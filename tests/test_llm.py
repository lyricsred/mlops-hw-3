import asyncio
import json

import httpx
import pytest

from agent.llm import LLM
from agent.embeddings import CONFIG
from agent.reliability import SETTINGS, AgentLimit, RequestBudget, wait_retry
from agent.tools import tool_schemas


def test_openai_protocol(monkeypatch):
    monkeypatch.setenv('LLM_BASE_URL', 'https://llm.test/v1')
    monkeypatch.setenv('LLM_MODEL', 'test-model')
    monkeypatch.setenv('LLM_API_KEY', 'test-key')
    llm = LLM()

    def handle(request):
        assert request.url.path == '/v1/chat/completions'
        payload = json.loads(request.content)
        assert payload['model'] == 'test-model'
        if payload.get('stream'):
            chunks = [
                {'choices': [{'delta': {'content': 'Привет'}}]},
                {'choices': [{'delta': {'content': '!'}, 'finish_reason': 'stop'}]},
            ]
            stream = ''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n'
            return httpx.Response(200, text=stream)
        assert len(payload['tools']) == 5
        return httpx.Response(200, json={'choices': [{'finish_reason': 'tool_calls', 'message': {
            'content': None, 'tool_calls': [{'id': 'call', 'type': 'function', 'function': {'name': 'get_account', 'arguments': '{}'}}],
        }}]})

    monkeypatch.setattr(llm, 'client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    async def run():
        messages = [{'role': 'user', 'content': 'Привет'}]
        budget = RequestBudget()
        choice = await llm.choose(messages, tool_schemas(), budget)
        assert choice.tool_calls[0].function.name == 'get_account'
        assert [fragment async for fragment in llm.answer(messages, budget)] == ['Привет', '!']
        assert budget.metrics()['llm_calls'] == 2

    asyncio.run(run())


def stream_response():
    chunks = [
        {'choices': [{'delta': {'content': 'Ответ'}, 'finish_reason': 'stop'}]},
        {'choices': [], 'usage': {'prompt_tokens': 10, 'completion_tokens': 2}},
    ]
    return httpx.Response(200, text=''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n')


@pytest.mark.parametrize('failure', [429, 503, 'timeout'])
@pytest.mark.parametrize('stream', [False, True])
def test_model_retries(monkeypatch, failure, stream):
    monkeypatch.setenv('LLM_BASE_URL', 'https://llm.test/v1')
    monkeypatch.setenv('LLM_MODEL', 'test-model')
    monkeypatch.setitem(SETTINGS, 'retry_base_seconds', 0)
    llm = LLM()
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            if failure == 'timeout':
                raise httpx.ReadTimeout('Test timeout', request=request)
            return httpx.Response(failure, headers={'Retry-After': '0'})
        if stream:
            return stream_response()
        return httpx.Response(200, json={
            'choices': [{'finish_reason': 'stop', 'message': {'content': 'READY'}}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 2},
        })

    monkeypatch.setattr(llm, 'client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    async def run():
        budget = RequestBudget()
        messages = [{'role': 'user', 'content': 'Привет'}]
        if stream:
            assert [fragment async for fragment in llm.answer(messages, budget)] == ['Ответ']
        else:
            assert (await llm.choose(messages, tool_schemas(), budget)).content == 'READY'
        metrics = budget.metrics()
        assert calls == metrics['llm_calls'] == 2
        assert metrics['retries'] == 1
        assert metrics['usage_incomplete']
        assert metrics['llm_attempts'][0]['state'] == 'error'
        assert metrics['llm_attempts'][1]['token_source'] == 'provider'

    asyncio.run(run())


def test_partial_stream_never_restarts(monkeypatch):
    monkeypatch.setenv('LLM_BASE_URL', 'https://llm.test/v1')
    monkeypatch.setenv('LLM_MODEL', 'test-model')
    llm = LLM()
    calls = 0

    class BrokenStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            chunk = {'choices': [{'delta': {'content': 'Начало'}}]}
            yield f'data: {json.dumps(chunk)}\n\n'.encode()
            raise httpx.ReadError('Lost response')

    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(200, stream=BrokenStream())

    monkeypatch.setattr(llm, 'client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    async def run():
        budget = RequestBudget()
        fragments = []
        with pytest.raises(httpx.ReadError):
            async for fragment in llm.answer([{'role': 'user', 'content': 'Вопрос'}], budget):
                fragments.append(fragment)
        assert fragments == ['Начало']
        assert calls == 1
        assert budget.metrics()['retries'] == 0
        assert budget.metrics()['usage_incomplete']

    asyncio.run(run())


@pytest.mark.parametrize(('setting', 'limit'), [('max_llm_calls', 1), ('max_total_output_tokens', 500), ('max_total_input_bytes', 1)])
def test_model_budget_before_retry(monkeypatch, setting, limit):
    monkeypatch.setenv('LLM_BASE_URL', 'https://llm.test/v1')
    monkeypatch.setenv('LLM_MODEL', 'test-model')
    monkeypatch.setitem(SETTINGS, 'retry_base_seconds', 0)
    monkeypatch.setitem(SETTINGS, setting, limit)
    llm = LLM()
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        return httpx.Response(503)

    monkeypatch.setattr(llm, 'client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))

    async def run():
        budget = RequestBudget()
        with pytest.raises(AgentLimit):
            await llm.choose([{'role': 'user', 'content': 'Вопрос'}], tool_schemas(), budget)
        assert calls == (0 if setting == 'max_total_input_bytes' else 1)

    asyncio.run(run())


def test_retry_limit_and_retry_after(monkeypatch):
    monkeypatch.setitem(SETTINGS, 'retry_base_seconds', 0)
    delays = []

    async def sleep(delay):
        delays.append(delay)

    monkeypatch.setattr('agent.reliability.asyncio.sleep', sleep)
    request = httpx.Request('POST', 'https://llm.test/v1/chat/completions')
    error = httpx.HTTPStatusError('Rate limited', request=request, response=httpx.Response(429, headers={'Retry-After': '2'}))

    async def run():
        budget = RequestBudget()
        await wait_retry(error, 0, budget)
        assert delays == [2.0]
        with pytest.raises(httpx.HTTPStatusError):
            await wait_retry(error, SETTINGS['max_retries'], budget)
        budget.deadline = budget.started + 1
        with pytest.raises(AgentLimit):
            await wait_retry(error, 0, budget)

    asyncio.run(run())


def test_nonretryable_model_error(monkeypatch):
    monkeypatch.setenv('LLM_BASE_URL', 'https://llm.test/v1')
    monkeypatch.setenv('LLM_MODEL', 'test-model')
    llm = LLM()
    monkeypatch.setattr(llm, 'client', lambda: httpx.AsyncClient(
        transport=httpx.MockTransport(lambda request: httpx.Response(401)),
    ))

    async def run():
        budget = RequestBudget()
        with pytest.raises(httpx.HTTPStatusError):
            await llm.choose([{'role': 'user', 'content': 'Вопрос'}], tool_schemas(), budget)
        assert budget.metrics()['llm_calls'] == 1
        assert budget.metrics()['retries'] == 0

    asyncio.run(run())


def test_usage_and_cost(monkeypatch):
    monkeypatch.setitem(CONFIG, 'pricing', {
        'enabled': True, 'input_per_million': 1.0, 'output_per_million': 2.0,
        'currency': 'USD', 'date': '2026-12-18', 'source': 'Test pricing',
    })
    budget = RequestBudget()
    payload = {'messages': [{'role': 'user', 'content': 'Вопрос'}], 'max_tokens': 500}
    with budget.model_attempt(payload) as record:
        record['usage'] = {'prompt_tokens': 100, 'completion_tokens': 50}
    metrics = budget.metrics()
    assert metrics['input_tokens'] == 100
    assert metrics['output_tokens'] == 50
    assert metrics['reserved_output_tokens'] == 500
    assert metrics['cost'] == pytest.approx(0.0002)
    assert metrics['pricing']['currency'] == 'USD'
    assert not metrics['usage_estimated']
