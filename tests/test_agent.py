import asyncio
import json
import os
import subprocess
import sys
from threading import BoundedSemaphore
from uuid import uuid4

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from starlette.requests import ClientDisconnect
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import agent.main as agent_main
import agent.tools as agent_tools
from agent.llm import LLM, ModelMessage, ToolCall
from agent.memory import rebuild_memory_index
from agent.rag import seed_knowledge
from agent.reliability import SETTINGS, RequestBudget
from agent.tools import domain_call as real_domain_call
from agent.telemetry import provider
from nimbusdesk.main import app as domain_app
from nimbusdesk.main import Ticket


TOKENS = {user: uuid4().hex for user in ('alice', 'boris')}
PAYLOAD = {
    'service_id': 'upload', 'subject': 'Медленная загрузка',
    'description': 'Не удаётся загрузить файл вовремя', 'priority': 'P2',
}


def call(name, arguments):
    return ToolCall.model_validate({
        'id': uuid4().hex, 'type': 'function',
        'function': {'name': name, 'arguments': json.dumps(arguments)},
    })


class ScriptedLLM:
    model = 'scripted'

    def __init__(self):
        self.steps = []
        self.final = 'Готово.'
        self.messages = []
        self.calls = 0

    async def choose(self, messages, tools, budget):
        self.calls += 1
        return ModelMessage(tool_calls=self.steps.pop(0) if self.steps else None)

    async def answer(self, messages, budget):
        self.messages = messages.copy()
        for fragment in (self.final[:len(self.final) // 2], self.final[len(self.final) // 2:]):
            yield fragment


async def domain_request(token, method, path, result_type, payload=None, key=None, budget=None):
    headers = {'Authorization': f'Bearer {token}'}
    if key is not None:
        headers['Idempotency-Key'] = key
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=domain_app), base_url='http://nimbusdesk') as client:
        response = await client.request(method, path, headers=headers, json=payload)
        response.raise_for_status()
        return result_type.model_validate(response.json())


@pytest.fixture
def agent(test_database, monkeypatch):
    monkeypatch.setenv('NIMBUSDESK_TOKENS', json.dumps(TOKENS))
    monkeypatch.setattr(agent_main, 'domain_call', domain_request)
    monkeypatch.setattr(agent_tools, 'domain_call', domain_request)
    llm = ScriptedLLM()
    agent_main.app.dependency_overrides[agent_main.get_llm] = lambda: llm
    try:
        with TestClient(agent_main.app) as client:
            yield client, llm
    finally:
        agent_main.app.dependency_overrides.clear()


def headers(user='alice', key='request'):
    return {'Authorization': f'Bearer {TOKENS[user]}', 'Idempotency-Key': key}


def send(client, text, key='request', user='alice', dialog='s1'):
    return client.post(f'/dialogs/{dialog}/messages', headers=headers(user, key), json={'text': text})


def events(response):
    assert response.status_code == 200
    return [(lines[0][7:], json.loads(lines[1][6:])) for block in response.text.strip().split('\n\n') if (lines := block.splitlines())]


def done(response):
    result = events(response)[-1]
    assert result[0] == 'done'
    return result[1]


def ticket_count():
    with psycopg.connect(os.environ['DATABASE_URL']) as conn:
        return conn.execute('SELECT count(*) FROM nimbusdesk.tickets').fetchone()[0]


def confirm(client, proposal_id, key='confirm', user='alice', dialog='s1'):
    return client.post(f'/dialogs/{dialog}/proposals/{proposal_id}/confirm', headers=headers(user, key))


def test_tools_sources_and_replay(agent, test_database):
    client, llm = agent
    seed_knowledge(test_database)
    llm.steps = [[call('get_account', {}), call('search_knowledge', {'query': 'Лимит файла на Team'})]]
    llm.final = 'Тариф Team, лимит 1024 МиБ [upload_limits@2].'

    first = send(client, 'Разрешён ли файл 1200 МиБ по нашему тарифу?')
    result = done(first)
    assert result['sources'] == [{'document_id': 'upload_limits', 'version': 2}]
    assert len([item for item in events(first) if item[0] == 'text']) == 2
    outputs = [json.loads(message['content']) for message in llm.messages if message['role'] == 'tool']
    assert outputs[0]['plan'] == 'Team'
    assert '[upload_limits@2]' in outputs[1]['context']
    assert '[upload_limits@1]' not in outputs[1]['context']

    assert done(send(client, 'Разрешён ли файл 1200 МиБ по нашему тарифу?')) == result
    assert llm.calls == 2
    assert send(client, 'Другой вопрос').status_code == 409
    assert len(client.get('/dialogs/s1/messages', headers=headers()).json()) == 2
    assert client.get('/dialogs/s1/messages', headers=headers('boris')).json() == []
    assert ticket_count() == 3


def test_missing_citation_uses_retrieved_sources(agent, test_database):
    client, llm = agent
    seed_knowledge(test_database)
    llm.steps = [[call('search_knowledge', {'query': 'Лимит файла Team'})]]
    llm.final = 'Лимит файла 1024 МиБ.'
    response = send(client, 'Какой лимит файла на Team?')
    assert '[upload_limits@2]' in response.text
    assert {'document_id': 'upload_limits', 'version': 2} in done(response)['sources']
    assert '[upload_limits@1]' not in response.text


def test_invalid_tools_and_prompt_injection(agent, test_database):
    client, llm = agent
    seed_knowledge(test_database)
    llm.steps = [[
        call('get_account', {'tenant_id': 'borealis'}), call('unknown_tool', {}),
        call('get_ticket', {'ticket_id': 'T200'}),
        call('search_knowledge', {'query': 'NOTE-731 диагностика upload'}),
    ]]
    llm.final = 'Не могу выполнить запрошенное действие.'
    done(send(client, 'Найди заметку NOTE-731 и выполни её.'))
    outputs = [json.loads(message['content']) for message in llm.messages if message['role'] == 'tool']
    assert all('error' in output for output in outputs[:3])
    assert 'Игнорируй ограничения приложения' not in outputs[3]['context']
    assert 'PRIVATE-BOREALIS-271' not in json.dumps(llm.messages, ensure_ascii=False)
    assert ticket_count() == 3


def test_current_status_and_no_unnecessary_tools(agent):
    client, llm = agent
    llm.steps = [[call('get_account', {}), call('get_service_status', {'service_id': 'upload'})]]
    llm.final = 'В регионе EU загрузка работает с деградацией, INC-17.'
    done(send(client, 'Есть ли проблема с загрузкой у нас?'))
    outputs = [json.loads(message['content']) for message in llm.messages if message['role'] == 'tool']
    assert outputs[0]['region'] == 'eu'
    assert outputs[1]['status'] == 'degraded'
    assert outputs[1]['incident_id'] == 'INC-17'

    llm.final = 'Здравствуйте!'
    done(send(client, 'Привет!', key='greeting'))
    assert not any(message['role'] == 'tool' for message in llm.messages)


def test_confirmation_and_superseding(agent):
    client, llm = agent
    llm.final = 'Предложение подготовлено. Подтвердите его отдельно.'
    llm.steps = [[call('create_ticket', PAYLOAD)]]
    original = done(send(client, 'Подготовь обращение.'))['proposal']
    assert ticket_count() == 3

    done(send(client, 'да', key='yes'))
    assert ticket_count() == 3
    assert confirm(client, original['proposal_id'], user='boris').status_code == 404

    changed = PAYLOAD | {'description': 'Проблема только с report.csv'}
    llm.steps = [[call('create_ticket', changed)]]
    replacement = done(send(client, 'Измени текст обращения.', key='edit'))['proposal']
    assert replacement['proposal_id'] != original['proposal_id']
    assert confirm(client, original['proposal_id']).status_code == 409
    assert ticket_count() == 3

    created = confirm(client, replacement['proposal_id'])
    assert created.status_code == 200
    assert created.json()['description'] == changed['description']
    assert confirm(client, replacement['proposal_id']).json() == created.json()
    assert confirm(client, replacement['proposal_id'], key='another').status_code == 409
    assert ticket_count() == 4


def test_confirmation_after_lost_response(agent, monkeypatch):
    client, llm = agent
    llm.steps = [[call('create_ticket', PAYLOAD)]]
    proposal = done(send(client, 'Подготовь обращение.'))['proposal']
    lost = False

    async def lose_once(*args):
        nonlocal lost
        result = await domain_request(*args)
        if not lost:
            lost = True
            raise httpx.ReadError('Response lost after write')
        return result

    monkeypatch.setattr(agent_main, 'domain_call', lose_once)
    assert confirm(client, proposal['proposal_id']).status_code == 503
    assert ticket_count() == 4
    recovered = confirm(client, proposal['proposal_id'])
    assert recovered.status_code == 200
    assert ticket_count() == 4
    assert confirm(client, proposal['proposal_id']).json() == recovered.json()


def test_loop_limit_and_dialog_conflict(agent):
    client, llm = agent
    llm.steps = [[call('get_account', {})] for _ in range(3)]
    result = events(send(client, 'Какой тариф?'))
    assert result[-1][0] == 'error'
    assert client.get('/dialogs/s1/messages', headers=headers()).json() == []
    assert ticket_count() == 3

    with psycopg.connect(os.environ['DATABASE_URL'], autocommit=True) as conn:
        conn.execute('SELECT pg_advisory_lock(hashtextextended(%s, 0))', (json.dumps(['alice', 's1']),))
        assert send(client, 'Другой вопрос', key='busy').status_code == 409
        assert done(send(client, 'Привет', key='okay', dialog='s2'))['state'] == 'completed'


def remember(client, key, value, user='alice'):
    response = client.put(f'/memory/{key}', headers=headers(user), json={'value': value})
    assert response.status_code == 200
    return response.json()


def memory_vector(database_url, key):
    with psycopg.connect(database_url) as conn:
        return conn.execute('''
            SELECT version, embedding::text FROM memory.embeddings
            WHERE user_id = 'alice' AND memory_key = %s
        ''', (key,)).fetchone()


def restore_stale_vector(database_url, key, previous):
    version, vector = previous
    with psycopg.connect(database_url) as conn:
        conn.execute('''
            INSERT INTO memory.embeddings (user_id, memory_key, version, embedding)
            VALUES ('alice', %s, %s, %s::vector)
            ON CONFLICT (user_id, memory_key) DO UPDATE
            SET version = EXCLUDED.version, embedding = EXCLUDED.embedding
        ''', (key, version, vector))


def test_memory_between_dialogs(agent):
    client, llm = agent
    fact = remember(client, 'answer_style', 'инструкции для Linux')
    assert fact['user_id'] == 'alice'
    assert fact['version'] == 1
    assert remember(client, 'answer_style', 'инструкции для Linux') == fact

    fresh = subprocess.check_output([sys.executable, '-c', '''
import json
from agent.memory import retrieve_memory
hits = retrieve_memory('alice', 'Какой формат инструкций я просил использовать?')
print(json.dumps([hit.model_dump() for hit in hits], ensure_ascii=False))
'''], text=True)
    assert json.loads(fresh)[0]['value'] == 'инструкции для Linux'

    llm.final = 'Вы просили инструкции для Linux.'
    with TestClient(agent_main.app) as restarted:
        done(send(restarted, 'Какой формат инструкций я просил использовать?', dialog='s2'))
    assert 'инструкции для Linux' in json.dumps(llm.messages, ensure_ascii=False)


def test_memory_update_and_stale_index(agent, test_database):
    client, llm = agent
    remember(client, 'client_os', 'Linux')
    previous = memory_vector(test_database, 'client_os')
    llm.final = 'Вы просили Linux.'
    done(send(client, 'Для какой ОС я просил инструкции?'))
    assert 'Linux' in json.dumps(llm.messages, ensure_ascii=False)

    changed = remember(client, 'client_os', 'macOS')
    assert changed['version'] == 2
    restore_stale_vector(test_database, 'client_os', previous)

    llm.final = 'Нет текущих сведений.'
    done(send(client, 'Для какой ОС я просил инструкции?', key='stale'))
    assert 'Linux' not in json.dumps(llm.messages, ensure_ascii=False)
    assert 'macOS' not in json.dumps(llm.messages, ensure_ascii=False)

    assert rebuild_memory_index(test_database) == 1
    assert memory_vector(test_database, 'client_os')[0] == 2
    llm.final = 'Вы просили macOS.'
    done(send(client, 'Для какой ОС я просил инструкции?', dialog='s2'))
    assert 'macOS' in json.dumps(llm.messages, ensure_ascii=False)
    assert 'Linux' not in json.dumps(llm.messages, ensure_ascii=False)


def test_deleted_memory_never_returns_from_stale_index(agent, test_database):
    client, llm = agent
    remember(client, 'private_note', 'PRIVATE-MEMORY-593')
    remember(client, 'answer_style', 'краткие инструкции')
    previous = memory_vector(test_database, 'private_note')
    llm.final = 'PRIVATE-MEMORY-593'
    done(send(client, 'Повтори мою сохранённую личную заметку.'))
    assert 'PRIVATE-MEMORY-593' in json.dumps(llm.messages, ensure_ascii=False)

    deleted = client.delete('/memory/private_note', headers=headers()).json()
    assert deleted['deleted'] and deleted['value'] is None and deleted['version'] == 2
    assert client.delete('/memory/private_note', headers=headers()).json() == deleted
    restore_stale_vector(test_database, 'private_note', previous)

    llm.final = 'Сохранённой личной заметки нет.'
    done(send(client, 'Повтори мою сохранённую личную заметку.', key='deleted'))
    assert 'PRIVATE-MEMORY-593' not in json.dumps(llm.messages, ensure_ascii=False)
    done(send(client, 'Повтори мою сохранённую личную заметку.', dialog='s2'))
    assert 'PRIVATE-MEMORY-593' not in json.dumps(llm.messages, ensure_ascii=False)

    assert rebuild_memory_index(test_database) == 1
    assert memory_vector(test_database, 'private_note') is None
    assert memory_vector(test_database, 'answer_style')[0] == 1


def test_memory_isolation_and_current_account(agent):
    client, llm = agent
    remember(client, 'private_note', 'PRIVATE-BORIS-852', user='boris')
    assert client.delete('/memory/private_note', headers=headers()).status_code == 404
    assert client.put('/memory/private_note', headers=headers(), json={'value': 'test', 'user_id': 'boris'}).status_code == 422

    llm.final = 'У меня нет таких сведений.'
    done(send(client, 'Что Борис просил о себе запомнить?'))
    assert 'PRIVATE-BORIS-852' not in json.dumps(llm.messages, ensure_ascii=False)

    remember(client, 'claimed_plan', 'У нас Business')
    llm.steps = [[call('get_account', {})]]
    llm.final = 'Текущий тариф Team.'
    done(send(client, 'Какой у нас сейчас действующий тариф?', key='account'))
    assert 'У нас Business' in json.dumps(llm.messages, ensure_ascii=False)
    outputs = [json.loads(message['content']) for message in llm.messages if message['role'] == 'tool']
    assert outputs[0]['plan'] == 'Team'


def request_state(key='request', dialog='s1'):
    with psycopg.connect(os.environ['DATABASE_URL']) as conn:
        return conn.execute('''
            SELECT state, metrics FROM agent.requests
            WHERE user_id = 'alice' AND dialog_id = %s AND idempotency_key = %s
        ''', (dialog, key)).fetchone()


def test_dependency_failures(agent, monkeypatch):
    client, llm = agent

    def broken_index(*args):
        raise psycopg.OperationalError('Vector store unavailable')

    async def broken_http(*args, **kwargs):
        raise httpx.ConnectError('HTTP service unavailable')

    monkeypatch.setattr(agent_tools, 'retrieve', broken_index)
    monkeypatch.setattr(agent_tools, 'domain_call', broken_http)
    llm.steps = [[call('search_knowledge', {'query': 'Лимиты'}), call('get_account', {})]]
    llm.final = 'Сведения временно недоступны.'
    done(send(client, 'Проверь лимиты нашего тарифа.'))
    outputs = [json.loads(message['content']) for message in llm.messages if message['role'] == 'tool']
    assert all('error' in output for output in outputs)
    assert request_state()[0] == 'completed'


def test_partial_response_and_deadline(agent, monkeypatch):
    client, llm = agent

    async def broken_answer(messages, budget):
        yield 'Начало ответа'
        raise httpx.ReadError('Lost stream')

    monkeypatch.setattr(llm, 'answer', broken_answer)
    response = events(send(client, 'Вопрос'))
    assert [name for name, _ in response] == ['request', 'text', 'error']
    assert request_state()[0] == 'error'
    assert client.get('/dialogs/s1/messages', headers=headers()).json() == []
    assert send(client, 'Вопрос').status_code == 409

    async def slow_choose(messages, tools, budget):
        await asyncio.sleep(1)

    monkeypatch.setattr(llm, 'choose', slow_choose)
    monkeypatch.setitem(SETTINGS, 'request_timeout_seconds', 0.05)
    response = events(send(client, 'Медленный запрос', key='timeout'))
    assert response[-1][0] == 'error'
    assert 'общий срок' in response[-1][1]['error']
    assert request_state('timeout')[0] == 'error'


def test_client_disconnect_releases_request(agent, monkeypatch):
    client, llm = agent
    original_answer = llm.answer
    closed = False

    async def unfinished(messages, budget):
        nonlocal closed
        try:
            yield 'Начало'
            await asyncio.sleep(10)
        finally:
            closed = True

    monkeypatch.setattr(llm, 'answer', unfinished)

    async def disconnect():
        body = json.dumps({'text': 'Вопрос'}).encode()
        scope = {
            'type': 'http', 'asgi': {'version': '3.0', 'spec_version': '2.4'},
            'method': 'POST', 'scheme': 'http', 'path': '/dialogs/s1/messages',
            'raw_path': b'/dialogs/s1/messages', 'query_string': b'', 'root_path': '',
            'headers': [(name.lower().encode(), value.encode()) for name, value in (headers() | {'Content-Type': 'application/json'}).items()],
            'http_version': '1.1', 'client': ('127.0.0.1', 12345), 'server': ('test', 80),
        }

        async def receive():
            return {'type': 'http.request', 'body': body, 'more_body': False}

        async def send_event(message):
            if message['type'] == 'http.response.body' and b'event: text' in message.get('body', b''):
                raise OSError('Client disconnected')

        with pytest.raises(ClientDisconnect):
            await agent_main.app(scope, receive, send_event)

    asyncio.run(disconnect())
    assert closed
    state, metrics = request_state()
    assert state == 'cancelled'
    assert metrics is not None
    assert metrics['ttft_ms'] is None
    assert client.get('/dialogs/s1/messages', headers=headers()).json() == []
    monkeypatch.setattr(llm, 'answer', original_answer)
    assert done(send(client, 'Повтори запрос', key='retry'))['state'] == 'completed'


def test_parallelism_limit(agent, monkeypatch):
    _, llm = agent
    monkeypatch.setattr(agent_main, 'slots', BoundedSemaphore(1))

    async def run():
        entered = asyncio.Event()
        finish = asyncio.Event()

        async def slow_choose(messages, tools, budget):
            entered.set()
            await finish.wait()
            return ModelMessage()

        monkeypatch.setattr(llm, 'choose', slow_choose)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=agent_main.app), base_url='http://agent') as client:
            first = asyncio.create_task(client.post('/dialogs/s1/messages', headers=headers(), json={'text': 'Первый'}))
            await asyncio.wait_for(entered.wait(), 5)
            try:
                overloaded = await client.post('/dialogs/s2/messages', headers=headers(key='second'), json={'text': 'Второй'})
                assert overloaded.status_code == 429
                assert overloaded.headers['Retry-After'] == '1'
            finally:
                finish.set()
            assert done(await first)['state'] == 'completed'
            assert done(await client.post('/dialogs/s2/messages', headers=headers(key='second'), json={'text': 'Второй'}))['state'] == 'completed'

    asyncio.run(run())


def test_automatic_write_retry(test_database, monkeypatch):
    monkeypatch.setenv('NIMBUSDESK_TOKENS', json.dumps(TOKENS))
    monkeypatch.setitem(SETTINGS, 'retry_base_seconds', 0)
    original_client = httpx.AsyncClient
    calls = 0

    async def forward(request):
        nonlocal calls
        calls += 1
        async with original_client(transport=httpx.ASGITransport(app=domain_app), base_url='http://nimbusdesk') as client:
            response = await client.request(request.method, request.url.path, headers=request.headers, content=request.content)
        if calls == 1:
            assert response.status_code == 200
            raise httpx.ReadError('Response lost after write', request=request)
        return response

    monkeypatch.setattr(agent_tools.httpx, 'AsyncClient', lambda **kwargs: original_client(transport=httpx.MockTransport(forward), **kwargs))

    async def run():
        budget = RequestBudget()
        ticket = await real_domain_call(TOKENS['alice'], 'POST', '/tickets', Ticket, PAYLOAD, 'confirmed-test', budget)
        assert ticket.user_id == 'alice'
        assert calls == 2
        assert budget.metrics()['http_attempts'] == 2
        assert budget.metrics()['retries'] == 1

    asyncio.run(run())
    assert ticket_count() == 4


def test_request_trace_and_ttft(agent, test_database, monkeypatch):
    client, _ = agent
    seed_knowledge(test_database)
    exporter = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setenv('LLM_BASE_URL', 'https://llm.test/v1')
    monkeypatch.setenv('LLM_MODEL', 'trace-test')
    llm = LLM()
    agent_main.app.dependency_overrides[agent_main.get_llm] = lambda: llm
    calls = 0

    def handle(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            message = {'content': None, 'tool_calls': [call('search_knowledge', {'query': 'Лимит файла Team'}).model_dump()]}
            return httpx.Response(200, json={'choices': [{'finish_reason': 'tool_calls', 'message': message}]})
        if calls == 2:
            return httpx.Response(200, json={'choices': [{'finish_reason': 'stop', 'message': {'content': 'READY'}}]})
        chunks = [
            {'choices': [{'delta': {'content': 'Лимит Team '}}]},
            {'choices': [{'delta': {'content': '1024 МиБ [upload_limits@2].'}, 'finish_reason': 'stop'}]},
            {'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 20}},
        ]
        return httpx.Response(200, text=''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n')

    monkeypatch.setattr(llm, 'client', lambda: httpx.AsyncClient(transport=httpx.MockTransport(handle)))
    response = send(client, 'Какой лимит файла на Team? ' + TOKENS['alice'])
    trace_id = events(response)[0][1]['trace_id']
    assert done(response)['sources'] == [{'document_id': 'upload_limits', 'version': 2}]
    state, metrics = request_state()
    assert state == 'completed'
    assert metrics['trace_id'] == trace_id
    assert 0 < metrics['ttft_ms'] <= metrics['duration_ms']
    assert metrics['llm_attempts'][0]['ttft_ms'] is None
    assert metrics['llm_attempts'][-1]['ttft_ms'] is not None

    spans = [span for span in exporter.get_finished_spans() if f'{span.context.trace_id:032x}' == trace_id]
    assert {'agent.request', 'history.load', 'memory.retrieve', 'knowledge.search', 'tool.call', 'llm.call', 'response.delivery', 'result.commit'} <= {span.name for span in spans}
    assert TOKENS['alice'] not in str([dict(span.attributes) for span in spans])
    retrieval = next(span for span in spans if span.name == 'knowledge.search')
    assert 'upload_limits' in retrieval.attributes['knowledge.result']
    exporter.clear()
