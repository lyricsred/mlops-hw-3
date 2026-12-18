import json
import os
from time import monotonic
from typing import Literal

import httpx
from pydantic import BaseModel

from agent.reliability import SETTINGS, AgentLimit, wait_retry


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str
    type: Literal['function']
    function: FunctionCall


class ModelMessage(BaseModel):
    content: str | None = None
    tool_calls: list[ToolCall] | None = None


class LLM:
    def __init__(self):
        self.base_url = os.environ.get('LLM_BASE_URL', '').rstrip('/')
        self.model = os.environ.get('LLM_MODEL', '')
        key = os.environ.get('LLM_API_KEY', '')
        self.headers = {'Authorization': f'Bearer {key}'} if key else {}

    def client(self):
        if not self.base_url or not self.model:
            raise ValueError('LLM is not configured')
        return httpx.AsyncClient(headers=self.headers, timeout=SETTINGS['llm_timeout_seconds'])

    def payload(self, messages, max_tokens):
        payload = {
            'model': self.model,
            'messages': messages,
            'temperature': SETTINGS['temperature'],
            'max_tokens': max_tokens,
        }
        if SETTINGS.get('reasoning_effort'):
            payload['reasoning_effort'] = SETTINGS['reasoning_effort']
        return payload

    async def choose(self, messages, tools, budget):
        payload = self.payload(messages, SETTINGS['planning_max_tokens']) | {
            'tools': tools, 'tool_choice': 'auto',
        }
        async with self.client() as client:
            for attempt in range(SETTINGS['max_retries'] + 1):
                try:
                    with budget.model_attempt(payload, retry=attempt > 0) as record:
                        response = await client.post(f'{self.base_url}/chat/completions', json=payload)
                        record['http_status'] = response.status_code
                        response.raise_for_status()
                        data = response.json()
                        record['usage'] = data.get('usage')
                        record['response_model'] = data.get('model')
                        record['provider'] = data.get('provider')
                        choice = data['choices'][0]
                        record['output'] = json.dumps(choice['message'], ensure_ascii=False)
                        if choice['finish_reason'] == 'length':
                            raise AgentLimit('Достигнут лимит вывода при выборе инструмента')
                        return ModelMessage.model_validate(choice['message'])
                except httpx.HTTPError as error:
                    await wait_retry(error, attempt, budget)

    async def answer(self, messages, budget):
        payload = self.payload(messages, SETTINGS['max_output_tokens']) | {'stream': True}
        if SETTINGS['stream_usage']:
            payload['stream_options'] = {'include_usage': True}
        async with self.client() as client:
            for attempt in range(SETTINGS['max_retries'] + 1):
                emitted = False
                try:
                    with budget.model_attempt(payload, retry=attempt > 0) as record:
                        async with client.stream('POST', f'{self.base_url}/chat/completions', json=payload) as response:
                            record['http_status'] = response.status_code
                            response.raise_for_status()
                            finish_reason = None
                            done = False
                            async for line in response.aiter_lines():
                                if not line.startswith('data:'):
                                    continue
                                data = line[5:].strip()
                                if data == '[DONE]':
                                    done = True
                                    break
                                chunk = json.loads(data)
                                if chunk.get('model'):
                                    record['response_model'] = chunk['model']
                                if chunk.get('provider'):
                                    record['provider'] = chunk['provider']
                                if chunk.get('usage'):
                                    record['usage'] = chunk['usage']
                                for choice in chunk.get('choices', []):
                                    text = choice.get('delta', {}).get('content')
                                    if text:
                                        if text.strip() and record['ttft_ms'] is None:
                                            record['ttft_ms'] = (monotonic() - record['started']) * 1000
                                        record['output'] += text
                                        emitted = True
                                        yield text
                                    finish_reason = choice.get('finish_reason') or finish_reason
                            if finish_reason == 'length':
                                raise AgentLimit('Достигнут лимит вывода ответа')
                            if finish_reason == 'stop' or (done and finish_reason is None):
                                return
                            raise httpx.RemoteProtocolError('Model stream ended without completion')
                except httpx.HTTPError as error:
                    if emitted:
                        raise
                    await wait_retry(error, attempt, budget)
