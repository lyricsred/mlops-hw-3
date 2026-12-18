import json
import os
import sys
from pathlib import Path
from time import monotonic, sleep
from unittest.mock import patch
from uuid import uuid4

import httpx
import psycopg
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row

import agent.main as agent_main
from agent.embeddings import CONFIG
from agent.llm import LLM
from agent.rag import seed_knowledge
from agent.telemetry import provider
from nimbusdesk.main import app as domain_app
from nimbusdesk.seed import seed


ASYNC_CLIENT = httpx.AsyncClient
DOMAIN_URL = 'http://isolated-nimbusdesk'


def call(name, arguments):
    return {'id': uuid4().hex, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}


class ControlledModel(LLM):
    def __init__(self, plans, answer, fail_once=False):
        super().__init__()
        self.model = 'controlled-llm'
        self.base_url = 'http://controlled-llm/v1'
        self.plans = list(plans)
        self.final = answer
        self.fail_once = fail_once

    def client(self):
        return ASYNC_CLIENT(transport=httpx.MockTransport(self.respond))

    def respond(self, request):
        payload = json.loads(request.content)
        if self.fail_once:
            self.fail_once = False
            return httpx.Response(503)
        if payload.get('stream'):
            middle = len(self.final) // 2
            chunks = [
                {'choices': [{'delta': {'content': self.final[:middle]}}]},
                {'choices': [{'delta': {'content': self.final[middle:]}, 'finish_reason': 'stop'}]},
                {'choices': [], 'usage': {'prompt_tokens': 100, 'completion_tokens': 20}},
            ]
            return httpx.Response(200, text=''.join(f'data: {json.dumps(chunk)}\n\n' for chunk in chunks) + 'data: [DONE]\n\n')
        selected = self.plans.pop(0) if self.plans else []
        message = {'content': None, 'tool_calls': [call(name, arguments) for name, arguments in selected]} if selected else {'content': 'READY'}
        return httpx.Response(200, json={
            'choices': [{'message': message, 'finish_reason': 'tool_calls' if selected else 'stop'}],
            'usage': {'prompt_tokens': 100, 'completion_tokens': 10},
        })


def isolated_http_client(*args, **kwargs):
    if kwargs.get('base_url') == DOMAIN_URL:
        return ASYNC_CLIENT(*args, transport=httpx.ASGITransport(app=domain_app), **kwargs)
    return ASYNC_CLIENT(*args, **kwargs)


def run_cases(database_url, token):
    scenarios = [
        ('ordinary', 'Какой лимит файла на Team?', [[('search_knowledge', {'query': 'Лимит файла Team'})]],
         'Лимит Team составляет 1024 МиБ [upload_limits@2].', False),
        ('multiple_tools', 'Есть ли сейчас проблема с загрузкой у нас?', [[('get_account', {}), ('get_service_status', {'service_id': 'upload'})]],
         'В регионе EU загрузка работает с деградацией, INC-17.', False),
        ('recovery', 'Какой у моей организации тариф?', [[('get_account', {})]], 'Текущий тариф Team.', True),
        ('limit', 'Какой у моей организации тариф?', [[('get_account', {})]] * 3, '', False),
    ]
    results = []
    with patch('agent.tools.httpx.AsyncClient', side_effect=isolated_http_client), TestClient(agent_main.app) as client:
        for name, text, plans, answer, failure in scenarios:
            model = ControlledModel(plans, answer, failure)
            agent_main.app.dependency_overrides[agent_main.get_llm] = lambda model=model: model
            response = client.post(f'/dialogs/{name}/messages', headers={
                'Authorization': f'Bearer {token}', 'Idempotency-Key': name,
            }, json={'text': text})
            response.raise_for_status()
            first = json.loads(response.text.splitlines()[1][6:])
            with psycopg.connect(database_url, row_factory=dict_row) as conn:
                row = conn.execute('''
                    SELECT request_id, state, result, metrics FROM agent.requests WHERE request_id = %s
                ''', (first['request_id'],)).fetchone()
            result = {'scenario': name, 'query': text, 'trace_id': first['trace_id'], 'request_id': first['request_id'], **row}
            assert row['state'] == ('error' if name == 'limit' else 'completed')
            assert row['metrics']['trace_id'] == first['trace_id']
            results.append(result)
    agent_main.app.dependency_overrides.clear()
    return results


def export_traces(results, output):
    if not provider.force_flush(timeout_millis=10000):
        raise RuntimeError('Trace exporter did not flush')
    output.mkdir(parents=True, exist_ok=True)
    with httpx.Client(base_url=os.environ['JAEGER_QUERY_URL'], timeout=5) as client:
        for result in results:
            identifier = result['trace_id']
            deadline = monotonic() + 10
            while True:
                response = client.get(f'/api/traces/{identifier}')
                if response.status_code == 200 and response.json().get('data'):
                    trace_data = response.json()
                    break
                if response.status_code not in (200, 404) or monotonic() >= deadline:
                    raise RuntimeError(f'Trace {identifier} is unavailable in Jaeger')
                sleep(0.2)
            name = result['scenario']
            (output / f'{name}.json').write_text(json.dumps(trace_data, ensure_ascii=False, indent=2), encoding='utf-8')
    summary = {
        'provider': 'controlled-llm', 'usage': 'synthetic provider usage',
        'requests': len(results), 'completed': sum(row['state'] == 'completed' for row in results),
        'errors': sum(row['state'] == 'error' for row in results),
        'cancelled': sum(row['state'] == 'cancelled' for row in results),
        'with_retries': sum(row['metrics']['retries'] > 0 for row in results),
        'limited': sum(row['metrics']['reason'] == 'limit' for row in results),
        'scenarios': results,
    }
    summary['rates'] = {key: summary[key] / summary['requests'] for key in ('errors', 'cancelled', 'with_retries', 'limited')}
    (output / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Exported {len(results)} controlled traces')


def main(output):
    admin_url = os.environ['DATABASE_URL']
    name = f'nimbusdesk_trace_{uuid4().hex}'
    database_url = make_conninfo(admin_url, dbname=name)
    token = uuid4().hex
    CONFIG['pricing']['enabled'] = False
    with psycopg.connect(admin_url, autocommit=True) as conn:
        conn.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        try:
            seed(database_url)
            seed_knowledge(database_url)
            os.environ['DATABASE_URL'] = database_url
            os.environ['NIMBUSDESK_TOKENS'] = json.dumps({'alice': token})
            os.environ['NIMBUSDESK_URL'] = DOMAIN_URL
            results = run_cases(database_url, token)
            export_traces(results, output)
        finally:
            conn.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))


if __name__ == '__main__':
    main(Path(sys.argv[1]))
