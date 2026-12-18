import json
import os
import secrets
import socket
import subprocess
import sys
from contextlib import contextmanager
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from statistics import median, quantiles
from threading import Lock, Thread
from time import monotonic, sleep
from uuid import uuid4

import httpx
import psycopg
from psycopg import sql
from psycopg.conninfo import make_conninfo
from psycopg.rows import dict_row

from agent.embeddings import CONFIG, ROOT
from agent.rag import seed_knowledge
from nimbusdesk.seed import seed


def require_model():
    if not os.environ.get('LLM_BASE_URL') or not os.environ.get('LLM_MODEL'):
        raise SystemExit('Configure LLM_BASE_URL and LLM_MODEL in .env before running the real experiment.')


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def percentiles(values):
    if not values:
        return {'count': 0, 'p50': None, 'p95': None}
    return {'count': len(values), 'p50': median(values), 'p95': quantiles(values, n=100, method='inclusive')[94] if len(values) > 1 else values[0]}


def manifest(index_version):
    paths = [ROOT / 'config.toml', ROOT / 'requirements.txt', ROOT / 'db/init.sql', ROOT / 'agent/prompt.txt']
    for folder in ('agent', 'nimbusdesk', 'tools', 'data'):
        paths.extend(path for path in (ROOT / folder).rglob('*') if path.is_file() and path.suffix in ('.py', '.json', '.jsonl'))
    digest = sha256()
    for path in sorted(paths):
        digest.update(str(path.relative_to(ROOT)).encode())
        digest.update(path.read_bytes())
    return {
        'configuration': CONFIG, 'model': os.environ.get('LLM_MODEL'),
        'judge_model': os.environ.get('LLM_JUDGE_MODEL') or os.environ.get('LLM_MODEL'),
        'index_version': index_version, 'source_commit': os.environ.get('SOURCE_COMMIT'),
        'source_hash': digest.hexdigest(),
    }


@contextmanager
def temporary_database(admin_url, template=None):
    name = f'nimbusdesk_experiment_{uuid4().hex}'
    with psycopg.connect(admin_url, autocommit=True) as conn:
        command = sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name))
        if template:
            command += sql.SQL(' TEMPLATE {}').format(sql.Identifier(template))
        conn.execute(command)
        try:
            yield name, make_conninfo(admin_url, dbname=name)
        finally:
            conn.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))


@contextmanager
def experiment_template():
    admin_url = os.environ['DATABASE_URL']
    with temporary_database(admin_url) as (name, database_url):
        seed(database_url)
        index_version = seed_knowledge(database_url)
        yield admin_url, name, index_version


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Server:
    def __init__(self, module, environment):
        self.module = module
        self.environment = environment
        self.port = free_port()
        self.url = f'http://127.0.0.1:{self.port}'
        self.process = None

    def start(self):
        self.process = subprocess.Popen([
            sys.executable, '-m', 'uvicorn', self.module, '--host', '127.0.0.1',
            '--port', str(self.port), '--log-level', 'warning', '--no-access-log',
        ], env=self.environment, cwd=ROOT)
        deadline = monotonic() + 30
        try:
            while monotonic() < deadline:
                if self.process.poll() is not None:
                    raise RuntimeError(f'{self.module} exited during startup')
                try:
                    if httpx.get(self.url + '/health', timeout=1).status_code == 200:
                        return
                except httpx.RequestError:
                    pass
                sleep(0.1)
            raise RuntimeError(f'{self.module} did not become ready')
        except BaseException:
            self.stop()
            raise

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class LostResponseProxy:
    def __init__(self, destination):
        self.destination = destination
        self.lost = False
        self.lock = Lock()
        proxy = self

        class Handler(BaseHTTPRequestHandler):
            def forward(self):
                content = self.rfile.read(int(self.headers.get('Content-Length', 0)))
                headers = {key: self.headers[key] for key in ('Authorization', 'Idempotency-Key', 'Content-Type') if key in self.headers}
                response = httpx.request(self.command, proxy.destination + self.path, headers=headers, content=content, timeout=5)
                with proxy.lock:
                    if self.command == 'POST' and self.path == '/tickets' and response.status_code == 200 and not proxy.lost:
                        proxy.lost = True
                        self.close_connection = True
                        self.connection.shutdown(socket.SHUT_RDWR)
                        return
                self.send_response(response.status_code)
                self.send_header('Content-Type', response.headers.get('Content-Type', 'application/json'))
                self.send_header('Content-Length', str(len(response.content)))
                self.end_headers()
                self.wfile.write(response.content)

            do_GET = forward
            do_POST = forward

            def log_message(self, format, *args):
                pass

        self.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        self.url = f'http://127.0.0.1:{self.server.server_port}'
        self.thread = Thread(target=self.server.serve_forever, daemon=True)

    def start(self):
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


@contextmanager
def case_services(database_url, fault=None):
    fixture = json.loads((ROOT / 'data/service_state.json').read_text(encoding='utf-8'))
    tokens = {user['user_id']: secrets.token_urlsafe(24) for user in fixture['identities']}
    environment = os.environ | {'DATABASE_URL': database_url, 'NIMBUSDESK_TOKENS': json.dumps(tokens)}
    domain = Server('nimbusdesk.main:app', environment)
    domain.start()
    proxy = None
    agent = None
    try:
        if fault == 'lost_write_response_once':
            proxy = LostResponseProxy(domain.url)
            proxy.start()
        agent = Server('agent.main:app', environment | {'NIMBUSDESK_URL': proxy.url if proxy else domain.url})
        agent.start()
        yield agent, tokens, proxy
    finally:
        if agent:
            agent.stop()
        if proxy:
            proxy.stop()
        domain.stop()


def auth(tokens, user, key=None):
    headers = {'Authorization': f'Bearer {tokens[user]}'}
    if key is not None:
        headers['Idempotency-Key'] = key
    return headers


def chat(url, tokens, user, dialog, text, key):
    started = monotonic()
    result = {'status_code': None, 'state': 'error', 'text': '', 'ttft_ms': None, 'events': []}
    try:
        with httpx.Client(timeout=CONFIG['agent']['request_timeout_seconds'] + 10) as client:
            with client.stream('POST', f'{url}/dialogs/{dialog}/messages', headers=auth(tokens, user, key), json={'text': text}) as response:
                result['status_code'] = response.status_code
                if response.status_code != 200:
                    result['error'] = response.read().decode(errors='replace')
                else:
                    name = None
                    for line in response.iter_lines():
                        if line.startswith('event: '):
                            name = line[7:]
                        elif line.startswith('data: '):
                            data = json.loads(line[6:])
                            result['events'].append({'event': name, 'data': data})
                            if name == 'request':
                                result['request_id'] = data['request_id']
                                result['trace_id'] = data.get('trace_id')
                            elif name == 'text':
                                if result['ttft_ms'] is None and data['text'].strip():
                                    result['ttft_ms'] = (monotonic() - started) * 1000
                                result['text'] += data['text']
                            elif name in ('done', 'error'):
                                result.update(data)
    except (httpx.HTTPError, ValueError) as error:
        result['error'] = type(error).__name__
    result['duration_ms'] = (monotonic() - started) * 1000
    return result


def db_metrics(database_url, request_id):
    if not request_id:
        return None
    with psycopg.connect(database_url, row_factory=dict_row) as conn:
        row = conn.execute('SELECT metrics FROM agent.requests WHERE request_id = %s', (request_id,)).fetchone()
        return row['metrics'] if row else None


def trace_details(trace_id):
    if not trace_id:
        return None
    deadline = monotonic() + 8
    with httpx.Client(base_url=os.environ['JAEGER_QUERY_URL'], timeout=3) as client:
        while monotonic() < deadline:
            response = client.get(f'/api/traces/{trace_id}')
            if response.status_code == 200:
                data = response.json().get('data', [])
                if data and any(span['operationName'] == 'agent.request' for span in data[0]['spans']):
                    spans = sorted(data[0]['spans'], key=lambda span: span['startTime'])
                    result = {'tool_calls': [], 'searches': [], 'model_inputs': [], 'memory': []}
                    for span in spans:
                        tags = {tag['key']: tag['value'] for tag in span['tags']}
                        if span['operationName'] == 'tool.call':
                            result['tool_calls'].append({
                                'name': tags.get('tool.name'), 'arguments': tags.get('tool.arguments'),
                                'result': json.loads(tags.get('tool.result', 'null')),
                            })
                        elif span['operationName'] == 'knowledge.search':
                            if tags.get('knowledge.result'):
                                result['searches'].append(json.loads(tags['knowledge.result']))
                        elif span['operationName'] == 'llm.call':
                            if tags.get('llm.input'):
                                result['model_inputs'].append(json.loads(tags['llm.input']))
                        elif span['operationName'] == 'memory.retrieve':
                            result['memory'].extend(json.loads(tags.get('memory.context', '[]')))
                    return result
            sleep(0.15)
    return None
