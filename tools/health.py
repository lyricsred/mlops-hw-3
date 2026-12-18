import os

import httpx
import psycopg


def http_probe(url, headers=None):
    httpx.get(url, headers=headers, timeout=5).raise_for_status()


def database_probe():
    with psycopg.connect(os.environ['DATABASE_URL'], connect_timeout=5) as conn:
        conn.execute('SELECT %s::vector <-> %s::vector', ('[1,2]', '[1,2]')).fetchone()


def check(name, probe):
    try:
        probe()
    except (httpx.HTTPError, psycopg.Error) as error:
        print(f'{name}: unavailable ({type(error).__name__})')
        return False
    print(f'{name}: ok')
    return True


def main():
    healthy = [
        check('Agent', lambda: http_probe('http://localhost:8000/health')),
        check('PostgreSQL / pgvector', database_probe),
        check('NimbusDesk', lambda: http_probe(os.environ['NIMBUSDESK_URL'] + '/health')),
        check('Jaeger', lambda: http_probe(os.environ['JAEGER_HEALTH_URL'])),
    ]

    base_url = os.environ.get('LLM_BASE_URL', '').rstrip('/')
    if base_url:
        key = os.environ.get('LLM_API_KEY', '')
        headers = {'Authorization': f'Bearer {key}'} if key else None
        check('LLM API', lambda: http_probe(base_url + '/models', headers))
    else:
        print('LLM API: not configured')

    return 0 if all(healthy) else 1


if __name__ == '__main__':
    raise SystemExit(main())

