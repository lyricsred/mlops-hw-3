import json
import os
from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import httpx
import psycopg
import pytest
from fastapi.testclient import TestClient
from nimbusdesk.main import app
from nimbusdesk.seed import seed


TOKENS = {user: uuid4().hex for user in ('alice', 'anton', 'olga', 'boris')}
PAYLOAD = {
    'service_id': 'upload',
    'subject': 'Медленная загрузка',
    'description': 'Не удаётся загрузить файл вовремя',
    'priority': 'P2',
}


@pytest.fixture
def client(test_database, monkeypatch):
    monkeypatch.setenv('NIMBUSDESK_TOKENS', json.dumps(TOKENS))
    with TestClient(app) as test_client:
        yield test_client


def headers(user, key=None):
    result = {'Authorization': f'Bearer {TOKENS[user]}'}
    if key is not None:
        result['Idempotency-Key'] = key
    return result


def ticket_count():
    with psycopg.connect(os.environ['DATABASE_URL']) as conn:
        return conn.execute('SELECT count(*) FROM nimbusdesk.tickets').fetchone()[0]


def test_authentication_and_account(client):
    assert client.get('/account').status_code == 401
    assert client.get('/account', headers={'Authorization': 'Bearer invalid'}).status_code == 401

    alice = client.get('/account?tenant_id=borealis', headers=headers('alice'))
    boris = client.get('/account', headers=headers('boris'))

    assert alice.status_code == 200
    assert alice.json()['tenant_id'] == 'aurora'
    assert alice.json()['plan'] == 'Team'
    assert boris.json()['tenant_id'] == 'borealis'
    assert boris.json()['plan'] == 'Business'


def test_service_status(client):
    alice = client.get('/services/upload/status?region=us', headers=headers('alice'))
    boris = client.get('/services/auth/status', headers=headers('boris'))

    assert alice.json()['region'] == 'eu'
    assert alice.json()['status'] == 'degraded'
    assert alice.json()['incident_id'] == 'INC-17'
    assert boris.json()['region'] == 'us'
    assert boris.json()['status'] == 'outage'
    assert boris.json()['incident_id'] == 'INC-23'
    assert client.get('/services/unknown/status', headers=headers('alice')).status_code == 404


@pytest.mark.parametrize(('user', 'ticket_id', 'status'), [
    ('alice', 'T100', 200),
    ('alice', 'T101', 404),
    ('alice', 'T200', 404),
    ('olga', 'T101', 200),
    ('olga', 'T200', 404),
    ('boris', 'T200', 200),
])
def test_ticket_access(client, user, ticket_id, status):
    response = client.get(f'/tickets/{ticket_id}', headers=headers(user))

    assert response.status_code == status
    if status == 404:
        assert response.json() == {'detail': 'Ticket not found'}
    else:
        assert response.json()['ticket_id'] == ticket_id


def test_creation_validation(client):
    assert client.post('/tickets', json=PAYLOAD).status_code == 401
    assert client.post('/tickets', headers=headers('alice'), json=PAYLOAD).status_code == 422

    for fields, status in (
        ({'service_id': 'unknown'}, 404),
        ({'priority': 'P4'}, 422),
        ({'subject': ''}, 422),
        ({'tenant_id': 'borealis', 'user_id': 'boris'}, 422),
    ):
        response = client.post('/tickets', headers=headers('alice', 'invalid'), json=PAYLOAD | fields)
        assert response.status_code == status

    assert ticket_count() == 3


def test_idempotent_creation_and_seed(client):
    first = client.post('/tickets', headers=headers('alice', 'create'), json=PAYLOAD)
    repeated = client.post('/tickets', headers=headers('alice', 'create'), json=PAYLOAD)
    changed = client.post(
        '/tickets', headers=headers('alice', 'create'), json=PAYLOAD | {'subject': 'Другой текст'},
    )

    assert first.status_code == repeated.status_code == 200
    assert first.json() == repeated.json()
    assert first.json()['user_id'] == 'alice'
    assert first.json()['tenant_id'] == 'aurora'
    assert changed.status_code == 409
    assert ticket_count() == 4

    seed(os.environ['DATABASE_URL'])
    seed(os.environ['DATABASE_URL'])

    assert ticket_count() == 4
    ticket_id = first.json()['ticket_id']
    assert client.get(f'/tickets/{ticket_id}', headers=headers('alice')).json() == first.json()
    assert client.get(f'/tickets/{ticket_id}', headers=headers('boris')).status_code == 404

    other = client.post('/tickets', headers=headers('boris', 'create'), json=PAYLOAD)
    assert other.status_code == 200
    assert other.json()['ticket_id'] != ticket_id
    assert ticket_count() == 5


def test_concurrent_retries(client):
    def create():
        return client.post('/tickets', headers=headers('alice', 'concurrent'), json=PAYLOAD)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first, second = [future.result() for future in (executor.submit(create), executor.submit(create))]

    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()
    assert ticket_count() == 4


def test_lost_write_response(client):
    lost = False

    def forward(request):
        nonlocal lost
        response = client.post(request.url.path, headers=request.headers, content=request.content)
        if not lost:
            lost = True
            raise httpx.ReadError('Response lost after write', request=request)
        return response

    with httpx.Client(transport=httpx.MockTransport(forward), base_url='http://nimbusdesk') as caller:
        with pytest.raises(httpx.ReadError):
            caller.post('/tickets', headers=headers('alice', 'lost'), json=PAYLOAD)

        assert ticket_count() == 4

        recovered = caller.post('/tickets', headers=headers('alice', 'lost'), json=PAYLOAD)

    assert recovered.status_code == 200
    assert recovered.json()['user_id'] == 'alice'
    assert ticket_count() == 4

    with psycopg.connect(os.environ['DATABASE_URL']) as conn:
        stored = conn.execute('''
            SELECT ticket_id FROM nimbusdesk.tickets
            WHERE user_id = 'alice' AND idempotency_key = 'lost'
        ''').fetchone()[0]
    assert recovered.json()['ticket_id'] == stored
