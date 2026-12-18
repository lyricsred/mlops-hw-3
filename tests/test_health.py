import pytest
from fastapi.testclient import TestClient

from agent.main import app as agent_app
from nimbusdesk.main import app as nimbusdesk_app


@pytest.mark.parametrize('app', [agent_app, nimbusdesk_app])
def test_health(app):
    with TestClient(app) as client:
        response = client.get('/health')

    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}

