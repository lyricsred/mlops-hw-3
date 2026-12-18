import os
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql
from psycopg.conninfo import make_conninfo

from nimbusdesk.seed import seed


@pytest.fixture
def test_database(monkeypatch):
    database_url = os.environ['DATABASE_URL']
    name = f'nimbusdesk_test_{uuid4().hex}'
    test_url = make_conninfo(database_url, dbname=name)

    with psycopg.connect(database_url, autocommit=True) as conn:
        conn.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        try:
            seed(test_url)
            monkeypatch.setenv('DATABASE_URL', test_url)
            yield test_url
        finally:
            conn.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(name)))
