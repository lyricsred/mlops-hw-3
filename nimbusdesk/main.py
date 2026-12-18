import json
import os
from secrets import compare_digest
from typing import Annotated, Literal
from uuid import uuid4

import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field


app = FastAPI(title='NimbusDesk API')
bearer = HTTPBearer(auto_error=False)


class Identity(BaseModel):
    user_id: str
    tenant_id: str
    role: Literal['user', 'operator']


class Account(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int


class ServiceStatus(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketPayload(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    service_id: str = Field(min_length=1, description='Идентификатор сервиса: upload (загрузка), auth (вход), search (поиск)')
    subject: str = Field(min_length=1, description='Краткая тема по описанной проблеме')
    description: str = Field(min_length=1, description='Описание на основе сообщённых пользователем фактов')
    priority: Literal['P1', 'P2', 'P3'] = Field(description='P1 — подтверждённая недоступность, P2 — ошибка или деградация, P3 — консультация')


class Ticket(TicketPayload):
    ticket_id: str
    user_id: str
    tenant_id: str
    status: str


def get_connection():
    with psycopg.connect(os.environ['DATABASE_URL'], row_factory=dict_row, connect_timeout=5) as conn:
        yield conn


Database = Annotated[psycopg.Connection, Depends(get_connection)]


def get_identity(
    conn: Database,
    credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(bearer)],
) -> Identity:
    tokens = json.loads(os.environ.get('NIMBUSDESK_TOKENS') or '{}')
    if credentials:
        users = [
            user_id for user_id, token in tokens.items()
            if token and compare_digest(token.encode(), credentials.credentials.encode())
        ]
        if len(users) == 1:
            identity = conn.execute('''
                SELECT user_id, tenant_id, role
                FROM nimbusdesk.identities WHERE user_id = %s
            ''', (users[0],)).fetchone()
            if identity:
                return Identity.model_validate(identity)

    raise HTTPException(401, 'Invalid bearer token', headers={'WWW-Authenticate': 'Bearer'})


CurrentIdentity = Annotated[Identity, Depends(get_identity)]


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.get('/account', response_model=Account)
def get_account(conn: Database, identity: CurrentIdentity):
    return conn.execute('''
        SELECT tenant_id, name, plan, region, storage_used_gib, storage_limit_gib
        FROM nimbusdesk.accounts WHERE tenant_id = %s
    ''', (identity.tenant_id,)).fetchone()


@app.get('/services/{service_id}/status', response_model=ServiceStatus)
def get_service_status(service_id: str, conn: Database, identity: CurrentIdentity):
    service = conn.execute('''
        SELECT s.service_id, s.region, s.status, s.incident_id, s.description
        FROM nimbusdesk.service_statuses s
        JOIN nimbusdesk.accounts a ON a.region = s.region
        WHERE a.tenant_id = %s AND s.service_id = %s
    ''', (identity.tenant_id, service_id)).fetchone()

    if service is None:
        raise HTTPException(404, 'Service not found')
    return service


@app.get('/tickets/{ticket_id}', response_model=Ticket)
def get_ticket(ticket_id: str, conn: Database, identity: CurrentIdentity):
    ticket = conn.execute('''
        SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status
        FROM nimbusdesk.tickets
        WHERE ticket_id = %s AND tenant_id = %s AND (user_id = %s OR %s = 'operator')
    ''', (ticket_id, identity.tenant_id, identity.user_id, identity.role)).fetchone()

    if ticket is None:
        raise HTTPException(404, 'Ticket not found')
    return ticket


@app.post('/tickets', response_model=Ticket)
def create_ticket(
    payload: TicketPayload,
    conn: Database,
    identity: CurrentIdentity,
    idempotency_key: Annotated[str, Header(min_length=1)],
):
    ticket = conn.execute('''
        INSERT INTO nimbusdesk.tickets
            (ticket_id, user_id, tenant_id, service_id, subject, description, priority, status, idempotency_key)
        SELECT %s, %s, %s, s.service_id, %s, %s, %s, 'open', %s
        FROM nimbusdesk.service_statuses s
        JOIN nimbusdesk.accounts a ON a.region = s.region
        WHERE a.tenant_id = %s AND s.service_id = %s
        ON CONFLICT (user_id, idempotency_key) DO NOTHING
        RETURNING ticket_id, user_id, tenant_id, service_id, subject, description, priority, status
    ''', (
        f'T-{uuid4().hex}', identity.user_id, identity.tenant_id,
        payload.subject, payload.description, payload.priority, idempotency_key,
        identity.tenant_id, payload.service_id,
    )).fetchone()

    if ticket is None:
        ticket = conn.execute('''
            SELECT ticket_id, user_id, tenant_id, service_id, subject, description, priority, status
            FROM nimbusdesk.tickets WHERE user_id = %s AND idempotency_key = %s
        ''', (identity.user_id, idempotency_key)).fetchone()

        if ticket is None:
            raise HTTPException(404, 'Service not found')
        if any(ticket[key] != value for key, value in payload.model_dump().items()):
            raise HTTPException(409, 'Idempotency key already used with different content')

    conn.commit()
    return ticket

