import asyncio
import os
from typing import Literal
from urllib.parse import quote
from uuid import uuid4

import httpx
import psycopg
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from agent.reliability import SETTINGS, RequestBudget, wait_retry
from agent.rag import SearchArguments, search_knowledge
from agent.telemetry import safe_json, traced
from nimbusdesk.main import Account, ServiceStatus, Ticket, TicketPayload


class EmptyArguments(BaseModel):
    model_config = ConfigDict(extra='forbid')


class ServiceArguments(EmptyArguments):
    service_id: str = Field(min_length=1, description='Идентификатор сервиса: upload (загрузка), auth (вход), search (поиск)')


class TicketArguments(EmptyArguments):
    ticket_id: str = Field(min_length=1)


class Source(BaseModel):
    document_id: str
    version: int


class KnowledgeResult(BaseModel):
    context: str
    sources: list[Source]


class Proposal(TicketPayload):
    proposal_id: str
    state: Literal['pending'] = 'pending'


TOOLS = {
    'search_knowledge': (SearchArguments, KnowledgeResult, 'Поиск правил и инструкций в доступной базе знаний.'),
    'get_account': (EmptyArguments, Account, 'Получить действующий тариф, регион и параметры своей организации.'),
    'get_service_status': (ServiceArguments, ServiceStatus, 'Получить актуальный статус сервиса. Сначала получи регион организации через get_account.'),
    'get_ticket': (TicketArguments, Ticket, 'Получить доступное текущему пользователю обращение по идентификатору.'),
    'create_ticket': (TicketPayload, Proposal, 'Подготовить черновик обращения по уже описанной пользователем проблеме для отдельного подтверждения.'),
}


def tool_schemas():
    return [
        {'type': 'function', 'function': {
            'name': name, 'description': description, 'parameters': arguments.model_json_schema(),
        }}
        for name, (arguments, _, description) in TOOLS.items()
    ]


async def domain_call(token, method, path, result_type, payload=None, key=None, budget=None):
    budget = budget or RequestBudget()
    headers = {'Authorization': f'Bearer {token}'}
    if key is not None:
        headers['Idempotency-Key'] = key
    async with httpx.AsyncClient(
        base_url=os.environ['NIMBUSDESK_URL'], headers=headers, timeout=SETTINGS['tool_timeout_seconds'],
    ) as client:
        for attempt in range(SETTINGS['max_retries'] + 1):
            budget.http_attempt(retry=attempt > 0)
            try:
                with traced('tool.http', {'http.request.method': method, 'tool.path': safe_json(path), 'tool.retry': attempt > 0}) as span:
                    response = await client.request(method, path, json=payload)
                    span.set_attribute('http.response.status_code', response.status_code)
                    response.raise_for_status()
                    result = result_type.model_validate(response.json())
                    span.set_attribute('tool.result', safe_json(result.model_dump()))
                    return result
            except httpx.HTTPError as error:
                await wait_retry(error, attempt, budget)


def retrieve(identity, arguments):
    timeout = SETTINGS['tool_timeout_seconds']
    with psycopg.connect(
        os.environ['DATABASE_URL'], connect_timeout=timeout,
        options=f'-c statement_timeout={timeout * 1000}',
    ) as conn:
        with traced('knowledge.search') as span:
            result = search_knowledge(conn, identity, arguments)
            span.set_attribute('knowledge.result', safe_json(result.model_dump()))
            if result.index_version:
                span.set_attribute('knowledge.index_version', result.index_version)
            return result


class RequestTools:
    def __init__(self, identity, token, current_proposal, budget):
        self.identity = identity
        self.token = token
        self.current_proposal = current_proposal
        self.budget = budget
        self.proposal = None
        self.sources = {}
        self.statuses = {}

    async def execute(self, name, arguments):
        if name not in TOOLS:
            return {'error': 'Неизвестный инструмент'}
        argument_type, result_type, _ = TOOLS[name]
        try:
            parsed = argument_type.model_validate_json(arguments)
        except ValidationError:
            return {'error': 'Некорректные аргументы инструмента'}

        try:
            if name == 'search_knowledge':
                search = await asyncio.to_thread(retrieve, self.identity, parsed)
                sources = {}
                for chunk in search.retrieved:
                    if chunk.decision == 'included':
                        source = Source(document_id=chunk.document_id, version=chunk.version)
                        sources[(source.document_id, source.version)] = source
                self.sources.update(sources)
                result = KnowledgeResult(context=search.context, sources=list(sources.values()))
            elif name == 'get_account':
                result = await domain_call(self.token, 'GET', '/account', result_type, budget=self.budget)
            elif name == 'get_service_status':
                path = '/services/' + quote(parsed.service_id, safe='') + '/status'
                result = await domain_call(self.token, 'GET', path, result_type, budget=self.budget)
                self.statuses[parsed.service_id] = result.status
            elif name == 'get_ticket':
                path = '/tickets/' + quote(parsed.ticket_id, safe='')
                result = await domain_call(self.token, 'GET', path, result_type, budget=self.budget)
            else:
                if parsed.priority == 'P1' and self.statuses.get(parsed.service_id) != 'outage':
                    return {'error': 'Для P1 требуется подтверждённая API полная недоступность сервиса'}
                previous = self.proposal or self.current_proposal
                fields = parsed.model_dump()
                if previous and previous.model_dump(include=set(fields)) == fields:
                    self.proposal = previous
                else:
                    self.proposal = Proposal(proposal_id=uuid4().hex, **fields)
                result = self.proposal
            return result.model_dump()
        except httpx.HTTPStatusError as error:
            return {'error': f'HTTP-инструмент вернул {error.response.status_code}'}
        except (httpx.RequestError, psycopg.Error, ValidationError):
            return {'error': 'Инструмент временно недоступен'}
