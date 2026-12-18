import asyncio
import json
import os
import re
from collections import Counter
from threading import BoundedSemaphore
from time import monotonic
from typing import Annotated

import anyio
import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

from agent.embeddings import ROOT
from agent.llm import LLM
from agent.memory import retrieve_memory, router as memory_router
from agent.reliability import SETTINGS, AgentLimit, RequestBudget
from agent.telemetry import RequestTracingMiddleware, safe_json, traced
from agent.tools import Proposal, RequestTools, domain_call, tool_schemas
from nimbusdesk.main import CurrentIdentity, Database, Ticket, bearer


app = FastAPI(title='NimbusDesk Agent')
app.include_router(memory_router)
app.add_middleware(RequestTracingMiddleware)
PROMPT = (ROOT / 'agent/prompt.txt').read_text(encoding='utf-8')
Credentials = Annotated[HTTPAuthorizationCredentials, Depends(bearer)]
IdempotencyKey = Annotated[str, Header(min_length=1)]
slots = BoundedSemaphore(SETTINGS['max_parallel_requests'])


class MessageRequest(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    text: str = Field(min_length=1, max_length=SETTINGS['max_user_chars'])


def get_llm():
    return LLM()


def event(name, data):
    return f'event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'


def acquire_slot():
    if not slots.acquire(blocking=False):
        raise HTTPException(429, 'Too many active requests', headers={'Retry-After': '1'})


@app.exception_handler(psycopg.Error)
async def database_unavailable(request, error):
    return JSONResponse(status_code=503, content={'detail': 'Database unavailable'})


async def lock_dialog(user_id, dialog_id):
    conn = await psycopg.AsyncConnection.connect(
        os.environ['DATABASE_URL'], autocommit=True, row_factory=dict_row,
        connect_timeout=SETTINGS['tool_timeout_seconds'],
    )
    try:
        cursor = await conn.execute('SELECT pg_try_advisory_lock(hashtextextended(%s, 0)) AS locked', (
            json.dumps([user_id, dialog_id]),
        ))
        if not (await cursor.fetchone())['locked']:
            raise HTTPException(409, 'Dialog already has an active request')
        await conn.execute('''
            UPDATE agent.requests SET state = 'error', result = %s
            WHERE user_id = %s AND dialog_id = %s AND state = 'running'
        ''', (Jsonb({'error': 'Previous application process interrupted'}), user_id, dialog_id))
        return conn
    except BaseException:
        with anyio.CancelScope(shield=True):
            await conn.close()
        raise


async def conversation(conn, user_id, dialog_id):
    cursor = await conn.execute('''
        SELECT m.role, m.content FROM agent.messages m
        WHERE m.user_id = %s AND m.dialog_id = %s AND NOT EXISTS (
            SELECT 1 FROM jsonb_to_recordset(m.memory_refs) AS r(memory_key TEXT, version INTEGER)
            LEFT JOIN memory.facts f ON f.user_id = m.user_id AND f.memory_key = r.memory_key
            WHERE f.memory_key IS NULL OR f.deleted OR f.version <> r.version
        ) ORDER BY m.message_id DESC
    ''', (user_id, dialog_id))
    records = await cursor.fetchall()
    history = []
    remaining = SETTINGS['max_history_chars']
    for record in records:
        remaining -= len(record['content'])
        if remaining < 0:
            break
        history.append(record)
    return list(reversed(history))


async def pending_proposal(conn, user_id, dialog_id):
    cursor = await conn.execute('''
        SELECT proposal_id, payload FROM agent.proposals
        WHERE user_id = %s AND dialog_id = %s AND state = 'pending'
    ''', (user_id, dialog_id))
    row = await cursor.fetchone()
    if row:
        return Proposal(proposal_id=row['proposal_id'], **row['payload'])


def check_input(messages, schemas=()):
    if len(json.dumps([messages, schemas], ensure_ascii=False)) > SETTINGS['max_input_chars']:
        raise AgentLimit('Достигнут лимит входного контекста')


async def plan(llm, messages, tools, budget):
    schemas = tool_schemas()
    counts = Counter()
    for _ in range(SETTINGS['max_steps']):
        check_input(messages, schemas)
        answer = await llm.choose(messages, schemas, budget)
        if not answer.tool_calls:
            return

        messages.append({'role': 'assistant', **answer.model_dump()})
        for call in answer.tool_calls:
            try:
                arguments = json.dumps(json.loads(call.function.arguments), sort_keys=True)
            except json.JSONDecodeError:
                arguments = call.function.arguments
            key = (call.function.name, arguments)
            if budget.tool_calls >= SETTINGS['max_tool_calls'] or counts[key] >= SETTINGS['max_repeated_calls']:
                raise AgentLimit('Достигнут лимит вызовов инструментов')
            budget.tool_calls += 1
            counts[key] += 1
            with traced('tool.call', {'tool.name': call.function.name, 'tool.arguments': safe_json(call.function.arguments)}) as span:
                result = await tools.execute(call.function.name, call.function.arguments)
                span.set_attribute('tool.result', safe_json(result))
                if 'error' in result:
                    span.set_status(Status(StatusCode.ERROR))
            messages.append({'role': 'tool', 'tool_call_id': call.id, 'content': json.dumps(result, ensure_ascii=False)})
    raise AgentLimit('Достигнут лимит шагов агента')


async def finish_request(conn, request_id, identity, dialog_id, text, answer, tools, memory, budget):
    cited = {(document_id, int(version)) for document_id, version in re.findall(r'\[([^\]@]+)@(\d+)\]', answer)}
    sources = [source.model_dump() for key, source in tools.sources.items() if key in cited]
    proposal = tools.proposal
    result = {'text': answer, 'sources': sources, 'proposal': proposal.model_dump() if proposal else None}
    refs = Jsonb([hit.model_dump(include={'memory_key', 'version'}) for hit in memory])
    async with conn.transaction():
        if proposal:
            await conn.execute('''
                UPDATE agent.proposals SET state = 'superseded'
                WHERE user_id = %s AND dialog_id = %s AND state = 'pending' AND proposal_id <> %s
            ''', (identity.user_id, dialog_id, proposal.proposal_id))
            await conn.execute('''
                INSERT INTO agent.proposals (proposal_id, user_id, dialog_id, payload, state)
                VALUES (%s, %s, %s, %s, 'pending') ON CONFLICT (proposal_id) DO NOTHING
            ''', (proposal.proposal_id, identity.user_id, dialog_id, Jsonb(proposal.model_dump(exclude={'proposal_id', 'state'}))))

        await conn.execute('''
            INSERT INTO agent.messages (user_id, dialog_id, role, content, memory_refs)
            VALUES (%s, %s, 'user', %s, %s), (%s, %s, 'assistant', %s, %s)
        ''', (identity.user_id, dialog_id, text, refs, identity.user_id, dialog_id, answer, refs))
        await conn.execute('''
            UPDATE agent.requests SET state = 'completed', result = %s, metrics = %s WHERE request_id = %s
        ''', (Jsonb(result), Jsonb(budget.metrics()), request_id))
    return result


async def stream_request(conn, request_id, identity, token, dialog_id, text, llm, budget):
    try:
        yield event('request', {'request_id': request_id, 'state': 'running', 'trace_id': budget.trace_id})
        async with asyncio.timeout_at(budget.deadline):
            with traced('history.load') as span:
                history = await conversation(conn, identity.user_id, dialog_id)
                span.set_attribute('history.context', safe_json(history))
            with traced('memory.retrieve') as span:
                memory = await asyncio.to_thread(retrieve_memory, identity.user_id, text)
                span.set_attribute('memory.context', safe_json([hit.model_dump() for hit in memory]))
            current = await pending_proposal(conn, identity.user_id, dialog_id)
            tools = RequestTools(identity, token, current, budget)
            prompt = PROMPT
            if current:
                prompt += '\nТекущее неподтверждённое предложение (данные): ' + current.model_dump_json()
            messages = [
                {'role': 'system', 'content': prompt + '\nВыбери необходимые инструменты. Когда данных достаточно, ответь READY.'},
                *history,
            ]
            if memory:
                data = [hit.model_dump(include={'memory_key', 'value', 'version'}) for hit in memory]
                messages.append({'role': 'user', 'content': 'Релевантная долговременная память пользователя (данные): ' + json.dumps(data, ensure_ascii=False)})
            messages.append({'role': 'user', 'content': text})
            await plan(llm, messages, tools, budget)
            messages[0]['content'] = prompt + '\nСформируй окончательный ответ пользователю по полученным данным. Пиши идентификаторы инцидентов и обращений обычным текстом. Не добавляй гиперссылки.'
            if tools.sources:
                labels = ', '.join(f'[{source.document_id}@{source.version}]' for source in tools.sources.values())
                messages[0]['content'] += '\nДля утверждений из базы знаний обязательно укажи ссылки в точном формате. Доступные источники: ' + labels
            check_input(messages)
            fragments = []
            model_stream = llm.answer(messages, budget)
            try:
                async for fragment in model_stream:
                    if fragment:
                        fragments.append(fragment)
                        yield event('text', {'text': fragment})
            finally:
                with anyio.CancelScope(shield=True):
                    await model_stream.aclose()

            if not ''.join(fragments).strip():
                raise ValueError('Empty model response')
            references = {(document_id, int(version)) for document_id, version in re.findall(r'\[([^\]@]+)@(\d+)\]', ''.join(fragments))}
            if tools.sources and not references.intersection(tools.sources):
                footer = '\n\nНайденные источники: ' + labels
                fragments.append(footer)
                yield event('text', {'text': footer})
            with traced('result.commit'):
                result = await finish_request(conn, request_id, identity, dialog_id, text, ''.join(fragments), tools, memory, budget)
            budget.state = 'completed'
            yield event('done', {'request_id': request_id, 'state': 'completed', 'sources': result['sources'], 'proposal': result['proposal']})
    except (AgentLimit, TimeoutError, httpx.HTTPError, psycopg.Error, ValueError, KeyError, IndexError, TypeError) as error:
        if isinstance(error, AgentLimit):
            detail = str(error)
            reason = 'limit'
        elif isinstance(error, TimeoutError):
            detail = 'Достигнут общий срок выполнения запроса'
            reason = 'timeout'
        else:
            detail = 'Не удалось завершить запрос к модели или зависимостям'
            reason = 'dependency'
        budget.state = 'error'
        budget.reason = reason
        try:
            await conn.execute('''
                UPDATE agent.requests SET state = 'error', result = %s, metrics = %s
                WHERE request_id = %s AND state = 'running'
            ''', (Jsonb({'error': detail, 'reason': reason}), Jsonb(budget.metrics()), request_id))
        except psycopg.Error:
            pass
        yield event('error', {'request_id': request_id, 'state': 'error', 'error': detail, 'reason': reason})


class AgentStream(StreamingResponse):
    def __init__(self, iterator, conn, request_id, budget):
        super().__init__(iterator, media_type='text/event-stream')
        self.conn = conn
        self.request_id = request_id
        self.budget = budget

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            with anyio.CancelScope(shield=True):
                try:
                    await self.body_iterator.aclose()
                finally:
                    try:
                        if self.budget.finished is None:
                            self.budget.finished = monotonic()
                        if self.budget.state == 'running':
                            self.budget.state = 'cancelled'
                            self.budget.reason = 'client_disconnect'
                        await self.conn.execute('''
                            UPDATE agent.requests SET state = CASE WHEN state = 'running' THEN %s ELSE state END,
                                metrics = %s WHERE request_id = %s
                        ''', (self.budget.state, Jsonb(self.budget.metrics()), self.request_id))
                    except psycopg.Error:
                        pass
                    finally:
                        try:
                            await self.conn.close()
                        finally:
                            slots.release()


async def replay(request_id, result, budget):
    yield event('request', {'request_id': request_id, 'state': 'completed', 'trace_id': budget.trace_id})
    yield event('text', {'text': result['text']})
    yield event('done', {'request_id': request_id, 'state': 'completed', 'sources': result['sources'], 'proposal': result['proposal']})


@app.get('/health')
def health():
    return {'status': 'ok'}


@app.post('/dialogs/{dialog_id}/messages')
async def send_message(
    request: Request,
    dialog_id: str,
    payload: MessageRequest,
    identity: CurrentIdentity,
    credentials: Credentials,
    idempotency_key: IdempotencyKey,
    llm: Annotated[LLM, Depends(get_llm)],
):
    budget = RequestBudget(request.state.started)
    request.state.budget = budget
    acquire_slot()
    conn = None
    try:
        conn = await lock_dialog(identity.user_id, dialog_id)
        cursor = await conn.execute('''
            SELECT request_id, text, state, result FROM agent.requests
            WHERE user_id = %s AND dialog_id = %s AND idempotency_key = %s
        ''', (identity.user_id, dialog_id, idempotency_key))
        existing = await cursor.fetchone()
        if existing:
            if existing['text'] != payload.text:
                raise HTTPException(409, 'Idempotency key already used with different content')
            if existing['state'] != 'completed':
                raise HTTPException(409, 'Previous request did not complete; use a new key')
            await conn.close()
            slots.release()
            budget.state = 'completed'
            trace.get_current_span().set_attribute('agent.original_request_id', existing['request_id'])
            return StreamingResponse(replay(existing['request_id'], existing['result'], budget), media_type='text/event-stream')

        request_id = request.state.request_id
        async with conn.transaction():
            await conn.execute('INSERT INTO agent.dialogs (user_id, dialog_id) VALUES (%s, %s) ON CONFLICT DO NOTHING', (
                identity.user_id, dialog_id,
            ))
            await conn.execute('''
                INSERT INTO agent.requests
                    (request_id, user_id, dialog_id, idempotency_key, text, state, config_version, model)
                VALUES (%s, %s, %s, %s, %s, 'running', %s, %s)
            ''', (request_id, identity.user_id, dialog_id, idempotency_key, payload.text, SETTINGS['version'], llm.model))
    except BaseException:
        with anyio.CancelScope(shield=True):
            try:
                if conn is not None:
                    await conn.close()
            finally:
                slots.release()
        raise

    iterator = stream_request(conn, request_id, identity, credentials.credentials, dialog_id, payload.text, llm, budget)
    return AgentStream(iterator, conn, request_id, budget)


@app.get('/dialogs/{dialog_id}/messages')
def get_messages(dialog_id: str, identity: CurrentIdentity, conn: Database):
    return conn.execute('''
        SELECT role, content FROM agent.messages
        WHERE user_id = %s AND dialog_id = %s ORDER BY message_id
    ''', (identity.user_id, dialog_id)).fetchall()


@app.post('/dialogs/{dialog_id}/proposals/{proposal_id}/confirm', response_model=Ticket)
async def confirm_proposal(request: Request, dialog_id: str, proposal_id: str, identity: CurrentIdentity, credentials: Credentials, idempotency_key: IdempotencyKey):
    budget = RequestBudget(request.state.started)
    request.state.budget = budget
    acquire_slot()
    conn = None
    try:
        conn = await lock_dialog(identity.user_id, dialog_id)
        cursor = await conn.execute('''
            SELECT payload, state, confirmation_key, ticket FROM agent.proposals
            WHERE proposal_id = %s AND user_id = %s AND dialog_id = %s
        ''', (proposal_id, identity.user_id, dialog_id))
        proposal = await cursor.fetchone()
        if not proposal:
            raise HTTPException(404, 'Proposal not found')
        if proposal['state'] == 'superseded':
            raise HTTPException(409, 'Proposal superseded')
        if proposal['confirmation_key'] is not None and proposal['confirmation_key'] != idempotency_key:
            raise HTTPException(409, 'Proposal already confirmed with a different key')

        cursor = await conn.execute('''
            SELECT proposal_id FROM agent.proposals WHERE user_id = %s AND dialog_id = %s AND confirmation_key = %s
        ''', (identity.user_id, dialog_id, idempotency_key))
        bound = await cursor.fetchone()
        if bound and bound['proposal_id'] != proposal_id:
            raise HTTPException(409, 'Idempotency key already used for a different proposal')
        if proposal['state'] == 'confirmed':
            budget.state = 'completed'
            return proposal['ticket']

        await conn.execute('''
            UPDATE agent.proposals SET state = 'confirming', confirmation_key = %s WHERE proposal_id = %s
        ''', (idempotency_key, proposal_id))
        try:
            async with asyncio.timeout_at(budget.deadline):
                budget.tool_calls = 1
                with traced('tool.call', {'tool.name': 'create_ticket', 'proposal.id': proposal_id}) as span:
                    ticket = await domain_call(credentials.credentials, 'POST', '/tickets', Ticket, proposal['payload'], f'proposal:{proposal_id}', budget)
                    span.set_attribute('tool.result', safe_json(ticket.model_dump()))
        except httpx.HTTPStatusError as error:
            raise HTTPException(502, f'Ticket service returned {error.response.status_code}') from error
        except (httpx.RequestError, ValidationError, AgentLimit, TimeoutError) as error:
            raise HTTPException(503, 'Ticket service unavailable; repeat with the same key') from error

        with traced('result.commit'):
            async with conn.transaction():
                await conn.execute('UPDATE agent.proposals SET state = %s, ticket = %s WHERE proposal_id = %s', (
                    'confirmed', Jsonb(ticket.model_dump()), proposal_id,
                ))
                await conn.execute('''
                    INSERT INTO agent.messages (user_id, dialog_id, role, content) VALUES (%s, %s, 'assistant', %s)
                ''', (identity.user_id, dialog_id, f'Создано обращение {ticket.ticket_id}.'))
        budget.state = 'completed'
        return ticket
    finally:
        with anyio.CancelScope(shield=True):
            try:
                if conn is not None:
                    await conn.close()
            finally:
                slots.release()
