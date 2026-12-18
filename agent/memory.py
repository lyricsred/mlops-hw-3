import json
import os
from typing import Annotated

import psycopg
from fastapi import APIRouter, HTTPException, Path
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from agent.embeddings import CONFIG, embed
from nimbusdesk.main import CurrentIdentity, Database


SETTINGS = CONFIG['memory']
router = APIRouter(prefix='/memory')
MemoryKey = Annotated[str, Path(min_length=1, max_length=128)]


class MemoryValue(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    value: str = Field(min_length=1, max_length=SETTINGS['max_value_chars'])


class MemoryFact(BaseModel):
    user_id: str
    memory_key: str
    version: int
    value: str | None
    deleted: bool


class MemoryHit(BaseModel):
    memory_key: str
    version: int
    value: str
    score: float


def passage(memory_key, value):
    return '{}: {}'.format(memory_key.replace('_', ' '), value)


def index_fact(conn, fact, vector):
    conn.execute('''
        INSERT INTO memory.embeddings (user_id, memory_key, version, embedding)
        VALUES (%s, %s, %s, %s::vector)
        ON CONFLICT (user_id, memory_key) DO UPDATE
        SET version = EXCLUDED.version, embedding = EXCLUDED.embedding
    ''', (fact['user_id'], fact['memory_key'], fact['version'], json.dumps(vector)))


@router.put('/{memory_key}', response_model=MemoryFact)
def remember(memory_key: MemoryKey, payload: MemoryValue, identity: CurrentIdentity, conn: Database):
    vector = embed([passage(memory_key, payload.value)], 'passage')[0]
    fact = conn.execute('''
        INSERT INTO memory.facts AS f (user_id, memory_key, value, version, deleted)
        VALUES (%s, %s, %s, 1, false)
        ON CONFLICT (user_id, memory_key) DO UPDATE
        SET value = EXCLUDED.value, deleted = false,
            version = f.version + CASE WHEN f.value IS DISTINCT FROM EXCLUDED.value THEN 1 ELSE 0 END
        RETURNING user_id, memory_key, value, version, deleted
    ''', (identity.user_id, memory_key, payload.value)).fetchone()

    index_fact(conn, fact, vector)
    conn.commit()
    return fact


@router.delete('/{memory_key}', response_model=MemoryFact)
def forget(memory_key: MemoryKey, identity: CurrentIdentity, conn: Database):
    fact = conn.execute('''
        UPDATE memory.facts SET value = NULL, version = version + CASE WHEN deleted THEN 0 ELSE 1 END, deleted = true
        WHERE user_id = %s AND memory_key = %s
        RETURNING user_id, memory_key, value, version, deleted
    ''', (identity.user_id, memory_key)).fetchone()

    if fact is None:
        raise HTTPException(404, 'Memory not found')
    conn.execute('DELETE FROM memory.embeddings WHERE user_id = %s AND memory_key = %s', (identity.user_id, memory_key))
    conn.commit()
    return fact


def retrieve_memory(user_id, query):
    timeout = CONFIG['agent']['tool_timeout_seconds']
    with psycopg.connect(
        os.environ['DATABASE_URL'], row_factory=dict_row, connect_timeout=timeout,
        options=f'-c statement_timeout={timeout * 1000}',
    ) as conn:
        exists = conn.execute('''
            SELECT 1 FROM memory.facts WHERE user_id = %s AND NOT deleted LIMIT 1
        ''', (user_id,)).fetchone()
        if not exists:
            return []

        vector = json.dumps(embed([query], 'query')[0])
        rows = conn.execute('''
            SELECT f.memory_key, f.version, f.value, 1 - (e.embedding <=> %s::vector) AS score
            FROM memory.embeddings e JOIN memory.facts f USING (user_id, memory_key, version)
            WHERE f.user_id = %s AND NOT f.deleted
            ORDER BY e.embedding <=> %s::vector, f.memory_key LIMIT %s
        ''', (vector, user_id, vector, SETTINGS['top_k'])).fetchall()

    hits = []
    remaining = SETTINGS['max_context_chars']
    for row in rows:
        hit = MemoryHit.model_validate(row)
        size = len(hit.model_dump_json())
        if hit.score >= SETTINGS['min_score'] and size <= remaining:
            hits.append(hit)
            remaining -= size
    return hits


def rebuild_memory_index(database_url):
    with psycopg.connect(database_url, row_factory=dict_row) as conn:
        conn.execute('LOCK TABLE memory.facts IN SHARE ROW EXCLUSIVE MODE')
        facts = conn.execute('''
            SELECT user_id, memory_key, version, value FROM memory.facts
            WHERE NOT deleted ORDER BY user_id, memory_key
        ''').fetchall()
        vectors = embed([passage(fact['memory_key'], fact['value']) for fact in facts], 'passage') if facts else []
        conn.execute('DELETE FROM memory.embeddings')
        for fact, vector in zip(facts, vectors):
            index_fact(conn, fact, vector)
    return len(facts)


if __name__ == '__main__':
    count = rebuild_memory_index(os.environ['DATABASE_URL'])
    print(f'Memory index rebuilt: {count} facts')
