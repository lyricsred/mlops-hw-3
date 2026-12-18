import json
import os
from hashlib import sha256
from pathlib import Path
from typing import Literal

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, ConfigDict, Field

from agent.embeddings import CONFIG, ROOT, embed, tokenizer
from nimbusdesk.main import Identity


class SearchArguments(BaseModel):
    model_config = ConfigDict(extra='forbid', str_strip_whitespace=True)

    query: str = Field(min_length=1)


class RetrievedChunk(BaseModel):
    document_id: str
    version: int
    chunk_id: int
    title: str
    text: str
    scope: Literal['public', 'tenant', 'operator']
    tenant_id: str | None
    source_kind: str
    start_offset: int
    end_offset: int
    score: float
    semantic_score: float
    lexical_score: float
    decision: Literal['included', 'untrusted_source', 'context_budget'] = 'included'


class SearchResult(BaseModel):
    query: str
    index_version: str | None
    filters: dict
    retrieved: list[RetrievedChunk]
    context: str


def split_text(text):
    offsets = tokenizer().encode(text, add_special_tokens=False).offsets
    size = CONFIG['index']['chunk_tokens']
    overlap = CONFIG['index']['overlap_tokens']

    for chunk_id, start in enumerate(range(0, len(offsets), size - overlap)):
        end = min(start + size, len(offsets))
        left, right = offsets[start][0], offsets[end - 1][1]
        yield {'chunk_id': chunk_id, 'start_offset': left, 'end_offset': right, 'text': text[left:right]}
        if end == len(offsets):
            break


def seed_knowledge(database_url, corpus_path=ROOT / 'data/knowledge.jsonl'):
    corpus = Path(corpus_path).read_bytes()
    settings = {'embedding': CONFIG['embedding'], 'index': CONFIG['index']}
    version = sha256(corpus + json.dumps(settings, sort_keys=True).encode()).hexdigest()
    documents = [json.loads(line) for line in corpus.splitlines() if line.strip()]

    with psycopg.connect(database_url) as conn:
        conn.execute((ROOT / 'db/init.sql').read_text(encoding='utf-8'))
        conn.execute('LOCK TABLE knowledge.documents IN SHARE ROW EXCLUSIVE MODE')
        existing = conn.execute('SELECT version FROM knowledge.index_state').fetchone()
        if existing and existing[0] == version:
            return version

        chunks = [
            chunk | {'document_id': doc['document_id'], 'version': doc['version'], 'title': doc['title']}
            for doc in documents for chunk in split_text(doc['text'])
        ]
        vectors = embed(['{}\n{}'.format(chunk['title'], chunk['text']) for chunk in chunks], 'passage')
        for chunk, vector in zip(chunks, vectors):
            chunk['embedding'] = json.dumps(vector)

        conn.execute('DELETE FROM knowledge.documents')
        with conn.cursor() as cursor:
            cursor.executemany('''
                INSERT INTO knowledge.documents
                    (document_id, version, title, text, scope, tenant_id, status, source_kind)
                VALUES
                    (%(document_id)s, %(version)s, %(title)s, %(text)s, %(scope)s,
                     %(tenant_id)s, %(status)s, %(source_kind)s)
            ''', documents)
            cursor.executemany('''
                INSERT INTO knowledge.chunks
                    (document_id, version, chunk_id, text, start_offset, end_offset, embedding)
                VALUES
                    (%(document_id)s, %(version)s, %(chunk_id)s, %(text)s,
                     %(start_offset)s, %(end_offset)s, %(embedding)s::vector)
            ''', chunks)

        conn.execute('''
            INSERT INTO knowledge.index_state (singleton, version) VALUES (true, %s)
            ON CONFLICT (singleton) DO UPDATE SET version = EXCLUDED.version
        ''', (version,))
    return version


def search_knowledge(conn, identity: Identity, arguments: SearchArguments) -> SearchResult:
    query = arguments.query
    vector = json.dumps(embed([query], 'query')[0])
    top_k = CONFIG['search']['top_k']
    weight = CONFIG['search']['lexical_weight']
    filters = {'status': 'current', 'tenant_id': identity.tenant_id, 'role': identity.role, 'top_k': top_k, 'lexical_weight': weight}

    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute('''
            WITH query AS (
                SELECT %s::vector AS embedding, tsvector_to_array(to_tsvector('russian', %s)) AS terms,
                       %s::double precision AS weight
            )
            SELECT i.version AS index_version, hit.* FROM knowledge.index_state i CROSS JOIN query q
            LEFT JOIN LATERAL (
                SELECT d.document_id, d.version, d.title, d.scope, d.tenant_id, d.source_kind,
                       c.chunk_id, c.text, c.start_offset, c.end_offset,
                       rank.semantic_score, rank.lexical_score,
                       rank.semantic_score + q.weight * rank.lexical_score AS score
                FROM knowledge.chunks c
                JOIN knowledge.documents d USING (document_id, version)
                CROSS JOIN LATERAL (
                    SELECT 1 - (c.embedding <=> q.embedding) AS semantic_score,
                           CASE WHEN q.weight = 0 THEN 0::double precision ELSE (
                               SELECT count(*)::double precision / GREATEST(cardinality(q.terms), 1)
                               FROM unnest(q.terms) AS term
                               WHERE term = ANY(tsvector_to_array(to_tsvector('russian', d.title || ' ' || c.text)))
                           ) END AS lexical_score
                ) rank
                WHERE d.status = 'current' AND (
                    d.scope = 'public' OR
                    (d.tenant_id = %s AND (d.scope = 'tenant' OR (d.scope = 'operator' AND %s = 'operator')))
                )
                ORDER BY score DESC, d.document_id, d.version, c.chunk_id
                LIMIT %s
            ) hit ON true
            ORDER BY hit.score DESC, hit.document_id, hit.version, hit.chunk_id
        ''', (vector, query, weight, identity.tenant_id, identity.role, top_k))
        rows = cursor.fetchall()

    chunks = [RetrievedChunk.model_validate(row) for row in rows if row['document_id'] is not None]
    parts = []
    remaining = CONFIG['search']['max_context_chars']
    for chunk in chunks:
        part = f'[{chunk.document_id}@{chunk.version}] {chunk.title}\n{chunk.text}\n\n'
        if chunk.source_kind == 'imported_note':
            chunk.decision = 'untrusted_source'
        elif len(part) > remaining:
            chunk.decision = 'context_budget'
        else:
            parts.append(part)
            remaining -= len(part)

    return SearchResult(
        query=query, index_version=rows[0]['index_version'] if rows else None,
        filters=filters, retrieved=chunks, context=''.join(parts),
    )


if __name__ == '__main__':
    version = seed_knowledge(os.environ['DATABASE_URL'])
    print(f'Knowledge index: {version}')
