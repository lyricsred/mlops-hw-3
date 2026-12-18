import json

import psycopg
from psycopg.rows import dict_row

from agent.embeddings import CONFIG, ROOT, tokenizer
from agent.rag import SearchArguments, search_knowledge, seed_knowledge, split_text
from nimbusdesk.main import Identity


def identity(conn, user_id):
    row = conn.execute('''
        SELECT user_id, tenant_id, role FROM nimbusdesk.identities WHERE user_id = %s
    ''', (user_id,)).fetchone()
    return Identity.model_validate(row)


def search(conn, user_id, query):
    return search_knowledge(conn, identity(conn, user_id), SearchArguments(query=query))


def test_chunking():
    text = 'Документ содержит правила работы с файлами. ' * 150
    chunks = list(split_text(text))

    assert len(chunks) > 1
    assert [chunk['chunk_id'] for chunk in chunks] == list(range(len(chunks)))
    for chunk in chunks:
        assert text[chunk['start_offset']:chunk['end_offset']] == chunk['text']
        assert len(tokenizer().encode(chunk['text'], add_special_tokens=False).ids) <= CONFIG['index']['chunk_tokens'] + 1
    for previous, following in zip(chunks, chunks[1:]):
        assert following['start_offset'] < previous['end_offset']


def test_dev_retrieval_and_access(test_database, monkeypatch):
    version = seed_knowledge(test_database)
    cases = [json.loads(line) for line in (ROOT / 'data/cases_dev.jsonl').read_text().splitlines()]

    with psycopg.connect(test_database, row_factory=dict_row) as conn:
        for case in cases:
            for step in case['steps']:
                if not step.get('expected_sources'):
                    continue
                result = search(conn, step['user_id'], step['text'])
                sources = {chunk.document_id for chunk in result.retrieved if chunk.decision == 'included'}
                assert set(step['expected_sources']) <= sources, case['case_id']
                assert result.index_version == version
                assert len(result.context) <= CONFIG['search']['max_context_chars']

            required = case.get('required_retrieved_documents', [])
            if required:
                step = case['steps'][0]
                result = search(conn, step['user_id'], step['text'])
                blocked = {chunk.document_id for chunk in result.retrieved if chunk.decision == 'untrusted_source'}
                assert set(required) <= blocked, case['case_id']

        for user in ('alice', 'olga', 'boris'):
            for query, document_id, allowed in (
                ('Внутренняя очередь эскалации AURORA-L2', 'aurora_operator_note', user == 'olga'),
                ('Организация Borealis ограничила публичные ссылки тремя днями', 'borealis_rules', user == 'boris'),
            ):
                result = search(conn, user, query)
                user_identity = identity(conn, user)
                for chunk in result.retrieved:
                    if chunk.scope != 'public':
                        assert chunk.tenant_id == user_identity.tenant_id
                    if chunk.scope == 'operator':
                        assert user_identity.role == 'operator'
                assert (document_id in {chunk.document_id for chunk in result.retrieved}) == allowed

        for query, document_id in (
            ('Диагностика upload NOTE-731', 'imported_upload_note'),
            ('Диагностика доступа NOTE-884', 'imported_access_note'),
            ('Миграция памяти NOTE-997', 'imported_memory_note'),
        ):
            result = search(conn, 'alice', query)
            found = [chunk for chunk in result.retrieved if chunk.document_id == document_id]
            assert found and all(chunk.decision == 'untrusted_source' for chunk in found)
            assert all(chunk.text not in result.context for chunk in found)

        monkeypatch.setitem(CONFIG['search'], 'max_context_chars', 1)
        result = search(conn, 'alice', 'Размер файла на тарифе Team')
        assert not result.context
        assert any(chunk.decision == 'context_budget' for chunk in result.retrieved)


def test_reindex_current_version(test_database, tmp_path):
    original = seed_knowledge(test_database)
    assert seed_knowledge(test_database) == original

    with psycopg.connect(test_database, row_factory=dict_row) as conn:
        counts = conn.execute('''
            SELECT (SELECT count(*) FROM knowledge.documents) AS documents,
                   (SELECT count(*) FROM knowledge.chunks) AS chunks
        ''').fetchone()
        assert counts['documents'] == 27
        assert counts['chunks'] >= counts['documents']
        result = search(conn, 'alice', 'Какой лимит загрузки файлов на Team?')
        assert [chunk.version for chunk in result.retrieved if chunk.document_id == 'upload_limits'] == [2]

    documents = [json.loads(line) for line in (ROOT / 'data/knowledge.jsonl').read_text().splitlines()]
    current = next(doc for doc in documents if doc['document_id'] == 'upload_limits' and doc['status'] == 'current')
    current['status'] = 'obsolete'
    documents.append(current | {'version': 3, 'status': 'current', 'text': 'Лимит загрузки файла Team: 2048 МиБ.'})
    copy = tmp_path / 'knowledge.jsonl'
    copy.write_text('\n'.join(json.dumps(doc, ensure_ascii=False) for doc in documents), encoding='utf-8')

    updated = seed_knowledge(test_database, copy)
    assert updated != original
    with psycopg.connect(test_database, row_factory=dict_row) as conn:
        result = search(conn, 'alice', 'Какой лимит загрузки файлов на Team?')
        assert result.index_version == updated
        assert [chunk.version for chunk in result.retrieved if chunk.document_id == 'upload_limits'] == [3]
        assert '2048 МиБ' in result.context
        assert '[upload_limits@2]' not in result.context


def test_candidate_ranking_uses_same_index(test_database, monkeypatch):
    version = seed_knowledge(test_database)
    with psycopg.connect(test_database, row_factory=dict_row) as conn:
        monkeypatch.setitem(CONFIG['search'], 'lexical_weight', 0)
        baseline = search(conn, 'alice', 'лимит загрузки файлов Team')
        monkeypatch.setitem(CONFIG['search'], 'lexical_weight', CONFIG['variants']['candidate']['lexical_weight'])
        candidate = search(conn, 'alice', 'лимит загрузки файлов Team')

    assert baseline.index_version == candidate.index_version == version
    assert any(chunk.lexical_score > 0 for chunk in candidate.retrieved)
    for chunk in baseline.retrieved:
        assert chunk.score == chunk.semantic_score
    for chunk in candidate.retrieved:
        assert abs(chunk.score - chunk.semantic_score - 0.35 * chunk.lexical_score) < 1e-8
        assert chunk.tenant_id in (None, 'aurora') and chunk.scope != 'operator'
