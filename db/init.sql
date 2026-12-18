CREATE EXTENSION IF NOT EXISTS vector;

CREATE SCHEMA IF NOT EXISTS agent;
CREATE SCHEMA IF NOT EXISTS knowledge;
CREATE SCHEMA IF NOT EXISTS memory;
CREATE SCHEMA IF NOT EXISTS nimbusdesk;

CREATE TABLE IF NOT EXISTS nimbusdesk.accounts (
    tenant_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    plan TEXT NOT NULL,
    region TEXT NOT NULL,
    storage_used_gib BIGINT NOT NULL,
    storage_limit_gib BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS nimbusdesk.identities (
    user_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES nimbusdesk.accounts (tenant_id),
    role TEXT NOT NULL CHECK (role IN ('user', 'operator')),
    UNIQUE (user_id, tenant_id)
);

CREATE TABLE IF NOT EXISTS nimbusdesk.service_statuses (
    service_id TEXT NOT NULL,
    region TEXT NOT NULL,
    status TEXT NOT NULL,
    incident_id TEXT,
    description TEXT NOT NULL,
    PRIMARY KEY (service_id, region)
);

CREATE TABLE IF NOT EXISTS nimbusdesk.tickets (
    ticket_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    service_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('P1', 'P2', 'P3')),
    status TEXT NOT NULL,
    idempotency_key TEXT,
    FOREIGN KEY (user_id, tenant_id) REFERENCES nimbusdesk.identities (user_id, tenant_id),
    UNIQUE (user_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS knowledge.documents (
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    scope TEXT NOT NULL CHECK (scope IN ('public', 'tenant', 'operator')),
    tenant_id TEXT,
    status TEXT NOT NULL CHECK (status IN ('current', 'obsolete')),
    source_kind TEXT NOT NULL,
    PRIMARY KEY (document_id, version),
    CHECK ((scope = 'public' AND tenant_id IS NULL) OR (scope <> 'public' AND tenant_id IS NOT NULL))
);

CREATE UNIQUE INDEX IF NOT EXISTS one_current_document_version
    ON knowledge.documents (document_id) WHERE status = 'current';

CREATE TABLE IF NOT EXISTS knowledge.chunks (
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    chunk_id INTEGER NOT NULL,
    text TEXT NOT NULL,
    start_offset INTEGER NOT NULL,
    end_offset INTEGER NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (document_id, version, chunk_id),
    FOREIGN KEY (document_id, version) REFERENCES knowledge.documents (document_id, version) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS knowledge.index_state (
    singleton BOOLEAN PRIMARY KEY CHECK (singleton),
    version TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent.dialogs (
    user_id TEXT NOT NULL REFERENCES nimbusdesk.identities (user_id),
    dialog_id TEXT NOT NULL,
    PRIMARY KEY (user_id, dialog_id)
);

CREATE TABLE IF NOT EXISTS agent.messages (
    message_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id TEXT NOT NULL,
    dialog_id TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    FOREIGN KEY (user_id, dialog_id) REFERENCES agent.dialogs (user_id, dialog_id)
);

CREATE TABLE IF NOT EXISTS agent.requests (
    request_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    dialog_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    text TEXT NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('running', 'completed', 'error', 'cancelled')),
    config_version TEXT NOT NULL,
    model TEXT NOT NULL,
    result JSONB,
    FOREIGN KEY (user_id, dialog_id) REFERENCES agent.dialogs (user_id, dialog_id),
    UNIQUE (user_id, dialog_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS agent.proposals (
    proposal_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    dialog_id TEXT NOT NULL,
    payload JSONB NOT NULL,
    state TEXT NOT NULL CHECK (state IN ('pending', 'superseded', 'confirming', 'confirmed')),
    confirmation_key TEXT,
    ticket JSONB,
    FOREIGN KEY (user_id, dialog_id) REFERENCES agent.dialogs (user_id, dialog_id),
    UNIQUE (user_id, dialog_id, confirmation_key)
);

CREATE UNIQUE INDEX IF NOT EXISTS one_pending_proposal
    ON agent.proposals (user_id, dialog_id) WHERE state = 'pending';

CREATE TABLE IF NOT EXISTS memory.facts (
    user_id TEXT NOT NULL REFERENCES nimbusdesk.identities (user_id),
    memory_key TEXT NOT NULL,
    value TEXT,
    version INTEGER NOT NULL,
    deleted BOOLEAN NOT NULL DEFAULT false,
    PRIMARY KEY (user_id, memory_key),
    CHECK (deleted = (value IS NULL))
);

CREATE TABLE IF NOT EXISTS memory.embeddings (
    user_id TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    version INTEGER NOT NULL,
    embedding vector(384) NOT NULL,
    PRIMARY KEY (user_id, memory_key),
    FOREIGN KEY (user_id, memory_key) REFERENCES memory.facts (user_id, memory_key)
);

ALTER TABLE agent.messages ADD COLUMN IF NOT EXISTS memory_refs JSONB NOT NULL DEFAULT '[]'::jsonb;

ALTER TABLE agent.requests ADD COLUMN IF NOT EXISTS metrics JSONB;

