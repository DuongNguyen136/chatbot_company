CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS app_user (
    id BIGSERIAL PRIMARY KEY,
    oidc_subject TEXT UNIQUE NOT NULL,
    email TEXT UNIQUE NOT NULL,
    display_name TEXT NOT NULL DEFAULT '',
    is_admin BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS user_group (
    id BIGSERIAL PRIMARY KEY,
    slug TEXT UNIQUE NOT NULL,
    name TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS user_group_member (
    user_id BIGINT REFERENCES app_user(id) ON DELETE CASCADE,
    group_id BIGINT REFERENCES user_group(id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, group_id)
);
CREATE TABLE IF NOT EXISTS document (
    id UUID PRIMARY KEY,
    source_key TEXT UNIQUE NOT NULL,
    title TEXT NOT NULL,
    mime_type TEXT NOT NULL,
    confidentiality TEXT NOT NULL DEFAULT 'internal',
    active_version_id UUID,
    created_by BIGINT REFERENCES app_user(id),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS document_version (
    id UUID PRIMARY KEY,
    document_id UUID NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    content_hash TEXT NOT NULL,
    version_no INTEGER NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','active','failed','superseded')),
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE(document_id, content_hash),
    UNIQUE(document_id, version_no)
);
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'document_active_version_fk'
          AND conrelid = 'document'::regclass
    ) THEN
        ALTER TABLE document ADD CONSTRAINT document_active_version_fk
            FOREIGN KEY (active_version_id) REFERENCES document_version(id);
    END IF;
END $$;
CREATE TABLE IF NOT EXISTS document_acl (
    document_id UUID REFERENCES document(id) ON DELETE CASCADE,
    group_id BIGINT REFERENCES user_group(id) ON DELETE CASCADE,
    PRIMARY KEY(document_id, group_id)
);
CREATE TABLE IF NOT EXISTS chunk (
    id UUID PRIMARY KEY,
    version_id UUID NOT NULL REFERENCES document_version(id) ON DELETE CASCADE,
    document_id UUID NOT NULL REFERENCES document(id) ON DELETE CASCADE,
    page INTEGER NOT NULL DEFAULT 0,
    ordinal INTEGER NOT NULL,
    content TEXT NOT NULL,
    active BOOLEAN NOT NULL DEFAULT FALSE,
    UNIQUE(version_id, page, ordinal)
);
CREATE INDEX IF NOT EXISTS chunk_content_trgm_idx
    ON chunk USING gin (content gin_trgm_ops);
CREATE INDEX IF NOT EXISTS chunk_content_trgm_gist_idx
    ON chunk USING gist (content gist_trgm_ops);
CREATE INDEX IF NOT EXISTS chunk_active_document_idx
    ON chunk(active, document_id);
CREATE TABLE IF NOT EXISTS faq (
    id BIGSERIAL PRIMARY KEY,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    document_id UUID REFERENCES document(id) ON DELETE SET NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS faq_question_trgm_idx
    ON faq USING gin (question gin_trgm_ops);
CREATE TABLE IF NOT EXISTS sop (
    id BIGSERIAL PRIMARY KEY,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    document_id UUID REFERENCES document(id) ON DELETE SET NULL,
    active BOOLEAN NOT NULL DEFAULT TRUE,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS feedback (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT REFERENCES app_user(id) ON DELETE SET NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    rating SMALLINT CHECK (rating IN (-1, 1)),
    comment TEXT NOT NULL DEFAULT '',
    citations JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS ingest_job (
    id UUID PRIMARY KEY,
    source_key TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('queued','running','done','failed','skipped')),
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    finished_at TIMESTAMPTZ
);
ALTER TABLE ingest_job ADD COLUMN IF NOT EXISTS job_type TEXT NOT NULL DEFAULT 'file';
ALTER TABLE ingest_job ADD COLUMN IF NOT EXISTS payload JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE ingest_job ADD COLUMN IF NOT EXISTS started_at TIMESTAMPTZ;
DROP INDEX IF EXISTS ingest_job_live_unique_idx;
CREATE UNIQUE INDEX IF NOT EXISTS ingest_job_source_live_unique_idx
    ON ingest_job(source_key)
    WHERE status IN ('queued','running');
