-- Local accounts coexist with OIDC identities. Existing OIDC rows remain valid.
ALTER TABLE app_user ALTER COLUMN oidc_subject DROP NOT NULL;
ALTER TABLE app_user ADD COLUMN IF NOT EXISTS password_hash TEXT;
ALTER TABLE app_user ADD COLUMN IF NOT EXISTS password_changed_at TIMESTAMPTZ;

-- Registration and OIDC upsert always store normalized email. This expression
-- index also protects mixed-case legacy rows from becoming duplicate accounts.
CREATE UNIQUE INDEX IF NOT EXISTS app_user_normalized_email_uidx
    ON app_user (lower(btrim(email)));
UPDATE app_user SET email=lower(btrim(email))
    WHERE email <> lower(btrim(email));

DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'app_user_has_login_method'
          AND conrelid = 'app_user'::regclass
    ) THEN
        ALTER TABLE app_user ADD CONSTRAINT app_user_has_login_method
            CHECK (oidc_subject IS NOT NULL OR password_hash IS NOT NULL);
    END IF;
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint
        WHERE conname = 'app_user_email_is_normalized'
          AND conrelid = 'app_user'::regclass
    ) THEN
        ALTER TABLE app_user ADD CONSTRAINT app_user_email_is_normalized
            CHECK (email = lower(btrim(email)));
    END IF;
END $$;

-- This table deliberately records unknown addresses too. That makes lockout
-- behavior uniform and avoids putting rate-limit state in a browser session.
CREATE TABLE IF NOT EXISTS local_login_attempt (
    email_normalized TEXT PRIMARY KEY,
    failed_count INTEGER NOT NULL DEFAULT 0 CHECK (failed_count >= 0),
    window_started_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    locked_until TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS local_login_attempt_updated_idx
    ON local_login_attempt(updated_at);
