# Study Chatbot 2.0

The 2.0 entrypoint is `app_v2.py`. The original `app.py` remains available
during migration and baseline verification.

The verified Python runtime is 3.11 with Streamlit 1.60.0, Chroma client/server
1.5.9, requests 2.34.2, pypdf 6.14.2, python-docx 1.2.0, psycopg 3.3.9 and
psycopg-pool 3.3.3. `requirements.txt` pins these versions and adds
`argon2-cffi` 25.1.0 for Argon2id password hashing.

## Services

- PostgreSQL is the source of truth for identity, groups, ACL, active document
  versions, chunks, FAQ/SOP metadata and feedback.
- Chroma runs over HTTP and stores vectors keyed by the same UUID as PostgreSQL
  chunks. Every search is ACL-filtered before retrieval and checked against
  current database membership and active chunks again before returning.
- Ollama remains external by default. Docker Desktop reaches the host through
  `host.docker.internal`.

## Architecture and data flow

```mermaid
flowchart LR
    User[Browser user] -->|sign in, upload, ask| App[Streamlit app_v2.py]
    App -->|identity, groups, ACL, jobs, metadata, lexical search| PG[(PostgreSQL)]
    App -->|queue uploads and catalog items| PG
    Worker[ingest_worker.py] -->|claim queued jobs| PG
    Worker -->|read uploaded and generated files| Files[(Document volumes)]
    Worker -->|embeddinggemma requests| Ollama[Host Ollama]
    Ollama -->|embeddings| Worker
    Worker -->|versioned chunks and activation state| PG
    Worker -->|chunk vectors keyed by PostgreSQL UUID| Chroma[(Chroma)]
    App -->|ACL-filtered vector query| Chroma
    App -->|query embedding and qwen3:4b chat| Ollama
    PG -->|allowed active chunks and lexical matches| App
    Chroma -->|vector matches| App
    App -->|fuse results, recheck ACL, answer with citations| User
```

PostgreSQL remains authoritative: Chroma is a retrieval index, not an ACL or
document-version source of truth. The app filters retrieval by the current
database permissions and checks active chunks and permissions again before it
returns an answer.

## First run with Docker Compose

Install Docker Desktop and Ollama first, and make sure both applications are
running. Then run these commands exactly (replace the example password with a
strong local-only value):

```bash
git clone https://github.com/DuongNguyen136/chatbot_company.git
cd chatbot_company/personal-study-chatbot
ollama pull qwen3:4b
ollama pull embeddinggemma
export POSTGRES_PASSWORD='replace-with-a-strong-local-password'
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build -d
```

Open <http://127.0.0.1:8501>. The development overlay publishes Streamlit only
on localhost; PostgreSQL and Chroma are not published to the host.

There is deliberately no default administrator. Register the intended local
administrator in the UI first, verify that person's identity and ownership of
the email address outside the application, and only then run the explicit
one-time grant (using the same shell where `POSTGRES_PASSWORD` is set):

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml exec app \
  python bootstrap_admin.py \
  --email 'admin@example.com' \
  --confirm-verified-owner
```

Self-service registration does not verify email ownership, so the confirmation
flag must not be treated as an automated verification step. Stop the local
stack with:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml down
```

## Local configuration

1. Local email/password accounts are enabled by default (`AUTH_MODE=local`).
   Set `AUTH_MODE=both` to also offer OIDC, or `AUTH_MODE=oidc` to disable local
   registration. OIDC modes require copying `.streamlit/secrets.toml.example`
   to `.streamlit/secrets.toml` and replacing all five placeholders with values
   supplied by the actual provider/account owner. Never commit that file.
2. Set `DATABASE_URL`, `CHROMA_HOST`, `CHROMA_PORT`, `OLLAMA_CHAT_URL`, and
   `OLLAMA_EMBED_URL` as needed.
   When not using Chroma HTTP, `CHROMA_PATH` must point to a separate v2
   directory. The v2 app, worker and harnesses deliberately refuse the legacy
   default `chroma_db` path to protect the existing index.
3. Install dependencies and migrate:

       pip install -r requirements.txt
       python -c "from db import migrate; migrate()"

4. Index documents incrementally:

       python ingest_worker.py

5. Run the 2.0 UI:

       streamlit run app_v2.py

New local accounts receive no groups and are not administrators. Self-service
registration does not verify ownership of an email address. After the intended
administrator has registered, verify the person's identity and email ownership
out of band, then make the explicit one-time grant:

       python bootstrap_admin.py --email 'admin@example.com' --confirm-verified-owner

For an OIDC account, the backwards-compatible subject form is:

       python bootstrap_admin.py --subject 'oidc-sub-from-provider'

There is no default administrator, automatic group assignment, or
environment-driven auto-promotion. Local users can change their display name
and password in the sidebar. An administrator can reset an existing local
account's password from the user-management panel.

Local login state lives only in Streamlit `session_state`: it is not stored in
the URL or a browser token. A browser refresh/reconnection may require login
again. Sessions also expire after 8 hours, after 30 minutes idle, and whenever
the account password changes (including an administrator reset).

The worker hashes every file. It stages vectors and chunks under a pending
version, then activates PostgreSQL metadata in one transaction. An unchanged
active hash is skipped; a previously indexed hash can be reactivated without
re-embedding. Failures before activation preserve the prior active version.

FAQ and SOP records are catalog metadata only. Their authoritative answer/body
content must also be ingested as a document version and chunks; user-facing
answers always pass through hybrid retrieval and document ACL.

## Docker Compose

For local development, `docker compose -f docker-compose.yml -f
docker-compose.dev.yml up --build` starts PostgreSQL, Chroma, the Streamlit app
and a continuously polling ingest worker. The development overlay binds
Streamlit to `127.0.0.1` only. Never expose password authentication over plain
HTTP outside localhost. Production local-password mode requires the provided
HTTPS reverse proxy (or an equivalent maintained TLS terminator), managed
secrets, backups and monitoring. OIDC additionally needs a redirect URI for its
public hostname.

## Verification

Suggested order:

1. Run `migrate()` twice against an empty disposable PostgreSQL database; it
   applies `sql/001_initial.sql` and `sql/002_local_auth.sql` idempotently.
2. Verify group grant/revoke changes are reflected on the next retrieval.
3. Index a file, index it unchanged, modify it, then restore the old content.
4. Confirm a forced embedding/Chroma failure leaves the previous version active.
5. Run the six legacy `app.py` orchestration baselines.
6. Run ACL isolation, multi-part missing-evidence and expired-OIDC scenarios in
   `app_v2.py`.

Install test dependencies and point explicitly at a disposable database and
temporary Chroma path before running the integration suite:

    pip install -r requirements-dev.txt
    DATABASE_URL=postgresql://USER@127.0.0.1:PORT/study_chatbot_test \
    CHROMA_PATH=/tmp/study-chatbot-chroma-test pytest -q tests

The integration fixtures refuse destructive setup unless the database name
ends in `_test`. Local-auth coverage includes Argon2id cost, normalized unique
email, zero initial privileges, generic failures, lockout, live ACL checks,
password changes/reset and explicit admin bootstrap. Vector/Ollama calls are
faked in the retrieval tests.

## Load probe

After ingesting the target 1,000-document corpus and creating test users in
different groups, prepare a JSONL file with one `question` per line and run:

    python load_test.py --questions questions.jsonl \
      --subjects sub-user-1,sub-user-2 --users 10

The script exercises PostgreSQL ACL, hybrid retrieval, Ollama orchestration and
citation validation concurrently, then reports success/error counts and p50/p95.
No latency SLA is claimed until this runs on the target server; in particular,
the `<60s` target remains unverified.

For functional baselines, provide a JSON array containing `name`, `question`
and optional `history`, then run with isolated `DATABASE_URL` and Chroma env:

    python run_v2_baselines.py --cases six_cases.json --subject test-admin-sub

Each case prints its route, answer, document ID, source, page and chunk ID.

## Backup and restore checklist

1. Quiesce the worker and uploads, then record the application image/tag.
2. Run `pg_dump -Fc` for PostgreSQL. The database is the source of truth for
   active versions and ACL.
3. Snapshot the Chroma persistent volume at the same logical point. If this is
   not possible, retain all source/generated/upload files so vectors can be
   rebuilt.
4. Back up `uploaded_documents` and `generated_documents`; do not back up OIDC
   client secrets into the same archive.
5. Restore PostgreSQL first, then files and Chroma. Run ACL isolation and a
   citation/source-view smoke test before reopening traffic.
6. Practice restore on a separate hostname/database and record RPO/RTO.

## HTTPS reverse proxy checklist

- Terminate TLS at a maintained reverse proxy/load balancer and redirect HTTP
  to HTTPS. Forward WebSocket upgrades required by Streamlit.
- Do not publish the Streamlit port directly when local password login is
  enabled. Passwords are submitted only in form bodies and must be protected by
  HTTPS in every non-local deployment.
- Forward the original host/proto headers, restrict request/upload size, and set
  the public OIDC `redirect_uri` to `https://HOST/oauth2callback` exactly.
- Store `cookie_secret`, OIDC secret and database credentials in the deployment
  secret manager, not images or Compose files.
- Restrict PostgreSQL, Chroma and Ollama to private networks; expose only the
  reverse proxy. Enable access/error logs without logging document text/tokens.

The provided production overlay publishes only Caddy. Set `DOMAIN` and run:

    docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build

Caddy obtains/renews public certificates automatically when DNS and ports 80/443
reach the server. For an internal CA, replace the automatic TLS behavior in
`Caddyfile.example` according to organizational PKI policy.

### Keycloak OIDC example

1. In the intended realm, create an OpenID Connect client with client
   authentication enabled (confidential client) and authorization-code flow.
2. Set the exact valid redirect URI to
   `https://YOUR_DOMAIN/oauth2callback`; set web origin to
   `https://YOUR_DOMAIN`. Do not use wildcard redirects in production.
3. Copy the generated client secret into the deployment secret mounted as
   `.streamlit/secrets.toml`. Configure:

       [auth]
       redirect_uri = "https://YOUR_DOMAIN/oauth2callback"
       cookie_secret = "LONG_RANDOM_VALUE"
       client_id = "study-chatbot"
       client_secret = "KEYCLOAK_CLIENT_SECRET"
       server_metadata_url = "https://KEYCLOAK/realms/REALM/.well-known/openid-configuration"

4. Ensure Keycloak emits stable `sub`, `email`, `name`, and `exp` claims. The
   app rejects missing/expired `exp` and reloads groups/admin rights from
   PostgreSQL for each protected operation.

If login raises `StreamlitMissingAuthlibError`, rebuild/reinstall from the
current `requirements.txt`; it intentionally uses the `streamlit[auth]` extra.
If Streamlit reports missing auth configuration, obtain the five provider
values and create `.streamlit/secrets.toml` from the example—do not invent
client IDs, secrets, metadata URLs, or redirect URIs.
