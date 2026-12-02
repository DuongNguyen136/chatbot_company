# Study Chatbot 2.0

Study Chatbot is a self-hosted document assistant with local/OIDC authentication,
group-based access control, versioned ingestion, hybrid retrieval, and cited
answers. PostgreSQL is the source of truth, Chroma stores the retrieval index,
and host-side Ollama provides chat and embedding models.

```mermaid
flowchart LR
    User[Browser user] -->|sign in, upload, ask| App[Streamlit app]
    App -->|identity, ACL, jobs, metadata, lexical search| PG[(PostgreSQL)]
    App -->|queue ingestion| PG
    App -->|store uploaded files| Files[(Document volumes)]
    Worker[Ingest worker] -->|claim jobs and activate versions| PG
    Worker -->|read uploaded and generated files| Files
    Worker -->|embeddinggemma| Ollama[Host Ollama]
    Worker -->|chunk vectors| Chroma[(Chroma)]
    App -->|ACL-filtered vector search| Chroma
    App -->|query embedding and qwen3:4b chat| Ollama
    PG -->|allowed active chunks| App
    Chroma -->|vector matches| App
    App -->|ACL recheck, answer, citations| User
```

## First run

Install Docker Desktop and Ollama first, and make sure both are running. Then
run these commands exactly, replacing the example database password with a
strong local-only value:

```bash
git clone https://github.com/DuongNguyen136/chatbot_company.git
cd chatbot_company/personal-study-chatbot
ollama pull qwen3:4b
ollama pull embeddinggemma
export POSTGRES_PASSWORD='replace-with-a-strong-local-password'
docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build -d
```

Open <http://127.0.0.1:8501>.

There is no default administrator. Register the intended administrator in the
UI first, verify the person's identity and email ownership outside the
application, and only then run this explicit one-time grant from the same shell:

```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml exec app \
  python bootstrap_admin.py \
  --email 'admin@example.com' \
  --confirm-verified-owner
```

Self-service registration does not verify email ownership; the confirmation
flag records an external verification rather than performing one.

See [the detailed Study Chatbot 2.0 guide](personal-study-chatbot/README_V2.md)
for configuration, authentication, verification, backup, and deployment notes.
