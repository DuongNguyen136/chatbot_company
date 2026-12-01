"""Run supplied baseline cases through answer_v2 in an isolated environment."""

import argparse
import json
from pathlib import Path

from access_control import Identity
from config import CHAT_MODEL, DEFAULT_TOP_K, ensure_v2_vector_target
from db import connection
from orchestration_v2 import answer_v2


POLICY = """Chỉ trả lời từ tài liệu được phép truy cập. Không tự suy diễn quy
định, đặc biệt không suy ra cấm từ việc không tìm thấy thông tin."""


def load_identity(subject: str) -> Identity:
    with connection() as conn:
        row = conn.execute(
            "SELECT id,email,display_name,is_admin FROM app_user WHERE oidc_subject=%s",
            (subject,),
        ).fetchone()
    if not row:
        raise SystemExit(f"Không tìm thấy subject {subject!r} trong DB test.")
    return Identity(
        subject, row["email"], row["display_name"], row["id"], row["is_admin"], ()
    )


def main() -> None:
    ensure_v2_vector_target()
    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--subject", required=True)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    identity = load_identity(args.subject)
    for index, case in enumerate(cases, 1):
        answer, citations, route = answer_v2(
            case["question"], identity, CHAT_MODEL, DEFAULT_TOP_K, POLICY,
            case.get("history", []),
        )
        result = {
            "case": case.get("name", index), "question": case["question"],
            "route": route, "answer": answer,
            "sources": [
                {
                    "document_id": item["document_id"],
                    "source": item["source"], "page": item.get("page", 0),
                    "chunk_id": item["id"],
                }
                for item in citations
            ],
        }
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
