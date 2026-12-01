"""Server-side concurrent load probe for the complete retrieval/orchestration path."""

import argparse
import json
import statistics
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from access_control import Identity
from config import CHAT_MODEL, DEFAULT_TOP_K, ensure_v2_vector_target
from db import connection
from orchestration_v2 import answer_v2


POLICY = "Chỉ trả lời dựa trên nguồn được cung cấp; thiếu căn cứ phải nói rõ."


def identity_for(subject: str) -> Identity:
    with connection() as conn:
        user = conn.execute(
            "SELECT id,email,display_name,is_admin FROM app_user WHERE oidc_subject=%s",
            (subject,),
        ).fetchone()
    if not user:
        raise ValueError(f"Không tìm thấy subject: {subject}")
    return Identity(
        subject, user["email"], user["display_name"], user["id"],
        user["is_admin"], (),
    )


def main() -> None:
    ensure_v2_vector_target()
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", type=Path, required=True, help="JSONL with question")
    parser.add_argument("--subjects", required=True, help="Comma-separated OIDC subjects")
    parser.add_argument("--users", type=int, default=10)
    args = parser.parse_args()
    questions = [
        json.loads(line)["question"]
        for line in args.questions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    identities = [identity_for(value.strip()) for value in args.subjects.split(",")]
    jobs = [
        (questions[index % len(questions)], identities[index % len(identities)])
        for index in range(max(len(questions), args.users))
    ]

    def run(job):
        question, identity = job
        started = time.perf_counter()
        answer_v2(question, identity, CHAT_MODEL, DEFAULT_TOP_K, POLICY, [])
        return time.perf_counter() - started

    durations, errors = [], []
    with ThreadPoolExecutor(max_workers=args.users) as executor:
        futures = {executor.submit(run, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                durations.append(future.result())
            except Exception as error:
                errors.append(str(error))
    ordered = sorted(durations)
    p50 = statistics.median(ordered) if ordered else None
    p95 = ordered[max(0, int(len(ordered) * 0.95) - 1)] if ordered else None
    print(json.dumps({
        "requests": len(jobs), "success": len(durations), "errors": len(errors),
        "p50_seconds": p50, "p95_seconds": p95, "error_samples": errors[:5],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
