"""ACL-aware fast/complex orchestration with one retrieval retry."""

import re
from typing import Any

from access_control import Identity, allowed_document_ids
from hybrid_retrieval import retrieve_hybrid
from orchestrator import (
    _accept_evidence,
    _expand_history_aliases,
    _has_unresolved_follow_up,
    _is_categorical_prohibition,
    _evidence_states_prohibition,
    _split_explicit_question_clauses,
    _strip_model_source_references,
    _subjects_are_grounded,
    ask_json,
)


def _numeric_conditions(text: str) -> list[str]:
    """Extract explicit percentages that must survive question rewriting."""

    return list(dict.fromkeys(
        re.findall(r"\d+(?:[.,]\d+)?\s*%", text)
    ))


def _condition_context(text: str) -> str:
    """Keep the full clause around thresholds, not just the number."""

    clauses = re.split(r"(?<=[.!?;])\s+", text)
    selected = [
        clause.strip()
        for clause in clauses
        if _numeric_conditions(clause)
    ]
    if not selected:
        return ""
    selected.sort(
        key=lambda clause: (
            re.search(r"(?i)\b(?:góp|vốn)\b", clause) is not None,
            -len(clause),
        ),
        reverse=True,
    )
    return selected[0]


def _percent_value(value: str) -> float:
    return float(value.replace(" ", "").replace(",", ".").replace("%", ""))


def _numeric_cap_verdict(
    part: str,
    answer: str,
    accepted: list[tuple[dict[str, Any], str]],
) -> bool | None:
    """Validate requested percentages against explicit quoted upper limits."""

    requested_values = _numeric_conditions(part)
    if not requested_values:
        return None
    requested = _percent_value(requested_values[0])
    cap_pattern = re.compile(
        r"(?i)(?:không\s+vượt\s+quá|không\s+quá|tối\s+đa)\s*"
        r"(\d+(?:[.,]\d+)?)\s*%"
    )
    stopwords = {
        "doanh", "nghiệp", "nhà", "đầu", "nước", "ngoài", "muốn",
        "tỷ", "vốn", "góp", "phù", "hợp", "nghị", "định", "trường",
        "giới", "hạn", "mức", "theo", "riêng", "được", "không",
    }
    part_terms = {
        token.casefold()
        for token in re.findall(r"\w+", part, flags=re.UNICODE)
        if len(token) >= 4 and token.casefold() not in stopwords
    }
    caps: list[float] = []
    for _, quote in accepted:
        quote_terms = {
            token.casefold()
            for token in re.findall(r"\w+", quote, flags=re.UNICODE)
            if len(token) >= 4 and token.casefold() not in stopwords
        }
        if len(part_terms & quote_terms) < 3:
            continue
        caps.extend(
            _percent_value(match.group(1) + "%")
            for match in cap_pattern.finditer(quote)
        )
    unique_caps = set(caps)
    if len(unique_caps) != 1:
        return None
    negative = re.search(
        r"(?i)\b(?:không\s+phù\s+hợp|vượt(?:\s+quá)?\s+giới\s+hạn)\b",
        answer,
    ) is not None
    positive = (
        not negative
        and re.search(r"(?i)\bphù\s+hợp\b", answer) is not None
    )
    if not negative and not positive:
        return None
    expected_negative = requested > next(iter(unique_caps))
    return negative if expected_negative else positive


def _deterministic_ab_parts(question: str) -> list[str]:
    """Split explicit A/B definitions and copy their shared trailing question."""

    pattern = re.compile(
        r"(?i)\bDoanh\s+nghiệp\s+([A-Z])\s+"
        r"(.+?)(?=\s+(?:và\s+)?Doanh\s+nghiệp\s+[A-Z]\b|[.;!?]|$)"
    )
    matches = list(pattern.finditer(question))
    aliases = {match.group(1).upper() for match in matches}
    if len(aliases) < 2:
        return []

    prefix = question[: matches[0].start()].strip(" \t\n.;:")
    tail = question[matches[-1].end() :].strip(" \t\n.;:")
    shared = " ".join(value for value in (prefix, tail) if value).strip()
    if not shared:
        return []
    shared = re.sub(
        r"(?is)\bHãy\s+trả\s+lời\s+riêng.*$",
        "",
        shared,
    ).strip(" \t\n.;:")
    shared = re.sub(
        r"(?i)\b(?:mỗi|cả\s+hai|hai)\s+doanh\s+nghiệp\b",
        "doanh nghiệp này",
        shared,
    )
    shared = re.sub(r"(?i)\bA\s+và\s+B\b", "trường hợp này", shared)
    shared = re.sub(
        r"(?i)\b(?:trong|cho)\s+từng\s+trường\s+hợp\b",
        "",
        shared,
    ).strip(" \t\n,.;:")
    if not shared:
        return []
    if "?" not in shared:
        shared = f"{shared}. Trường hợp này có phù hợp không?"

    parts: list[str] = []
    for match in matches:
        alias = match.group(1).upper()
        predicate = match.group(2).strip(" ,.;:")
        entity = f"doanh nghiệp {alias} {predicate}"
        if re.search(r"(?i)\bdoanh\s+nghiệp\s+này\b", shared):
            part = re.sub(
                r"(?i)\bdoanh\s+nghiệp\s+này\b",
                entity,
                shared,
            )
        else:
            part = f"Đối với {entity}, {shared}"
        part = re.sub(
            r"(?<![.!?])\s+(Theo\s+(?:Nghị\s+định|quy\s+định))",
            r". \1",
            part,
            flags=re.IGNORECASE,
        )
        part = re.sub(r"\s{2,}", " ", part).strip(" ,.;:")
        parts.append(part)
    return parts


def _plan(
    question: str,
    history: list[dict[str, str]],
    model: str,
) -> tuple[list[str], str | None]:
    expanded, alias_expanded = _expand_history_aliases(question, history)
    explicit = _split_explicit_question_clauses(expanded)
    if explicit:
        return explicit, None
    deterministic_ab = _deterministic_ab_parts(question)
    if deterministic_ab:
        return deterministic_ab, None
    previous_user_context = next(
        (
            str(message.get("content", "")).strip()
            for message in reversed(history)
            if message.get("role") == "user"
            and str(message.get("content", "")).strip()
        ),
        "",
    )
    explicit_follow_up = re.search(
        r"(?i)\bcòn\s+trường\s+hợp\b",
        question,
    ) is not None
    if explicit_follow_up and alias_expanded and previous_user_context:
        entity_question = re.sub(
            r"(?i)^\s*Còn\s+trường\s+hợp\s+",
            "Đối với ",
            expanded,
        )
        entity_question = re.sub(
            r"(?i)\s+thì\s+sao\s*\?\s*$",
            "",
            entity_question,
        ).strip(" ,.;:")
        condition_context = _condition_context(previous_user_context)
        condition_context = re.sub(
            r"(?i)\b(?:mỗi|cả\s+hai|hai)\s+doanh\s+nghiệp\b",
            "doanh nghiệp này",
            condition_context,
        ).strip()
        return [
            f"{entity_question}. {condition_context} "
            "Xét riêng doanh nghiệp này, mức góp đó có phù hợp không?"
        ], None
    complex_request = bool(
        _has_unresolved_follow_up(question, history)
        or explicit_follow_up
        or len(re.findall(r"\bDoanh\s+nghiệp\s+[A-Z]\b", question)) > 1
    )
    if not complex_request:
        return [expanded], None
    plan = ask_json(
        model,
        """Giải quyết tham chiếu bằng history và chia mọi trường hợp thành các
câu hỏi tự đủ nghĩa. Phải chép lại tỷ lệ, ngưỡng, tiêu chí và điều kiện từ
previous_user_context khi xử lý câu tiếp nối; giữ đầy đủ định nghĩa A/B. Trả
{"parts":["..."]}; chỉ trả {"clarify":"..."} nếu thực sự không thể xác định
tham chiếu. Không trả lời nội dung câu hỏi.""",
        {
            "question": question,
            "expanded": expanded,
            "previous_user_context": previous_user_context,
            "history": history,
        },
    )
    clarify = plan.get("clarify")
    if (
        isinstance(clarify, str)
        and clarify.strip()
        and not alias_expanded
        and (
            explicit_follow_up
            or _has_unresolved_follow_up(question, history)
        )
    ):
        return [], clarify.strip()
    raw = plan.get("parts")
    parts = [
        part.strip()
        for part in raw
        if isinstance(part, str) and part.strip()
    ] if isinstance(raw, list) else []
    requested_aliases = set(
        re.findall(r"\bDoanh\s+nghiệp\s+([A-Z])\b", question)
    )
    required_conditions = _numeric_conditions(question)
    parts_cover_request = (
        len(parts) >= len(requested_aliases)
        and all(
            all(condition in part for condition in required_conditions)
            for part in parts
        )
    )
    if requested_aliases and not parts_cover_request:
        deterministic_parts = _deterministic_ab_parts(question)
        if deterministic_parts:
            return deterministic_parts, None
        labels = ", ".join(sorted(requested_aliases))
        return [], f"Chưa thể tách đầy đủ các trường hợp {labels}."
    if explicit_follow_up and previous_user_context:
        history_conditions = _numeric_conditions(previous_user_context)
        if not parts or any(
            condition not in part
            for condition in history_conditions
            for part in parts
        ):
            condition_context = _condition_context(previous_user_context)
            contextual = (
                f"{expanded} Điều kiện từ câu hỏi trước: {condition_context}"
                if condition_context
                else (
                    f"Bối cảnh câu hỏi trước: {previous_user_context}\n"
                    f"Câu hỏi tiếp nối: {expanded}"
                )
            )
            return [contextual], None
    if parts:
        return parts, None
    contextual = (
        f"Bối cảnh câu hỏi trước: {previous_user_context}\n"
        f"Câu hỏi tiếp nối: {expanded}"
        if explicit_follow_up and previous_user_context
        else expanded
    )
    return [contextual], None


def _answer_part(
    part: str,
    identity: Identity,
    model: str,
    top_k: int,
    policy: str,
) -> tuple[str, list[dict[str, Any]]]:
    query = part
    for attempt in range(2):
        items = retrieve_hybrid(query, identity, top_k)
        if not items:
            decision: dict[str, Any] = {"retry": f"{part} căn cứ trực tiếp"}
        else:
            decision = ask_json(
                model,
                policy + """
Chỉ trả lời part hiện tại dựa trên sources. Không suy ra cấm/cho phép từ việc
không tìm thấy quy định. Chỉ trích nguyên văn ngắn gọn, tối đa 500 ký tự cho
mỗi quote. Nếu đủ căn cứ trả JSON
{"answer":"...","evidence":[{"id":1,"quote":"nguyên văn"}]}.
Chỉ khi part hỏi hoặc so sánh một tỷ lệ vốn góp cụ thể với trần số liệu, kết
luận "phù hợp/không phù hợp với giới hạn". Nếu part hỏi một hoạt động có thuộc
phạm vi được liệt kê hay không, trả lời trực tiếp về phạm vi đó; không biến nó
thành so sánh tỷ lệ. Không đổi thành kết luận cấm tuyệt đối nếu quote không nói
cấm.
Nếu thiếu trả {"retry":"truy vấn cụ thể"}. Không tự ghi tên file/trang.
""",
                {
                    "part": part,
                    "sources": [
                        {
                            "id": i,
                            "content": item.get("content", ""),
                            "source": item.get("source", "Không rõ"),
                            "page": item.get("page", 0),
                        }
                        for i, item in enumerate(items, 1)
                    ],
                },
            )
            answer = decision.get("answer")
            if isinstance(answer, str):
                answer = _strip_model_source_references(answer)
            accepted = _accept_evidence(decision.get("evidence"), items)
            if answer and accepted:
                grounded, missing = _subjects_are_grounded(part, accepted)
                numeric_cap_verdict = _numeric_cap_verdict(
                    part,
                    answer,
                    accepted,
                )
                prohibition_grounded = (
                    not _is_categorical_prohibition(answer)
                    or _evidence_states_prohibition(accepted)
                )
                if grounded and prohibition_grounded:
                    verdict = (
                        {"supported": True}
                        if numeric_cap_verdict is True
                        else {
                            "supported": False,
                            "retry": f"{part} giới hạn tỷ lệ vốn góp cụ thể",
                        }
                        if numeric_cap_verdict is False
                        else ask_json(
                            model,
                            """Kiểm tra mọi kết luận của draft chỉ theo evidence và
đúng part. Trả {"supported":true} hoặc
{"supported":false,"retry":"truy vấn phần thiếu"}. Không suy ra cấm/không
được phép chỉ từ việc nguồn không đề cập.""",
                            {"part": part, "draft": answer, "evidence": [
                                {"quote": quote, **item}
                                for item, quote in accepted
                            ]},
                        )
                    )
                    if verdict.get("supported") is not True:
                        decision = verdict
                    else:
                        current_allowed = allowed_document_ids(identity)
                        if any(
                            str(item.get("document_id", ""))
                            not in current_allowed
                            for item, _ in accepted
                        ):
                            return (
                                "Quyền truy cập nguồn đã thay đổi trong khi xử lý. "
                                "Vui lòng gửi lại câu hỏi.",
                                [],
                            )
                        citations = []
                        lines = [answer]
                        for item, quote in accepted:
                            label = item["source"]
                            if item.get("page"):
                                label += f", trang {item['page']}"
                            lines.append(f"“{quote}” ({label})")
                            citations.append(item)
                        return "\n\n".join(lines), citations
                elif not grounded:
                    decision = {
                        "retry": f"{part} nhắc trực tiếp {', '.join(missing)}"
                    }
                else:
                    decision = {
                        "retry": f"{part} quy định trực tiếp cấm hoặc không cho phép"
                    }
        if attempt == 0:
            retry = decision.get("retry")
            query = retry.strip() if isinstance(retry, str) else f"{part} căn cứ"
    return "Chưa đủ căn cứ trong tài liệu được phép truy cập.", []


def answer_v2(
    question: str,
    identity: Identity,
    model: str,
    top_k: int,
    policy: str,
    history: list[dict[str, str]] | None = None,
) -> tuple[str, list[dict[str, Any]], str]:
    history = history or []
    parts, clarification = _plan(question, history, model)
    if clarification:
        return clarification, [], "complex"
    route = "complex" if (
        len(parts) > 1
        or _has_unresolved_follow_up(question, history)
        or re.search(r"(?i)\bcòn\s+trường\s+hợp\b", question)
        or len(re.findall(r"\bDoanh\s+nghiệp\s+[A-Z]\b", question)) > 1
    ) else "fast"
    sections: list[str] = []
    citations: list[dict[str, Any]] = []
    seen: set[str] = set()
    for part in parts:
        answer, used = _answer_part(part, identity, model, top_k, policy)
        sections.append(
            f"**{part}**\n\n{answer}" if len(parts) > 1 else answer
        )
        for item in used:
            if item["id"] not in seen:
                seen.add(item["id"])
                citations.append(item)
    final_allowed = allowed_document_ids(identity)
    if any(item["document_id"] not in final_allowed for item in citations):
        return (
            "Quyền truy cập nguồn đã thay đổi trong khi xử lý. "
            "Vui lòng gửi lại câu hỏi.",
            [],
            route,
        )
    return "\n\n".join(sections), citations, route
