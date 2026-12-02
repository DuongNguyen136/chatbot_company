import orchestration_v2


def test_answer_prompt_limits_numeric_language_to_numeric_questions(monkeypatch):
    item = {
        "id": "chunk-1",
        "document_id": "document-1",
        "content": "Dịch vụ này thuộc phạm vi được liệt kê.",
        "source": "policy.pdf",
        "page": 1,
    }
    instructions = []
    monkeypatch.setattr(orchestration_v2, "retrieve_hybrid", lambda *args: [item])

    def fake_ask_json(model, instruction, data, temperature=0.0):
        instructions.append(instruction)
        return {"retry": "không có"}

    monkeypatch.setattr(orchestration_v2, "ask_json", fake_ask_json)
    orchestration_v2._answer_part("Hoạt động này có thuộc phạm vi không?", object(), "m", 3, "")

    assert instructions
    assert "Chỉ khi part hỏi hoặc so sánh một tỷ lệ vốn góp cụ thể" in instructions[0]
    assert "trả lời trực tiếp về phạm vi đó" in instructions[0]


def test_answer_part_exposes_numeric_source_id_and_keeps_internal_uuid(
    monkeypatch,
):
    item = {
        "id": "87cad6ca-6f8c-49bf-adc8-24132e08ed3d",
        "document_id": "document-1",
        "content": "Doanh nghiệp đáp ứng điều kiện cấp giấy phép.",
        "source": "policy.pdf",
        "page": 7,
        "fusion_score": 0.75,
    }
    seen_sources = []

    monkeypatch.setattr(
        orchestration_v2,
        "retrieve_hybrid",
        lambda *args, **kwargs: [item],
    )
    monkeypatch.setattr(
        orchestration_v2,
        "allowed_document_ids",
        lambda identity: {"document-1"},
    )

    def fake_ask_json(model, instruction, data, temperature=0.0):
        if "sources" in data:
            seen_sources.extend(data["sources"])
            return {
                "answer": "Doanh nghiệp đáp ứng điều kiện.",
                "evidence": [{
                    "id": data["sources"][0]["id"],
                    "quote": item["content"],
                }],
            }
        return {"supported": True}

    monkeypatch.setattr(orchestration_v2, "ask_json", fake_ask_json)

    answer, citations = orchestration_v2._answer_part(
        "Doanh nghiệp đáp ứng điều kiện nào?",
        object(),
        "model",
        3,
        "policy",
    )

    assert seen_sources == [{
        "id": 1,
        "content": item["content"],
        "source": "policy.pdf",
        "page": 7,
    }]
    assert item["content"] in answer
    assert citations == [item]


def test_answer_part_displays_recovered_quote_exactly_as_scanned_source(
    monkeypatch,
):
    source_quote = "Doanh nghiệp được câp giấy phép hoạt động hợp lệ."
    item = {
        "id": "chunk-1",
        "document_id": "document-1",
        "content": source_quote,
        "source": "scan.pdf",
        "page": 2,
    }
    monkeypatch.setattr(
        orchestration_v2,
        "retrieve_hybrid",
        lambda *args, **kwargs: [item],
    )
    monkeypatch.setattr(
        orchestration_v2,
        "allowed_document_ids",
        lambda identity: {"document-1"},
    )

    def fake_ask_json(model, instruction, data, temperature=0.0):
        if "sources" in data:
            return {
                "answer": "Doanh nghiệp có giấy phép hợp lệ.",
                "evidence": [{
                    "id": 1,
                    "quote": (
                        "Doanh nghiệp được cấp giấy phép hoạt động hợp lệ."
                    ),
                }],
            }
        return {"supported": True}

    monkeypatch.setattr(orchestration_v2, "ask_json", fake_ask_json)

    answer, citations = orchestration_v2._answer_part(
        "Doanh nghiệp có giấy phép hợp lệ không?",
        object(),
        "model",
        3,
        "policy",
    )

    assert f"“{source_quote}” (scan.pdf, trang 2)" in answer
    assert "được cấp giấy phép hoạt động" not in answer
    assert citations == [item]


def test_long_self_contained_question_stays_fast_without_planner(monkeypatch):
    question = "Theo quy định cụ thể, " + ("nội dung đầy đủ " * 20) + "có áp dụng không?"
    monkeypatch.setattr(
        orchestration_v2,
        "ask_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("planner called")),
    )
    parts, clarify = orchestration_v2._plan(question, [], "model")
    assert parts == [question]
    assert clarify is None


def test_follow_up_is_deterministic_and_keeps_previous_threshold(monkeypatch):
    history = [{
        "role": "user",
        "content": "Doanh nghiệp A vận hành đội tàu treo cờ Việt Nam. Nhà đầu tư góp 50%.",
    }]
    monkeypatch.setattr(
        orchestration_v2,
        "ask_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("planner called")),
    )
    parts, clarify = orchestration_v2._plan("Còn trường hợp A thì sao?", history, "model")
    assert clarify is None
    assert "50%" in parts[0]
    assert "vận hành đội tàu treo cờ Việt Nam" in parts[0]


def test_ab_plan_falls_back_to_two_self_contained_cases(monkeypatch):
    question = (
        "Doanh nghiệp A vận tải biển và Doanh nghiệp B xếp dỡ container; "
        "nhà đầu tư góp 50% có được không?"
    )
    monkeypatch.setattr(
        orchestration_v2,
        "ask_json",
        lambda *args, **kwargs: {"parts": ["Chỉ một trường hợp"]},
    )
    parts, clarify = orchestration_v2._plan(question, [], "model")
    assert clarify is None
    assert len(parts) == 2
    assert "doanh nghiệp A" in parts[0]
    assert "doanh nghiệp B" in parts[1]
    assert all("50%" in part for part in parts)
    assert "Doanh nghiệp B" not in parts[0]
    assert "Doanh nghiệp A" not in parts[1]
    assert all("trả lời riêng" not in part.lower() for part in parts)
    assert all("mỗi doanh nghiệp" not in part.lower() for part in parts)


def test_follow_up_restores_threshold_when_planner_drops_it(monkeypatch):
    history = [{
        "role": "user",
        "content": "Doanh nghiệp A vận hành đội tàu treo cờ Việt Nam. Nhà đầu tư góp 50%.",
    }]
    monkeypatch.setattr(
        orchestration_v2,
        "ask_json",
        lambda *args, **kwargs: {"parts": ["Doanh nghiệp vận hành đội tàu có phù hợp không?"]},
    )
    parts, clarify = orchestration_v2._plan("Còn trường hợp A thì sao?", history, "model")
    assert clarify is None
    assert len(parts) == 1
    assert "50%" in parts[0]
    assert "vận hành đội tàu treo cờ Việt Nam" in parts[0]
    assert "doanh nghiệp này" in parts[0]


def test_two_question_marks_override_planner(monkeypatch):
    question = "Container có được góp 50%? Sao Hỏa có được góp 50%?"
    monkeypatch.setattr(
        orchestration_v2,
        "ask_json",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("planner called")),
    )
    parts, clarify = orchestration_v2._plan(question, [], "model")
    assert len(parts) == 2
    assert clarify is None


def test_ab_parts_are_natural_case_specific_questions():
    question = (
        "Doanh nghiệp A vận hành đội tàu treo cờ Việt Nam để vận tải quốc tế. "
        "Doanh nghiệp B kinh doanh dịch vụ xếp dỡ container. "
        "Một nhà đầu tư nước ngoài muốn góp 50% vốn vào mỗi doanh nghiệp "
        "Theo Nghị định hiện hành, mức 50% có phù hợp không? "
        "Hãy trả lời riêng A và B trong từng trường hợp."
    )
    parts = orchestration_v2._deterministic_ab_parts(question)
    assert len(parts) == 2
    assert "doanh nghiệp A vận hành đội tàu" in parts[0]
    assert "doanh nghiệp B kinh doanh dịch vụ" in parts[1]
    assert all(". Theo Nghị định" in part for part in parts)
    assert all("doanh nghiệp này Theo" not in part for part in parts)
    assert all("từng trường hợp" not in part for part in parts)
    assert all("50%" in part and part.endswith("?") for part in parts)


def test_numeric_cap_verdict_validates_50_against_49():
    evidence = [(
        {"content": "", "source": "law.pdf", "page": 2},
        "vận tải hàng hóa quốc tế bằng đường biển, tỷ lệ vốn góp không vượt quá 49%",
    )]
    part = "Vận tải hàng hóa quốc tế bằng đường biển góp 50% có phù hợp không?"
    assert orchestration_v2._numeric_cap_verdict(
        part,
        "Mức 50% không phù hợp vì vượt giới hạn 49%.",
        evidence,
    ) is True
    assert orchestration_v2._numeric_cap_verdict(
        part,
        "Mức 50% phù hợp.",
        evidence,
    ) is False


def test_numeric_cap_verdict_accepts_equal_50_cap():
    evidence = [(
        {"content": "", "source": "law.pdf", "page": 3},
        "tỷ lệ vốn góp của nhà đầu tư nước ngoài không quá 50%",
    )]
    assert orchestration_v2._numeric_cap_verdict(
        "Dịch vụ xếp dỡ container hỗ trợ vận tải biển góp 50% có phù hợp không?",
        "Mức 50% phù hợp với giới hạn.",
        [(
            evidence[0][0],
            "dịch vụ xếp dỡ container hỗ trợ vận tải biển, tỷ lệ vốn góp không quá 50%",
        )],
    ) is True


def test_numeric_cap_verdict_does_not_choose_between_conflicting_caps():
    evidence = [(
        {"content": "", "source": "law.pdf", "page": 3},
        "dịch vụ vận tải biển có giới hạn không quá 49% và không quá 51%",
    )]
    assert orchestration_v2._numeric_cap_verdict(
        "Dịch vụ vận tải hàng hóa quốc tế bằng đường biển góp 50% có phù hợp không?",
        "Mức 50% không phù hợp.",
        evidence,
    ) is None
