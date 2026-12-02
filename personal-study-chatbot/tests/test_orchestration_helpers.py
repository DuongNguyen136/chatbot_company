from orchestrator import (
    _accept_evidence,
    _required_subject_phrases,
    _split_explicit_question_clauses,
)


def test_explicit_questions_are_not_collapsed():
    question = "Container có được góp 50%? Vận tải trên sao Hỏa có được góp 50%?"
    assert len(_split_explicit_question_clauses(question)) == 2


def test_named_location_requires_grounding():
    assert _required_subject_phrases(
        "Có được lập doanh nghiệp vận tải trên sao Hỏa không?"
    ) == ["sao Hỏa"]


def test_evidence_recovers_one_ocr_diacritic_typo_from_source():
    content = "Doanh nghiệp được câp giấy phép hoạt động hợp lệ."
    items = [{"content": content, "source": "scan.pdf", "page": 4}]

    accepted = _accept_evidence(
        [{
            "id": 1,
            "quote": "Doanh nghiệp được cấp giấy phép hoạt động hợp lệ.",
        }],
        items,
    )

    assert accepted == [(items[0], content)]
    assert accepted[0][1] in items[0]["content"]


def test_evidence_recovery_rejects_weak_or_ambiguous_matches():
    assert _accept_evidence(
        [{"id": 1, "quote": "cấp giấy"}],
        [{"content": "câp giấy", "source": "scan.pdf"}],
    ) is None

    quote = "Doanh nghiệp được cấp giấy phép hoạt động hợp lệ."
    source = "Doanh nghiệp được câp giấy phép hoạt động hợp lệ."
    assert _accept_evidence(
        [{"id": 1, "quote": quote}],
        [{"content": f"{source} {source}", "source": "scan.pdf"}],
    ) is None


def test_evidence_recovery_remains_closed_to_paraphrases():
    assert _accept_evidence(
        [{
            "id": 1,
            "quote": "Doanh nghiệp đã được cấp một giấy phép hợp lệ.",
        }],
        [{
            "content": "Doanh nghiệp được câp giấy phép hoạt động hợp lệ.",
            "source": "scan.pdf",
        }],
    ) is None


def test_evidence_rejects_overlong_exact_quote():
    quote = " ".join(["nguyên văn"] * 60)
    assert len(quote) > 500

    assert _accept_evidence(
        [{"id": 1, "quote": quote}],
        [{"content": quote, "source": "policy.pdf"}],
    ) is None


def test_evidence_recovers_unique_ordered_ellipsis_as_exact_source_span():
    source = (
        "Trường hợp kinh doanh dịch vụ vận tải hàng hóa thuộc dịch vụ vận tải "
        "biển (trừ vận tải nội địa): nhà đầu tư phải đáp ứng điều kiện công bố "
        "và tỷ lệ vốn góp của nhà đầu tư nước ngoài không quá 49%."
    )
    quote = (
        "Trường hợp kinh doanh dịch vụ vận tải hàng hóa thuộc dịch vụ vận tải "
        "biển (trừ vận tải nội địa): ... tỷ lệ vốn góp của nhà đầu tư nước "
        "ngoài không quá 49%."
    )
    items = [{"content": source, "source": "163.signed.pdf", "page": 2}]

    assert _accept_evidence([{"id": 1, "quote": quote}], items) == [
        (items[0], source)
    ]


def test_evidence_ellipsis_recovery_fails_closed():
    first = "Trường hợp kinh doanh dịch vụ vận tải hàng hóa quốc tế"
    second = "tỷ lệ vốn góp của nhà đầu tư nước ngoài không quá 49%."

    assert _accept_evidence(
        [{"id": 1, "quote": f"{first} ... {second}"}],
        [{"content": f"{first}; nội dung. {first}; chi tiết; {second}"}],
    ) is None
    assert _accept_evidence(
        [{"id": 1, "quote": f"{first} ... không quá 51%."}],
        [{"content": f"{first}; chi tiết; {second}"}],
    ) is None
    assert _accept_evidence(
        [{"id": 1, "quote": "vận tải biển ... không quá 49%."}],
        [{"content": f"{first}; chi tiết; {second}"}],
    ) is None
