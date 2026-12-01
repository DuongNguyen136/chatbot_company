from pathlib import Path

import pytest

import config


def test_v2_rejects_legacy_chroma_path(monkeypatch):
    monkeypatch.setattr(config, "CHROMA_HOST", "")
    monkeypatch.setattr(config, "CHROMA_PATH", config.BASE_DIR / "chroma_db")
    with pytest.raises(RuntimeError, match="từ chối dùng Chroma legacy"):
        config.ensure_v2_vector_target()


def test_v2_allows_separate_local_chroma_path(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "CHROMA_HOST", "")
    monkeypatch.setattr(config, "CHROMA_PATH", Path(tmp_path) / "v2-chroma")
    config.ensure_v2_vector_target()


def test_v2_allows_http_chroma(monkeypatch):
    monkeypatch.setattr(config, "CHROMA_HOST", "127.0.0.1")
    monkeypatch.setattr(config, "CHROMA_PATH", config.BASE_DIR / "chroma_db")
    config.ensure_v2_vector_target()
