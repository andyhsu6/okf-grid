"""Tests for the thread-safe rjieba tokenizer and pluggable embedding adapters."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from okf_grid.embeddings import (
    EmbeddingAdapter,
    NullEmbeddingAdapter,
    OnnxEmbeddingAdapter,
    _mean_pool_and_normalize,
    create_embedding_adapter,
)
from okf_grid.tokenizer import ThreadSafeTokenizer

CJK_QUERY = "曹操(孟德) 官渡之战?"
CJK_TOKENS = {"曹操", "孟德", "官渡", "官渡之战"}


def _unquote(clause: str) -> str:
    assert clause.startswith('"') and clause.endswith('"'), clause
    return clause[1:-1].replace('""', '"')


def test_rjieba_multithreaded_cut_and_add_word_no_borrow_error() -> None:
    tokenizer = ThreadSafeTokenizer()
    errors: list[BaseException] = []
    barrier = threading.Barrier(10)

    def reader() -> None:
        try:
            barrier.wait(timeout=30)
            for _ in range(200):
                tokens = tokenizer.cut_for_search("官渡之战曹操大败袁绍于乌巢")
                assert isinstance(tokens, list)
                assert tokenizer.tokenize_for_fts("官渡之战曹操大败袁绍于乌巢")
        except BaseException as exc:  # noqa: BLE001 - recorded for the assertion below
            errors.append(exc)

    def writer(offset: int) -> None:
        try:
            barrier.wait(timeout=30)
            for index in range(100):
                tokenizer.add_words([f"alias_{offset}_{index}"])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=reader) for _ in range(8)]
    threads += [threading.Thread(target=writer, args=(offset,)) for offset in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=120)
        assert not thread.is_alive()

    assert errors == []
    # Idempotent re-adding must not raise or duplicate state.
    tokenizer.add_words(["alias_0_0", "alias_0_0", "  ", ""])


def test_fts_query_builder_escapes_special_chars_and_prioritizes_and() -> None:
    tokenizer = ThreadSafeTokenizer()
    queries = tokenizer.build_fts_queries(CJK_QUERY)

    assert len(queries) == 2
    and_clauses = queries[0].split(" AND ")
    or_clauses = queries[1].split(" OR ")

    assert {_unquote(clause) for clause in and_clauses} == CJK_TOKENS
    assert {_unquote(clause) for clause in or_clauses} == CJK_TOKENS
    # FTS5 operators/keyword syntax never leaks through unquoted.
    for clause in (*and_clauses, *or_clauses):
        _unquote(clause)

    # Single token -> a single quoted clause.
    assert tokenizer.build_fts_queries("曹操") == ['"曹操"']
    # Empty / punctuation-only query -> [].
    assert tokenizer.build_fts_queries("  ?! ") == []

    # OR fallback is capped at 8 clauses while AND keeps every token.
    many = "曹操 袁绍 官渡 乌巢 许攸 张辽 关羽 荆州 赤壁 孙权 刘备 周瑜"
    many_queries = tokenizer.build_fts_queries(many)
    assert len(many_queries) == 2
    assert len(many_queries[0].split(" AND ")) > 8
    assert len(many_queries[1].split(" OR ")) == 8

    # Stopword-only input falls back to the unfiltered non-punctuation tokens.
    fallback = tokenizer.build_fts_queries("的 了")
    assert len(fallback) == 2
    assert {_unquote(clause) for clause in fallback[0].split(" AND ")} == {"的", "了"}

    # ASCII stopwords are dropped case-insensitively when other tokens exist.
    mixed = tokenizer.build_fts_queries("The 官渡 and 曹操 of 之战")
    assert "The" not in mixed[0]
    assert "and" not in mixed[0]
    assert "of" not in mixed[0]


def test_tokenize_for_fts_drops_punctuation_and_whitespace() -> None:
    tokenizer = ThreadSafeTokenizer()
    joined = tokenizer.tokenize_for_fts(CJK_QUERY)
    assert joined.split(" ") == ["曹操", "孟德", "官渡", "官渡之战"]


def test_null_adapter_graceful_fallback(tmp_path: Path) -> None:
    adapter = create_embedding_adapter(tmp_path / "missing")

    assert isinstance(adapter, NullEmbeddingAdapter)
    assert isinstance(adapter, EmbeddingAdapter)
    assert adapter.enabled is False
    assert adapter.dim == 0
    assert adapter.model_id == "disabled"
    assert adapter.model_sha256 == ""
    assert adapter.encode(["hi"]).shape == (1, 0)
    assert adapter.encode(["hi"]).dtype == np.float32

    assert isinstance(create_embedding_adapter(tmp_path, enabled=False), NullEmbeddingAdapter)
    assert isinstance(create_embedding_adapter(None), NullEmbeddingAdapter)


def test_onnx_mean_pool_and_l2_normalize_math() -> None:
    rng = np.random.default_rng(7)
    hidden = rng.normal(size=(2, 4, 3)).astype(np.float32)
    mask = np.array([[1, 1, 1, 0], [1, 1, 0, 0]], dtype=np.int64)

    out = _mean_pool_and_normalize(hidden, mask)

    assert out.dtype == np.float32
    assert out.shape == (2, 3)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), np.ones(2), rtol=1e-5, atol=1e-6)

    expected = hidden[0, :3].mean(axis=0)
    expected = expected / np.linalg.norm(expected)
    np.testing.assert_allclose(out[0], expected, rtol=1e-5, atol=1e-6)

    # Values at padded positions must not influence the pooled embedding.
    perturbed = hidden.copy()
    perturbed[0, 3] = 1e6
    perturbed[1, 2:] = -1e6
    np.testing.assert_allclose(_mean_pool_and_normalize(perturbed, mask), out, rtol=1e-5, atol=1e-6)


def _write_tokenizer_json(model_dir: Path) -> None:
    spec: dict[str, Any] = {
        "version": "1.0",
        "truncation": {"max_length": 128, "strategy": "LongestFirst", "stride": 0},
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {
            "type": "WordLevel",
            "vocab": {"[UNK]": 0, "hello": 1, "world": 2, "曹操": 3},
            "unk_token": "[UNK]",
        },
    }
    (model_dir / "tokenizer.json").write_text(json.dumps(spec), encoding="utf-8")


class _FakeNode:
    def __init__(self, name: str, shape: list[Any]) -> None:
        self.name = name
        self.shape = shape


class _FakeSession:
    """Stand-in for onnxruntime.InferenceSession returning deterministic embeddings."""

    def __init__(self, path: str, providers: list[str] | None = None) -> None:
        self.path = path
        self.providers = providers
        self._outputs = [_FakeNode("last_hidden_state", ["batch", "sequence", 4])]

    def get_inputs(self) -> list[_FakeNode]:
        return [
            _FakeNode("input_ids", ["batch", "sequence"]),
            _FakeNode("attention_mask", ["batch", "sequence"]),
            _FakeNode("token_type_ids", ["batch", "sequence"]),
        ]

    def get_outputs(self) -> list[_FakeNode]:
        return self._outputs

    def run(self, output_names: Any, feeds: dict[str, np.ndarray]) -> list[np.ndarray]:
        input_ids = np.asarray(feeds["input_ids"], dtype=np.int64)
        hidden = np.eye(4, dtype=np.float32)[np.abs(input_ids) % 4]
        # Distinct, mask-sensitive values so padding mistakes cannot go unnoticed.
        hidden = hidden * (1.0 + input_ids[..., np.newaxis].astype(np.float32))
        return [hidden]


def test_onnx_adapter_overrides_baked_in_truncation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import onnxruntime

    model_dir = tmp_path / "fake-embedding-model"
    model_dir.mkdir()
    _write_tokenizer_json(model_dir)
    model_path = model_dir / "model.onnx"
    model_path.write_bytes(b"not-a-real-onnx-graph")

    monkeypatch.setattr(onnxruntime, "InferenceSession", _FakeSession)

    adapter = OnnxEmbeddingAdapter(model_dir, max_length=256)

    assert adapter.enabled is True
    assert adapter.model_id == "fake-embedding-model"
    assert adapter.max_length == 256
    assert adapter.dim == 4
    assert adapter._tokenizer.truncation["max_length"] == 256
    assert len(adapter.model_sha256) == 64
    int(adapter.model_sha256, 16)

    vectors = adapter.encode(["hello world hello", "曹操"])
    assert vectors.shape == (2, 4)
    assert vectors.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(vectors, axis=1), np.ones(2), rtol=1e-5, atol=1e-6)
    assert not np.allclose(vectors[0], vectors[1])

    assert adapter.encode([]).shape == (0, 4)
    assert adapter.encode([]).dtype == np.float32

    # Re-importing the factory through the patched module yields a live adapter.
    assert isinstance(create_embedding_adapter(model_dir), OnnxEmbeddingAdapter)


def test_corrupted_model_and_bad_tokenizer_gracefully_fallback(tmp_path: Path) -> None:
    # Real onnxruntime raises InvalidProtobuf (a bare Exception subclass) here.
    broken_model_dir = tmp_path / "broken-model"
    broken_model_dir.mkdir()
    _write_tokenizer_json(broken_model_dir)
    (broken_model_dir / "model.onnx").write_bytes(b"\x00not-an-onnx-protobuf")

    corrupted = create_embedding_adapter(broken_model_dir)
    assert isinstance(corrupted, NullEmbeddingAdapter)
    assert corrupted.enabled is False
    assert corrupted.dim == 0

    # Real tokenizers raises a bare Exception for an unknown model schema.
    bad_tokenizer_dir = tmp_path / "bad-tokenizer"
    bad_tokenizer_dir.mkdir()
    (bad_tokenizer_dir / "model.onnx").write_bytes(b"\x00not-an-onnx-protobuf")
    (bad_tokenizer_dir / "tokenizer.json").write_text(
        json.dumps({"version": "1.0", "model": {"type": "NotARealModelType"}}),
        encoding="utf-8",
    )

    invalid_schema = create_embedding_adapter(bad_tokenizer_dir)
    assert isinstance(invalid_schema, NullEmbeddingAdapter)
    assert invalid_schema.enabled is False
