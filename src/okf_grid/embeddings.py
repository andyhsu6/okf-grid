"""Pluggable embedding adapters: null fallback and ONNX mean-pooled encoder."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np

_HASH_CHUNK_SIZE = 1 << 20
_DEFAULT_PAD_TOKEN = "[PAD]"

_LOGGER = logging.getLogger(__name__)


@runtime_checkable
class EmbeddingAdapter(Protocol):
    """Minimal contract every embedding backend implements."""

    model_id: str
    model_sha256: str
    dim: int
    enabled: bool

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray: ...


def _mean_pool_and_normalize(
    last_hidden_state: np.ndarray, attention_mask: np.ndarray
) -> np.ndarray:
    """Mask-aware mean pooling followed by L2 normalisation."""
    mask = attention_mask[..., np.newaxis].astype(np.float32)
    summed = np.sum(last_hidden_state.astype(np.float32) * mask, axis=1)
    counts = np.maximum(np.sum(mask, axis=1), 1e-12)
    pooled = summed / counts
    norms = np.linalg.norm(pooled, axis=1, keepdims=True)
    return (pooled / np.maximum(norms, 1e-12)).astype(np.float32)


class NullEmbeddingAdapter:
    """Inert adapter used when embeddings are disabled or unavailable."""

    enabled: bool = False
    dim: int = 0
    model_id: str = "disabled"
    model_sha256: str = ""

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        return np.zeros((len(texts), 0), dtype=np.float32)


def _resolve_model_paths(model_dir: Path) -> tuple[Path, Path]:
    model_path = model_dir / "model.onnx"
    if not model_path.is_file():
        nested = model_dir / "onnx" / "model.onnx"
        if nested.is_file():
            model_path = nested
    tokenizer_path = model_dir / "tokenizer.json"
    if not model_path.is_file():
        raise FileNotFoundError(f"no model.onnx found under {model_dir}")
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"no tokenizer.json found under {model_dir}")
    return model_path, tokenizer_path


def _stream_sha256(path: Path, suffix: bytes = b"") -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    digest.update(suffix)
    return digest.hexdigest()


def _is_pad_id(value: Any) -> bool:
    """True only for genuine ints (``bool`` is an ``int`` subclass)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve_padding(tokenizer_path: Path) -> tuple[int, str]:
    """Derive a padding id/token from the tokenizer's JSON config."""
    try:
        config: dict[str, Any] = json.loads(tokenizer_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0, _DEFAULT_PAD_TOKEN
    padding = config.get("padding") or {}
    model = config.get("model") or {}
    pad_token = (
        padding.get("pad_token")
        or model.get("pad_token")
        or model.get("unk_token")
        or _DEFAULT_PAD_TOKEN
    )
    pad_id = padding.get("pad_id")
    if not _is_pad_id(pad_id):
        vocab = model.get("vocab")
        pad_id = vocab.get(pad_token) if isinstance(vocab, dict) else None
    if not _is_pad_id(pad_id) or pad_id < 0:
        pad_id = 0
    return pad_id, pad_token


class OnnxEmbeddingAdapter:
    """ONNX sentence encoder with mean pooling and L2 normalisation."""

    def __init__(self, model_dir: Path, max_length: int = 256) -> None:
        self._encode_lock = threading.Lock()
        model_dir = Path(model_dir)
        model_path, tokenizer_path = _resolve_model_paths(model_dir)

        # Imported lazily so Intel Macs (no onnxruntime wheel) can import this module.
        import onnxruntime as ort
        from tokenizers import Tokenizer

        pad_id, pad_token = _resolve_padding(tokenizer_path)
        self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self._tokenizer.enable_truncation(max_length=max_length)
        self._tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        self._session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self._input_names = {node.name for node in self._session.get_inputs()}

        self.model_id = model_dir.name
        self.model_sha256 = _stream_sha256(
            model_path,
            f":max_length={max_length}".encode(),  # UTF-8 by default
        )
        self.max_length = max_length
        self.enabled = True
        self.dim = 0
        self.dim = self._infer_dim()

    def _infer_dim(self) -> int:
        outputs = self._session.get_outputs()
        if outputs:
            shape = outputs[0].shape
            last = shape[-1] if shape else None
            if isinstance(last, int) and last > 0:
                return last
        return int(self.encode(["probe"]).shape[-1])

    def _encode_chunk(self, texts: list[str]) -> np.ndarray:
        with self._encode_lock:
            encodings = self._tokenizer.encode_batch(texts)
        input_ids = np.asarray([encoding.ids for encoding in encodings], dtype=np.int64)
        attention_mask = np.asarray(
            [encoding.attention_mask for encoding in encodings], dtype=np.int64
        )
        feeds: dict[str, np.ndarray] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if "token_type_ids" in self._input_names:
            feeds["token_type_ids"] = np.zeros_like(input_ids, dtype=np.int64)
        outputs = self._session.run(None, feeds)
        return _mean_pool_and_normalize(np.asarray(outputs[0]), attention_mask)

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        items = list(texts)
        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)
        step = max(1, int(batch_size))
        chunks = [
            self._encode_chunk(items[start : start + step]) for start in range(0, len(items), step)
        ]
        merged = chunks[0] if len(chunks) == 1 else np.concatenate(chunks, axis=0)
        return merged.astype(np.float32, copy=False)


def create_embedding_adapter(
    model_dir: Path | None, enabled: bool = True, max_length: int = 256
) -> EmbeddingAdapter:
    """Build the best available adapter, degrading to the null adapter."""
    if not enabled or model_dir is None:
        return NullEmbeddingAdapter()
    try:
        return OnnxEmbeddingAdapter(model_dir, max_length=max_length)
    except Exception as exc:  # noqa: BLE001 - onnxruntime/tokenizers raise bare Exception
        _LOGGER.warning("embedding adapter disabled for %s: %s", model_dir, exc)
        return NullEmbeddingAdapter()
