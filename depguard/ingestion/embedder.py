"""bge-small-en-v1.5 embedding via ONNX Runtime (CPU, 384-dim).

One-time model download (from repo root) — the Xenova repo ships ready
ONNX exports, so no optimum/torch install is needed:
    python -c "from huggingface_hub import hf_hub_download; hf_hub_download('Xenova/bge-small-en-v1.5', 'onnx/model.onnx', local_dir='depguard/models/bge-small-en-v1.5'); hf_hub_download('Xenova/bge-small-en-v1.5', 'tokenizer.json', local_dir='depguard/models/bge-small-en-v1.5')"
    move depguard\\models\\bge-small-en-v1.5\\onnx\\model.onnx depguard\\models\\bge-small-en-v1.5\\model.onnx

Runtime deps are just onnxruntime + tokenizers + numpy — no transformers.
Supports both the tokenizers v1 API (Padding/Truncation + compile()) and
the legacy API (enable_padding/enable_truncation).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "bge-small-en-v1.5"
VECTOR_DIM = 384
MAX_LENGTH = 512
BATCH_SIZE = 32
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

_ONNX_CANDIDATES = ("model.onnx", "model_optimized.onnx", "model_fp16.onnx")


class ModelNotExported(RuntimeError):
    """Raised when the ONNX model files are missing from the models directory."""


class OnnxEmbedder:
    """Batch text encoder: tokenize -> ONNX inference -> masked mean pool -> L2 normalize."""

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR) -> None:
        model_dir = Path(model_dir)
        onnx_path = next(
            (model_dir / name for name in _ONNX_CANDIDATES if (model_dir / name).exists()),
            None,
        )
        tokenizer_path = model_dir / "tokenizer.json"
        if onnx_path is None or not tokenizer_path.exists():
            raise ModelNotExported(
                f"model files not found in {model_dir}. Run the one-time export:\n"
                "  pip install 'optimum[exporters]'\n"
                "  optimum-cli export onnx --model BAAI/bge-small-en-v1.5 "
                f"{model_dir}"
            )

        self._session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self._input_names = {item.name for item in self._session.get_inputs()}
        self._tokenizer = self._load_tokenizer(tokenizer_path)

    @staticmethod
    def _load_tokenizer(path: Path) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(path))
        if hasattr(tokenizer, "compile"):  # tokenizers v1 API
            from tokenizers import Padding, Truncation

            tokenizer.truncation = Truncation(max_length=MAX_LENGTH)
            tokenizer.padding = Padding(pad_id=0, pad_token="[PAD]")
            return tokenizer.compile()
        # legacy API (tokenizers < 1.0)
        tokenizer.enable_truncation(max_length=MAX_LENGTH)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        return tokenizer

    def encode(
        self,
        texts: list[str],
        *,
        is_query: bool = False,
        batch_size: int = BATCH_SIZE,
    ) -> list[list[float]]:
        """Encode texts into unit-normalized 384-dim vectors.

        is_query=True prepends the bge retrieval instruction — use for search
        queries; documents are encoded without the prefix.
        """
        if is_query:
            texts = [QUERY_PREFIX + text for text in texts]
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            vectors.extend(self._encode_batch(texts[start : start + batch_size]))
        return vectors

    def _encode_batch(self, batch: list[str]) -> list[list[float]]:
        encodings = self._tokenizer.encode_batch(batch)
        input_ids = np.array([encoding.ids for encoding in encodings], dtype=np.int64)
        attention_mask = np.array(
            [encoding.attention_mask for encoding in encodings], dtype=np.int64
        )

        feed: dict[str, np.ndarray] = {}
        if "input_ids" in self._input_names:
            feed["input_ids"] = input_ids
        if "attention_mask" in self._input_names:
            feed["attention_mask"] = attention_mask
        if "token_type_ids" in self._input_names:
            feed["token_type_ids"] = np.zeros_like(input_ids)

        hidden = self._session.run(None, feed)[0]  # (batch, seq, dim)
        mask = attention_mask[..., None].astype(hidden.dtype)
        summed = (hidden * mask).sum(axis=1)
        counts = np.clip(mask.sum(axis=1), 1e-9, None)
        pooled = summed / counts
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        normalized = pooled / np.clip(norms, 1e-12, None)
        return normalized.astype(np.float32).tolist()
