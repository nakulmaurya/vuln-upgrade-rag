"""CPU cross-encoder reranker implementing the core RerankerPort contract.

Model: ``cross-encoder/ms-marco-MiniLM-L-6-v2`` (fp32 ONNX export from the
Xenova Hub mirror). Pair-encodes ``(query, chunk_text)``, runs one forward
pass per pair, and applies a sigmoid to the single relevance logit so scores
land in ``[0, 1]`` — the same scale ``core.fusion.apply_abstention`` gates on
(0.35).

One-time model download (from repo root):
    python -c "from huggingface_hub import hf_hub_download; import shutil, pathlib; t=pathlib.Path('depguard/models/ms-marco-MiniLM-L-6-v2'); t.mkdir(parents=True, exist_ok=True); shutil.copyfile(hf_hub_download('Xenova/ms-marco-MiniLM-L-6-v2','onnx/model.onnx'), t/'model.onnx'); shutil.copyfile(hf_hub_download('Xenova/ms-marco-MiniLM-L-6-v2','tokenizer.json'), t/'tokenizer.json')"

Runtime deps: onnxruntime + tokenizers + numpy.
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from depguard.core.models import RerankedChunk, RetrievalChunk

DEFAULT_MODEL_DIR = (
    Path(__file__).resolve().parent.parent / "models" / "ms-marco-MiniLM-L-6-v2"
)
MAX_LENGTH = 512
DEFAULT_BATCH_SIZE = 1
DEFAULT_MAX_CONCURRENCY = 2
DEFAULT_TOP_K = 5

_ONNX_CANDIDATES = ("model.onnx", "model_optimized.onnx", "model_quantized.onnx")


class RerankerModelMissing(RuntimeError):
    """Raised when the cross-encoder ONNX files are not present."""


def _sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-values))


class OnnxReranker:
    """Batched cross-encoder scoring with bounded CPU concurrency."""

    def __init__(
        self,
        model_dir: Path = DEFAULT_MODEL_DIR,
        *,
        max_concurrency: int = DEFAULT_MAX_CONCURRENCY,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        model_dir = Path(model_dir)
        onnx_path = next(
            (model_dir / name for name in _ONNX_CANDIDATES if (model_dir / name).exists()),
            None,
        )
        tokenizer_path = model_dir / "tokenizer.json"
        if onnx_path is None or not tokenizer_path.exists():
            raise RerankerModelMissing(
                f"reranker model files not found in {model_dir}. "
                "See the module docstring for the one-time download command."
            )

        self._session = ort.InferenceSession(
            str(onnx_path), providers=["CPUExecutionProvider"]
        )
        self._input_names = {item.name for item in self._session.get_inputs()}
        self._tokenizer = self._load_tokenizer(tokenizer_path)
        self._batch_size = max(1, batch_size)
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))

    @staticmethod
    def _load_tokenizer(path: Path) -> Tokenizer:
        tokenizer = Tokenizer.from_file(str(path))
        if hasattr(tokenizer, "compile"):  # tokenizers v1 API
            from tokenizers import Padding, Truncation

            tokenizer.truncation = Truncation(max_length=MAX_LENGTH)
            tokenizer.padding = Padding(pad_id=0, pad_token="[PAD]")
            return tokenizer.compile()
        tokenizer.enable_truncation(max_length=MAX_LENGTH)
        tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        return tokenizer

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievalChunk],
        top_k: int = DEFAULT_TOP_K,
    ) -> list[RerankedChunk]:
        """Score ``(query, chunk.text)`` pairs and return the best ``top_k``."""
        if not chunks:
            return []

        async with self._semaphore:
            scores = await asyncio.to_thread(
                self._score_pairs, query, [chunk.text for chunk in chunks]
            )

        ranked = sorted(
            zip(chunks, scores), key=lambda pair: (-pair[1], pair[0].chunk_id)
        )
        return [
            RerankedChunk(chunk=chunk, score=float(score))
            for chunk, score in ranked[: max(1, top_k)]
        ]

    def _score_pairs(self, query: str, texts: list[str]) -> list[float]:
        # Sort by length before batching, then restore input order. The
        # tokenizer pads every pair in a batch to its longest member, so
        # grouping similar lengths avoids padding short chunks up to the
        # longest chunk's token count (the batch contents do not change any
        # individual pair's score; attention masks hide padding).
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        ordered_scores: list[float] = []
        for start in range(0, len(order), self._batch_size):
            batch_indices = order[start : start + self._batch_size]
            batch = [(query, texts[i]) for i in batch_indices]
            ordered_scores.extend(self._score_batch(batch))
        scores = [0.0] * len(texts)
        for index, score in zip(order, ordered_scores):
            scores[index] = score
        return scores

    def _score_batch(self, pairs: list[tuple[str, str]]) -> list[float]:
        encodings = self._tokenizer.encode_batch(pairs)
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
            feed["token_type_ids"] = np.array(
                [encoding.type_ids for encoding in encodings], dtype=np.int64
            )

        logits = np.asarray(self._session.run(None, feed)[0])
        logits = logits.reshape(len(pairs), -1)[:, 0]
        return _sigmoid(logits.astype(np.float64)).tolist()
