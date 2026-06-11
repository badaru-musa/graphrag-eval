# src/graphrag_eval/utils/embed_client.py
"""
Drop-in replacement for SentenceTransformer.encode() that routes embedding
to either:
  (a) the host-side MPS server  — when EMBEDDING_SERVICE_URL is set
  (b) a local SentenceTransformer — using the best available device
      (MPS > CUDA > CPU) when the variable is unset

Every callsite in the codebase replaces:
    from sentence_transformers import SentenceTransformer
    encoder = SentenceTransformer(model_name)
with:
    from ..utils.embed_client import EmbedClient
    encoder = EmbedClient(model_name)

The .encode() signature is intentionally identical to SentenceTransformer so
no other code in the caller has to change.
"""
from __future__ import annotations

import os
import numpy as np

__all__ = ["EmbedClient"]


class EmbedClient:
    """Routes SentenceTransformer.encode() to the host MPS service or a local model."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        service_url: str | None = None,
    ) -> None:
        self.model_name = model_name
        url = (service_url or os.environ.get("EMBEDDING_SERVICE_URL", "")).strip()
        self._url: str | None = url.rstrip("/") if url else None
        self._local = None

        if self._url:
            # Fail loudly at construction time, not mid-pipeline.
            self._check_health()
        else:
            self._local = self._load_local(model_name)

    # ------------------------------------------------------------------ #
    # Initialisation helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_local(model_name: str):
        """Load SentenceTransformer on the best device available locally."""
        import torch
        from sentence_transformers import SentenceTransformer
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            device = "mps"
        elif torch.cuda.is_available():
            device = "cuda"
        else:
            device = "cpu"
        return SentenceTransformer(model_name, device=device)

    def _check_health(self) -> None:
        """Verify the embedding server is reachable before the first encode call."""
        import httpx
        try:
            r = httpx.get(f"{self._url}/health", timeout=5.0)
            r.raise_for_status()
            health = r.json()
            if health.get("model") != self.model_name:
                raise RuntimeError(
                    f"embedding server model is {health.get('model')!r}, "
                    f"but {self.model_name!r} was requested"
                )
            required_device = os.environ.get("EMBEDDING_REQUIRE_DEVICE", "").strip()
            if required_device and health.get("device") != required_device:
                raise RuntimeError(
                    f"embedding server device is {health.get('device')!r}, "
                    f"but {required_device!r} is required"
                )
            self._health = health
        except Exception as exc:
            raise RuntimeError(
                f"Embedding service at {self._url!r} is not reachable.\n"
                f"  Start it with:  bash scripts/start_embedding_server.sh\n"
                f"  Then re-run the phase command.\n"
                f"  Underlying error: {exc}"
            ) from exc

    def health(self) -> dict:
        """Return metadata from the verified embedding backend."""
        if self._url is None:
            return {"model": self.model_name, "device": "local"}
        return dict(self._health)

    # ------------------------------------------------------------------ #
    # Public API — mirrors SentenceTransformer.encode() exactly
    # ------------------------------------------------------------------ #
    def encode(
        self,
        sentences: list[str] | str,
        *,
        normalize_embeddings: bool = False,
        batch_size: int = 64,
        convert_to_numpy: bool = True,    # accepted for API compat; always returns ndarray
        show_progress_bar: bool = False,
        **_kwargs,                         # absorb any other SentenceTransformer kwargs
    ) -> np.ndarray:
        if isinstance(sentences, str):
            sentences = [sentences]
        if not sentences:
            return np.empty((0, 384), dtype=np.float32)

        if self._local is not None:
            return self._local.encode(
                sentences,
                normalize_embeddings=normalize_embeddings,
                batch_size=batch_size,
                convert_to_numpy=True,
                show_progress_bar=show_progress_bar,
            )
        return self._remote_encode(sentences, normalize_embeddings, batch_size, show_progress_bar)

    # ------------------------------------------------------------------ #
    # Remote path — calls the host MPS server via httpx
    # ------------------------------------------------------------------ #
    def _remote_encode(
        self,
        texts: list[str],
        normalize: bool,
        batch_size: int,
        show_progress: bool,
    ) -> np.ndarray:
        import httpx

        # Split into batches so we never send a single huge JSON body.
        batches = [texts[i:i + batch_size] for i in range(0, len(texts), batch_size)]
        all_embs: list[list[float]] = []

        _iter: object = batches
        if show_progress:
            try:
                from tqdm import tqdm
                _iter = tqdm(batches, desc="embedding (MPS)", unit="batch")
            except ImportError:
                pass

        for batch in _iter:
            resp = httpx.post(
                f"{self._url}/embed",
                json={
                    "model": self.model_name,
                    "texts": batch,
                    "normalize": normalize,
                    "batch_size": batch_size,
                },
                timeout=300.0,   # first-batch latency on large corpora can be high
            )
            resp.raise_for_status()
            all_embs.extend(resp.json()["embeddings"])

        return np.array(all_embs, dtype=np.float32)
