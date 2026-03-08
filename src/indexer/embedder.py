"""
Embedder: Tạo vector embeddings dùng jina-embeddings-v2-base-code.
Chạy local qua HuggingFace Transformers, tối ưu cho Apple Silicon M4 (MPS).
"""

import logging
from typing import Optional

import torch
from transformers import AutoModel, AutoTokenizer

from src.config import settings

logger = logging.getLogger(__name__)

EMBEDDING_DIM = 768  # jina-embeddings-v2-base-code output dimension


class CodeEmbedder:
    """
    Wrapper cho jina-embeddings-v2-base-code.
    Thread-safe sau khi khởi tạo.
    """

    def __init__(
        self,
        model_id: str = settings.embedding_model_id,
        device: str = settings.embedding_device,
        batch_size: int = settings.embedding_batch_size,
    ):
        self.model_id = model_id
        self.batch_size = batch_size
        self._device: Optional[torch.device] = None
        self._tokenizer = None
        self._model = None
        self._resolved_device = device

    def _load(self) -> None:
        """Lazy load model (chỉ tải khi cần lần đầu)."""
        if self._model is not None:
            return

        logger.info(f"Loading embedding model: {self.model_id}")

        # Resolve device: MPS cho M4, CUDA cho GPU, CPU fallback
        if self._resolved_device == "mps" and torch.backends.mps.is_available():
            device = torch.device("mps")
        elif self._resolved_device == "cuda" and torch.cuda.is_available():
            device = torch.device("cuda")
        else:
            device = torch.device("cpu")
            if self._resolved_device != "cpu":
                logger.warning(
                    f"Device '{self._resolved_device}' not available, falling back to CPU"
                )

        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModel.from_pretrained(
            self.model_id,
            trust_remote_code=True,  # Required for jina models
        )
        self._model.eval()
        self._model.to(self._device)
        logger.info(f"Embedding model loaded on {self._device}")

    def embed(self, texts: list[str]) -> list[list[float]]:
        """
        Tạo embeddings cho danh sách texts.

        Args:
            texts: Danh sách strings cần embed

        Returns:
            Danh sách vectors, mỗi vector có 768 dimensions
        """
        self._load()

        if not texts:
            return []

        all_embeddings = []

        # Process theo batch để tránh OOM
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            embeddings = self._embed_batch(batch)
            all_embeddings.extend(embeddings)

            if len(texts) > self.batch_size:
                logger.debug(f"Embedded batch {i // self.batch_size + 1}/{(len(texts) - 1) // self.batch_size + 1}")

        return all_embeddings

    def embed_single(self, text: str) -> list[float]:
        """Tạo embedding cho 1 text (dùng khi query)."""
        return self.embed([text])[0]

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        with torch.no_grad():
            encoded = self._tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            # Chuyển sang device
            encoded = {k: v.to(self._device) for k, v in encoded.items()}

            output = self._model(**encoded)

            # Mean pooling over token embeddings
            attention_mask = encoded["attention_mask"]
            token_embeddings = output.last_hidden_state
            embeddings = self._mean_pool(token_embeddings, attention_mask)

            # Normalize để dùng cosine similarity
            embeddings = torch.nn.functional.normalize(embeddings, p=2, dim=1)

            return embeddings.cpu().float().tolist()

    @staticmethod
    def _mean_pool(token_embeddings: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Mean pooling: average token embeddings, bỏ qua padding tokens."""
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(
            input_mask_expanded.sum(1), min=1e-9
        )


# Singleton instance (lazy loaded)
_embedder: Optional[CodeEmbedder] = None


def get_embedder() -> CodeEmbedder:
    """Lấy singleton embedder instance."""
    global _embedder
    if _embedder is None:
        _embedder = CodeEmbedder()
    return _embedder
