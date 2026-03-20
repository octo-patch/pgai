from collections.abc import AsyncGenerator
from typing import Literal

import httpx
from pydantic import BaseModel
from typing_extensions import override

from ..embeddings import (
    ApiKeyMixin,
    Embedder,
    EmbeddingResponse,
    EmbeddingVector,
    Usage,
    logger,
)

# MiniMax embo-01 produces 1536-dimensional vectors
MINIMAX_EMBO_01_DIMENSIONS = 1536
MINIMAX_DEFAULT_BASE_URL = "https://api.minimax.io/v1"


class MiniMax(ApiKeyMixin, BaseModel, Embedder):
    """
    Embedder that uses MiniMax's API to embed documents into vector
    representations.

    Attributes:
        implementation (Literal["minimax"]): The literal identifier for this
            implementation.
        model (str): The name of the MiniMax model used for embeddings.
        dimensions (int | None): Output dimensions for the embeddings.
        input_type ("db" | "query" | None): Set the input type of the
            items to be embedded. Use "db" for storage and "query" for
            search queries.
        base_url (str | None): Custom base URL for the MiniMax API.
    """

    implementation: Literal["minimax"]
    model: str
    dimensions: int | None = None
    input_type: Literal["db"] | Literal["query"] | None = "db"
    base_url: str | None = None

    @override
    def _max_chunks_per_batch(self) -> int:
        # MiniMax embedding API supports batch requests but has strict rate
        # limits. Use a conservative batch size.
        return 128

    @override
    async def embed(
        self, documents: list[str]
    ) -> AsyncGenerator[list[EmbeddingVector], None]:
        """
        Embeds a list of documents into vectors using the MiniMax
        embeddings API.

        Args:
            documents (list[str]): A list of documents to be embedded.

        Returns:
            AsyncGenerator[list[EmbeddingVector], None]: The embeddings for
            each document.
        """
        await logger.adebug(f"Chunks produced: {len(documents)}")
        # MiniMax does not provide a public tokenizer, so we use zero-length
        # token counts and rely on max_chunks_per_batch for batching.
        chunk_lengths = [0 for _ in documents]
        async for embeddings in self.batch_chunks_and_embed(documents, chunk_lengths):
            yield embeddings

    @override
    async def call_embed_api(self, documents: list[str]) -> EmbeddingResponse:
        url = f"{self.base_url or MINIMAX_DEFAULT_BASE_URL}/embeddings"

        # MiniMax uses a non-standard request format with "texts" instead of
        # "input" and a "type" field for db/query distinction.
        payload: dict = {
            "model": self.model,
            "texts": documents,
        }
        if self.input_type is not None:
            payload["type"] = self.input_type

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        async with httpx.AsyncClient() as client:
            response = await client.post(
                url, json=payload, headers=headers, timeout=60.0
            )
            response.raise_for_status()
            data = response.json()

        # Check for API-level errors
        base_resp = data.get("base_resp", {})
        if base_resp.get("status_code", 0) != 0:
            raise ValueError(
                f"MiniMax API error: {base_resp.get('status_msg', 'unknown error')}"
            )

        vectors = data.get("vectors", [])
        total_tokens = data.get("total_tokens", 0)
        usage = Usage(prompt_tokens=total_tokens, total_tokens=total_tokens)
        return EmbeddingResponse(embeddings=vectors, usage=usage)
