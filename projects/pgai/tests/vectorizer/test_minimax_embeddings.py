import json

import httpx
import pytest

from pgai.vectorizer.embedders.minimax import (
    MINIMAX_DEFAULT_BASE_URL,
    MiniMax,
)
from pgai.vectorizer.embeddings import batch_indices


@pytest.fixture
def minimax_embedder() -> MiniMax:
    """Create a MiniMax embedder instance for testing."""
    embedder = MiniMax(
        implementation="minimax",
        model="embo-01",
        dimensions=1536,
        input_type="db",
        api_key_name="MINIMAX_API_KEY",
    )
    embedder.set_api_key({"MINIMAX_API_KEY": "test-api-key"})
    return embedder


def test_minimax_max_chunks_per_batch(minimax_embedder: MiniMax):
    """Test that max chunks per batch is set correctly."""
    assert minimax_embedder._max_chunks_per_batch() == 128


def test_minimax_max_tokens_per_batch(minimax_embedder: MiniMax):
    """Test that max tokens per batch returns None (no token-based batching)."""
    assert minimax_embedder._max_tokens_per_batch() is None


def test_minimax_implementation_literal(minimax_embedder: MiniMax):
    """Test that the implementation literal is set correctly."""
    assert minimax_embedder.implementation == "minimax"


def test_minimax_default_base_url():
    """Test the default base URL constant."""
    assert MINIMAX_DEFAULT_BASE_URL == "https://api.minimax.io/v1"


def test_minimax_custom_base_url():
    """Test that custom base URL is respected."""
    embedder = MiniMax(
        implementation="minimax",
        model="embo-01",
        base_url="https://custom.api.example.com/v1",
    )
    assert embedder.base_url == "https://custom.api.example.com/v1"


def test_minimax_input_type_default():
    """Test that input_type defaults to 'db'."""
    embedder = MiniMax(
        implementation="minimax",
        model="embo-01",
    )
    assert embedder.input_type == "db"


def test_minimax_input_type_query():
    """Test that input_type can be set to 'query'."""
    embedder = MiniMax(
        implementation="minimax",
        model="embo-01",
        input_type="query",
    )
    assert embedder.input_type == "query"


def test_minimax_batching_with_zero_token_counts():
    """Test that batching works with zero-length token counts (no token limit)."""
    # With max_chunks_per_batch=128 and no token limit, all 10 docs fit in one batch
    chunk_lengths = [0] * 10
    batches = batch_indices(chunk_lengths, max_chunks_per_batch=128, max_tokens_per_batch=None)
    assert batches == [(0, 10)]


def test_minimax_batching_exceeds_chunk_limit():
    """Test that batching splits when chunk limit is exceeded."""
    chunk_lengths = [0] * 200
    batches = batch_indices(chunk_lengths, max_chunks_per_batch=128, max_tokens_per_batch=None)
    assert len(batches) == 2
    assert batches[0] == (0, 128)
    assert batches[1] == (128, 200)


@pytest.mark.asyncio
async def test_minimax_call_embed_api_success(minimax_embedder: MiniMax):
    """Test successful API call with mocked response."""

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "embo-01"
        assert body["type"] == "db"
        assert "texts" in body

        num_texts = len(body["texts"])
        vectors = [[0.1] * 1536 for _ in range(num_texts)]
        return httpx.Response(
            200,
            json={
                "vectors": vectors,
                "total_tokens": num_texts * 10,
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    transport = httpx.MockTransport(mock_handler)

    # Monkey-patch httpx.AsyncClient to use our mock transport
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        original_init(self, *args, **kwargs)

    httpx.AsyncClient.__init__ = patched_init  # type: ignore
    try:
        response = await minimax_embedder.call_embed_api(["hello", "world"])
        assert len(response.embeddings) == 2
        assert len(response.embeddings[0]) == 1536
        assert response.usage.total_tokens == 20
    finally:
        httpx.AsyncClient.__init__ = original_init  # type: ignore


@pytest.mark.asyncio
async def test_minimax_call_embed_api_error(minimax_embedder: MiniMax):
    """Test API error handling."""

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "vectors": [],
                "total_tokens": 0,
                "base_resp": {
                    "status_code": 1004,
                    "status_msg": "invalid api key",
                },
            },
        )

    transport = httpx.MockTransport(mock_handler)
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        original_init(self, *args, **kwargs)

    httpx.AsyncClient.__init__ = patched_init  # type: ignore
    try:
        with pytest.raises(ValueError, match="MiniMax API error"):
            await minimax_embedder.call_embed_api(["hello"])
    finally:
        httpx.AsyncClient.__init__ = original_init  # type: ignore


@pytest.mark.asyncio
async def test_minimax_call_embed_api_http_error(minimax_embedder: MiniMax):
    """Test HTTP error handling."""

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "unauthorized"})

    transport = httpx.MockTransport(mock_handler)
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        original_init(self, *args, **kwargs)

    httpx.AsyncClient.__init__ = patched_init  # type: ignore
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await minimax_embedder.call_embed_api(["hello"])
    finally:
        httpx.AsyncClient.__init__ = original_init  # type: ignore


@pytest.mark.asyncio
async def test_minimax_call_embed_api_auth_header(minimax_embedder: MiniMax):
    """Test that the authorization header is set correctly."""

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer test-api-key"
        assert request.headers["Content-Type"] == "application/json"
        return httpx.Response(
            200,
            json={
                "vectors": [[0.1] * 1536],
                "total_tokens": 5,
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    transport = httpx.MockTransport(mock_handler)
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        original_init(self, *args, **kwargs)

    httpx.AsyncClient.__init__ = patched_init  # type: ignore
    try:
        await minimax_embedder.call_embed_api(["test"])
    finally:
        httpx.AsyncClient.__init__ = original_init  # type: ignore


@pytest.mark.asyncio
async def test_minimax_call_embed_api_no_input_type():
    """Test API call without input_type."""
    embedder = MiniMax(
        implementation="minimax",
        model="embo-01",
        input_type=None,
        api_key_name="MINIMAX_API_KEY",
    )
    embedder.set_api_key({"MINIMAX_API_KEY": "test-api-key"})

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert "type" not in body
        return httpx.Response(
            200,
            json={
                "vectors": [[0.1] * 1536],
                "total_tokens": 5,
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    transport = httpx.MockTransport(mock_handler)
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        original_init(self, *args, **kwargs)

    httpx.AsyncClient.__init__ = patched_init  # type: ignore
    try:
        response = await embedder.call_embed_api(["test"])
        assert len(response.embeddings) == 1
    finally:
        httpx.AsyncClient.__init__ = original_init  # type: ignore


@pytest.mark.asyncio
async def test_minimax_embed_produces_vectors(minimax_embedder: MiniMax):
    """Test the full embed() flow with mocked API."""

    async def mock_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        num_texts = len(body["texts"])
        vectors = [[float(i) * 0.01] * 1536 for i in range(num_texts)]
        return httpx.Response(
            200,
            json={
                "vectors": vectors,
                "total_tokens": num_texts * 10,
                "base_resp": {"status_code": 0, "status_msg": "success"},
            },
        )

    transport = httpx.MockTransport(mock_handler)
    original_init = httpx.AsyncClient.__init__

    def patched_init(self, *args, **kwargs):
        kwargs["transport"] = transport
        original_init(self, *args, **kwargs)

    httpx.AsyncClient.__init__ = patched_init  # type: ignore
    try:
        documents = ["doc1", "doc2", "doc3"]
        all_embeddings = []
        async for batch in minimax_embedder.embed(documents):
            all_embeddings.extend(batch)
        assert len(all_embeddings) == 3
        assert len(all_embeddings[0]) == 1536
    finally:
        httpx.AsyncClient.__init__ = original_init  # type: ignore
