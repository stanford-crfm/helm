from unittest.mock import Mock

from helm.clients.vllm_client import VLLMClient
from helm.common.cache import BlackHoleCacheConfig
from helm.common.request import Request
from helm.tokenizers.tokenizer import Tokenizer


def test_vllm_legacy_client_initialization() -> None:
    tokenizer = Mock(spec=Tokenizer)
    client = VLLMClient(
        tokenizer=tokenizer,
        tokenizer_name="test-tokenizer",
        cache_config=BlackHoleCacheConfig(),
        base_url="http://localhost:8000/v1",
        vllm_model_name="local-model",
        max_retries=0,
    )
    try:
        assert client.tokenizer is tokenizer
        assert client.tokenizer_name == "test-tokenizer"
        assert str(client.client.base_url).rstrip("/") == "http://localhost:8000/v1"
        assert client.client.max_retries == 0
        request = Request(model="local/test", prompt="hello", temperature=0, top_k_per_token=3)
        raw = client._to_raw_completion_request(request)
        assert raw["model"] == "local-model"
        assert raw["best_of"] == 1
    finally:
        client.client.close()
