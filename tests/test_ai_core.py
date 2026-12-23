from importlib.util import find_spec

import pytest

if find_spec("ai_core") is None:
    pytest.skip("AI-core migration package is not present in this checkout", allow_module_level=True)

from ai_core.model_gateway import ModelGateway, ProviderError
from ai_core.prompt_registry import PromptNotFoundError, PromptRegistry
from ai_core.schemas import ModelRequest, ModelResult


def test_prompt_registry_renders_a_versioned_prompt():
    registry = PromptRegistry()
    registry.register(
        name="nutrition.analysis",
        version="v1",
        template="分析用户 {user_name} 的饮食：{meal}",
    )

    rendered = registry.render(
        "nutrition.analysis",
        "v1",
        user_name="小林",
        meal="鸡胸肉和米饭",
    )

    assert rendered == "分析用户 小林 的饮食：鸡胸肉和米饭"


def test_prompt_registry_reports_missing_prompt_explicitly():
    registry = PromptRegistry()

    with pytest.raises(PromptNotFoundError):
        registry.render("nutrition.analysis", "v1", meal="米饭")


def test_model_gateway_retries_provider_and_returns_auditable_result():
    attempts = 0

    def provider(request: ModelRequest) -> dict:
        nonlocal attempts
        attempts += 1
        if attempts < 2:
            raise ProviderError("temporary provider failure")
        return {"answer": "建议训练后补充蛋白质"}

    gateway = ModelGateway(
        providers={"test": provider},
        max_retries=1,
    )

    result = gateway.complete(
        ModelRequest(
            task="nutrition.analysis",
            prompt="分析训练后的饮食",
            model="test-model",
            prompt_version="nutrition.v1",
        ),
        provider_name="test",
    )

    assert isinstance(result, ModelResult)
    assert result.output == {"answer": "建议训练后补充蛋白质"}
    assert result.attempts == 2
    assert result.fallback_used is False
    assert result.provider == "test"


def test_model_gateway_uses_local_fallback_after_provider_failure():
    def provider(request: ModelRequest) -> dict:
        raise ProviderError("provider unavailable")

    def fallback(request: ModelRequest, error: Exception) -> dict:
        return {"answer": "请先补充足够饮水，并根据实际情况安排训练"}

    gateway = ModelGateway(
        providers={"test": provider},
        fallback=fallback,
        max_retries=1,
    )

    result = gateway.complete(
        ModelRequest(
            task="recovery.recommendation",
            prompt="生成恢复建议",
            model="test-model",
            prompt_version="recovery.v1",
        ),
        provider_name="test",
    )

    assert result.output["answer"].startswith("请先补充")
    assert result.fallback_used is True
    assert result.attempts == 2
    assert result.error_code == "PROVIDER_UNAVAILABLE"
