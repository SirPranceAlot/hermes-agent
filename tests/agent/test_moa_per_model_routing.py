"""MoA slots honor model-specific OpenRouter routing without changing other aux tasks."""

import pytest

from agent.auxiliary_client import _build_call_kwargs


@pytest.fixture
def routing_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.yaml").write_text(
        """
provider_routing:
  only: [flat-main-only]
  models:
    vendor/acting-model:
      only: [deepinfra, venice, wafer]
      order: [deepinfra, venice, wafer]
      require_parameters: true
      data_collection: deny
    vendor/advisor-model:
      only: [deepinfra, wafer, relace, doubleword]
      order: [deepinfra, wafer, relace]
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    return home


@pytest.mark.parametrize("task,model,expected", [
    ("moa_aggregator", "vendor/acting-model", {
        "only": ["deepinfra", "venice", "wafer"],
        "order": ["deepinfra", "venice", "wafer"],
        "require_parameters": True,
        "data_collection": "deny",
    }),
    ("moa_reference", "vendor/advisor-model", {
        "only": ["deepinfra", "wafer", "relace", "doubleword"],
        "order": ["deepinfra", "wafer", "relace"],
    }),
])
def test_moa_openrouter_request_uses_slot_model_routing(routing_home, task, model, expected):
    kwargs = _build_call_kwargs(
        "openrouter", model, [{"role": "user", "content": "hello"}],
        base_url="https://openrouter.ai/api/v1", task=task,
    )
    assert kwargs["extra_body"]["provider"] == expected


def test_moa_routing_does_not_leak_to_unmatched_models_or_other_destinations(routing_home):
    for task, provider, model, url in [
        ("moa_reference", "openrouter", "vendor/unmatched", "https://openrouter.ai/api/v1"),
        ("compression", "openrouter", "vendor/acting-model", "https://openrouter.ai/api/v1"),
        ("moa_aggregator", "custom", "vendor/acting-model", "https://example.com/v1"),
    ]:
        kwargs = _build_call_kwargs(provider, model, [{"role": "user", "content": "hello"}], base_url=url, task=task)
        assert "provider" not in kwargs.get("extra_body", {})


def test_moa_explicit_provider_override_wins(routing_home):
    explicit = {"only": ["user-choice"]}
    kwargs = _build_call_kwargs(
        "openrouter", "vendor/acting-model", [{"role": "user", "content": "hello"}],
        base_url="https://openrouter.ai/api/v1", task="moa_aggregator",
        extra_body={"provider": explicit},
    )
    assert kwargs["extra_body"]["provider"] == explicit


def test_moa_facade_sends_each_slots_routing_to_openrouter(routing_home, monkeypatch):
    from types import SimpleNamespace

    from agent import auxiliary_client, moa_loop

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    config_path = routing_home / "config.yaml"
    config_path.write_text(config_path.read_text(encoding="utf-8") + """
moa:
  presets:
    routing-test:
      enabled: true
      reference_models:
        - provider: openrouter
          model: vendor/advisor-model
      aggregator:
        provider: openrouter
        model: vendor/acting-model
""", encoding="utf-8")
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content="response", tool_calls=[])
        return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")], usage=None, model=kwargs["model"])

    client = SimpleNamespace(base_url="https://openrouter.ai/api/v1", chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(auxiliary_client, "_create_openai_client", lambda **kwargs: client)
    monkeypatch.setattr(moa_loop, "_reference_context_length", lambda *args, **kwargs: None)
    facade = moa_loop.MoAChatCompletions("routing-test")
    facade.create(messages=[{"role": "user", "content": "hello"}])
    by_model = {call["model"]: call["extra_body"]["provider"] for call in calls}
    assert by_model["vendor/acting-model"]["only"] == ["deepinfra", "venice", "wafer"]
    assert by_model["vendor/advisor-model"]["only"] == ["deepinfra", "wafer", "relace", "doubleword"]
