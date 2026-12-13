
import pytest

from app.agents.models import (
    AgentDefinition,
    AgentInstance,
    AgentModel,
    AgentRole,
    AgentRunRequest,
    AgentRunStatus,
    AgentStatus,
    AgentRuntimeConfig,
    RuntimeType,
)
from app.agents.registry import (
    AgentAlreadyExistsError,
    AgentNotFoundError,
    AgentRegistry,
)
from app.agents.lifecycle import (
    AgentLifecycle,
)
from app.agents import lifecycle as lifecycle_module


def create_local_agent(registry):
    definition = registry.register_definition(
        AgentDefinition(
            name="Test Research Agent",
            description="Agent used for automated tests.",
            role=AgentRole.ARGUMENT,
            capabilities=["reasoning", "text_generation"],
        )
    )

    instance = registry.register_instance(
        AgentInstance(
            definition_id=definition.id,
            name="Test Qwen Instance",
            runtime=AgentRuntimeConfig(
                runtime_type=RuntimeType.LOCAL_OLLAMA,
                model=AgentModel(
                    model_name="qwen3.5:4b",
                    temperature=0.2,
                ),
            ),
        )
    )

    return definition, instance


def successful_response():
    return {
        "model": "qwen3.5:4b",
        "message": {
            "role": "assistant",
            "content": "This is a successful test response.",
        },
        "done": True,
        "total_duration": 1000000,
        "load_duration": 100000,
        "prompt_eval_count": 20,
        "eval_count": 12,
    }


class FakeOllamaRuntime:
    def __init__(self, config):
        self.config = config

    def get_model(self):
        return {
            "name": "qwen3.5:4b",
            "digest": "test-model-digest",
        }

    def chat(self, messages, think=None):
        assert think is False
        return successful_response()


def test_agent_definition_registration():
    registry = AgentRegistry()

    definition = AgentDefinition(
        name="Research Agent",
        description="Test definition",
        role=AgentRole.ARGUMENT,
    )

    registered = registry.register_definition(definition)

    assert registered.id == definition.id
    assert registered.name == "Research Agent"

    retrieved = registry.get_definition(definition.id)

    assert retrieved.id == definition.id


def test_duplicate_definition_is_rejected():
    registry = AgentRegistry()

    definition = AgentDefinition(
        name="Research Agent",
        role=AgentRole.ARGUMENT,
    )

    registry.register_definition(definition)

    with pytest.raises(AgentAlreadyExistsError):
        registry.register_definition(definition)


def test_missing_definition_raises_error():
    registry = AgentRegistry()

    with pytest.raises(AgentNotFoundError):
        registry.get_definition("missing-definition")


def test_instance_requires_registered_definition():
    registry = AgentRegistry()

    instance = AgentInstance(
        definition_id="missing-definition",
        name="Unregistered Instance",
        runtime=AgentRuntimeConfig(
            runtime_type=RuntimeType.LOCAL_OLLAMA,
            model=AgentModel(model_name="qwen3.5:4b"),
        ),
    )

    with pytest.raises(AgentNotFoundError):
        registry.register_instance(instance)


def test_local_ollama_requires_model():
    with pytest.raises(ValueError):
        AgentRuntimeConfig(
            runtime_type=RuntimeType.LOCAL_OLLAMA,
        )


def test_managed_remote_requires_service_id():
    with pytest.raises(ValueError):
        AgentRuntimeConfig(
            runtime_type=RuntimeType.MANAGED_REMOTE,
        )


def test_lifecycle_success(monkeypatch):
    registry = AgentRegistry()
    _, instance = create_local_agent(registry)

    lifecycle = AgentLifecycle(registry)

    monkeypatch.setattr(
        lifecycle_module,
        "OllamaRuntime",
        FakeOllamaRuntime,
    )

    run = lifecycle.execute(
        AgentRunRequest(
            agent_id=instance.id,
            task="Explain what an Agent does.",
        )
    )

    assert run.status == AgentRunStatus.COMPLETED
    assert run.error is None
    assert run.result["content"] == (
        "This is a successful test response."
    )
    assert "thinking" not in run.result

    assert run.provenance["model"] == "qwen3.5:4b"
    assert run.provenance["model_digest"] == "test-model-digest"

    updated_instance = registry.get_instance(instance.id)

    assert updated_instance.status == AgentStatus.READY


def test_lifecycle_rejects_empty_model_response(monkeypatch):
    registry = AgentRegistry()
    _, instance = create_local_agent(registry)

    lifecycle = AgentLifecycle(registry)

    class EmptyResponseRuntime(FakeOllamaRuntime):
        def chat(self, messages, think=None):
            return {
                **successful_response(),
                "message": {
                    "role": "assistant",
                    "content": "",
                },
            }

    monkeypatch.setattr(
        lifecycle_module,
        "OllamaRuntime",
        EmptyResponseRuntime,
    )

    run = lifecycle.execute(
        AgentRunRequest(
            agent_id=instance.id,
            task="Return a test response.",
        )
    )

    assert run.status == AgentRunStatus.FAILED
    assert run.result is None
    assert "empty response content" in run.error.lower()

    updated_instance = registry.get_instance(instance.id)

    assert updated_instance.status == AgentStatus.READY


def test_lifecycle_handles_runtime_exception(monkeypatch):
    registry = AgentRegistry()
    _, instance = create_local_agent(registry)

    lifecycle = AgentLifecycle(registry)

    class FailingRuntime(FakeOllamaRuntime):
        def chat(self, messages, think=None):
            raise RuntimeError("Simulated inference failure")

    monkeypatch.setattr(
        lifecycle_module,
        "OllamaRuntime",
        FailingRuntime,
    )

    run = lifecycle.execute(
        AgentRunRequest(
            agent_id=instance.id,
            task="Trigger a simulated failure.",
        )
    )

    assert run.status == AgentRunStatus.FAILED
    assert "Simulated inference failure" in run.error

    updated_instance = registry.get_instance(instance.id)

    assert updated_instance.status == AgentStatus.READY


def test_disabled_agent_cannot_execute(monkeypatch):
    registry = AgentRegistry()
    _, instance = create_local_agent(registry)

    registry.update_instance(
        instance.id,
        enabled=False,
        status=AgentStatus.DISABLED,
    )

    lifecycle = AgentLifecycle(registry)

    monkeypatch.setattr(
        lifecycle_module,
        "OllamaRuntime",
        FakeOllamaRuntime,
    )

    run = lifecycle.execute(
        AgentRunRequest(
            agent_id=instance.id,
            task="This task must not execute.",
        )
    )

    assert run.status == AgentRunStatus.FAILED
    assert "disabled" in run.error.lower()
    assert run.result is None


def test_unsupported_runtime_cannot_execute():
    registry = AgentRegistry()

    definition = registry.register_definition(
        AgentDefinition(
            name="External Agent",
            role=AgentRole.RESEARCH if hasattr(AgentRole, "RESEARCH") else AgentRole.ARGUMENT,
        )
    )

    instance = registry.register_instance(
        AgentInstance(
            definition_id=definition.id,
            name="External Instance",
            runtime=AgentRuntimeConfig(
                runtime_type=RuntimeType.EXTERNAL,
            ),
        )
    )

    lifecycle = AgentLifecycle(registry)

    run = lifecycle.execute(
        AgentRunRequest(
            agent_id=instance.id,
            task="This runtime is not implemented.",
        )
    )

    assert run.status == AgentRunStatus.FAILED
    assert "not implemented" in run.error.lower()


def test_lifecycle_run_history():
    registry = AgentRegistry()
    _, instance = create_local_agent(registry)

    lifecycle = AgentLifecycle(registry)

    run = lifecycle._create_failed_run(
        lifecycle._save_run(
            __import__(
                "app.agents.models",
                fromlist=["AgentRun"],
            ).AgentRun(
                agent_id=instance.id,
                definition_id=instance.definition_id,
                task="Test history",
            )
        ),
        "Test failure",
    )

    retrieved = lifecycle.get_run(run.id)

    assert retrieved.id == run.id
    assert retrieved.status == AgentRunStatus.FAILED

    history = lifecycle.list_runs(agent_id=instance.id)

    assert len(history) == 1
    assert history[0].id == run.id
