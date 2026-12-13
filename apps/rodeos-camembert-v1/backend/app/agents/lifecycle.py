
import json
from threading import RLock
from datetime import datetime, timezone
from typing import Any

from .models import (
    AgentRun,
    AgentRunRequest,
    AgentRunStatus,
    AgentStatus,
    RuntimeType,
)
from .registry import (
    AgentRegistry,
    AgentNotFoundError,
    agent_registry,
)
from .ollama_runtime import OllamaRuntime


class AgentExecutionError(Exception):
    """Base exception for Agent execution errors."""


class AgentDisabledError(AgentExecutionError):
    """Raised when attempting to execute a disabled Agent."""


class AgentBusyError(AgentExecutionError):
    """Raised when an Agent is already executing a task."""


class UnsupportedRuntimeError(AgentExecutionError):
    """Raised when the requested runtime is not implemented."""


class AgentLifecycle:
    """
    Manages Agent execution and lifecycle.

    Current implementation:
    - Local Ollama runtime
    - Explicitly disabled model thinking output
    - Agent execution state
    - Run history
    - Result validation
    - Result and provenance tracking

    External and managed remote runtimes are reserved for future support.
    """

    def __init__(
        self,
        registry: AgentRegistry | None = None,
    ) -> None:
        self.registry = registry or agent_registry
        self._runs: dict[str, AgentRun] = {}
        self._lock = RLock()

    def _save_run(self, run: AgentRun) -> AgentRun:
        with self._lock:
            self._runs[run.id] = run.model_copy(deep=True)

        return run.model_copy(deep=True)

    def get_run(self, run_id: str) -> AgentRun:
        with self._lock:
            run = self._runs.get(run_id)

            if run is None:
                raise AgentExecutionError(
                    f"Agent run not found: {run_id}"
                )

            return run.model_copy(deep=True)

    def list_runs(
        self,
        agent_id: str | None = None,
    ) -> list[AgentRun]:
        with self._lock:
            runs = list(self._runs.values())

            if agent_id is not None:
                runs = [
                    run for run in runs
                    if run.agent_id == agent_id
                ]

            return [
                run.model_copy(deep=True)
                for run in sorted(
                    runs,
                    key=lambda item: item.created_at,
                    reverse=True,
                )
            ]

    def _build_messages(
        self,
        definition: Any,
        request: AgentRunRequest,
    ) -> list[dict[str, str]]:
        system_prompt = (
            f"You are {definition.name}, an Agent operating within RodeOS.\n"
            f"Role: {definition.role.value}\n"
            f"Description: {definition.description}\n"
            f"Capabilities: {', '.join(definition.capabilities)}\n"
            "Perform the requested task carefully. "
            "Provide a clear, direct answer in the message content. "
            "Do not output internal reasoning or private thinking. "
            "Do not claim to have executed external actions or tools "
            "unless they were actually provided and executed."
        )

        user_content = request.task

        if request.context:
            context_json = json.dumps(
                request.context,
                ensure_ascii=False,
                indent=2,
                default=str,
            )

            user_content = (
                "Context data:\n"
                f"{context_json}\n\n"
                "Task:\n"
                f"{request.task}"
            )

        return [
            {
                "role": "system",
                "content": system_prompt,
            },
            {
                "role": "user",
                "content": user_content,
            },
        ]

    def _create_failed_run(
        self,
        run: AgentRun,
        error: str,
    ) -> AgentRun:
        run.status = AgentRunStatus.FAILED
        run.error = error
        run.completed_at = datetime.now(timezone.utc)

        return self._save_run(run)

    def execute(
        self,
        request: AgentRunRequest,
    ) -> AgentRun:
        """
        Execute a task using a registered Agent instance.

        The current implementation supports local Ollama only.
        """

        instance = self.registry.get_instance(request.agent_id)
        definition = self.registry.get_definition(
            instance.definition_id
        )

        run = AgentRun(
            agent_id=instance.id,
            definition_id=definition.id,
            task=request.task,
            requested_by=request.requested_by,
            metadata=request.metadata,
        )

        self._save_run(run)

        with self._lock:
            current_instance = self.registry.get_instance(
                instance.id
            )

            if not current_instance.enabled:
                return self._create_failed_run(
                    run,
                    "Agent is disabled.",
                )

            if current_instance.status in {
                AgentStatus.DISABLED,
                AgentStatus.BUSY,
                AgentStatus.ERROR,
            }:
                return self._create_failed_run(
                    run,
                    (
                        "Agent cannot execute while status is "
                        f"'{current_instance.status.value}'."
                    ),
                )

            if (
                current_instance.runtime.runtime_type
                != RuntimeType.LOCAL_OLLAMA
            ):
                return self._create_failed_run(
                    run,
                    (
                        "Runtime is not implemented yet: "
                        f"{current_instance.runtime.runtime_type.value}"
                    ),
                )

            self.registry.update_instance(
                instance.id,
                status=AgentStatus.BUSY,
            )

        run.status = AgentRunStatus.RUNNING
        run.started_at = datetime.now(timezone.utc)
        self._save_run(run)

        model_info = None
        response = None

        runtime_config = instance.runtime
        model_config = runtime_config.model

        run.provenance = {
            "agent_id": instance.id,
            "definition_id": definition.id,
            "definition_version": definition.version,
            "runtime_type": runtime_config.runtime_type.value,
            "provider": (
                model_config.provider
                if model_config is not None
                else None
            ),
            "model": (
                model_config.model_name
                if model_config is not None
                else None
            ),
            "ollama_base_url": runtime_config.base_url,
            "started_at": run.started_at.isoformat(),
        }

        try:
            runtime = OllamaRuntime(runtime_config)

            model_info = runtime.get_model()

            messages = self._build_messages(
                definition,
                request,
            )

            response = runtime.chat(
                messages,
                think=False,
            )

            message = response.get("message")

            if not isinstance(message, dict):
                raise AgentExecutionError(
                    "Runtime returned an invalid message object."
                )

            content = message.get("content")

            if not isinstance(content, str) or not content.strip():
                raise AgentExecutionError(
                    "Model returned empty response content. "
                    "The run cannot be marked as completed."
                )

            if response.get("done") is not True:
                raise AgentExecutionError(
                    "Model did not report successful completion."
                )

            run.result = {
                "content": content.strip(),
                "model": response["model"],
                "done": response["done"],
                "usage": {
                    "prompt_eval_count": response["prompt_eval_count"],
                    "eval_count": response["eval_count"],
                    "total_duration": response["total_duration"],
                    "load_duration": response["load_duration"],
                },
            }

            run.status = AgentRunStatus.COMPLETED

            run.provenance.update({
                "model": response["model"],
                "model_digest": model_info.get("digest"),
            })

        except Exception as exc:
            run.status = AgentRunStatus.FAILED
            run.error = f"{type(exc).__name__}: {exc}"
            run.result = None

            if model_info is not None:
                run.provenance["model_digest"] = model_info.get(
                    "digest"
                )

        finally:
            run.completed_at = datetime.now(timezone.utc)

            run.provenance["completed_at"] = (
                run.completed_at.isoformat()
            )

            try:
                self.registry.update_instance(
                    instance.id,
                    status=AgentStatus.READY,
                )
            except AgentNotFoundError:
                pass

            self._save_run(run)

        return run


# Shared process-level lifecycle manager.
agent_lifecycle = AgentLifecycle()
