
from threading import RLock

from .models import (
    AgentDefinition,
    AgentInstance,
    AgentStatus,
)


class AgentRegistryError(Exception):
    """Base exception for Agent Registry errors."""


class AgentAlreadyExistsError(AgentRegistryError):
    """Raised when an Agent with the same ID already exists."""


class AgentNotFoundError(AgentRegistryError):
    """Raised when an Agent cannot be found."""


class AgentRegistry:
    """
    In-memory registry for Agent definitions and instances.

    Definitions describe reusable Agent capabilities.
    Instances bind definitions to a specific runtime configuration.
    """

    def __init__(self) -> None:
        self._definitions: dict[str, AgentDefinition] = {}
        self._instances: dict[str, AgentInstance] = {}
        self._lock = RLock()

    # ---------------------------------------------------------
    # Definitions
    # ---------------------------------------------------------

    def register_definition(
        self,
        definition: AgentDefinition,
    ) -> AgentDefinition:
        with self._lock:
            if definition.id in self._definitions:
                raise AgentAlreadyExistsError(
                    f"Agent definition already exists: {definition.id}"
                )

            self._definitions[definition.id] = definition
            return definition.model_copy(deep=True)

    def get_definition(self, definition_id: str) -> AgentDefinition:
        with self._lock:
            definition = self._definitions.get(definition_id)

            if definition is None:
                raise AgentNotFoundError(
                    f"Agent definition not found: {definition_id}"
                )

            return definition.model_copy(deep=True)

    def list_definitions(self) -> list[AgentDefinition]:
        with self._lock:
            return [
                item.model_copy(deep=True)
                for item in self._definitions.values()
            ]

    def remove_definition(self, definition_id: str) -> None:
        with self._lock:
            if definition_id not in self._definitions:
                raise AgentNotFoundError(
                    f"Agent definition not found: {definition_id}"
                )

            linked_instances = [
                instance.id
                for instance in self._instances.values()
                if instance.definition_id == definition_id
            ]

            if linked_instances:
                raise AgentRegistryError(
                    "Cannot remove a definition while instances reference it."
                )

            del self._definitions[definition_id]

    # ---------------------------------------------------------
    # Instances
    # ---------------------------------------------------------

    def register_instance(
        self,
        instance: AgentInstance,
    ) -> AgentInstance:
        with self._lock:
            if instance.id in self._instances:
                raise AgentAlreadyExistsError(
                    f"Agent instance already exists: {instance.id}"
                )

            if instance.definition_id not in self._definitions:
                raise AgentNotFoundError(
                    f"Agent definition not found: {instance.definition_id}"
                )

            self._instances[instance.id] = instance
            return instance.model_copy(deep=True)

    def get_instance(self, instance_id: str) -> AgentInstance:
        with self._lock:
            instance = self._instances.get(instance_id)

            if instance is None:
                raise AgentNotFoundError(
                    f"Agent instance not found: {instance_id}"
                )

            return instance.model_copy(deep=True)

    def list_instances(
        self,
        include_disabled: bool = True,
    ) -> list[AgentInstance]:
        with self._lock:
            instances = list(self._instances.values())

            if not include_disabled:
                instances = [
                    item for item in instances
                    if item.enabled and item.status != AgentStatus.DISABLED
                ]

            return [
                item.model_copy(deep=True)
                for item in instances
            ]

    def update_instance(
        self,
        instance_id: str,
        **updates,
    ) -> AgentInstance:
        with self._lock:
            current = self._instances.get(instance_id)

            if current is None:
                raise AgentNotFoundError(
                    f"Agent instance not found: {instance_id}"
                )

            updated = current.model_copy(
                update=updates,
                deep=True,
            )

            from .models import utc_now

            updated.updated_at = utc_now()

            self._instances[instance_id] = updated
            return updated.model_copy(deep=True)

    def remove_instance(self, instance_id: str) -> None:
        with self._lock:
            if instance_id not in self._instances:
                raise AgentNotFoundError(
                    f"Agent instance not found: {instance_id}"
                )

            del self._instances[instance_id]

    # ---------------------------------------------------------
    # Registry inspection
    # ---------------------------------------------------------

    def clear(self) -> None:
        """Clear all definitions and instances. Intended for tests."""
        with self._lock:
            self._instances.clear()
            self._definitions.clear()

    def summary(self) -> dict[str, int]:
        with self._lock:
            return {
                "definitions": len(self._definitions),
                "instances": len(self._instances),
                "enabled_instances": sum(
                    1 for item in self._instances.values()
                    if item.enabled and item.status != AgentStatus.DISABLED
                ),
            }


# Shared process-level registry.
agent_registry = AgentRegistry()
