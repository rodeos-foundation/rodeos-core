
"""Extensible hypothesis registry for VectorWorld.

The registry records competing agent proposals without imposing
a predefined mathematical model or relationship semantics.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4


VALID_STATUSES = {
    "proposed",
    "testing",
    "accepted",
    "rejected",
    "superseded",
}


@dataclass
class HypothesisEvent:
    timestamp: str
    previous_status: str | None
    new_status: str
    note: str | None = None


@dataclass
class Hypothesis:
    hypothesis_id: str
    world_id: str
    created_from_version: int
    agent_id: str
    proposal: dict[str, Any]
    rationale: str = ""
    evidence: list[dict[str, Any]] = field(default_factory=list)
    status: str = "proposed"
    events: list[HypothesisEvent] = field(default_factory=list)
    created_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def as_dict(self) -> dict[str, Any]:
        return {
            "hypothesis_id": self.hypothesis_id,
            "world_id": self.world_id,
            "created_from_version": self.created_from_version,
            "agent_id": self.agent_id,
            "proposal": deepcopy(self.proposal),
            "rationale": self.rationale,
            "evidence": deepcopy(self.evidence),
            "status": self.status,
            "events": [
                {
                    "timestamp": event.timestamp,
                    "previous_status": event.previous_status,
                    "new_status": event.new_status,
                    "note": event.note,
                }
                for event in self.events
            ],
            "created_at": self.created_at,
        }


class HypothesisRegistry:
    """In-memory registry of competing world hypotheses."""

    def __init__(self) -> None:
        self._hypotheses: dict[str, Hypothesis] = {}

    @property
    def hypotheses(self) -> dict[str, Hypothesis]:
        return dict(self._hypotheses)

    def submit(
        self,
        *,
        world_id: str,
        created_from_version: int,
        agent_id: str,
        proposal: dict[str, Any],
        rationale: str = "",
        evidence: list[dict[str, Any]] | None = None,
    ) -> Hypothesis:
        if not world_id:
            raise ValueError("world_id is required")

        if created_from_version < 1:
            raise ValueError("created_from_version must be >= 1")

        if not agent_id:
            raise ValueError("agent_id is required")

        if not isinstance(proposal, dict) or not proposal:
            raise ValueError("proposal must be a non-empty dictionary")

        if evidence is not None and not isinstance(evidence, list):
            raise ValueError("evidence must be a list")

        hypothesis_id = str(uuid4())

        hypothesis = Hypothesis(
            hypothesis_id=hypothesis_id,
            world_id=world_id,
            created_from_version=created_from_version,
            agent_id=agent_id,
            proposal=deepcopy(proposal),
            rationale=rationale,
            evidence=deepcopy(evidence or []),
        )

        hypothesis.events.append(
            HypothesisEvent(
                timestamp=datetime.now(timezone.utc).isoformat(),
                previous_status=None,
                new_status="proposed",
                note="Hypothesis submitted",
            )
        )

        self._hypotheses[hypothesis_id] = hypothesis
        return hypothesis

    def get(self, hypothesis_id: str) -> Hypothesis:
        try:
            return self._hypotheses[hypothesis_id]
        except KeyError:
            raise KeyError(f"Unknown hypothesis: {hypothesis_id}")

    def list_for_world(self, world_id: str) -> list[Hypothesis]:
        return sorted(
            (
                hypothesis
                for hypothesis in self._hypotheses.values()
                if hypothesis.world_id == world_id
            ),
            key=lambda item: item.created_at,
        )

    def update_status(
        self,
        hypothesis_id: str,
        new_status: str,
        note: str | None = None,
    ) -> Hypothesis:
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid hypothesis status: {new_status}")

        hypothesis = self.get(hypothesis_id)
        previous_status = hypothesis.status

        if previous_status == new_status:
            raise ValueError("Hypothesis already has this status")

        if previous_status in {"accepted", "rejected", "superseded"}:
            raise ValueError(
                f"Cannot transition from terminal status: {previous_status}"
            )

        hypothesis.status = new_status
        hypothesis.events.append(
            HypothesisEvent(
                timestamp=datetime.now(timezone.utc).isoformat(),
                previous_status=previous_status,
                new_status=new_status,
                note=note,
            )
        )

        return hypothesis

    def compare(
        self,
        first_id: str,
        second_id: str,
    ) -> dict[str, Any]:
        first = self.get(first_id)
        second = self.get(second_id)

        return {
            "same_world": first.world_id == second.world_id,
            "same_source_version": (
                first.created_from_version == second.created_from_version
            ),
            "first": first.as_dict(),
            "second": second.as_dict(),
        }

    def history(self, hypothesis_id: str) -> list[dict[str, Any]]:
        hypothesis = self.get(hypothesis_id)
        return [
            {
                "timestamp": event.timestamp,
                "previous_status": event.previous_status,
                "new_status": event.new_status,
                "note": event.note,
            }
            for event in hypothesis.events
        ]
