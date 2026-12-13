
import pytest

from vectorworld.hypotheses import HypothesisRegistry


def test_submit_creates_hypothesis_with_provenance():
    registry = HypothesisRegistry()

    hypothesis = registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-alpha",
        proposal={"operation": "modify_relation", "weight": 3},
        rationale="Observed a possible structural pattern.",
        evidence=[{"source": "snapshot", "version": 1}],
    )

    assert hypothesis.world_id == "world-1"
    assert hypothesis.created_from_version == 1
    assert hypothesis.agent_id == "agent-alpha"
    assert hypothesis.status == "proposed"
    assert len(hypothesis.events) == 1
    assert hypothesis.events[0].new_status == "proposed"


def test_competing_hypotheses_are_preserved_independently():
    registry = HypothesisRegistry()

    first = registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-alpha",
        proposal={"model": "model-A"},
    )

    second = registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-beta",
        proposal={"model": "model-B"},
    )

    hypotheses = registry.list_for_world("world-1")

    assert len(hypotheses) == 2
    assert first.hypothesis_id != second.hypothesis_id
    assert first.proposal != second.proposal


def test_proposal_is_copied_on_submission():
    registry = HypothesisRegistry()
    proposal = {"structure": {"dimensions": [1, 2, 3]}}

    hypothesis = registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-alpha",
        proposal=proposal,
    )

    proposal["structure"]["dimensions"].append(4)

    assert hypothesis.proposal["structure"]["dimensions"] == [1, 2, 3]


def test_status_changes_preserve_history():
    registry = HypothesisRegistry()

    hypothesis = registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-alpha",
        proposal={"model": "candidate"},
    )

    registry.update_status(
        hypothesis.hypothesis_id,
        "testing",
        note="Starting isolated evaluation.",
    )

    registry.update_status(
        hypothesis.hypothesis_id,
        "accepted",
        note="Validation passed.",
    )

    history = registry.history(hypothesis.hypothesis_id)

    assert hypothesis.status == "accepted"
    assert len(history) == 3
    assert history[0]["new_status"] == "proposed"
    assert history[1]["new_status"] == "testing"
    assert history[2]["new_status"] == "accepted"


def test_terminal_status_cannot_be_changed():
    registry = HypothesisRegistry()

    hypothesis = registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-alpha",
        proposal={"model": "candidate"},
    )

    registry.update_status(hypothesis.hypothesis_id, "rejected")

    with pytest.raises(ValueError):
        registry.update_status(hypothesis.hypothesis_id, "testing")


def test_invalid_submission_and_status_are_rejected():
    registry = HypothesisRegistry()

    with pytest.raises(ValueError):
        registry.submit(
            world_id="world-1",
            created_from_version=0,
            agent_id="agent-alpha",
            proposal={"model": "candidate"},
        )

    with pytest.raises(ValueError):
        registry.submit(
            world_id="world-1",
            created_from_version=1,
            agent_id="agent-alpha",
            proposal={},
        )

    hypothesis = registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-alpha",
        proposal={"model": "candidate"},
    )

    with pytest.raises(ValueError):
        registry.update_status(hypothesis.hypothesis_id, "unknown-status")


def test_hypotheses_can_be_compared():
    registry = HypothesisRegistry()

    first = registry.submit(
        world_id="world-1",
        created_from_version=2,
        agent_id="agent-alpha",
        proposal={"model": "A"},
    )

    second = registry.submit(
        world_id="world-1",
        created_from_version=3,
        agent_id="agent-beta",
        proposal={"model": "B"},
    )

    comparison = registry.compare(
        first.hypothesis_id,
        second.hypothesis_id,
    )

    assert comparison["same_world"] is True
    assert comparison["same_source_version"] is False
    assert comparison["first"]["proposal"] == {"model": "A"}
    assert comparison["second"]["proposal"] == {"model": "B"}


def test_world_listing_does_not_mix_worlds():
    registry = HypothesisRegistry()

    registry.submit(
        world_id="world-1",
        created_from_version=1,
        agent_id="agent-alpha",
        proposal={"model": "A"},
    )

    registry.submit(
        world_id="world-2",
        created_from_version=1,
        agent_id="agent-beta",
        proposal={"model": "B"},
    )

    assert len(registry.list_for_world("world-1")) == 1
    assert len(registry.list_for_world("world-2")) == 1
    assert registry.list_for_world("world-3") == []
