
import pytest

from vectorworld.comparison import (
    ExperimentComparisonEngine,
    MetricDefinition,
    MetricValue,
)


class FakeExperiment:
    def __init__(
        self,
        experiment_id,
        world_id="world-1",
        source_version=3,
        status="completed",
    ):
        self.experiment_id = experiment_id
        self.world_id = world_id
        self.source_version = source_version
        self.status = status


def metric(name, value, direction="neutral", unit=None):
    return MetricValue(
        definition=MetricDefinition(
            name=name,
            direction=direction,
            unit=unit,
        ),
        value=value,
    )


@pytest.fixture
def engine():
    return ExperimentComparisonEngine()


@pytest.fixture
def experiments():
    return [
        FakeExperiment("exp-1"),
        FakeExperiment("exp-2"),
    ]


@pytest.fixture
def metrics():
    return {
        "exp-1": [
            metric("prediction_error", 0.25, "lower", "score"),
            metric("stability", 0.90, "higher"),
        ],
        "exp-2": [
            metric("prediction_error", 0.15, "lower", "score"),
            metric("stability", 0.95, "higher"),
        ],
    }


def test_compare_completed_experiments(engine, experiments, metrics):
    result = engine.compare(experiments, metrics)

    assert result.world_id == "world-1"
    assert result.source_version == 3
    assert result.experiment_ids == ["exp-1", "exp-2"]
    assert len(result.differences) == 2


def test_calculates_pairwise_differences(engine, experiments, metrics):
    result = engine.compare(experiments, metrics)

    differences = {
        item.metric_name: item.difference
        for item in result.differences
    }

    assert differences["prediction_error"] == pytest.approx(-0.10)
    assert differences["stability"] == pytest.approx(0.05)


def test_preserves_metric_direction(engine, experiments, metrics):
    result = engine.compare(experiments, metrics)

    definitions = {
        name: item["definition"]
        for name, item in result.metrics.items()
    }

    assert definitions["prediction_error"]["direction"] == "lower"
    assert definitions["stability"]["direction"] == "higher"


def test_rejects_single_experiment(engine, metrics):
    with pytest.raises(ValueError, match="At least two"):
        engine.compare([FakeExperiment("exp-1")], metrics)


def test_rejects_different_worlds(engine, metrics):
    experiments = [
        FakeExperiment("exp-1", world_id="world-1"),
        FakeExperiment("exp-2", world_id="world-2"),
    ]

    with pytest.raises(ValueError, match="same world"):
        engine.compare(experiments, metrics)


def test_rejects_different_source_versions(engine, metrics):
    experiments = [
        FakeExperiment("exp-1", source_version=3),
        FakeExperiment("exp-2", source_version=4),
    ]

    with pytest.raises(ValueError, match="same source version"):
        engine.compare(experiments, metrics)


def test_rejects_non_completed_experiment(engine, metrics):
    experiments = [
        FakeExperiment("exp-1"),
        FakeExperiment("exp-2", status="running"),
    ]

    with pytest.raises(ValueError, match="not completed"):
        engine.compare(experiments, metrics)


def test_rejects_missing_metric_values(engine, experiments):
    metrics = {
        "exp-1": [metric("score", 0.5)],
    }

    with pytest.raises(ValueError, match="every experiment"):
        engine.compare(experiments, metrics)


def test_rejects_incompatible_metric_definitions(engine, experiments):
    metrics = {
        "exp-1": [metric("score", 0.5, "higher")],
        "exp-2": [metric("score", 0.7, "lower")],
    }

    with pytest.raises(ValueError, match="Incompatible definitions"):
        engine.compare(experiments, metrics)


def test_rejects_non_finite_metric_values(engine, experiments):
    metrics = {
        "exp-1": [metric("score", float("nan"))],
        "exp-2": [metric("score", 0.7)],
    }

    with pytest.raises(ValueError, match="must be finite"):
        engine.compare(experiments, metrics)


def test_rejects_duplicate_metric_names(engine, experiments):
    metrics = {
        "exp-1": [
            metric("score", 0.5),
            metric("score", 0.6),
        ],
        "exp-2": [metric("score", 0.7)],
    }

    with pytest.raises(ValueError, match="Duplicate metric"):
        engine.compare(experiments, metrics)


def test_serialization_preserves_comparison(engine, experiments, metrics):
    result = engine.compare(experiments, metrics)
    data = result.as_dict()

    assert data["world_id"] == "world-1"
    assert data["source_version"] == 3
    assert data["metrics"]["stability"]["values"]["exp-2"] == 0.95
    assert data["differences"][0]["metric_name"] in {
        "prediction_error",
        "stability",
    }


def test_metadata_is_preserved(engine, experiments, metrics):
    metadata = {"agent_id": "agent-7", "trial": 2}

    result = engine.compare(
        experiments,
        metrics,
        metadata=metadata,
    )

    assert result.metadata == metadata
    metadata["trial"] = 99
    assert result.metadata["trial"] == 2


def test_rejects_duplicate_experiment_ids(engine, metrics):
    experiments = [
        FakeExperiment("exp-1"),
        FakeExperiment("exp-1"),
    ]

    with pytest.raises(ValueError, match="Duplicate experiment IDs"):
        engine.compare(experiments, metrics)
