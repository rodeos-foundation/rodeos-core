
"""
RodeOS Genetic Algorithm Engine

Evolves the transforms of an approved 33-marker rat skeleton configuration.

Responsibilities:
    Qwen proposes marker-to-bone assignments.
    RodeOS validates and approves those assignments.
    The genetic algorithm optimizes marker local locations and rotations.

Bone attachments and registration metadata are immutable during evolution.
Marker scale is intentionally excluded.

Fitness is maximized.
"""

from __future__ import annotations

import copy
import random

from typing import Any, Mapping, Sequence


EXPECTED_MARKER_IDS = {
    f"marker_{index:02d}"
    for index in range(33)
}


# ---------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------

def validate_genome(genome: Sequence[Mapping[str, Any]]) -> None:
    """Validate a genome against the 33-marker configuration schema."""

    if len(genome) != 33:
        raise ValueError("A genome must contain exactly 33 markers")

    marker_ids = [marker.get("marker_id") for marker in genome]

    if len(set(marker_ids)) != 33:
        raise ValueError("Marker IDs must be unique")

    if set(marker_ids) != EXPECTED_MARKER_IDS:
        raise ValueError(
            "Marker IDs must be marker_00 through marker_32"
        )

    for marker in genome:
        marker_id = marker["marker_id"]

        if marker.get("coordinate_space") != "bone_local":
            raise ValueError(
                f"{marker_id} must use bone_local coordinates"
            )

        if not isinstance(marker.get("attached_bone"), str) or not marker[
            "attached_bone"
        ].strip():
            raise ValueError(
                f"{marker_id} must have an attached bone"
            )

        for field in ("location", "rotation"):
            values = marker.get(field)

            if not isinstance(values, dict):
                raise ValueError(
                    f"{marker_id}: {field} must be a dictionary"
                )

            if set(values) != {"x", "y", "z"}:
                raise ValueError(
                    f"{marker_id}: {field} must contain x, y and z"
                )

            if not all(
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                for value in values.values()
            ):
                raise ValueError(
                    f"{marker_id}: {field} values must be numeric"
                )


def _bone_mapping(
    genome: Sequence[Mapping[str, Any]],
) -> dict[str, str]:
    """Return the immutable marker-to-bone mapping."""

    return {
        marker["marker_id"]: marker["attached_bone"]
        for marker in genome
    }


# ---------------------------------------------------------------------
# Initial population
# ---------------------------------------------------------------------

def create_initial_population(
    template: Sequence[Mapping[str, Any]],
    population_size: int = 40,
    seed: int | None = None,
    location_mutation_range: float = 1.0,
    rotation_mutation_range: float = 5.0,
) -> list[list[dict[str, Any]]]:
    """
    Create the initial population.

    Individual 0 is the unchanged approved reference configuration.
    Remaining individuals are transform mutations of that configuration.

    Every individual retains the exact same bone assignments and
    registration metadata.
    """

    if population_size < 4:
        raise ValueError("Population size must be at least 4")

    validate_genome(template)

    rng = random.Random(seed)

    population = [copy.deepcopy(list(template))]

    while len(population) < population_size:
        individual = mutate_genome(
            template,
            rng=rng,
            mutation_rate=1.0,
            location_mutation_range=location_mutation_range,
            rotation_mutation_range=rotation_mutation_range,
        )

        population.append(individual)

    return population


# ---------------------------------------------------------------------
# Mutation
# ---------------------------------------------------------------------

def mutate_genome(
    genome: Sequence[Mapping[str, Any]],
    rng: random.Random,
    mutation_rate: float = 0.12,
    location_mutation_range: float = 1.0,
    rotation_mutation_range: float = 5.0,
) -> list[dict[str, Any]]:
    """
    Mutate marker transforms only.

    Mutation operations:
        - Change local X/Y/Z position.
        - Change local X/Y/Z rotation.

    attached_bone, coordinate_space and all other registration
    metadata are never mutated.
    No scale operation exists.
    """

    validate_genome(genome)

    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be between 0 and 1")

    if location_mutation_range < 0 or rotation_mutation_range < 0:
        raise ValueError("Mutation ranges cannot be negative")

    child = copy.deepcopy(list(genome))

    original_bones = _bone_mapping(genome)

    for marker in child:
        for axis in ("x", "y", "z"):
            if rng.random() < mutation_rate:
                marker["location"][axis] += rng.uniform(
                    -location_mutation_range,
                    location_mutation_range,
                )

        for axis in ("x", "y", "z"):
            if rng.random() < mutation_rate:
                marker["rotation"][axis] += rng.uniform(
                    -rotation_mutation_range,
                    rotation_mutation_range,
                )

    validate_genome(child)

    if _bone_mapping(child) != original_bones:
        raise RuntimeError(
            "Genetic mutation changed an approved bone assignment"
        )

    return child


# ---------------------------------------------------------------------
# Crossover
# ---------------------------------------------------------------------

def crossover(
    parent_a: Sequence[Mapping[str, Any]],
    parent_b: Sequence[Mapping[str, Any]],
    rng: random.Random,
) -> list[dict[str, Any]]:
    """
    Transform-only crossover.

    Both parents must have identical approved bone assignments.

    Only location and rotation are inherited from either parent.
    Registration metadata, including attached_bone and
    coordinate_space, remains from Parent A.
    """

    validate_genome(parent_a)
    validate_genome(parent_b)

    parent_a_bones = _bone_mapping(parent_a)
    parent_b_bones = _bone_mapping(parent_b)

    if parent_a_bones != parent_b_bones:
        raise ValueError(
            "Cannot cross genomes with different bone mappings. "
            "Both parents must use the same approved registration."
        )

    parent_a_by_id = {
        marker["marker_id"]: marker
        for marker in parent_a
    }

    parent_b_by_id = {
        marker["marker_id"]: marker
        for marker in parent_b
    }

    child = []

    for marker_id in sorted(EXPECTED_MARKER_IDS):
        marker = copy.deepcopy(parent_a_by_id[marker_id])

        source = (
            parent_a_by_id[marker_id]
            if rng.random() < 0.5
            else parent_b_by_id[marker_id]
        )

        marker["location"] = copy.deepcopy(source["location"])
        marker["rotation"] = copy.deepcopy(source["rotation"])

        child.append(marker)

    validate_genome(child)

    if _bone_mapping(child) != parent_a_bones:
        raise RuntimeError(
            "Crossover changed an approved bone assignment"
        )

    return child


# ---------------------------------------------------------------------
# Selection
# ---------------------------------------------------------------------

def tournament_selection(
    evaluated_population: Sequence[Mapping[str, Any]],
    rng: random.Random,
    tournament_size: int = 3,
) -> Mapping[str, Any]:
    """
    Select the highest-fitness individual from a random tournament.

    Expected individual structure:
        {
            "genome": [...],
            "fitness": 0.85
        }
    """

    if not evaluated_population:
        raise ValueError("Population cannot be empty")

    if tournament_size < 1:
        raise ValueError("tournament_size must be positive")

    participants = rng.sample(
        list(evaluated_population),
        k=min(tournament_size, len(evaluated_population)),
    )

    return max(
        participants,
        key=lambda individual: float(individual["fitness"]),
    )


# ---------------------------------------------------------------------
# Next generation
# ---------------------------------------------------------------------

def evolve_population(
    evaluated_population: Sequence[Mapping[str, Any]],
    population_size: int = 40,
    seed: int | None = None,
    mutation_rate: float = 0.12,
    crossover_rate: float = 0.75,
    elite_count: int = 2,
    tournament_size: int = 3,
    location_mutation_range: float = 1.0,
    rotation_mutation_range: float = 5.0,
) -> list[list[dict[str, Any]]]:
    """
    Produce the next generation.

    Steps:
        1. Rank evaluated individuals.
        2. Verify all individuals share the same bone mapping.
        3. Preserve elite individuals.
        4. Select parents through tournament selection.
        5. Perform transform-only crossover.
        6. Apply transform-only mutation.
        7. Verify every child retains the approved bone mapping.
        8. Return the next population.
    """

    if not evaluated_population:
        raise ValueError("No evaluated individuals supplied")

    if population_size < 4:
        raise ValueError("Population size must be at least 4")

    if not 0.0 <= crossover_rate <= 1.0:
        raise ValueError("crossover_rate must be between 0 and 1")

    if not 0.0 <= mutation_rate <= 1.0:
        raise ValueError("mutation_rate must be between 0 and 1")

    if elite_count < 0 or elite_count >= population_size:
        raise ValueError("Invalid elite_count")

    if location_mutation_range < 0 or rotation_mutation_range < 0:
        raise ValueError("Mutation ranges cannot be negative")

    rng = random.Random(seed)

    ranked = sorted(
        evaluated_population,
        key=lambda individual: float(individual["fitness"]),
        reverse=True,
    )

    for individual in ranked:
        validate_genome(individual["genome"])

    approved_bones = _bone_mapping(ranked[0]["genome"])

    for individual in ranked[1:]:
        if _bone_mapping(individual["genome"]) != approved_bones:
            raise ValueError(
                "Evaluated population contains different bone mappings. "
                "All individuals must derive from the same approved "
                "marker registration."
            )

    next_population = [
        copy.deepcopy(individual["genome"])
        for individual in ranked[:elite_count]
    ]

    while len(next_population) < population_size:
        parent_a = tournament_selection(
            ranked,
            rng,
            tournament_size,
        )

        parent_b = tournament_selection(
            ranked,
            rng,
            tournament_size,
        )

        if rng.random() < crossover_rate:
            child = crossover(
                parent_a["genome"],
                parent_b["genome"],
                rng,
            )
        else:
            child = copy.deepcopy(parent_a["genome"])

        child = mutate_genome(
            child,
            rng=rng,
            mutation_rate=mutation_rate,
            location_mutation_range=location_mutation_range,
            rotation_mutation_range=rotation_mutation_range,
        )

        if _bone_mapping(child) != approved_bones:
            raise RuntimeError(
                "Evolution changed an approved bone assignment"
            )

        next_population.append(child)

    return next_population
