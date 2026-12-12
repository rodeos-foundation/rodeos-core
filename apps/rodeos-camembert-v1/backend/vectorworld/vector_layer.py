from dataclasses import dataclass, field

@dataclass
class VectorEntity:
    entity_id: str
    position: tuple[int, int, int]
    features: tuple[int, ...]
    metadata: dict[str, str] = field(default_factory=dict)

    def validate(self, dimensions):
        if len(self.position) != 3:
            raise ValueError("Physical position must have 3 coordinates")
        if len(self.features) != dimensions:
            raise ValueError(f"Expected {dimensions} feature dimensions")


@dataclass(frozen=True)
class Relation:
    source: str
    target: str
    relation_type: str
    weight: int = 1


@dataclass
class VectorLayer:
    dimensions: int
    entities: dict[str, VectorEntity] = field(default_factory=dict)
    relations: set[Relation] = field(default_factory=set)

    def add_entity(self, entity):
        entity.validate(self.dimensions)
        if entity.entity_id in self.entities:
            raise ValueError(f"Duplicate entity: {entity.entity_id}")
        self.entities[entity.entity_id] = entity

    def add_relation(self, relation):
        if relation.source not in self.entities or relation.target not in self.entities:
            raise KeyError("Both relation endpoints must exist")
        self.relations.add(relation)

    def related_to(self, entity_id):
        if entity_id not in self.entities:
            raise KeyError(entity_id)
        return sorted(
            (r for r in self.relations if r.source == entity_id or r.target == entity_id),
            key=lambda r: (r.relation_type, r.source, r.target),
        )

    def compose(self, entity_ids, new_id):
        # Derived application-level entity; not a reversible lattice operation.
        if not entity_ids:
            raise ValueError("At least one source entity is required")
        sources = [self.entities[i] for i in entity_ids]
        features = tuple(sum(e.features[d] for e in sources) for d in range(self.dimensions))
        position = tuple(
            sum(e.position[d] for e in sources) // len(sources) for d in range(3)
        )
        result = VectorEntity(
            new_id, position, features,
            {"derived_from": ",".join(entity_ids)}
        )
        self.add_entity(result)
        return result
