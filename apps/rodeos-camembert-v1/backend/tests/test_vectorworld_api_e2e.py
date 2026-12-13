
import json
import sqlite3
import uuid

from fastapi.testclient import TestClient

from app.config import settings
from app.database import DB_PATH
from app.main import app
from app.services.vectorworld_runtime import runtime


def test_vectorworld_api_end_to_end():
    run_id = uuid.uuid4().hex[:10]
    created_record_ids = []
    world_id = None
    observation_id = None

    try:
        with TestClient(app) as client:
            api_key = settings.api_key
            assert api_key, "RODEOS_API_KEY was not loaded"

            headers = {"X-API-Key": api_key}

            # 1. Create Coordinator
            coordinator_response = client.post(
                "/api/v1/primitives",
                headers=headers,
                json={
                    "name": f"E2E Coordinator {run_id}",
                    "category": "coordinator",
                    "biological_space": "preclinical_simulated",
                    "description": "Temporary VectorWorld API test",
                    "payload": {"test_run": run_id},
                },
            )
            assert coordinator_response.status_code == 200, coordinator_response.text
            coordinator = coordinator_response.json()
            created_record_ids.append(coordinator["id"])

            # 2. Create Assay
            assay_response = client.post(
                "/api/v1/primitives",
                headers=headers,
                json={
                    "name": f"E2E Assay {run_id}",
                    "category": "assay",
                    "biological_space": "preclinical_simulated",
                    "description": "Temporary VectorWorld API test",
                    "payload": {"test_run": run_id},
                },
            )
            assert assay_response.status_code == 200, assay_response.text
            assay = assay_response.json()
            created_record_ids.append(assay["id"])

            # 3. Create World
            world_response = client.post(
                "/api/v1/vectorworld/worlds",
                headers=headers,
                json={
                    "dimensions": 6,
                    "biological_space": "preclinical_simulated",
                    "coordinator_id": coordinator["id"],
                    "assay_id": assay["id"],
                    "node_coords": [[0, 0, 0]],
                    "metadata": {"test_run": run_id},
                },
            )
            assert world_response.status_code == 200, world_response.text
            world = world_response.json()
            world_id = world["world_id"]

            assert world["tick"] == 0
            assert world["dimensions"] == 6
            assert world["assay_id"] == assay["id"]
            assert world["coordinator_id"] == coordinator["id"]
            assert world["lattice"]["total_q"] == 0

            initial_channels = world["lattice"]["nodes"][0]["channels"]

            # 4. Add two entities
            for entity_id, position in [
                ("entity_A", [0, 0, 0]),
                ("entity_B", [1, 0, 0]),
            ]:
                response = client.post(
                    f"/api/v1/vectorworld/worlds/{world_id}/entities",
                    headers=headers,
                    json={
                        "entity_id": entity_id,
                        "position": position,
                        "features": [1, 2, 3, 4, 5, 6],
                        "metadata": {"test_run": run_id},
                    },
                )
                assert response.status_code == 200, response.text

            # 5. Add relation
            relation_response = client.post(
                f"/api/v1/vectorworld/worlds/{world_id}/relations",
                headers=headers,
                json={
                    "source": "entity_A",
                    "target": "entity_B",
                    "relation_type": "test_relation",
                    "weight": 1,
                },
            )
            assert relation_response.status_code == 200, relation_response.text

            world_check = client.get(
                f"/api/v1/vectorworld/worlds/{world_id}"
            )
            assert world_check.status_code == 200, world_check.text
            world_data = world_check.json()

            assert len(world_data["entities"]) == 2
            assert len(world_data["relations"]) == 1

            # 6. Execute a non-trivial kernel step
            step_response = client.post(
                f"/api/v1/vectorworld/worlds/{world_id}/kernel/step",
                headers=headers,
                json={"u_by_node": {"0,0,0": [9] * 48}},
            )
            assert step_response.status_code == 200, step_response.text
            step = step_response.json()

            assert step["tick"] == 1
            assert step["q_before"] == 0
            assert step["q_after"] == 48
            assert step["total_q"] == 48
            assert step["witnesses_recorded"] == 48

            observation = step["observation"]
            observation_id = observation["id"]
            assert observation["category"] == "observation"

            # 7. Verify persisted observation
            records_response = client.get(
                "/api/v1/primitives",
                params={"category": "observation"},
            )
            assert records_response.status_code == 200
            matching = [
                record for record in records_response.json()
                if record["id"] == observation_id
            ]
            assert len(matching) == 1

            payload = matching[0]["payload"]
            if isinstance(payload, str):
                payload = json.loads(payload)
            assert payload["world_id"] == world_id
            assert payload["provenance"] == "vectorworld_kernel"

            # 8. Reverse the kernel step
            reverse_response = client.post(
                f"/api/v1/vectorworld/worlds/{world_id}/kernel/reverse",
                headers=headers,
            )
            assert reverse_response.status_code == 200, reverse_response.text
            reverse = reverse_response.json()

            assert reverse["tick"] == 0
            assert reverse["total_q"] == 0
            assert reverse["reversed"] is True

            # 9. Verify exact restoration
            final_response = client.get(
                f"/api/v1/vectorworld/worlds/{world_id}"
            )
            assert final_response.status_code == 200
            final_world = final_response.json()

            assert final_world["lattice"]["nodes"][0]["channels"] == initial_channels
            assert final_world["lattice"]["total_q"] == 0
            assert len(final_world["entities"]) == 2
            assert len(final_world["relations"]) == 1

    finally:
        # Remove this test's in-memory world.
        if world_id is not None:
            runtime.worlds.pop(world_id, None)

        # Remove only records created by this test.
        with sqlite3.connect(DB_PATH) as connection:
            if observation_id is not None:
                created_record_ids.append(observation_id)

            # Also catch an observation persisted before a later API error.
            if world_id is not None:
                rows = connection.execute(
                    "SELECT id, payload FROM records WHERE category = 'observation'"
                ).fetchall()

                for record_id, raw_payload in rows:
                    try:
                        payload = json.loads(raw_payload)
                        if payload.get("world_id") == world_id:
                            created_record_ids.append(record_id)
                    except (TypeError, ValueError):
                        pass

            if created_record_ids:
                connection.executemany(
                    "DELETE FROM records WHERE id = ?",
                    [(record_id,) for record_id in set(created_record_ids)],
                )

    print("VectorWorld API end-to-end test passed.")
