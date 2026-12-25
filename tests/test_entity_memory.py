"""Unit and integration tests for entity registry, embeddings, and repeat matching."""

from pathlib import Path
import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import numpy as np
from openai import RateLimitError
import pytest

from app.db import (
    get_connection,
    get_entity,
    init_db,
    insert_scenario,
    list_entities,
    list_entity_observations,
)
from app.entity_memory import (
    EmbeddingConfig,
    EmbeddingConfigurationError,
    cosine_similarity,
    generate_entity_embedding,
    match_or_register_entity,
)
from app.models import DetectedEntity
from app.pipeline import ingest_text_scenario


@pytest.fixture
def temp_db(tmp_path: Path) -> Path:
    """Provide an isolated temporary SQLite database."""
    db_file = tmp_path / "entity_test.db"
    init_db(db_file)
    return db_file


def _mock_azure_embedding_client(vector: list[float]) -> MagicMock:
    """Create a mocked AzureOpenAI embeddings client."""
    client = MagicMock()
    client.embeddings.create.return_value = SimpleNamespace(
        data=[SimpleNamespace(embedding=vector)]
    )
    return client


def test_new_entity_creation_and_repeat_vehicle_scenario(temp_db: Path) -> None:
    """Verify scenario_1_repeat_vehicle.json registers at 09:15, skips 09:15:02, matches at 14:30."""
    frames = ingest_text_scenario(
        Path("data/scenarios/scenario_1_repeat_vehicle.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
    )
    assert len(frames) == 3

    entities = list_entities("scenario_1_repeat_vehicle", db_path=temp_db)
    assert len(entities) == 1

    veh = entities[0]
    assert veh.category == "vehicle"
    assert veh.first_seen_ts == "09:15:00"
    assert veh.last_seen_ts == "14:30:00"
    assert veh.visit_count == 2
    assert veh.identity_source == "simulated"
    assert veh.embedding_source == "mock_embedding"

    # Only 2 genuine observations (09:15 and 14:30); static 09:15:02 frame skipped
    obs = list_entity_observations("scenario_1_repeat_vehicle", db_path=temp_db)
    assert len(obs) == 2
    assert obs[0]["is_new_entity"] == 1
    assert obs[1]["is_new_entity"] == 0
    assert obs[1]["sim_timestamp"] == "14:30:00"


def test_different_vehicles_not_incorrectly_merged(temp_db: Path) -> None:
    """Verify distinct vehicles create separate canonical entities."""
    insert_scenario("s-diff", "Different Vehicles", db_path=temp_db)

    r1 = match_or_register_entity(
        scenario_id="s-diff",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="blue Ford F150 pickup truck",
            color="blue",
            object_type="Ford F150",
            confidence=0.95,
            identity_source="visual_ai",
        ),
        sim_timestamp="09:00:00",
        zone="Garage",
        use_mock_embeddings=True,
        db_path=temp_db,
    )
    r2 = match_or_register_entity(
        scenario_id="s-diff",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="white Toyota Corolla sedan",
            color="white",
            object_type="Toyota Corolla",
            confidence=0.92,
            identity_source="visual_ai",
        ),
        sim_timestamp="10:00:00",
        zone="Garage",
        use_mock_embeddings=True,
        db_path=temp_db,
    )

    assert r1.is_new_entity is True
    assert r2.is_new_entity is True
    assert r1.entity_id != r2.entity_id
    assert len(list_entities("s-diff", db_path=temp_db)) == 2


def test_different_categories_never_merged(temp_db: Path) -> None:
    """Verify a vehicle and a person are never merged even with identical descriptions."""
    insert_scenario("s-cat", "Category Separation", db_path=temp_db)
    shared_vec = [1.0, 0.0, 0.0, 0.0]
    cfg = EmbeddingConfig(
        endpoint="https://example.openai.azure.com/",
        api_key="test-key",
        api_version="2024-08-01-preview",
        embedding_deployment="text-embedding-3-small",
        mock_mode=False,
    )
    client = _mock_azure_embedding_client(shared_vec)

    r_veh = match_or_register_entity(
        scenario_id="s-cat",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="dark figure near Main Gate",
            confidence=0.9,
            identity_source="visual_ai",
        ),
        sim_timestamp="00:01:00",
        zone="Main Gate",
        embedding_config=cfg,
        embedding_client=client,
        use_mock_embeddings=False,
        db_path=temp_db,
    )
    r_per = match_or_register_entity(
        scenario_id="s-cat",
        detected=DetectedEntity(
            category="person",
            canonical_description="dark figure near Main Gate",
            confidence=0.9,
            identity_source="visual_ai",
        ),
        sim_timestamp="00:02:00",
        zone="Main Gate",
        embedding_config=cfg,
        embedding_client=client,
        use_mock_embeddings=False,
        db_path=temp_db,
    )

    assert r_veh.entity_id != r_per.entity_id
    assert r_per.is_new_entity is True


def test_attribute_conflicts_reject_match(temp_db: Path) -> None:
    """Verify contradictory visible attributes (red vs blue) prevent merging."""
    insert_scenario("s-attr", "Attribute Conflict", db_path=temp_db)
    shared_vec = [0.5, 0.5, 0.5, 0.5]
    cfg = EmbeddingConfig(
        endpoint="https://example.openai.azure.com/",
        api_key="test-key",
        api_version="2024-08-01-preview",
        embedding_deployment="text-embedding-3-small",
    )
    client = _mock_azure_embedding_client(shared_vec)

    r1 = match_or_register_entity(
        scenario_id="s-attr",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="Ford F150 pickup truck",
            color="blue",
            object_type="Ford F150",
            confidence=0.95,
            identity_source="visual_ai",
        ),
        sim_timestamp="09:00:00",
        zone="Garage",
        embedding_config=cfg,
        embedding_client=client,
        use_mock_embeddings=False,
        db_path=temp_db,
    )
    r2 = match_or_register_entity(
        scenario_id="s-attr",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="Ford F150 pickup truck",
            color="red",
            object_type="Ford F150",
            confidence=0.95,
            identity_source="visual_ai",
        ),
        sim_timestamp="11:00:00",
        zone="Garage",
        embedding_config=cfg,
        embedding_client=client,
        use_mock_embeddings=False,
        db_path=temp_db,
    )

    assert r2.is_new_entity is True
    assert r1.entity_id != r2.entity_id


def test_similarity_threshold_and_unknown_attributes(temp_db: Path) -> None:
    """Verify similarity_threshold controls matching and unknown attrs aren't forced."""
    insert_scenario("s-thresh", "Threshold Test", db_path=temp_db)

    r1 = match_or_register_entity(
        scenario_id="s-thresh",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="blue Ford F150 pickup truck",
            color="blue",
            object_type="Ford F150",
            confidence=0.9,
            identity_source="visual_ai",
        ),
        sim_timestamp="09:00:00",
        zone="Garage",
        use_mock_embeddings=True,
        db_path=temp_db,
    )

    # Unknown attributes + slightly different description under strict threshold (0.99)
    r2 = match_or_register_entity(
        scenario_id="s-thresh",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="dark vehicle silhouette",
            color=None,
            object_type="unknown",
            confidence=0.4,
            identity_source="visual_ai",
        ),
        sim_timestamp="12:00:00",
        zone="Garage",
        similarity_threshold=0.99,
        use_mock_embeddings=True,
        db_path=temp_db,
    )
    assert r2.is_new_entity is True
    assert r2.entity_id != r1.entity_id


def test_mock_embedding_and_missing_config_and_api_fallback(
    temp_db: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify mock embeddings, missing config error, and API failure attribute fallback."""
    vec, source = generate_entity_embedding(
        description="blue Ford F150",
        attributes={"color": "blue", "object_type": "Ford F150"},
        category="vehicle",
        use_mock=True,
    )
    assert source == "mock_embedding"
    assert vec is not None
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-4)
    assert cosine_similarity(vec, vec) == pytest.approx(1.0, abs=1e-5)

    for var in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_OPENAI_API_VERSION",
        "AZURE_OPENAI_EMBEDDING_DEPLOYMENT",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FLYTGUARD_EMBEDDING_MOCK", "false")

    cfg = EmbeddingConfig.from_env(load_env_file=False)
    with pytest.raises(EmbeddingConfigurationError):
        generate_entity_embedding(
            description="blue Ford F150",
            config=cfg,
            use_mock=False,
            raise_on_error=True,
        )

    # API failure fallback in match_or_register_entity still matches by attributes
    insert_scenario("s-fallback", "Fallback Test", db_path=temp_db)
    req = httpx.Request("POST", "https://example.openai.azure.com/")
    resp = httpx.Response(429, request=req)
    failing_client = MagicMock()
    failing_client.embeddings.create.side_effect = RateLimitError(
        "rate limited", response=resp, body=None
    )
    valid_cfg = EmbeddingConfig(
        endpoint="https://example.openai.azure.com/",
        api_key="test-key",
        api_version="2024-08-01-preview",
        embedding_deployment="text-embedding-3-small",
    )

    f1 = match_or_register_entity(
        scenario_id="s-fallback",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="blue Ford F150",
            color="blue",
            object_type="Ford F150",
            confidence=0.9,
            identity_source="visual_ai",
        ),
        sim_timestamp="09:15:00",
        zone="Garage",
        embedding_config=valid_cfg,
        embedding_client=failing_client,
        use_mock_embeddings=False,
        db_path=temp_db,
    )
    assert f1.embedding_source == "unavailable"
    assert f1.is_new_entity is True

    f2 = match_or_register_entity(
        scenario_id="s-fallback",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="blue Ford F150",
            color="blue",
            object_type="Ford F150",
            confidence=0.92,
            identity_source="visual_ai",
        ),
        sim_timestamp="14:30:00",
        zone="Garage",
        embedding_config=valid_cfg,
        embedding_client=failing_client,
        use_mock_embeddings=False,
        db_path=temp_db,
    )
    assert f2.embedding_source == "unavailable"
    assert f2.is_new_entity is False
    assert f2.entity_id == f1.entity_id


def test_existing_database_migration(tmp_path: Path) -> None:
    """Verify init_db safely migrates a pre-Stage-5 entities table."""
    legacy_db = tmp_path / "legacy.db"
    conn = sqlite3.connect(str(legacy_db))
    conn.executescript(
        """
        CREATE TABLE scenarios (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            created_at TEXT NOT NULL
        );
        CREATE TABLE entities (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            entity_id TEXT NOT NULL UNIQUE,
            scenario_id TEXT NOT NULL,
            category TEXT NOT NULL,
            canonical_description TEXT NOT NULL,
            color TEXT,
            object_type TEXT,
            first_seen_ts TEXT NOT NULL,
            last_seen_ts TEXT NOT NULL,
            visit_count INTEGER NOT NULL DEFAULT 1,
            zones_visited_json TEXT NOT NULL DEFAULT '[]',
            confidence REAL NOT NULL,
            identity_source TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()

    init_db(legacy_db)

    migrated_conn = get_connection(legacy_db)
    try:
        cols = {
            row["name"]
            for row in migrated_conn.execute("PRAGMA table_info(entities)").fetchall()
        }
    finally:
        migrated_conn.close()

    assert {
        "first_seen_zone",
        "last_seen_zone",
        "attributes_json",
        "embedding_json",
        "embedding_source",
    }.issubset(cols)


def test_simulated_vs_real_identity_provenance(temp_db: Path) -> None:
    """Verify simulated and real visual_ai identity sources remain distinct."""
    ingest_text_scenario(
        Path("data/scenarios/scenario_1_repeat_vehicle.json"),
        db_path=temp_db,
        enable_entity_memory=True,
        use_mock_embeddings=True,
    )
    sim_entity = list_entities("scenario_1_repeat_vehicle", db_path=temp_db)[0]
    assert sim_entity.identity_source == "simulated"

    insert_scenario("real-scen", "Real Vision", db_path=temp_db)
    real_res = match_or_register_entity(
        scenario_id="real-scen",
        detected=DetectedEntity(
            category="vehicle",
            canonical_description="blue Ford F150",
            color="blue",
            object_type="Ford F150",
            confidence=0.95,
            identity_source="visual_ai",
        ),
        sim_timestamp="09:15:00",
        zone="Garage",
        use_mock_embeddings=True,
        db_path=temp_db,
    )
    real_entity = get_entity(real_res.entity_id, db_path=temp_db)
    assert real_entity is not None
    assert real_entity.identity_source == "visual_ai"
