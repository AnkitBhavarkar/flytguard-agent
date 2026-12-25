"""Stateful entity registry, Azure OpenAI embeddings, and hybrid entity matching."""

from dataclasses import dataclass
import hashlib
import logging
import os
from pathlib import Path
import re
from typing import Any, Optional

from dotenv import load_dotenv
import numpy as np
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    AzureOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

from app.db import (
    DEFAULT_DB_PATH,
    insert_entity,
    insert_entity_observation,
    insert_event_log,
    list_entities,
    update_entity_observation,
)
from app.models import (
    DetectedEntity,
    EmbeddingSource,
    EntityMatchResult,
    EntityRecord,
    IdentitySource,
)

logger = logging.getLogger(__name__)

DEFAULT_SIMILARITY_THRESHOLD = 0.78
_UNKNOWN_VALUES = {"", "unknown", "none", "n/a", "null", "unspecified"}


class EmbeddingConfigurationError(Exception):
    """Raised when Azure OpenAI embedding environment variables are missing."""


class EmbeddingGenerationError(Exception):
    """Raised when Azure OpenAI embedding generation fails."""


@dataclass
class EmbeddingConfig:
    """Configuration for Azure OpenAI embeddings loaded strictly from environment."""

    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    embedding_deployment: Optional[str] = None
    mock_mode: bool = False
    timeout_sec: float = 20.0

    @classmethod
    def from_env(cls, load_env_file: bool = True) -> "EmbeddingConfig":
        """Load embedding configuration from environment variables without secrets."""
        if load_env_file:
            load_dotenv(override=False)

        mock_raw = os.getenv("FLYTGUARD_EMBEDDING_MOCK", "false").strip().lower()
        return cls(
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").strip() or None,
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip() or None,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "").strip() or None,
            embedding_deployment=os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT", "").strip()
            or None,
            mock_mode=mock_raw in {"1", "true", "yes", "on"},
        )

    def validate_for_azure(self) -> None:
        """Ensure all required Azure OpenAI embedding settings are present."""
        missing = []
        if not self.endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.api_version:
            missing.append("AZURE_OPENAI_API_VERSION")
        if not self.embedding_deployment:
            missing.append("AZURE_OPENAI_EMBEDDING_DEPLOYMENT")
        if missing:
            raise EmbeddingConfigurationError(
                f"Missing required Azure OpenAI embedding configuration: {', '.join(missing)}"
            )


def normalize_vector(vector: list[float] | np.ndarray) -> list[float]:
    """L2-normalize a vector using NumPy."""
    arr = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return [0.0] * int(arr.size)
    normalized = arr / norm
    return [float(x) for x in normalized.tolist()]


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity in [0.0, 1.0] between two vectors using NumPy."""
    a = np.asarray(vec_a, dtype=np.float32)
    b = np.asarray(vec_b, dtype=np.float32)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    sim = float(np.dot(a, b) / denom)
    return max(0.0, min(1.0, round(sim, 6)))


def _build_embedding_text(
    description: str,
    attributes: Optional[dict[str, Any]] = None,
    category: Optional[str] = None,
) -> str:
    """Build a canonical text representation for embedding generation."""
    parts: list[str] = []
    if category:
        parts.append(f"category:{category.strip().lower()}")
    if description:
        parts.append(description.strip().lower())
    if attributes:
        for key in sorted(attributes.keys()):
            val = attributes[key]
            if val is not None:
                val_str = str(val).strip().lower()
                if val_str and val_str not in _UNKNOWN_VALUES:
                    parts.append(f"{key}:{val_str}")
    return " | ".join(parts)


def generate_mock_embedding(text: str, dim: int = 128) -> list[float]:
    """Generate a deterministic normalized mock embedding vector for local testing."""
    vec = np.zeros(dim, dtype=np.float32)
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    if not tokens:
        return [0.0] * dim

    features: list[str] = list(tokens)
    for tok in tokens:
        if len(tok) >= 3:
            features.extend(tok[i : i + 3] for i in range(len(tok) - 2))

    for feat in features:
        digest = hashlib.sha256(feat.encode("utf-8")).digest()
        idx = int.from_bytes(digest[:2], "big") % dim
        sign = 1.0 if (digest[2] % 2 == 0) else -1.0
        vec[idx] += sign

    return normalize_vector(vec)


def generate_entity_embedding(
    description: str,
    attributes: Optional[dict[str, Any]] = None,
    category: Optional[str] = None,
    config: Optional[EmbeddingConfig] = None,
    client: Optional[AzureOpenAI] = None,
    use_mock: Optional[bool] = None,
    raise_on_error: bool = True,
) -> tuple[Optional[list[float]], EmbeddingSource]:
    """Generate a normalized embedding vector via Azure OpenAI or explicit mock mode."""
    cfg = config or EmbeddingConfig.from_env()
    mock_active = cfg.mock_mode if use_mock is None else use_mock
    text = _build_embedding_text(description, attributes=attributes, category=category)

    if mock_active:
        logger.info("Generating deterministic mock embedding (not real Azure embedding).")
        return generate_mock_embedding(text), "mock_embedding"

    try:
        cfg.validate_for_azure()
        azure_client = client or AzureOpenAI(
            azure_endpoint=cfg.endpoint,  # type: ignore[arg-type]
            api_key=cfg.api_key,  # type: ignore[arg-type]
            api_version=cfg.api_version,  # type: ignore[arg-type]
            timeout=cfg.timeout_sec,
            max_retries=1,
        )
        response = azure_client.embeddings.create(
            model=cfg.embedding_deployment,  # type: ignore[arg-type]
            input=text,
        )
        raw_vector = response.data[0].embedding
        return normalize_vector(raw_vector), "azure_embedding"
    except EmbeddingConfigurationError as exc:
        logger.warning("Azure embedding configuration missing: %s", exc)
        if raise_on_error:
            raise
        return None, "unavailable"
    except (
        AuthenticationError,
        BadRequestError,
        APITimeoutError,
        RateLimitError,
        InternalServerError,
        APIConnectionError,
        APIStatusError,
        IndexError,
        AttributeError,
    ) as exc:
        logger.warning("Azure embedding generation failed (%s).", type(exc).__name__)
        if raise_on_error:
            raise EmbeddingGenerationError(
                f"Embedding generation failed: {type(exc).__name__}"
            ) from exc
        return None, "unavailable"


def _clean_attr(val: Any) -> Optional[str]:
    """Normalize an attribute value, returning None if unknown or empty."""
    if val is None:
        return None
    cleaned = str(val).strip().lower()
    if cleaned in _UNKNOWN_VALUES:
        return None
    return cleaned


def _extract_attributes(detected: DetectedEntity) -> dict[str, Any]:
    """Extract normalized attribute dictionary from a DetectedEntity."""
    attrs: dict[str, Any] = {}
    color = _clean_attr(detected.color)
    obj_type = _clean_attr(detected.object_type)
    if color:
        attrs["color"] = color
    if obj_type:
        attrs["object_type"] = obj_type
    return attrs


def compute_attribute_compatibility(
    cand_attrs: dict[str, Any],
    existing_attrs: dict[str, Any],
) -> tuple[float, list[str], bool]:
    """Compare structured attributes between a candidate and an existing entity.

    Returns (score in [0, 1], reasons, has_conflict).
    Unknown attributes are ignored and never treated as confirmed matches.
    """
    keys = ("color", "object_type", "make", "model")
    compared = 0
    matched = 0
    reasons: list[str] = []

    for key in keys:
        c_val = _clean_attr(cand_attrs.get(key))
        e_val = _clean_attr(existing_attrs.get(key))
        if c_val is None or e_val is None:
            continue
        compared += 1
        if c_val == e_val:
            matched += 1
            reasons.append(f"{key} matches ({c_val})")
        else:
            reasons.append(f"{key} conflict ({c_val} vs {e_val})")
            return 0.0, reasons, True

    if compared == 0:
        return 0.0, ["no comparable known attributes"], False

    return round(matched / compared, 4), reasons, False


def _next_entity_id(scenario_id: str, category: str, existing: list[EntityRecord]) -> str:
    """Generate a deterministic unique entity ID for a scenario."""
    prefix_map = {
        "vehicle": "VEH",
        "person": "PER",
        "animal": "ANI",
        "drone": "DRN",
        "object": "OBJ",
        "unknown": "UNK",
    }
    prefix = prefix_map.get(category, "ENT")
    count = sum(1 for e in existing if e.category == category) + 1
    scen_hash = hashlib.sha1(scenario_id.encode("utf-8")).hexdigest()[:6].upper()
    return f"ENT-{scen_hash}-{prefix}-{count:03d}"


def match_or_register_entity(
    scenario_id: str,
    detected: DetectedEntity,
    sim_timestamp: str,
    zone: str,
    frame_id: Optional[int] = None,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    embedding_config: Optional[EmbeddingConfig] = None,
    embedding_client: Optional[AzureOpenAI] = None,
    use_mock_embeddings: Optional[bool] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> EntityMatchResult:
    """Match a newly observed entity against the registry or register a new one."""
    cand_attrs = _extract_attributes(detected)
    cand_embedding, emb_source = generate_entity_embedding(
        description=detected.canonical_description,
        attributes=cand_attrs,
        category=detected.category,
        config=embedding_config,
        client=embedding_client,
        use_mock=use_mock_embeddings,
        raise_on_error=False,
    )

    all_entities = list_entities(scenario_id, db_path=db_path)
    best_entity: Optional[EntityRecord] = None
    best_score = 0.0
    best_reason = "no prior entity of matching category"

    if detected.category != "unknown":
        same_cat_entities = [e for e in all_entities if e.category == detected.category]
        for existing in same_cat_entities:
            existing_attrs = dict(existing.attributes)
            if existing.color and "color" not in existing_attrs:
                existing_attrs["color"] = existing.color
            if existing.object_type and "object_type" not in existing_attrs:
                existing_attrs["object_type"] = existing.object_type

            attr_score, attr_reasons, has_conflict = compute_attribute_compatibility(
                cand_attrs, existing_attrs
            )
            if has_conflict:
                continue

            if cand_embedding is not None and existing.embedding is not None:
                emb_sim = cosine_similarity(cand_embedding, existing.embedding)
                if attr_reasons and attr_score > 0:
                    combined = round(0.65 * emb_sim + 0.35 * attr_score, 4)
                    reason = f"embedding={emb_sim:.3f}; " + ", ".join(attr_reasons)
                else:
                    combined = round(emb_sim * 0.85, 4)
                    reason = f"embedding={emb_sim:.3f} (no confirmed attributes)"
            else:
                # Safe fallback when embeddings are unavailable: require strong attribute match
                if attr_score < 0.75:
                    continue
                combined = round(attr_score * 0.9, 4)
                reason = "attribute fallback: " + ", ".join(attr_reasons)

            if combined >= similarity_threshold and combined > best_score:
                best_score = combined
                best_entity = existing
                best_reason = reason

    if best_entity is not None:
        new_visit_count = best_entity.visit_count + 1
        zones = list(best_entity.zones_visited)
        if zone not in zones:
            zones.append(zone)
        identity_conf = round(min(1.0, (best_score + detected.confidence) / 2.0), 4)

        update_entity_observation(
            entity_id=best_entity.entity_id,
            last_seen_ts=sim_timestamp,
            last_seen_zone=zone,
            visit_count=new_visit_count,
            zones_visited=zones,
            confidence=identity_conf,
            identity_source=detected.identity_source,
            db_path=db_path,
        )

        if frame_id is not None:
            insert_entity_observation(
                scenario_id=scenario_id,
                frame_id=frame_id,
                entity_id=best_entity.entity_id,
                sim_timestamp=sim_timestamp,
                zone=zone,
                similarity_score=best_score,
                identity_confidence=identity_conf,
                identity_source=detected.identity_source,
                match_reason=best_reason,
                is_new_entity=False,
                db_path=db_path,
            )
            insert_event_log(
                scenario_id=scenario_id,
                frame_id=frame_id,
                sim_timestamp=sim_timestamp,
                zone=zone,
                entity_id=best_entity.entity_id,
                category=detected.category,
                log_message=(
                    f"Repeat observation #{new_visit_count} of {best_entity.entity_id} "
                    f"({best_reason}; source={detected.identity_source})."
                ),
                db_path=db_path,
            )

        return EntityMatchResult(
            entity_id=best_entity.entity_id,
            is_new_entity=False,
            similarity_score=best_score,
            matching_reason=best_reason,
            identity_confidence=identity_conf,
            identity_source=detected.identity_source,
            embedding_source=emb_source,
        )

    # Register new entity
    new_entity_id = _next_entity_id(scenario_id, detected.category, all_entities)
    new_record = EntityRecord(
        entity_id=new_entity_id,
        scenario_id=scenario_id,
        category=detected.category,
        canonical_description=detected.canonical_description,
        color=detected.color,
        object_type=detected.object_type,
        attributes=cand_attrs,
        first_seen_ts=sim_timestamp,
        last_seen_ts=sim_timestamp,
        first_seen_zone=zone,
        last_seen_zone=zone,
        visit_count=1,
        zones_visited=[zone],
        confidence=detected.confidence,
        identity_source=detected.identity_source,
        embedding=cand_embedding,
        embedding_source=emb_source,
    )
    insert_entity(new_record, db_path=db_path)

    reason_new = f"registered new {detected.category} entity ({best_reason})"
    if frame_id is not None:
        insert_entity_observation(
            scenario_id=scenario_id,
            frame_id=frame_id,
            entity_id=new_entity_id,
            sim_timestamp=sim_timestamp,
            zone=zone,
            similarity_score=1.0,
            identity_confidence=detected.confidence,
            identity_source=detected.identity_source,
            match_reason=reason_new,
            is_new_entity=True,
            db_path=db_path,
        )
        insert_event_log(
            scenario_id=scenario_id,
            frame_id=frame_id,
            sim_timestamp=sim_timestamp,
            zone=zone,
            entity_id=new_entity_id,
            category=detected.category,
            log_message=(
                f"Registered new entity {new_entity_id}: {detected.canonical_description} "
                f"(source={detected.identity_source})."
            ),
            db_path=db_path,
        )

    return EntityMatchResult(
        entity_id=new_entity_id,
        is_new_entity=True,
        similarity_score=1.0,
        matching_reason=reason_new,
        identity_confidence=detected.confidence,
        identity_source=detected.identity_source,
        embedding_source=emb_source,
    )
