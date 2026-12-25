"""Grounded AI Security Analyst Q&A and scenario summary service for FlytGuard AI."""

from dataclasses import dataclass, field
import json
import logging
import os
from pathlib import Path
import re
from typing import Any, Optional

from dotenv import load_dotenv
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

from app.alerts import is_genuine_observation, list_alerts_for_scenario
from app.db import (
    DEFAULT_DB_PATH,
    get_latest_telemetry,
    get_scenario,
    list_all_entities,
    list_frames,
    list_telemetry,
    query_frames,
)
from app.models import (
    DroneTelemetry,
    EntityRecord,
    EvidenceReference,
    FollowUpQuestionResponse,
    FrameRecord,
    ScenarioSummaryResponse,
    SecurityAlert,
)

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "what", "when", "where",
    "who", "why", "how", "did", "do", "does", "in", "at", "on", "to", "for",
    "of", "and", "or", "any", "there", "this", "that", "about", "with", "has",
    "have", "been", "seen", "tell", "me", "show",
}


@dataclass
class QAConfig:
    """Configuration for Azure OpenAI Q&A loaded strictly from environment."""

    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    chat_deployment: Optional[str] = None
    mock_mode: bool = False
    timeout_sec: float = 25.0

    @classmethod
    def from_env(cls, load_env_file: bool = True) -> "QAConfig":
        """Load Q&A Azure OpenAI settings from environment without hardcoding secrets."""
        if load_env_file:
            load_dotenv(override=False)

        mock_raw = os.getenv("FLYTGUARD_QA_MOCK", "false").strip().lower()
        deployment = (
            os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT", "").strip()
            or os.getenv("AZURE_OPENAI_VISION_DEPLOYMENT", "").strip()
            or None
        )
        return cls(
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").strip() or None,
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip() or None,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "").strip() or None,
            chat_deployment=deployment,
            mock_mode=mock_raw in {"1", "true", "yes", "on"},
        )

    def is_azure_configured(self) -> bool:
        """Return True if all required Azure OpenAI settings are present."""
        return bool(
            self.endpoint
            and self.api_key
            and self.api_version
            and self.chat_deployment
        )


@dataclass
class RetrievedContext:
    """Grounded database records retrieved prior to answer generation."""

    genuine_frames: list[FrameRecord] = field(default_factory=list)
    entities: list[EntityRecord] = field(default_factory=list)
    alerts: list[SecurityAlert] = field(default_factory=list)
    telemetry: Optional[DroneTelemetry] = None
    motion_skipped_count: int = 0
    vision_failed_count: int = 0
    evidence_refs: list[EvidenceReference] = field(default_factory=list)
    provenance_notes: list[str] = field(default_factory=list)


def _tokenize(text: str) -> set[str]:
    """Extract lowercase alphanumeric tokens excluding common stopwords."""
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _score_text_match(query_tokens: set[str], target_text: str) -> int:
    """Count overlapping tokens between query and target text."""
    if not query_tokens:
        return 0
    target_tokens = _tokenize(target_text)
    return len(query_tokens.intersection(target_tokens))


def retrieve_grounded_evidence(
    question: str,
    scenario_id: Optional[str] = None,
    top_k: int = 5,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> RetrievedContext:
    """Retrieve relevant frames, entities, alerts, and telemetry from SQLite.

    Strictly excludes motion_skipped and vision_failed frames from confirmed
    detection evidence.
    """
    q_tokens = _tokenize(question)
    all_frames = query_frames(scenario_id=scenario_id, db_path=db_path)

    genuine_frames: list[FrameRecord] = []
    motion_skipped_count = 0
    vision_failed_count = 0

    for fr in all_frames:
        if fr.state_source == "motion_skipped":
            motion_skipped_count += 1
        elif fr.state_source == "vision_failed":
            vision_failed_count += 1
        elif is_genuine_observation(fr):
            genuine_frames.append(fr)

    # Rank genuine frames by keyword relevance
    scored_frames = sorted(
        genuine_frames,
        key=lambda f: (
            _score_text_match(
                q_tokens,
                f"{f.zone} {f.sim_timestamp} {f.raw_description} "
                + " ".join(o.canonical_description for o in f.objects),
            ),
            f.frame_index,
        ),
        reverse=True,
    )
    selected_frames = scored_frames[:top_k]

    entities = list_all_entities(scenario_id=scenario_id, db_path=db_path)
    scored_entities = sorted(
        entities,
        key=lambda e: (
            _score_text_match(
                q_tokens,
                f"{e.entity_id} {e.category} {e.canonical_description} "
                f"{e.color or ''} {e.object_type or ''} {' '.join(e.zones_visited)}",
            ),
            e.visit_count,
        ),
        reverse=True,
    )[:top_k]

    alerts = list_alerts_for_scenario(scenario_id=scenario_id, db_path=db_path)
    scored_alerts = sorted(
        alerts,
        key=lambda a: (
            _score_text_match(
                q_tokens,
                f"{a.alert_id or ''} {a.severity} {a.zone} {a.rule_triggered} "
                f"{a.title} {a.explanation}",
            ),
            1 if a.severity == "CRITICAL" else 0,
        ),
        reverse=True,
    )[:top_k]

    telemetry = get_latest_telemetry(scenario_id=scenario_id, db_path=db_path)

    refs: list[EvidenceReference] = []
    for a in scored_alerts:
        refs.append(
            EvidenceReference(
                record_type="alert",
                record_id=a.alert_id or str(a.id),
                sim_timestamp=a.sim_timestamp,
                zone=a.zone,
                provenance=a.provenance,
                summary=f"[{a.severity}] {a.title or a.rule_triggered}: {a.explanation}",
            )
        )
    for e in scored_entities:
        refs.append(
            EvidenceReference(
                record_type="entity",
                record_id=e.entity_id,
                sim_timestamp=f"{e.first_seen_ts}..{e.last_seen_ts}",
                zone=", ".join(e.zones_visited),
                provenance=e.identity_source,
                summary=(
                    f"{e.category}: {e.canonical_description} "
                    f"(visits={e.visit_count})"
                ),
            )
        )
    for f in selected_frames:
        refs.append(
            EvidenceReference(
                record_type="frame",
                record_id=f"frame#{f.frame_index}",
                sim_timestamp=f.sim_timestamp,
                zone=f.zone,
                provenance=f.state_source,
                summary=f.raw_description or "Genuine frame observation.",
            )
        )
    if telemetry is not None:
        refs.append(
            EvidenceReference(
                record_type="telemetry",
                record_id=f"tel#{telemetry.id or 0}",
                sim_timestamp=telemetry.sim_timestamp,
                zone=telemetry.zone,
                provenance="simulated",
                summary=(
                    f"Battery {telemetry.battery_pct}%, dock={telemetry.dock_state}, "
                    f"altitude={telemetry.altitude_m}m"
                ),
            )
        )

    notes: list[str] = []
    if motion_skipped_count:
        notes.append(
            f"{motion_skipped_count} motion_skipped frame(s) excluded from new detection evidence."
        )
    if vision_failed_count:
        notes.append(
            f"{vision_failed_count} vision_failed frame(s) excluded from confirmed detections."
        )

    return RetrievedContext(
        genuine_frames=selected_frames,
        entities=scored_entities,
        alerts=scored_alerts,
        telemetry=telemetry,
        motion_skipped_count=motion_skipped_count,
        vision_failed_count=vision_failed_count,
        evidence_refs=refs,
        provenance_notes=notes,
    )


def _has_relevant_evidence(question: str, ctx: RetrievedContext) -> bool:
    """Check whether retrieved records actually contain information relevant to the question."""
    if not ctx.genuine_frames and not ctx.entities and not ctx.alerts and ctx.telemetry is None:
        return False

    q_tokens = _tokenize(question)
    if not q_tokens:
        return True

    # Generic summary/overview queries always match if any records exist
    generic_terms = {"summary", "status", "alert", "alerts", "entity", "entities", "frame", "frames", "telemetry", "battery", "happened", "report"}
    if q_tokens.intersection(generic_terms):
        return True

    corpus_parts: list[str] = []
    for f in ctx.genuine_frames:
        corpus_parts.append(f"{f.zone} {f.sim_timestamp} {f.raw_description}")
        corpus_parts.extend(o.canonical_description for o in f.objects)
    for e in ctx.entities:
        corpus_parts.append(
            f"{e.entity_id} {e.category} {e.canonical_description} {e.color or ''} {e.object_type or ''}"
        )
    for a in ctx.alerts:
        corpus_parts.append(f"{a.alert_id or ''} {a.zone} {a.title} {a.explanation} {a.rule_triggered}")
    if ctx.telemetry:
        corpus_parts.append(f"{ctx.telemetry.zone} {ctx.telemetry.dock_state}")

    corpus_tokens = _tokenize(" ".join(corpus_parts))
    return len(q_tokens.intersection(corpus_tokens)) > 0


def _build_deterministic_answer(question: str, ctx: RetrievedContext) -> str:
    """Synthesize a strictly grounded answer from retrieved SQLite evidence."""
    if not _has_relevant_evidence(question, ctx):
        return (
            "Information unavailable in recorded patrol evidence: no indexed frames, "
            "entities, or alerts match your query."
        )

    q_lower = question.lower()
    parts: list[str] = []

    if any(k in q_lower for k in ("battery", "telemetry", "dock", "altitude")):
        if ctx.telemetry is not None:
            parts.append(
                f"Simulated telemetry at {ctx.telemetry.sim_timestamp} in {ctx.telemetry.zone}: "
                f"battery {ctx.telemetry.battery_pct}%, dock state {ctx.telemetry.dock_state}, "
                f"altitude {ctx.telemetry.altitude_m}m."
            )
        else:
            parts.append("No drone telemetry snapshots are recorded.")

    if any(k in q_lower for k in ("alert", "critical", "intrusion", "anomaly", "why", "severity", "recommend")):
        if ctx.alerts:
            for a in ctx.alerts[:3]:
                parts.append(
                    f"Alert {a.alert_id} ({a.severity}, {a.rule_triggered}, source={a.provenance}) "
                    f"at {a.sim_timestamp} in {a.zone}: {a.explanation} "
                    f"Recommendation: {a.drone_recommendation}"
                )
        else:
            parts.append("No security alerts were generated for the queried records.")

    if ctx.entities and (
        not parts or any(k in q_lower for k in ("vehicle", "car", "truck", "f150", "person", "repeat", "visit", "entity", "who", "when"))
    ):
        for e in ctx.entities[:3]:
            parts.append(
                f"Entity {e.entity_id} ({e.category}, source={e.identity_source}): "
                f"{e.canonical_description}, observed {e.visit_count} time(s) "
                f"from {e.first_seen_ts} to {e.last_seen_ts} in {', '.join(e.zones_visited)}."
            )

    if not parts and ctx.genuine_frames:
        for f in ctx.genuine_frames[:3]:
            parts.append(
                f"Frame #{f.frame_index} ({f.state_source}) at {f.sim_timestamp} in {f.zone}: "
                f"{f.raw_description}"
            )

    return " ".join(parts) if parts else (
        "Information unavailable in recorded patrol evidence."
    )


def _build_llm_messages(question: str, ctx: RetrievedContext) -> list[dict[str, str]]:
    """Build grounded system and user messages containing only retrieved SQLite evidence."""
    evidence_payload = {
        "alerts": [
            {
                "alert_id": a.alert_id,
                "severity": a.severity,
                "rule": a.rule_triggered,
                "timestamp": a.sim_timestamp,
                "zone": a.zone,
                "entity_id": a.entity_id,
                "explanation": a.explanation,
                "recommendation": a.drone_recommendation,
                "provenance": a.provenance,
                "status": a.status,
            }
            for a in ctx.alerts
        ],
        "entities": [
            {
                "entity_id": e.entity_id,
                "category": e.category,
                "description": e.canonical_description,
                "first_seen": e.first_seen_ts,
                "last_seen": e.last_seen_ts,
                "visit_count": e.visit_count,
                "zones_visited": e.zones_visited,
                "identity_source": e.identity_source,
            }
            for e in ctx.entities
        ],
        "genuine_frames": [
            {
                "frame_index": f.frame_index,
                "timestamp": f.sim_timestamp,
                "zone": f.zone,
                "state_source": f.state_source,
                "description": f.raw_description,
                "objects": [o.canonical_description for o in f.objects],
            }
            for f in ctx.genuine_frames
        ],
        "telemetry": ctx.telemetry.model_dump() if ctx.telemetry else None,
        "provenance_notes": ctx.provenance_notes,
    }

    system_prompt = (
        "You are FlytGuard AI, a grounded drone security analyst. "
        "Answer ONLY using the provided JSON evidence from SQLite.\n"
        "Strict rules:\n"
        "1. Never invent vehicles, people, alerts, timestamps, or drone actions.\n"
        "2. If the evidence does not answer the question, state clearly that the information is unavailable.\n"
        "3. Cite exact timestamps, zones, entity IDs, alert IDs, and distinguish 'simulated' vs 'visual_ai' provenance.\n"
        "4. Never treat motion_skipped or vision_failed frames as confirmed detections."
    )
    user_prompt = (
        f"Question: {question}\n\n"
        f"Retrieved Evidence:\n{json.dumps(evidence_payload, ensure_ascii=False)}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def answer_security_question(
    question: str,
    scenario_id: Optional[str] = None,
    top_k: int = 5,
    config: Optional[QAConfig] = None,
    client: Optional[AzureOpenAI] = None,
    use_mock: Optional[bool] = None,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> FollowUpQuestionResponse:
    """Answer a security analyst question grounded in retrieved SQLite evidence."""
    ctx = retrieve_grounded_evidence(
        question=question,
        scenario_id=scenario_id,
        top_k=top_k,
        db_path=db_path,
    )

    cfg = config or QAConfig.from_env()
    mock_active = cfg.mock_mode if use_mock is None else use_mock

    if mock_active:
        answer_text = _build_deterministic_answer(question, ctx)
        return FollowUpQuestionResponse(
            scenario_id=scenario_id,
            question=question,
            answer=answer_text,
            answer_source="mock_llm",
            evidence=ctx.evidence_refs,
            provenance_notes=ctx.provenance_notes,
        )

    if not cfg.is_azure_configured() and client is None:
        logger.info("Azure OpenAI Q&A not configured; using deterministic evidence fallback.")
        return FollowUpQuestionResponse(
            scenario_id=scenario_id,
            question=question,
            answer=_build_deterministic_answer(question, ctx),
            answer_source="deterministic_fallback",
            evidence=ctx.evidence_refs,
            provenance_notes=ctx.provenance_notes,
        )

    # If no relevant evidence exists, return grounded unavailability without risking hallucination
    if not _has_relevant_evidence(question, ctx):
        return FollowUpQuestionResponse(
            scenario_id=scenario_id,
            question=question,
            answer=_build_deterministic_answer(question, ctx),
            answer_source="deterministic_fallback",
            evidence=ctx.evidence_refs,
            provenance_notes=ctx.provenance_notes,
        )

    try:
        azure_client = client or AzureOpenAI(
            azure_endpoint=cfg.endpoint,  # type: ignore[arg-type]
            api_key=cfg.api_key,  # type: ignore[arg-type]
            api_version=cfg.api_version,  # type: ignore[arg-type]
            timeout=cfg.timeout_sec,
            max_retries=1,
        )
        messages = _build_llm_messages(question, ctx)
        response = azure_client.chat.completions.create(
            model=cfg.chat_deployment or "gpt-4o-mini",
            temperature=0.0,
            messages=messages,  # type: ignore[arg-type]
        )
        content = response.choices[0].message.content if response.choices else None
        if not content or not content.strip():
            raise ValueError("Empty LLM response")
        return FollowUpQuestionResponse(
            scenario_id=scenario_id,
            question=question,
            answer=content.strip(),
            answer_source="azure_llm",
            evidence=ctx.evidence_refs,
            provenance_notes=ctx.provenance_notes,
        )
    except (
        AuthenticationError,
        BadRequestError,
        APITimeoutError,
        RateLimitError,
        InternalServerError,
        APIConnectionError,
        APIStatusError,
        ValueError,
        IndexError,
    ) as exc:
        logger.warning("Azure Q&A LLM failed (%s); using deterministic fallback.", type(exc).__name__)
        return FollowUpQuestionResponse(
            scenario_id=scenario_id,
            question=question,
            answer=_build_deterministic_answer(question, ctx),
            answer_source="deterministic_fallback",
            evidence=ctx.evidence_refs,
            provenance_notes=ctx.provenance_notes,
        )


def generate_scenario_summary(
    scenario_id: str,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Optional[ScenarioSummaryResponse]:
    """Generate a concise one-sentence summary derived strictly from SQLite records."""
    scen = get_scenario(scenario_id, db_path=db_path)
    frames = list_frames(scenario_id, db_path=db_path)
    if scen is None and not frames:
        return None

    entities = list_all_entities(scenario_id=scenario_id, db_path=db_path)
    alerts = list_alerts_for_scenario(scenario_id=scenario_id, db_path=db_path)

    genuine_count = sum(1 for f in frames if is_genuine_observation(f))
    skipped_count = sum(1 for f in frames if f.state_source == "motion_skipped")
    failed_count = sum(1 for f in frames if f.state_source == "vision_failed")

    scen_name = scen["name"] if scen else scenario_id
    if alerts:
        top_alert = alerts[0]
        summary = (
            f"{top_alert.title or top_alert.rule_triggered} at {top_alert.zone} "
            f"({top_alert.sim_timestamp}, {top_alert.provenance}), generating "
            f"{len(alerts)} {top_alert.severity} alert(s) across {len(frames)} indexed frame(s)."
        )
    else:
        zones = sorted({f.zone for f in frames})
        zone_text = ", ".join(zones) if zones else "monitored zones"
        summary = (
            f"Scenario '{scen_name}' indexed {len(frames)} frame(s) in {zone_text} "
            f"and tracked {len(entities)} entity record(s) with 0 security alerts."
        )

    return ScenarioSummaryResponse(
        scenario_id=scenario_id,
        summary=summary,
        frames_count=len(frames),
        genuine_frames_count=genuine_count,
        motion_skipped_count=skipped_count,
        vision_failed_count=failed_count,
        entities_count=len(entities),
        alerts_count=len(alerts),
    )
