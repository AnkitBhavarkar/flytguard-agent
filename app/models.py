"""Domain and API Pydantic data models for FlytGuard AI."""

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


SeverityLevel = Literal["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
AlertStatus = Literal["OPEN", "ACKNOWLEDGED", "RESOLVED"]
EntityCategory = Literal["vehicle", "person", "animal", "drone", "object", "unknown"]
StateSource = Literal[
    "visual_ai",
    "mock_vision",
    "pending_vision",
    "vision_failed",
    "motion_skipped",
    "simulated",
]
IdentitySource = Literal["visual_ai", "mock_vision", "simulated", "registry_match"]
EmbeddingSource = Literal["azure_embedding", "mock_embedding", "unavailable"]


class DroneTelemetry(BaseModel):
    """Simulated or observed drone telemetry snapshot."""

    id: Optional[int] = None
    scenario_id: str = Field(..., min_length=1)
    sim_timestamp: str = Field(..., min_length=1)
    latitude: float
    longitude: float
    altitude_m: float = Field(..., ge=0.0, description="Altitude in meters (non-negative).")
    gimbal_yaw: float
    battery_pct: int = Field(..., ge=0, le=100, description="Battery percentage (0-100).")
    dock_state: str = Field(..., min_length=1)
    zone: str = Field(..., min_length=1)


class DetectedEntity(BaseModel):
    """Entity detected within a frame or simulated event."""

    category: EntityCategory
    canonical_description: str = Field(..., min_length=1)
    color: Optional[str] = None
    object_type: Optional[str] = None
    confidence: float = Field(..., ge=0.0, le=1.0, description="Detection confidence (0-1).")
    identity_source: IdentitySource = "visual_ai"


class VisionAnalysisResult(BaseModel):
    """Structured output returned by Azure OpenAI Vision (or explicit mock mode)."""

    objects: list[DetectedEntity] = Field(default_factory=list)
    category: EntityCategory = "unknown"
    description: str = ""
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    activity: str = "none"
    zone: str = Field(..., min_length=1)
    risk_indicators: list[str] = Field(default_factory=list)
    reasoning_summary: str = ""
    vlm_called: bool = False
    state_source: StateSource = "pending_vision"


class FrameAnalysis(BaseModel):
    """Result of motion-gated frame analysis."""

    raw_description: str = ""
    objects: list[DetectedEntity] = Field(default_factory=list)
    vlm_called: bool = False
    state_source: StateSource = "motion_skipped"
    motion_score: float = Field(default=0.0, ge=0.0)
    embedding: Optional[list[float]] = None


class FrameRecord(BaseModel):
    """Persistent frame index record combining telemetry, motion gating, and provenance."""

    id: Optional[int] = None
    scenario_id: str = Field(..., min_length=1)
    frame_index: int = Field(..., ge=0)
    sim_timestamp: str = Field(..., min_length=1)
    zone: str = Field(..., min_length=1)
    altitude_m: float = Field(..., ge=0.0)
    gimbal_yaw: float
    battery_pct: int = Field(..., ge=0, le=100)
    dock_state: str = Field(..., min_length=1)
    motion_score: float = Field(default=0.0, ge=0.0)
    vlm_called: bool = False
    state_source: StateSource
    raw_description: str = ""
    objects: list[DetectedEntity] = Field(default_factory=list)
    thumbnail_path: Optional[str] = None
    embedding: Optional[list[float]] = None
    created_at: Optional[str] = None


class EntityRecord(BaseModel):
    """Persistent canonical entity in the cross-frame entity registry."""

    id: Optional[int] = None
    entity_id: str = Field(..., min_length=1)
    scenario_id: str = Field(..., min_length=1)
    category: EntityCategory
    canonical_description: str = Field(..., min_length=1)
    color: Optional[str] = None
    object_type: Optional[str] = None
    attributes: dict[str, Any] = Field(default_factory=dict)
    first_seen_ts: str = Field(..., min_length=1)
    last_seen_ts: str = Field(..., min_length=1)
    first_seen_zone: Optional[str] = None
    last_seen_zone: Optional[str] = None
    visit_count: int = Field(default=1, ge=1)
    zones_visited: list[str] = Field(default_factory=list)
    confidence: float = Field(..., ge=0.0, le=1.0)
    identity_source: IdentitySource
    embedding: Optional[list[float]] = None
    embedding_source: EmbeddingSource = "unavailable"


class EntityMatchResult(BaseModel):
    """Explainable outcome of matching a detected object against the entity registry."""

    entity_id: str = Field(..., min_length=1)
    is_new_entity: bool
    similarity_score: float = Field(..., ge=0.0, le=1.0)
    matching_reason: str = Field(..., min_length=1)
    identity_confidence: float = Field(..., ge=0.0, le=1.0)
    identity_source: IdentitySource
    embedding_source: EmbeddingSource = "unavailable"


class SecurityAlert(BaseModel):
    """Deterministic security alert with telemetry-aware recommendation."""

    id: Optional[int] = None
    alert_id: Optional[str] = None
    scenario_id: str = Field(..., min_length=1)
    frame_id: Optional[int] = None
    sim_timestamp: str = Field(..., min_length=1)
    zone: str = Field(..., min_length=1)
    alert_type: str = "SECURITY_RULE"
    severity: SeverityLevel
    rule_triggered: str = Field(..., min_length=1)
    title: str = ""
    explanation: str = ""
    alert_message: str = Field(..., min_length=1)
    entity_id: Optional[str] = None
    evidence_frame_ids: list[int] = Field(default_factory=list)
    drone_recommendation: str = Field(..., min_length=1)
    undock_suppressed: bool = False
    provenance: StateSource = "simulated"
    status: AlertStatus = "OPEN"
    dedup_key: Optional[str] = None
    created_at: Optional[str] = None


class SimulateEventRequest(BaseModel):
    """Request payload for injecting a simulated event into a scenario."""

    scenario_id: str = Field(..., min_length=1)
    sim_timestamp: str = Field(..., min_length=1)
    zone: str = Field(..., min_length=1)
    telemetry: DroneTelemetry
    detected_entities: list[DetectedEntity] = Field(default_factory=list)
    notes: Optional[str] = None


class FollowUpQuestionRequest(BaseModel):
    """Request payload for agentic follow-up Q&A over patrol history."""

    scenario_id: Optional[str] = None
    question: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        """Ensure the question contains non-whitespace characters."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty or whitespace")
        return stripped


class EvidenceReference(BaseModel):
    """Grounded database record reference supporting a Q&A answer."""

    record_type: Literal["frame", "entity", "alert", "telemetry"]
    record_id: str
    sim_timestamp: Optional[str] = None
    zone: Optional[str] = None
    provenance: Optional[str] = None
    summary: str


class FollowUpQuestionResponse(BaseModel):
    """Response payload for grounded security analyst Q&A."""

    scenario_id: Optional[str] = None
    question: str
    answer: str
    answer_source: Literal["azure_llm", "mock_llm", "deterministic_fallback"]
    evidence: list[EvidenceReference] = Field(default_factory=list)
    provenance_notes: list[str] = Field(default_factory=list)


class ScenarioSummaryResponse(BaseModel):
    """Concise, record-derived summary for a processed scenario."""

    scenario_id: str
    summary: str
    frames_count: int = Field(..., ge=0)
    genuine_frames_count: int = Field(..., ge=0)
    motion_skipped_count: int = Field(..., ge=0)
    vision_failed_count: int = Field(..., ge=0)
    entities_count: int = Field(..., ge=0)
    alerts_count: int = Field(..., ge=0)
    summary_source: Literal["deterministic_records"] = "deterministic_records"
