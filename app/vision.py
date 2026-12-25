"""Azure OpenAI Vision client and structured frame analysis for FlytGuard AI."""

import base64
from dataclasses import dataclass
import json
import logging
import os
from pathlib import Path
import time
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
from pydantic import ValidationError

from app.models import (
    DetectedEntity,
    DroneTelemetry,
    StateSource,
    VisionAnalysisResult,
)

logger = logging.getLogger(__name__)


class VisionConfigurationError(Exception):
    """Raised when required Azure OpenAI Vision environment variables are missing."""


class VisionAnalysisError(Exception):
    """Raised when Azure OpenAI Vision analysis fails or returns invalid output."""


@dataclass
class VisionConfig:
    """Configuration for Azure OpenAI Vision loaded strictly from environment."""

    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    api_version: Optional[str] = None
    vision_deployment: Optional[str] = None
    mock_mode: bool = False
    timeout_sec: float = 30.0
    max_retries: int = 2
    retry_backoff_sec: float = 0.5

    @classmethod
    def from_env(cls, load_env_file: bool = True) -> "VisionConfig":
        """Load configuration from environment variables without hardcoding secrets."""
        if load_env_file:
            load_dotenv(override=False)

        mock_raw = os.getenv("FLYTGUARD_VISION_MOCK", "false").strip().lower()
        return cls(
            endpoint=os.getenv("AZURE_OPENAI_ENDPOINT", "").strip() or None,
            api_key=os.getenv("AZURE_OPENAI_API_KEY", "").strip() or None,
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "").strip() or None,
            vision_deployment=os.getenv("AZURE_OPENAI_VISION_DEPLOYMENT", "").strip()
            or None,
            mock_mode=mock_raw in {"1", "true", "yes", "on"},
        )

    def validate_for_azure(self) -> None:
        """Ensure all required Azure OpenAI Vision settings are present."""
        missing = []
        if not self.endpoint:
            missing.append("AZURE_OPENAI_ENDPOINT")
        if not self.api_key:
            missing.append("AZURE_OPENAI_API_KEY")
        if not self.api_version:
            missing.append("AZURE_OPENAI_API_VERSION")
        if not self.vision_deployment:
            missing.append("AZURE_OPENAI_VISION_DEPLOYMENT")
        if missing:
            raise VisionConfigurationError(
                f"Missing required Azure OpenAI configuration: {', '.join(missing)}"
            )


def _read_image_bytes(image: Path | str | bytes) -> bytes:
    """Load image bytes from a file path or validate raw bytes."""
    if isinstance(image, (bytes, bytearray)):
        data = bytes(image)
        if not data:
            raise VisionAnalysisError("Image bytes must not be empty.")
        return data

    path = Path(image)
    if not path.exists() or not path.is_file():
        raise VisionAnalysisError(f"Image file not found: {path}")
    data = path.read_bytes()
    if not data:
        raise VisionAnalysisError(f"Image file is empty: {path}")
    return data


def _strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences around JSON output."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def _build_vision_prompt(
    sim_timestamp: str,
    zone: str,
    telemetry: Optional[DroneTelemetry | dict[str, Any]],
) -> str:
    """Build a grounded, anti-hallucination prompt for drone security frame analysis."""
    tel_dict: dict[str, Any] = {}
    if isinstance(telemetry, DroneTelemetry):
        tel_dict = telemetry.model_dump()
    elif isinstance(telemetry, dict):
        tel_dict = telemetry

    tel_context = json.dumps(
        {
            "sim_timestamp": sim_timestamp,
            "zone": zone,
            "altitude_m": tel_dict.get("altitude_m"),
            "battery_pct": tel_dict.get("battery_pct"),
            "dock_state": tel_dict.get("dock_state"),
            "gimbal_yaw": tel_dict.get("gimbal_yaw"),
        },
        ensure_ascii=False,
    )

    return (
        "You are FlytGuard AI, an autonomous drone security vision analyst. "
        "Analyze ONLY what is visibly present in this image.\n"
        f"Frame context: {tel_context}\n\n"
        "Strict rules:\n"
        "1. Identify visible people, vehicles, animals, drones, or relevant security objects.\n"
        "2. Do NOT invent or assume objects that are not clearly visible in the image.\n"
        "3. If the scene is unclear or empty, set category to 'unknown' and use low confidence.\n"
        "4. Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "objects": [{"category": "vehicle|person|animal|drone|object|unknown", '
        '"canonical_description": "...", "color": "... or null", '
        '"object_type": "... or null", "confidence": 0.0}],\n'
        '  "category": "vehicle|person|animal|drone|object|unknown",\n'
        '  "description": "Concise factual description of visible scene",\n'
        '  "confidence": 0.0,\n'
        '  "activity": "observed activity or none",\n'
        f'  "zone": "{zone}",\n'
        '  "risk_indicators": ["list of visible risk indicators, or empty"],\n'
        '  "reasoning_summary": "Brief grounded rationale"\n'
        "}"
    )


def _mock_vision_response(sim_timestamp: str, zone: str) -> VisionAnalysisResult:
    """Return an explicit mock result when mock mode is enabled for local testing."""
    return VisionAnalysisResult(
        objects=[],
        category="unknown",
        description=(
            f"Mock vision analysis for {zone} at {sim_timestamp} "
            "(no real Azure OpenAI Vision call was made)."
        ),
        confidence=0.0,
        activity="mock_inspection",
        zone=zone,
        risk_indicators=[],
        reasoning_summary=(
            "Explicit local mock mode active; results are synthetic placeholders "
            "and not real AI visual detections."
        ),
        vlm_called=False,
        state_source="mock_vision",
    )


def analyze_frame_with_vision(
    image: Path | str | bytes,
    sim_timestamp: str,
    zone: str,
    telemetry: Optional[DroneTelemetry | dict[str, Any]] = None,
    config: Optional[VisionConfig] = None,
    client: Optional[AzureOpenAI] = None,
    use_mock: Optional[bool] = None,
) -> VisionAnalysisResult:
    """Analyze a single frame using Azure OpenAI Vision or explicit mock mode."""
    cfg = config or VisionConfig.from_env()
    mock_active = cfg.mock_mode if use_mock is None else use_mock

    # Validate image input even in mock mode so missing/empty images fail fast
    image_bytes = _read_image_bytes(image)

    if mock_active:
        logger.info(
            "Vision mock mode active for zone=%s sim_timestamp=%s; skipping Azure API call.",
            zone,
            sim_timestamp,
        )
        return _mock_vision_response(sim_timestamp=sim_timestamp, zone=zone)

    cfg.validate_for_azure()

    azure_client = client or AzureOpenAI(
        azure_endpoint=cfg.endpoint,  # type: ignore[arg-type]
        api_key=cfg.api_key,  # type: ignore[arg-type]
        api_version=cfg.api_version,  # type: ignore[arg-type]
        timeout=cfg.timeout_sec,
        max_retries=0,
    )

    encoded_image = base64.b64encode(image_bytes).decode("ascii")
    prompt = _build_vision_prompt(
        sim_timestamp=sim_timestamp,
        zone=zone,
        telemetry=telemetry,
    )

    last_error: Optional[Exception] = None
    attempts = cfg.max_retries + 1

    for attempt in range(1, attempts + 1):
        try:
            logger.info(
                "Calling Azure OpenAI Vision deployment=%s zone=%s sim_timestamp=%s attempt=%d/%d",
                cfg.vision_deployment,
                zone,
                sim_timestamp,
                attempt,
                attempts,
            )
            response = azure_client.chat.completions.create(
                model=cfg.vision_deployment,  # type: ignore[arg-type]
                temperature=0.0,
                response_format={"type": "json_object"},
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/jpeg;base64,{encoded_image}"
                                },
                            },
                        ],
                    }
                ],
            )
            raw_content = response.choices[0].message.content if response.choices else None
            if not raw_content:
                raise VisionAnalysisError("Azure OpenAI Vision returned empty content.")

            cleaned = _strip_json_fences(raw_content)
            parsed_json = json.loads(cleaned)

            # Enforce visual_ai provenance on all detected objects
            raw_objects = parsed_json.get("objects", [])
            validated_objects: list[DetectedEntity] = []
            for obj in raw_objects:
                obj_payload = dict(obj)
                obj_payload["identity_source"] = "visual_ai"
                validated_objects.append(DetectedEntity(**obj_payload))

            parsed_json["objects"] = [o.model_dump() for o in validated_objects]
            parsed_json.setdefault("zone", zone)
            parsed_json["vlm_called"] = True
            parsed_json["state_source"] = "visual_ai"

            return VisionAnalysisResult.model_validate(parsed_json)

        except (AuthenticationError, BadRequestError) as exc:
            logger.error(
                "Non-retryable Azure OpenAI Vision error for zone=%s sim_timestamp=%s: %s",
                zone,
                sim_timestamp,
                type(exc).__name__,
            )
            raise VisionAnalysisError(
                f"Azure OpenAI Vision authentication or request error: {type(exc).__name__}"
            ) from exc

        except (
            APITimeoutError,
            RateLimitError,
            InternalServerError,
            APIConnectionError,
            APIStatusError,
        ) as exc:
            last_error = exc
            logger.warning(
                "Transient Azure OpenAI Vision error (%s) on attempt %d/%d for zone=%s",
                type(exc).__name__,
                attempt,
                attempts,
                zone,
            )
            if attempt < attempts:
                time.sleep(cfg.retry_backoff_sec * attempt)

        except (json.JSONDecodeError, ValidationError, KeyError, IndexError) as exc:
            logger.error(
                "Invalid JSON or schema from Azure OpenAI Vision for zone=%s: %s",
                zone,
                type(exc).__name__,
            )
            raise VisionAnalysisError(
                f"Invalid Vision model response: {type(exc).__name__}"
            ) from exc

    raise VisionAnalysisError(
        f"Azure OpenAI Vision failed after {attempts} attempts: {type(last_error).__name__}"
    ) from last_error
