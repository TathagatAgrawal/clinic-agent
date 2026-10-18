"""Application settings and typed loaders for the YAML policy files in ``config/``.

Environment-level settings (database URL, secrets, LLM keys) come from :class:`Settings`.
Clinic data and policies (booking windows, routing thresholds, user-facing copy) live in versioned
YAML files and are loaded into typed Pydantic models so that misconfiguration fails at startup.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_DIR = REPO_ROOT / "config"


class Settings(BaseSettings):
    """Environment-driven settings.

    Values are read from environment variables (case-insensitive) and an optional ``.env`` file.

    Attributes:
        database_url: SQLAlchemy URL of the PostgreSQL database.
        session_secret: Secret used to derive CSRF tokens.
        environment: Deployment environment; controls cookie flags and log rendering.
        clinic_timezone: IANA time zone used for scheduling rules and display.
        config_dir: Directory containing the YAML policy files.
        llm_enabled: Master switch for LLM use; when false the zero-LLM path is used everywhere.
        gemini_api_key: Gemini API key; empty means the LLM is unavailable.
        llm_model: Primary LLM model name.
        llm_fallback_model: Lighter model used when the primary is over quota.
        llm_rpm_limit: In-process requests-per-minute guard for LLM calls.
        llm_rpd_limit: In-process requests-per-day guard for LLM calls.
        llm_timeout_seconds: Per-call LLM timeout.
        embedding_model: fastembed model identifier used for semantic matching.
        embedding_cache_dir: Where downloaded embedding model files are cached.
        prompts_dir: Directory of versioned prompt files.
        routing_policy_file: Active routing policy file in ``config_dir`` (policies are versioned).
        log_level: Root log level.
    """

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    database_url: str = "postgresql+psycopg://localhost/clinic_agent"
    session_secret: str = "dev-only-insecure-secret"
    environment: Literal["dev", "test", "prod"] = "dev"
    clinic_timezone: str = "Asia/Kolkata"
    config_dir: Path = DEFAULT_CONFIG_DIR

    llm_enabled: bool = True
    gemini_api_key: str = ""
    llm_model: str = "gemini-3.5-flash-lite"
    llm_fallback_model: str = "gemini-3.1-flash-lite"
    llm_rpm_limit: int = 8
    llm_rpd_limit: int = 200
    llm_timeout_seconds: float = 15.0

    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_cache_dir: Path = REPO_ROOT / ".cache" / "fastembed"
    prompts_dir: Path = REPO_ROOT / "prompts"
    routing_policy_file: str = "routing_policy.v4.yaml"
    log_level: str = "INFO"

    @property
    def llm_available(self) -> bool:
        """Whether LLM calls may be attempted at all.

        Returns:
            True if the master switch is on and an API key is configured.
        """
        return self.llm_enabled and bool(self.gemini_api_key)


def validate_for_environment(settings: Settings) -> None:
    """Refuse unsafe configuration in production.

    Args:
        settings: The settings to check.

    Raises:
        RuntimeError: If ``ENVIRONMENT=prod`` is used with a missing, default or short session
            secret.
    """
    if settings.environment == "prod" and (
        settings.session_secret == "dev-only-insecure-secret" or len(settings.session_secret) < 32
    ):
        raise RuntimeError(
            "SESSION_SECRET must be set to a random value of at least 32 characters in production"
        )


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance.

    Returns:
        The cached :class:`Settings` object.
    """
    return Settings()


class ClinicInfo(BaseModel):
    """Clinic identity and patient-facing constants."""

    name: str
    emergency_number: str
    arrival_instructions: str
    address: str = ""
    phone: str = ""
    opening_hours: str = ""


class SchedulingPolicy(BaseModel):
    """Slot generation and offer policy."""

    slot_grid_minutes: int = Field(gt=0)
    min_lead_minutes: int = Field(ge=0)
    horizon_days: int = Field(gt=0)
    initial_search_days: int = Field(gt=0)
    offer_ttl_minutes: int = Field(gt=0)
    max_offers: int = Field(gt=0)
    max_offers_per_doctor: int = Field(gt=0)
    min_offer_separation_minutes: int = Field(ge=0)


class BookingPolicy(BaseModel):
    """Patient-facing booking, cancellation and follow-up rules."""

    patient_change_cutoff_hours: int = Field(ge=0)
    max_active_future_appointments: int = Field(gt=0)
    followup_window_days: int = Field(gt=0)


class IntakePolicy(BaseModel):
    """Limits and triggers for the intake form and clarification step."""

    concern_min_chars: int
    concern_max_chars: int
    clarification_answer_max_chars: int
    vague_text_max_chars: int
    vague_text_max_words: int
    abandon_after_hours: int
    submissions_per_hour: int


class NoticeVersions(BaseModel):
    """Current versions of consent notices shown to patients."""

    ai_intake_notice: str


class AppointmentTypeConfig(BaseModel):
    """An appointment type definition seeded into the database."""

    code: str
    name: str
    duration_minutes: int = Field(gt=0)
    buffer_minutes: int = Field(ge=0)
    is_followup: bool = False


class ClinicConfig(BaseModel):
    """Contents of ``config/clinic.yaml``."""

    clinic: ClinicInfo
    scheduling: SchedulingPolicy
    booking_policy: BookingPolicy
    intake: IntakePolicy
    notice_versions: NoticeVersions
    appointment_types: list[AppointmentTypeConfig]


class SpecialtyThresholds(BaseModel):
    """Thresholds for confidence-gated specialty selection."""

    tau_high: float
    tau_low: float
    margin_over_default: float
    delta_include: float
    age_boost: float
    exemplar_top_k: int


class DoctorWeights(BaseModel):
    """Weights of the doctor ranking score components."""

    spec: float
    focus: float
    early: float
    load: float
    lang: float


class SlotSelectionPolicy(BaseModel):
    """Parameters of slot candidate selection and diversification."""

    candidate_doctors: int
    preference_bonus: float
    earliness_bonus: float


class RerankPolicy(BaseModel):
    """Settings of the optional LLM re-rank stage."""

    enabled: bool = False
    ambiguity_margin: float
    max_shortlist: int
    min_confidence: Literal["low", "medium", "high"]


class RouterPolicy(BaseModel):
    """Which specialty router runs and the parameters of the trained classifier.

    Attributes:
        kind: ``similarity`` (example-phrase scoring with thresholds) or ``classifier`` (trained,
            calibrated model; falls back to ``similarity`` if its artifact is unusable).
        artifact: Classifier artifact path without extension, relative to the repository root.
        p_min: Minimum calibrated probability for choosing a specialist.
        delta_include: A second specialist is included when within this probability of the first.
    """

    kind: Literal["similarity", "classifier"] = "similarity"
    artifact: str = "models/routing_classifier.v1"
    p_min: float = 0.7
    delta_include: float = 0.05


class RoutingPolicy(BaseModel):
    """Contents of ``config/routing_policy.v1.yaml``; changing values means a new version file."""

    version: str
    router: RouterPolicy = RouterPolicy()
    specialty: SpecialtyThresholds
    doctor_weights: DoctorWeights
    slots: SlotSelectionPolicy
    rerank: RerankPolicy


class CopyConfig(BaseModel):
    """Contents of ``config/copy.yaml``: user-facing text that is not clinical guidance."""

    messages: dict[str, str]


def _read_yaml(path: Path) -> dict[str, Any]:
    """Read a YAML file into a dictionary.

    Args:
        path: Location of the YAML file.

    Returns:
        The parsed top-level mapping.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the top level of the file is not a mapping.
    """
    with path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"{path} must contain a YAML mapping at the top level")
    return data


@lru_cache
def get_clinic_config() -> ClinicConfig:
    """Load and validate ``clinic.yaml``.

    Returns:
        The cached clinic configuration.
    """
    return ClinicConfig.model_validate(_read_yaml(get_settings().config_dir / "clinic.yaml"))


@lru_cache
def get_routing_policy() -> RoutingPolicy:
    """Load and validate the active routing policy file (``ROUTING_POLICY_FILE``).

    Returns:
        The cached routing policy.
    """
    settings = get_settings()
    return RoutingPolicy.model_validate(
        _read_yaml(settings.config_dir / settings.routing_policy_file)
    )


@lru_cache
def get_copy() -> CopyConfig:
    """Load and validate ``copy.yaml``.

    Returns:
        The cached user-facing copy.
    """
    return CopyConfig.model_validate(_read_yaml(get_settings().config_dir / "copy.yaml"))
