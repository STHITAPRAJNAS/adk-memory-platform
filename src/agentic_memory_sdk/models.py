from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, Field


class UpperConceptType(str, Enum):
    """
    Layer 0 Platform Upper Ontology & Cognitive Memory Taxonomy mandatory for all apps:
      - ACTOR (`p:Actor`): Who (people, users, customers, merchants, teams, organizations, agents)
      - OBJECT (`p:Object`): What physical or digital system/asset (services, DBs, SKUs, warehouses, tools)
      - EVENT (`p:Event`): What happened (orders, shipments, incidents, transactions, deployments)
      - CONCEPT (`p:Concept`): General domain concepts, tiers, categories, and states
      - PREFERENCE (`p:UserPreference`): Personal user preferences & persona traits (`user:{tenant}:{user_id}`)
      - GUARDRAIL (`p:PolicyGuardrail`): Hard constraints, safety boundaries, compliance rules ("what must not happen")
      - HYPOTHESIS (`p:WorkingHypothesis`): Epistemic memory—unconfirmed theories or beliefs (never invalidates confirmed functional facts)
      - LESSON (`p:EpisodicLesson`): Reflexion/experiential memory—user corrections, postmortem lessons, pitfalls to avoid
      - GOAL (`p:ProspectiveGoal`): Prospective memory—active goals, SLAs, pending follow-ups, and deferred intentions
      - METRIC (`p:QuantitativeMetric`): Measurable KPIs, thresholds, financial figures, and latency/error observations
      - LOCATION (`p:SpatialLocation`): Physical or logical locations, venues, and coordinates
      - CANDIDATE (`p:CandidateConcept`): Bucket-2 emergent overflow quarantine class
    """

    ACTOR = "p:Actor"
    OBJECT = "p:Object"
    EVENT = "p:Event"
    CONCEPT = "p:Concept"
    PREFERENCE = "p:UserPreference"
    GUARDRAIL = "p:PolicyGuardrail"
    HYPOTHESIS = "p:WorkingHypothesis"
    LESSON = "p:EpisodicLesson"
    GOAL = "p:ProspectiveGoal"
    METRIC = "p:QuantitativeMetric"
    LOCATION = "p:SpatialLocation"
    CANDIDATE = "p:CandidateConcept"


class MemoryScope(str, Enum):
    """
    Smart memory sharing & visibility scope determined during extraction/classification:
      - AUTO: Inferred automatically from TBox class, confidence, and app governance tier
      - EPHEMERAL: Short-lived chitchat/acknowledgment; skipped from graph & pruned in cleanup
      - USER_GLOBAL: Shared across ALL agent apps for the SAME `user_id` (`user:{tenant}:{user_id}`)
      - APP_PRIVATE: Isolated to a single agent app (`app:{tenant}:{app}`)
      - DOMAIN_SHARED: Shared across all apps and users subscribed to the same domain (`domain:{tenant}:{domain}`)
      - TENANT_GLOBAL: Shared across all apps and users in the tenant (`global:{tenant}:core`)
    """

    AUTO = "auto"
    EPHEMERAL = "ephemeral"
    USER_GLOBAL = "user_global"
    APP_PRIVATE = "app_private"
    DOMAIN_SHARED = "domain_shared"
    TENANT_GLOBAL = "tenant_global"


class GovernanceTier(str, Enum):
    """Progressive governance tiers scaling strictness with blast radius."""

    TIER0_AUTO = "tier0_auto"                  # Zero-config, app-private only
    TIER1_APP_TYPED = "tier1_app_typed"        # Custom app schema, app-private
    TIER2_DOMAIN_SHARED = "tier2_domain_shared"  # Shared domain pack + app overflow
    TIER3_ENTERPRISE_CORE = "tier3_enterprise_core"  # Read-only reference data for agents

    @classmethod
    def _missing_(cls, value: object) -> "GovernanceTier | None":
        if not isinstance(value, str):
            return None
        norm = value.strip().lower()
        aliases = {
            "auto": cls.TIER0_AUTO,
            "tier0": cls.TIER0_AUTO,
            "tier0_auto": cls.TIER0_AUTO,
            "app_private": cls.TIER1_APP_TYPED,
            "app_typed": cls.TIER1_APP_TYPED,
            "tier1": cls.TIER1_APP_TYPED,
            "tier1_app_typed": cls.TIER1_APP_TYPED,
            "domain_shared": cls.TIER2_DOMAIN_SHARED,
            "tier2": cls.TIER2_DOMAIN_SHARED,
            "tier2_domain_shared": cls.TIER2_DOMAIN_SHARED,
            "enterprise_core": cls.TIER3_ENTERPRISE_CORE,
            "global_core": cls.TIER3_ENTERPRISE_CORE,
            "tier3": cls.TIER3_ENTERPRISE_CORE,
            "tier3_enterprise_core": cls.TIER3_ENTERPRISE_CORE,
        }
        return aliases.get(norm)


class ExtractionMode(str, Enum):
    """
    Controls when LLM ontology extraction & graph mutation occur:
      - HOT: Extracts entities and bi-temporal facts immediately during `add_events_to_memory`.
      - SLEEP_TIME: Hot path (<10ms, zero LLM cost) only scrubs PII and embeds raw episodes
        with `extraction_pending=True`; `run_memory_maintenance()` batch-extracts the knowledge
        graph asynchronously every N turns or during idle sleep-time compute windows.
    """

    HOT = "hot"
    SLEEP_TIME = "sleep_time"


class ExtractionProfile(str, Enum):
    """
    Per-application MemoryETL extraction strategy profile:
      - FULL_ONTOLOGY: Full Stratified TBox + Two-Bucket Bi-Temporal Graph + Dual-Fidelity Episodic/Cue Anchors.
      - DISCRETE_FACTS: Fast discrete episodic & cue-anchor distillation with cognitive reconciliation (skips ABox graph LLM call).
      - PREFERENCES_ONLY: Extracts and persists user-global preferences & cognitive guardrails/lessons/goals while skipping transient domain objects.
      - ROLLING_SUMMARY: Maintains episodic turns plus an incrementally updated `[ROLLING_SESSION_SUMMARY]` per session without ABox graph writes.
      - CUSTOM_SCHEMA: Restricts ontology extraction strictly to the app's declared `custom_classes` & `custom_relations` (zero emergent overflow).
    """

    FULL_ONTOLOGY = "full_ontology"
    DISCRETE_FACTS = "discrete_facts"
    PREFERENCES_ONLY = "preferences_only"
    ROLLING_SUMMARY = "rolling_summary"
    CUSTOM_SCHEMA = "custom_schema"


class HarmonicQueryMode(str, Enum):
    """
    Dual-Fidelity Cue-Anchored Tier-1 indexing & retrieval channel selector:
      - PRIMARY_ONLY: Search only primary episode embeddings.
      - CUE_ONLY: Search only `cue_anchors` embeddings and dereference linked episodes.
      - BOTH: Search both primary embeddings and `cue_anchors` plus lexical Okapi BM25
        hybrid channel, merged via Weighted Reciprocal Rank Fusion (RRF).
    """

    PRIMARY_ONLY = "primary_only"
    CUE_ONLY = "cue_only"
    BOTH = "both"


class RetrievalStrategy(str, Enum):
    """
    Controls single-pass Weighted-RRF retrieval vs. multi-step iterative / GRPO policy retrieval:
      - HARMONIC_RRF: Single-pass Weighted RRF over primary embeddings, cue anchors, and Okapi BM25.
      - ITERATIVE_POLICY: Multi-step control loop (`INIT_RETRIEVE` -> `EXPAND` cue/session frontier /
        `RE_QUERY` relative pointers / `STOP`) returning both memories and `retrieval_trace`.
      - GRPO_POLICY: Neural PyTorch Group Relative Policy Optimization (`GRPORetrievalController`)
        policy balancing multi-hop recall against prompt token budget and redundancy.
    """

    HARMONIC_RRF = "harmonic_rrf"
    ITERATIVE_POLICY = "iterative_policy"
    GRPO_POLICY = "grpo_policy"


class RelationRule(BaseModel):
    """TBox relationship predicate definition with domain, range, and cardinality rules."""

    predicate: str
    domain_class: str = "owl:Thing"
    range_class: str = "owl:Thing"
    is_functional: bool = False  # True = at most 1 active target (triggers bi-temporal invalidation)
    is_transitive: bool = False  # True = transitive closure traversal supported
    description: str = ""


class DomainPackSpec(BaseModel):
    """Layer 1 Federated Domain Pack published by domain stewards (e.g., payments@v2.1)."""

    pack_id: str  # e.g., "payments@v2.1"
    domain_name: str  # e.g., "payments"
    version: str = "1.0.0"
    classes: dict[str, str] = Field(
        default_factory=dict,
        description="Mapping of class_name -> parent_class_name (e.g., {'Microservice': 'p:Object'})",
    )
    disjoint_classes: list[tuple[str, str]] = Field(default_factory=list)
    relations: dict[str, RelationRule] = Field(default_factory=dict)
    synonyms: dict[str, list[str]] = Field(
        default_factory=dict,
        description="Optional mapping of canonical class/predicate name -> business synonyms (e.g. from Apache Ossie)",
    )
    certified: bool = Field(
        default=False,
        description="Whether this Domain Pack has been certified by a domain expert or ontology steward",
    )
    certified_by: str | None = None


class MemoryRetentionPolicy(BaseModel):
    """
    Configurable per-app memory lifecycle, TTL, and recency-decay policy
    (comparable to AWS Bedrock AgentCore LTM TTL & cognitive forgetting curves).
    """

    default_episode_ttl_days: int | None = Field(
        default=None,
        description="Optional default TTL (days) for ordinary episodic memories (None = retain indefinitely)",
    )
    hypothesis_ttl_days: int = Field(
        default=14,
        ge=1,
        description="Auto-expire unconfirmed p:WorkingHypothesis records after this many days",
    )
    completed_goal_ttl_days: int = Field(
        default=30,
        ge=1,
        description="Auto-expire resolved/completed p:ProspectiveGoal records after this many days",
    )
    enable_recency_decay: bool = Field(
        default=True,
        description="Apply temporal decay/activation weighting to non-pinned memories during ranking",
    )
    decay_model: Literal["exponential", "act_r"] = Field(
        default="exponential",
        description="Temporal activation model: 'exponential' creation half-life or 'act_r' Petrov (2006) power-law rehearsal + importance",
    )
    decay_half_life_days: float = Field(
        default=30.0,
        gt=0.0,
        description="Half-life (in days) for non-pinned episodic exponential recency decay",
    )
    recency_boost_weight: float = Field(
        default=0.15,
        ge=0.0,
        le=1.0,
        description="Blend weight w in [0, 1] for `semantic_score * (1 - w) + temporal_signal * w`",
    )
    record_read_rehearsal: bool = Field(
        default=True,
        description="Record bounded O(1) read-rehearsal presentation timestamps when episodes are recalled",
    )
    act_r_decay_d: float = Field(
        default=0.5,
        gt=0.0,
        le=1.5,
        description="ACT-R power-law decay exponent d (standard Anderson value = 0.5)",
    )
    act_r_threshold_tau: float = Field(
        default=-4.5,
        description="ACT-R retrieval threshold tau in log-seconds activation units",
    )
    act_r_noise_s: float = Field(
        default=1.2,
        gt=0.0,
        description="ACT-R Boltzmann logistic activation noise scale s",
    )
    act_r_importance_weight: float = Field(
        default=1.5,
        ge=0.0,
        le=5.0,
        description="Weight beta multiplying intrinsic cognitive importance offset (I_i - 0.5)",
    )
    act_r_promote_min_accesses: int = Field(
        default=3,
        ge=2,
        description="Minimum presentation count n >= 2 required for Auto-Dreaming ACT-R core memory promotion",
    )
    act_r_promote_threshold: float = Field(
        default=-4.5,
        description="Minimum total ACT-R activation B_i required for Auto-Dreaming core memory promotion",
    )
    act_r_archive_threshold: float | None = Field(
        default=None,
        description="Optional ACT-R cold-archival threshold; old non-pinned episodes with B_i < threshold are cold-archived",
    )
    act_r_archive_min_age_days: float = Field(
        default=30.0,
        ge=0.0,
        description="Minimum episode age in days before ACT-R cold archival can apply",
    )


class FewShotExtractionExample(BaseModel):
    """
    Vertex AI Memory Bank-style customizable few-shot extraction example
    injected into the TBox extraction prompt for higher domain precision.
    """

    input_text: str
    expected_entities: list[dict[str, Any]] = Field(default_factory=list)
    expected_facts: list[dict[str, Any]] = Field(default_factory=list)
    notes: str = ""


class AppMemoryManifest(BaseModel):
    """
    Developer-facing Ontology-as-Code registration manifest for any ADK agent app.
    Supports zero-config (Tier 0), app-scoped Pydantic types (Tier 1), and shared Domain Packs (Tier 2).
    """

    tenant_id: str
    app_name: str
    governance_tier: GovernanceTier = GovernanceTier.TIER0_AUTO
    subscribed_domain_packs: list[str] = Field(default_factory=list)
    custom_classes: dict[str, str] = Field(
        default_factory=dict,
        description="App-local classes mapped to UpperConceptType or parent class",
    )
    custom_relations: list[RelationRule] = Field(default_factory=list)
    allow_emergent_overflow: bool = True
    min_domain_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    extraction_mode: ExtractionMode = ExtractionMode.HOT
    extraction_profile: ExtractionProfile = ExtractionProfile.FULL_ONTOLOGY
    enable_content_hash_dedup: bool = Field(
        default=True,
        description="Short-circuit duplicate turn ingestion via SHA-256 content hash before embedding/LLM calls",
    )
    retention_policy: MemoryRetentionPolicy = Field(default_factory=MemoryRetentionPolicy)
    custom_extraction_topics: list[str] = Field(
        default_factory=list,
        description="Optional domain-specific topics/instructions guiding what the extractor prioritizes",
    )
    few_shot_examples: list[FewShotExtractionExample] = Field(
        default_factory=list,
        description="Optional few-shot extraction examples injected into the LLM TBox prompt",
    )
    max_rpm: int = 600
    max_active_vertices: int = 500_000


def _default_layer0_relations() -> dict[str, RelationRule]:
    """
    Battle-tested Layer 0 Universal Relations active out-of-the-box for every agent
    (even in Zero-Config TIER0_AUTO mode without any Domain Pack).
    """
    return {
        "RELATED_TO": RelationRule(
            predicate="RELATED_TO",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="General associative link or quarantined overflow relation",
        ),
        "PREFERS": RelationRule(
            predicate="PREFERS",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="User-scoped preference shared across apps for the same user",
        ),
        "HAS_STATUS": RelationRule(
            predicate="HAS_STATUS",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=True,
            description="Current lifecycle status (functional: supersedes prior status)",
        ),
        "ASSIGNED_TO": RelationRule(
            predicate="ASSIGNED_TO",
            domain_class="owl:Thing",
            range_class="p:Actor",
            is_functional=True,
            description="Current primary assignee/owner (functional: supersedes prior assignee)",
        ),
        "OWNED_BY": RelationRule(
            predicate="OWNED_BY",
            domain_class="owl:Thing",
            range_class="p:Actor",
            is_functional=True,
            description="Primary owning team or actor (functional)",
        ),
        "LOCATED_IN": RelationRule(
            predicate="LOCATED_IN",
            domain_class="owl:Thing",
            range_class="p:Object",
            is_functional=True,
            description="Primary location or deployment environment (functional)",
        ),
        "DEPENDS_ON": RelationRule(
            predicate="DEPENDS_ON",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            is_transitive=True,
            description="Upstream dependency (transitive across multi-hop chains)",
        ),
        "PART_OF": RelationRule(
            predicate="PART_OF",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            is_transitive=True,
            description="Compositional hierarchy (transitive)",
        ),
        "CAUSED_BY": RelationRule(
            predicate="CAUSED_BY",
            domain_class="p:Event",
            range_class="owl:Thing",
            is_functional=False,
            description="Root-cause causal link from an Event to an Object/Event/Actor",
        ),
        "MUST_NOT_EXECUTE": RelationRule(
            predicate="MUST_NOT_EXECUTE",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="Hard negative constraint or prohibited action (PolicyGuardrail)",
        ),
        "REQUIRES_APPROVAL_FOR": RelationRule(
            predicate="REQUIRES_APPROVAL_FOR",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="Compliance or human-in-the-loop approval gate (PolicyGuardrail)",
        ),
        "CONSTRAINED_BY_POLICY": RelationRule(
            predicate="CONSTRAINED_BY_POLICY",
            domain_class="owl:Thing",
            range_class="p:PolicyGuardrail",
            is_functional=False,
            description="Links an actor, service, or workflow to a governing PolicyGuardrail",
        ),
        "HYPOTHESIZES_CAUSE": RelationRule(
            predicate="HYPOTHESIZES_CAUSE",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="Tentative, unconfirmed root-cause hypothesis (never invalidates confirmed functional facts)",
        ),
        "ASSUMES_STATE": RelationRule(
            predicate="ASSUMES_STATE",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="Probabilistic belief or working assumption pending verification",
        ),
        "LEARNED_FROM_FAILURE": RelationRule(
            predicate="LEARNED_FROM_FAILURE",
            domain_class="owl:Thing",
            range_class="p:EpisodicLesson",
            is_functional=False,
            description="Experiential lesson or postmortem insight learned from a prior failure",
        ),
        "AVOIDS_PITFALL": RelationRule(
            predicate="AVOIDS_PITFALL",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="Known operational pitfall or anti-pattern to avoid",
        ),
        "CORRECTED_BY_USER": RelationRule(
            predicate="CORRECTED_BY_USER",
            domain_class="owl:Thing",
            range_class="p:EpisodicLesson",
            is_functional=False,
            description="Explicit user correction overriding a prior agent mistake",
        ),
        "HAS_PENDING_GOAL": RelationRule(
            predicate="HAS_PENDING_GOAL",
            domain_class="owl:Thing",
            range_class="p:ProspectiveGoal",
            is_functional=False,
            description="Active prospective goal, follow-up intention, or SLA commitment",
        ),
        "HAS_GOAL_STATUS": RelationRule(
            predicate="HAS_GOAL_STATUS",
            domain_class="p:ProspectiveGoal",
            range_class="p:Concept",
            is_functional=True,
            description="Current prospective goal lifecycle state (PENDING -> IN_PROGRESS -> COMPLETED)",
        ),
        "BLOCKED_BY": RelationRule(
            predicate="BLOCKED_BY",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=False,
            description="Dependency or condition blocking a prospective goal or task",
        ),
        "MEASURED_AT_VALUE": RelationRule(
            predicate="MEASURED_AT_VALUE",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=True,
            description="Current measured value of a QuantitativeMetric (functional: new reading supersedes old reading)",
        ),
        "HAS_THRESHOLD": RelationRule(
            predicate="HAS_THRESHOLD",
            domain_class="owl:Thing",
            range_class="owl:Thing",
            is_functional=True,
            description="Configured SLA or alert threshold for a QuantitativeMetric (functional)",
        ),
    }


class CompiledTBox(BaseModel):
    """Compiled Terminological Box governing an app's runtime extraction and SHACL-lite validation."""

    version: str = "1.0.0"
    governance_tier: GovernanceTier = GovernanceTier.TIER0_AUTO
    extraction_mode: ExtractionMode = ExtractionMode.HOT
    extraction_profile: ExtractionProfile = ExtractionProfile.FULL_ONTOLOGY
    enable_content_hash_dedup: bool = True
    allow_emergent_overflow: bool = True
    min_domain_confidence: float = 0.85
    classes: dict[str, str] = Field(
        default_factory=lambda: {c.value: "owl:Thing" for c in UpperConceptType}
    )
    disjoint_classes: list[tuple[str, str]] = Field(default_factory=list)
    relations: dict[str, RelationRule] = Field(default_factory=_default_layer0_relations)
    retention_policy: MemoryRetentionPolicy = Field(default_factory=MemoryRetentionPolicy)
    custom_extraction_topics: list[str] = Field(default_factory=list)
    few_shot_examples: list[FewShotExtractionExample] = Field(default_factory=list)

    def is_subclass_of(self, child_cls: str, target_parent_cls: str) -> bool:
        """Checks RDFS subClassOf hierarchy transitively (e.g. Microservice -> SoftwareAsset -> Asset -> p:Object)."""
        if target_parent_cls in ("owl:Thing", child_cls):
            return True
        visited: set[str] = set()
        curr = child_cls
        while curr in self.classes and curr not in visited:
            visited.add(curr)
            parent = self.classes[curr]
            if parent == target_parent_cls or parent == "owl:Thing" and target_parent_cls == "owl:Thing":
                return True
            curr = parent
        return False

    def resolve_upper_class(self, cls_name: str) -> str:
        """Resolves the root Layer 0 UpperConceptType for any class in the hierarchy."""
        upper_values = {c.value for c in UpperConceptType}
        if cls_name in upper_values:
            return cls_name
        visited: set[str] = set()
        curr = cls_name
        while curr in self.classes and curr not in visited:
            visited.add(curr)
            parent = self.classes[curr]
            if parent in upper_values:
                return parent
            curr = parent
        return UpperConceptType.CONCEPT.value


class PlatformTenantContext(BaseModel):
    """Resolved security, namespace, and ontology context for a single ADK invocation."""

    tenant_id: str
    app_name: str
    user_id: str
    app_private_namespace: str
    write_namespace: str
    read_namespaces: list[str]
    tbox: CompiledTBox
    max_rpm: int = 600
    max_active_vertices: int = 500_000

    @property
    def user_private_namespace(self) -> str:
        """Cross-app user namespace (`user:{tenant_id}:{user_id}`) shared across apps for this specific user."""
        return f"user:{self.tenant_id}:{self.user_id}"


class EpisodicRecord(BaseModel):
    """Tier 1 Immutable Episodic Memory record."""

    episode_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str
    app_name: str
    user_id: str
    session_id: str
    namespace: str
    author: str
    content_text: str
    primary_abstraction: str = Field(
        default="",
        description="Concise 6-10 word entity-anchored canonical topic phrase distilled for indexing",
    )
    cue_anchors: list[str] = Field(
        default_factory=list,
        description="Many-to-many 2-5 word '[Main Entity] + [Key Aspect]' semantic hooks bridging related memories",
    )
    score: float = Field(
        default=0.0,
        description="Normalized Weighted-RRF or retrieval relevance score in [0.0, 1.0]",
    )
    embedding: list[float] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    expires_at: str | None = Field(
        default=None,
        description="Optional ISO-8601 expiration timestamp for TTL enforcement",
    )
    access_count: int = Field(
        default=1,
        ge=1,
        description="Cumulative ACT-R presentations n >= 1 (initial encoding + read/write rehearsals)",
    )
    last_accessed_at: str | None = Field(
        default=None,
        description="ISO-8601 UTC timestamp of most recent rehearsal presentation",
    )
    importance_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Deterministic or caller-supplied intrinsic cognitive importance prior I_i in [0.0, 1.0]",
    )
    metadata: dict[str, Any] = Field(default_factory=dict)


class ExtractedEntity(BaseModel):
    """Candidate entity extracted from conversation or tool output."""

    canonical_name: str = Field(description="Normalized canonical entity name")
    entity_class: str = Field(description="Target Ontology TBox class name")
    summary: str = Field(description="1-2 sentence atomic description of the entity")
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    scope: MemoryScope = Field(
        default=MemoryScope.AUTO,
        description="Target sharing scope (auto, user_global, app_private, domain_shared)",
    )
    epistemic_status: Literal["CONFIRMED", "HYPOTHESIS", "REFUTED"] = Field(
        default="CONFIRMED",
        description="Epistemic certainty of the fact; HYPOTHESIS never invalidates CONFIRMED functional edges",
    )
    expires_at: str | None = Field(
        default=None,
        description="Optional ISO-8601 TTL expiration timestamp for this fact",
    )


class ExtractedFact(BaseModel):
    """Candidate relationship fact extracted from conversation or tool output."""

    source_entity: str
    source_class: str
    predicate: str
    target_entity: str
    target_class: str
    fact_summary: str
    confidence: float = Field(default=0.9, ge=0.0, le=1.0)
    valid_from: str | None = Field(
        default=None,
        validation_alias=AliasChoices("valid_from", "valid_from_iso", "t_valid"),
    )
    scope: MemoryScope = Field(
        default=MemoryScope.AUTO,
        description="Target sharing scope (auto, user_global, app_private, domain_shared)",
    )
    epistemic_status: Literal["CONFIRMED", "HYPOTHESIS", "REFUTED"] = Field(
        default="CONFIRMED",
        description="Epistemic certainty of the fact; HYPOTHESIS never invalidates CONFIRMED functional edges",
    )
    expires_at: str | None = Field(
        default=None,
        description="Optional ISO-8601 TTL expiration timestamp for this fact",
    )


class ExtractionPayload(BaseModel):
    """
    Complete structured output from an OntologyExtractorAdapter.
    Combines LLM-based turn classification (`is_ephemeral_chitchat`) with
    scoped entity and bi-temporal fact extraction in a single LLM pass.
    """

    is_ephemeral_chitchat: bool = Field(
        default=False,
        description=(
            "True if the transcript is purely social pleasantries, greetings, or terminal sign-offs "
            "with zero durable factual, procedural, or preference value."
        ),
    )
    classification_reason: str = Field(
        default="",
        description="Brief explanation if classified as ephemeral chitchat or special scope",
    )
    primary_abstraction: str = Field(
        default="",
        description="Concise 6-10 word self-contained topic abstraction including specific entity/domain context",
    )
    cue_anchors: list[str] = Field(
        default_factory=list,
        description="1-4 distinct 2-5 word '[Main Entity] + [Key Aspect]' semantic cue anchors covering facets beyond primary_abstraction",
    )
    entities: list[ExtractedEntity] = Field(default_factory=list)
    facts: list[ExtractedFact] = Field(default_factory=list)


class GraphVertexUpsert(BaseModel):
    """Canonical vertex representation for both the Seed Index and Graph KB."""

    vertex_id: str
    tenant_id: str
    namespace: str
    entity_class: str
    upper_class: str
    canonical_name: str
    summary: str
    embedding: list[float] = Field(default_factory=list)
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @staticmethod
    def deterministic_id(
        tenant_id: str, namespace: str, entity_class: str, canonical_name: str
    ) -> str:
        """
        Deterministic UUIDv5/SHA-256 canonical vertex ID.
        Prevents duplicate vertex creation under concurrent multi-agent race conditions.
        """
        norm = f"{tenant_id}:{namespace}:{entity_class}:{canonical_name.strip().lower()}"
        digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
        return f"v_{tenant_id}_{digest}"


class GraphEdgeMutation(BaseModel):
    """Bi-temporal directed relationship edge mutation in the ABox."""

    edge_id: str
    tenant_id: str
    namespace: str
    source_vertex_id: str
    target_vertex_id: str
    predicate: str
    fact_summary: str
    is_functional: bool
    confidence: float
    source_episode_id: str
    source_app: str
    user_id: str
    t_valid: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    t_invalid: str = "ACTIVE"
    t_created: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    reinforcement_count: int = 1


class GraphFactReadResult(BaseModel):
    """Active or point-in-time historical edge returned during subgraph expansion."""

    source_name: str
    source_class: str = "p:Concept"
    predicate: str
    target_name: str
    target_class: str = "p:Concept"
    fact_summary: str
    t_valid: str
    t_invalid: str
    namespace: str
    source_episode_id: str = ""
    confidence: float = 1.0
    reinforcement_count: int = 1


class ReasoningTraceStep(BaseModel):
    """Tier 3 Procedural Memory step capturing an ADK agent's tool call and touched entities."""

    step_index: int
    tool_name: str
    tool_input_summary: str
    tool_output_summary: str
    touched_vertex_ids: list[str] = Field(default_factory=list)
    status: Literal["SUCCESS", "ERROR", "FALLBACK"] = "SUCCESS"


class PlaybookRecord(BaseModel):
    """
    Redis Iris-inspired Tier 3 Semantic Playbook Record.
    Caches proven, reusable multi-step resolution workflows and tool sequences
    so agents can resolve recurring intents with lower latency and fewer LLM tokens.
    """

    playbook_id: str = Field(default_factory=lambda: f"pb_{uuid.uuid4().hex[:12]}")
    tenant_id: str
    namespace: str
    app_name: str
    trigger_intent: str
    workflow_steps: list[str] = Field(default_factory=list)
    resolution_summary: str
    embedding: list[float] = Field(default_factory=list)
    success_count: int = 1
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class OutboxOperation(BaseModel):
    """Transactional Outbox item ensuring eventual consistency between Vector/Seed DB and Graph DB."""

    outbox_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    tenant_id: str
    operation_type: Literal["UPSERT_GRAPH_BATCH", "RECORD_TRACE", "PURGE_LINEAGE"]
    payload: dict[str, Any]
    status: str = "PENDING"
    attempts: int = 0
    last_error: str | None = None
    next_retry_at: str | None = None


class OntologyAuditLogEntry(BaseModel):
    """
    Immutable Schema Provenance record tracking every ontology registration,
    LLM-assisted review modification, and bottom-up overflow evolution.
    """

    audit_id: str = Field(default_factory=lambda: f"aud_{uuid.uuid4().hex[:12]}")
    tenant_id: str
    target_id: str  # pack_id or app_name
    action: Literal[
        "REGISTER_DOMAIN_PACK",
        "REGISTER_APP_MANIFEST",
        "LLM_REVIEW_AND_REFINE",
        "AUTO_EVOLVE_FROM_OVERFLOW",
        "CERTIFY_DOMAIN_PACK",
        "INDUCE_DOMAIN_PACK",
    ]
    previous_version: str = "0.0.0"
    new_version: str = "1.0.0"
    added_or_modified_classes: dict[str, str] = Field(default_factory=dict)
    added_or_modified_relations: dict[str, dict[str, Any]] = Field(default_factory=dict)
    modifications_summary: list[str] = Field(default_factory=list)
    triggered_by: str = "platform_steward"
    source_episode_ids: list[str] = Field(default_factory=list)
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class MemoryRevisionRecord(BaseModel):
    """
    Immutable memory revision audit record (comparable to Vertex AI Memory Bank Revisions).
    Tracks every ADD, UPDATE, RESOLVE, DELETE, EXPIRE, or MANUAL_EDIT event on a memory.
    """

    revision_id: str = Field(default_factory=lambda: f"rev_{uuid.uuid4().hex[:12]}")
    tenant_id: str
    app_name: str
    user_id: str
    memory_id: str
    action: Literal[
        "ADD",
        "UPDATE",
        "RESOLVE",
        "DELETE",
        "EXPIRE",
        "MANUAL_EDIT",
        "PROMOTE_HYPOTHESIS",
        "GRAPH_FACT_INVALIDATE",
        "PLAYBOOK_DELETE",
        "AUTO_DREAM_PLAYBOOK",
        "CONSOLIDATE_CONCEPT",
        "PROMOTE_ACT_R",
        "ARCHIVE_ACT_R",
        "GDPR_PURGE",
    ]
    previous_content: str | None = None
    new_content: str | None = None
    reason: str = ""
    actor: str = "memory_service"
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class WorkingMemoryBlock(BaseModel):
    """
    Letta / MemGPT-style self-editable Core Working Memory Block.
    Allows an agent (or operator via the Console UI) to pin, replace, or append
    structured working scratchpad state that is always injected into recall context.
    """

    block_id: str = Field(default_factory=lambda: f"blk_{uuid.uuid4().hex[:10]}")
    tenant_id: str
    app_name: str
    user_id: str
    label: str = Field(description="Short block identifier, e.g. 'human_profile', 'active_task', 'guardrails'")
    value: str = Field(default="", description="Current text contents of the working memory block")
    max_chars: int = Field(default=2000, ge=64, le=32000)
    updated_by: str = "agent"
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())


class ReconciliationDecision(BaseModel):
    """
    Mem0 / Vertex AI Memory Bank-style free-text memory reconciliation decision
    for non-functional cognitive memories (UserPreference, ProspectiveGoal, WorkingHypothesis, EpisodicLesson).
    """

    action: Literal["ADD", "UPDATE", "RESOLVE", "DELETE", "NOOP"]
    target_episode_id: str | None = None
    merged_content: str | None = None
    reason: str = ""


class HarmonicCueAnchorRecord(BaseModel):
    """
    Many-to-Many Cue Anchor Index Entry.
    Maps a compact semantic facet (`[Main Entity] + [Key Aspect]`) and its dense embedding
    to one or more primary `EpisodicRecord` IDs within a strictly isolated `(tenant_id, app_name, user_id)` scope.
    """

    cue_id: str
    tenant_id: str
    app_name: str
    user_id: str
    namespace: str
    cue_text: str
    embedding: list[float] = Field(default_factory=list)
    linked_episode_ids: list[str] = Field(default_factory=list)
    updated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    @staticmethod
    def deterministic_id(tenant_id: str, app_name: str, user_id: str, cue_text: str) -> str:
        norm = " ".join(cue_text.strip().lower().split())
        raw = f"{tenant_id}:{app_name}:{user_id}:{norm}"
        return f"cue_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


class PolicyRetrievalDecision(BaseModel):
    """
    Iterative retrieval policy decision (`EXPAND` | `RE_QUERY` | `STOP`).
    """

    action: Literal["EXPAND", "RE_QUERY", "STOP"]
    reason: str = ""
    confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    frontier_ids: list[str] = Field(default_factory=list)
    new_query: str = ""


class PolicyRetrievalStep(BaseModel):
    """
    Single step in an iterative policy retrieval trace for observability & auditing.
    """

    step: int
    action: Literal[
        "DECOMPOSE_QUERY",
        "INIT_RETRIEVE",
        "EXPAND",
        "RE_QUERY",
        "STOP",
        "HYDRATE_PARENTS",
        "HYDRATE_NEIGHBORS",
        "RELEVANCE_FILTER",
    ]
    query: str
    working_set_count: int
    frontier_size: int
    added_ids: list[str] = Field(default_factory=list)
    reason: str = ""
    confidence: float = 1.0
    duration_ms: float = 0.0


class TopicalSegment(BaseModel):
    """
    Coherent multi-turn topical conversation episode produced by `TopicalConversationSegmenter`.
    """

    segment_index: int
    topic: str
    turn_indices: list[int] = Field(default_factory=list)
    combined_text: str
    shift_reason: str = ""


class DecomposedQueryPlan(BaseModel):
    """
    Pre-retrieval multi-query and exact-phrase decomposition plan (`HarmonicQueryDecomposer`).
    """

    original_query: str
    sub_queries: list[str] = Field(default_factory=list)
    exact_phrases: list[str] = Field(default_factory=list)
    is_compound: bool = False


class DocumentSectionEntry(BaseModel):
    """
    Hierarchical factual or procedural memory entry distilled from a structured document.
    """

    section_title: str
    hierarchy_path: str
    memory_type: Literal["factual", "procedural"] = "factual"
    primary_abstraction: str
    cue_anchors: list[str] = Field(default_factory=list)
    content_text: str
    workflow_steps: list[str] = Field(default_factory=list)
    summary: str = ""


class DocumentIngestionReport(BaseModel):
    """
    Summary report returned by `CompositeMemoryService.ingest_document`.
    """

    document_title: str
    format_detected: str
    sections_processed: int
    factual_memories_ingested: int
    procedural_playbooks_registered: int
    episode_ids: list[str] = Field(default_factory=list)
    playbook_ids: list[str] = Field(default_factory=list)


BackgroundTaskStatus = Literal["QUEUED", "RUNNING", "RETRYING", "SUCCEEDED", "FAILED"]
BackgroundTaskType = Literal[
    "INGEST_EVENTS",
    "INGEST_DOCUMENT",
    "RECORD_TRACE",
    "AUTO_DREAM_CYCLE",
    "OUTBOX_FLUSH",
    "ONTOLOGY_EVOLVE",
]


class AutoDreamConfig(BaseModel):
    """
    Configuration for the built-in Auto-Dreaming (Sleep-Time Cognitive Consolidation)
    and Managed Background Task Supervisor.
    """

    enabled: bool = True
    interval_sec: float = Field(default=300.0, gt=0.05)
    write_trigger_threshold: int = Field(
        default=12,
        ge=1,
        description="Automatically wakes an Auto-Dreaming consolidation cycle after N writes accumulate.",
    )
    min_episodes_to_compact: int = Field(default=4, ge=2)
    min_overflow_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    synthesize_playbooks_from_traces: bool = True
    min_trace_support_for_playbook: int = Field(default=2, ge=1)
    auto_evolve_overflow: bool = False
    auto_evolve_min_support: int = Field(default=2, ge=1)
    auto_evolve_min_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    extract_atomic_facts_on_dream: bool = False
    enable_act_r_lifecycle: bool = Field(
        default=True,
        description="Run ACT-R activation-driven core memory auto-promotion and optional cold archival during Auto-Dreaming",
    )
    act_r_promote_min_accesses: int | None = Field(
        default=None,
        ge=2,
        description="Optional override for retention_policy.act_r_promote_min_accesses during Auto-Dreaming",
    )
    act_r_promote_threshold: float | None = Field(
        default=None,
        description="Optional override for retention_policy.act_r_promote_threshold during Auto-Dreaming",
    )
    act_r_archive_threshold: float | None = Field(
        default=None,
        description="Optional override for retention_policy.act_r_archive_threshold during Auto-Dreaming",
    )
    act_r_archive_min_age_days: float | None = Field(
        default=None,
        ge=0.0,
        description="Optional override for retention_policy.act_r_archive_min_age_days during Auto-Dreaming",
    )
    advisory_lock_id: int = 8842102026


class AutoDreamReport(BaseModel):
    """
    Structured telemetry report returned by a 7-stage Auto-Dreaming consolidation cycle.
    """

    dream_id: str = Field(default_factory=lambda: f"drm_{uuid.uuid4().hex[:12]}")
    triggered_by: str = "manual"
    tenant_filter: str | None = None
    app_filter: str | None = None
    skipped_due_to_lock: bool = False
    sleep_time_extracted_batches: int = 0
    sleep_time_extracted_episodes: int = 0
    atomic_facts_distilled: int = 0
    outbox_flushed: int = 0
    pruned_ephemeral_episodes: int = 0
    expired_ttl_episodes: int = 0
    compacted_raw_episodes: int = 0
    summaries_created: int = 0
    pruned_low_confidence_overflow_edges: int = 0
    synthesized_playbooks: int = 0
    auto_evolved_apps: list[str] = Field(default_factory=list)
    overflow_recommendations: list[dict[str, Any]] = Field(default_factory=list)
    synthesized_entity_dossiers: int = 0
    act_r_promoted_episodes: int = 0
    act_r_archived_episodes: int = 0
    duration_ms: float = 0.0
    completed_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class BackgroundTaskRecord(BaseModel):
    """
    Auditable lifecycle record for every app-managed background task
    (async ingestion, trace persistence, outbox flush, or Auto-Dreaming cycle).
    """

    task_id: str = Field(default_factory=lambda: f"tsk_{uuid.uuid4().hex[:14]}")
    task_type: BackgroundTaskType
    tenant_id: str = "*"
    app_name: str = "*"
    user_id: str = "system"
    status: BackgroundTaskStatus = "QUEUED"
    attempts: int = 0
    max_attempts: int = 3
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    started_at: str | None = None
    finished_at: str | None = None
    duration_ms: float = 0.0
    payload_summary: dict[str, Any] = Field(default_factory=dict)
    result: dict[str, Any] = Field(default_factory=dict)
    last_error: str | None = None


class ActiveSessionTurn(BaseModel):
    """Single durable working-window conversation event stored in `SessionStoreAdapter`."""

    event_id: str = Field(default_factory=lambda: f"ev_{uuid.uuid4().hex[:12]}")
    author: str = "user"
    role: str = "user"
    text: str = ""
    timestamp: float = Field(default_factory=lambda: datetime.now(timezone.utc).timestamp())
    state_delta: dict[str, Any] = Field(default_factory=dict)
    raw_event_json: dict[str, Any] | None = None


class ManagedSessionRecord(BaseModel):
    """
    Durable multi-pod Active Session & Working-Window Record backing both Google ADK
    `CompositeAdkSessionService` (`BaseSessionService`) and LangGraph `CompositeLangGraphCheckpointer`.
    """

    session_id: str
    tenant_id: str
    app_name: str
    user_id: str
    state: dict[str, Any] = Field(default_factory=dict)
    events: list[ActiveSessionTurn] = Field(default_factory=list)
    rolling_summary: str = ""
    compacted_event_count: int = 0
    consolidated_event_count: int = 0
    revision: int = 0
    created_at: float = Field(default_factory=lambda: datetime.now(timezone.utc).timestamp())
    last_update_time: float = Field(
        default_factory=lambda: datetime.now(timezone.utc).timestamp()
    )
    expires_at: float | None = None
    checkpoint_blob_b64: str | None = None


class IntentRouteSpec(BaseModel):
    """Registered fast embedding-based intent route mapping user intents to sub-agents, tools, or playbooks."""

    route_id: str = Field(default_factory=lambda: f"rt_{uuid.uuid4().hex[:10]}")
    tenant_id: str = "t1"
    app_name: str = "*"
    intent_name: str
    utterances: list[str] = Field(default_factory=list)
    target_handler: str = Field(
        description="Target sub-agent name, tool name, or workflow identifier"
    )
    min_similarity: float = Field(default=0.72, ge=0.0, le=1.0)
    utterance_embeddings: list[list[float]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class SemanticCacheEntry(BaseModel):
    """
    Fact-aware, tenant- & user-isolated semantic Q&A cache entry with bi-temporal entity
    and user-revision watermark tracking so stale answers are automatically evicted on state mutation.
    """

    cache_id: str = Field(default_factory=lambda: f"sc_{uuid.uuid4().hex[:12]}")
    tenant_id: str
    app_name: str
    user_id: str
    query_text: str
    query_embedding: list[float] = Field(default_factory=list)
    response_text: str
    referenced_entities: list[str] = Field(default_factory=list)
    distinguishing_tokens: list[str] = Field(default_factory=list)
    scope_watermark: int = 0
    tenant_watermark: int = 0
    app_watermark: int = 0
    entity_watermarks: dict[str, int] = Field(default_factory=dict)
    created_at: float = Field(default_factory=lambda: datetime.now(timezone.utc).timestamp())
    expires_at: float | None = None
    hit_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class IntentRouteDecision(BaseModel):
    """Unified sub-10ms classification across registered Intent Routes, Tier-3 Playbooks, and Fact-Aware Semantic Cache."""

    query: str
    recommended_action: Literal[
        "SERVE_CACHE", "EXECUTE_PLAYBOOK", "DELEGATE_ROUTE", "FULL_REASONING"
    ] = "FULL_REASONING"
    confidence: float = 0.0
    matched_route: dict[str, Any] | None = None
    matched_playbook: dict[str, Any] | None = None
    cache_hit: dict[str, Any] | None = None
    stale_cache_evicted: bool = False
    latency_ms: float = 0.0


class HydratedPromptResponse(BaseModel):
    """
    Single-call token-budgeted prompt hydration payload merging all 5 context layers:
    1) Working Memory Blocks, 2) Matched Procedural Playbooks, 3) Bi-Temporal Knowledge Graph,
    4) Dual-Fidelity Recency-Weighted Episodes, and 5) Rolling Session Summary + Active Verbatim Turns.
    """

    tenant_id: str
    app_name: str
    user_id: str
    session_id: str | None = None
    query: str
    system_instruction: str
    messages: list[dict[str, str]] = Field(default_factory=list)
    estimated_tokens: int = 0
    token_budget: int = 2000
    truncated: bool = False
    layers_included: list[str] = Field(default_factory=list)
    cache_hit: dict[str, Any] | None = None
    route_decision: IntentRouteDecision | None = None
