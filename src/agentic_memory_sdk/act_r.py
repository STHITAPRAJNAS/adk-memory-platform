"""
Petrov (2006) Bounded-O(1) Hybrid ACT-R Base-Level Activation & Intrinsic Importance Engine.

Implements John Anderson's ACT-R Base-Level Learning equation paired with Alexander Petrov's
(2006) constant-space hybrid power-law approximation and a deterministic cognitive importance
prior:

  1. Exact Recent Rehearsal Sum (`k <= 16` most recent presentation timestamps):
       S_recent = sum_{j=1..m} max(t_now - t_j, dt_min)^(-d)

  2. Closed-Form Older Presentation Integral (`n > m`, zero unbounded history growth):
       S_older  = ((n - m) * (T_n^(1 - d) - T_m^(1 - d))) / ((1 - d) * (T_n - T_m))
     with continuous limits at `d -> 1` and `T_n -> T_m`.

  3. Total Log-Odds Activation & Boltzmann Retrieval Probability:
       B_i(t_now)     = ln(S_recent + S_older) + beta * (I_i - 0.5)
       P_recall(B_i)  = 1 / (1 + exp(-(B_i - tau) / s))
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Iterable, Sequence, TypeGuard

from pydantic import BaseModel, Field

from .models import EpisodicRecord, UpperConceptType

_COGNITIVE_MARKER_ALIASES: dict[str, str] = {
    "guardrail": UpperConceptType.GUARDRAIL.value,
    "policy_guardrail": UpperConceptType.GUARDRAIL.value,
    UpperConceptType.GUARDRAIL.value.lower(): UpperConceptType.GUARDRAIL.value,
    "lesson": UpperConceptType.LESSON.value,
    "episodic_lesson": UpperConceptType.LESSON.value,
    UpperConceptType.LESSON.value.lower(): UpperConceptType.LESSON.value,
    "preference": UpperConceptType.PREFERENCE.value,
    "user_preference": UpperConceptType.PREFERENCE.value,
    UpperConceptType.PREFERENCE.value.lower(): UpperConceptType.PREFERENCE.value,
    "goal": UpperConceptType.GOAL.value,
    "prospective_goal": UpperConceptType.GOAL.value,
    UpperConceptType.GOAL.value.lower(): UpperConceptType.GOAL.value,
    "metric": UpperConceptType.METRIC.value,
    "quantitative_metric": UpperConceptType.METRIC.value,
    UpperConceptType.METRIC.value.lower(): UpperConceptType.METRIC.value,
    "hypothesis": UpperConceptType.HYPOTHESIS.value,
    "working_hypothesis": UpperConceptType.HYPOTHESIS.value,
    UpperConceptType.HYPOTHESIS.value.lower(): UpperConceptType.HYPOTHESIS.value,
}


def _is_finite_number(val: Any) -> TypeGuard[int | float]:
    """Returns True strictly for finite int/float values (excluding booleans, NaN, and Inf)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


class ActRActivationResult(BaseModel):
    """Computed ACT-R activation and Boltzmann recall probability for a single episode."""

    base_level_b: float = Field(
        description="Unshifted Petrov (2006) hybrid base-level log activation ln(S_recent + S_older)"
    )
    importance_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Intrinsic cognitive importance prior I_i in [0.0, 1.0]",
    )
    importance_offset: float = Field(
        description="Additive activation prior beta * (I_i - 0.5)"
    )
    total_activation: float = Field(
        description="Total ACT-R activation B_i = base_level_b + importance_offset"
    )
    retrieval_probability: float = Field(
        ge=0.0,
        le=1.0,
        description="Boltzmann logistic recall probability 1 / (1 + exp(-(B_i - tau) / s))",
    )
    access_count: int = Field(
        ge=1,
        description="Total cumulative presentations n >= 1 (initial encoding + rehearsals)",
    )
    stored_recent_count: int = Field(
        ge=1,
        description="Number of exact recent presentation timestamps m <= k evaluated",
    )
    age_seconds: float = Field(
        ge=0.0,
        description="Elapsed seconds since initial episode encoding",
    )


class ActRActivationEngine:
    """
    Deterministic, zero-LLM ACT-R cognitive activation, rehearsal tracking, and
    intrinsic importance scoring engine.
    """

    MAX_RECENT_TIMESTAMPS: int = 16
    MIN_ELAPSED_SECONDS: float = 1.0

    @staticmethod
    def normalize_cognitive_types(markers: Iterable[Any] | None) -> set[str]:
        """Normalizes short classifier tags and Layer-0 URIs to canonical `UpperConceptType` values."""
        if not markers:
            return set()
        out: set[str] = set()
        for raw in markers:
            if not isinstance(raw, str):
                continue
            key = raw.strip()
            if not key:
                continue
            mapped = _COGNITIVE_MARKER_ALIASES.get(key.lower())
            out.add(mapped if mapped is not None else key)
        return out

    @staticmethod
    def _to_utc_epoch(val: datetime | str | float | int | None, fallback: float) -> float:
        if val is None or isinstance(val, bool):
            return fallback
        if isinstance(val, (int, float)):
            fval = float(val)
            return fval if math.isfinite(fval) and fval > 0.0 else fallback
        if isinstance(val, datetime):
            dt = val if val.tzinfo is not None else val.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        if isinstance(val, str):
            raw = val.strip()
            if not raw:
                return fallback
            if raw.endswith("Z"):
                raw = raw[:-1] + "+00:00"
            try:
                dt = datetime.fromisoformat(raw)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return dt.timestamp()
            except ValueError:
                try:
                    fval = float(raw)
                    return fval if math.isfinite(fval) and fval > 0.0 else fallback
                except ValueError:
                    return fallback
        return fallback

    @classmethod
    def _resolve_explicit_importance(cls, meta: dict[str, Any]) -> float | None:
        for explicit_key in ("importance", "importance_score"):
            raw_exp = meta.get(explicit_key)
            if _is_finite_number(raw_exp):
                return round(min(1.0, max(0.0, float(raw_exp))), 4)
        return None

    @classmethod
    def compute_intrinsic_importance(
        cls,
        *,
        content_text: str,
        author: str = "user",
        namespace: str = "",
        metadata: dict[str, Any] | None = None,
        primary_abstraction: str = "",
    ) -> float:
        """
        Computes a deterministic intrinsic cognitive importance prior `I_i` in `[0.0, 1.0]`.
        Honors explicit numeric `metadata["importance"]` or `metadata["importance_score"]`
        when provided by the caller; otherwise derives importance from Layer-0 cognitive
        taxonomy markers (`p:PolicyGuardrail`, `p:EpisodicLesson`, `p:UserPreference`,
        `p:ProspectiveGoal`, `p:QuantitativeMetric`, `p:WorkingHypothesis`), namespace
        scope, and structural distillation markers.
        """
        meta = metadata or {}
        explicit = cls._resolve_explicit_importance(meta)
        if explicit is not None:
            return explicit

        if meta.get("ephemeral") is True:
            return 0.10

        score = 0.50
        cog_types = cls.normalize_cognitive_types(meta.get("cognitive_types"))

        if UpperConceptType.GUARDRAIL.value in cog_types:
            score += 0.35
        if UpperConceptType.LESSON.value in cog_types:
            score += 0.30
        if UpperConceptType.PREFERENCE.value in cog_types or namespace.startswith("user:"):
            score += 0.25
        if UpperConceptType.GOAL.value in cog_types:
            score += 0.20
        if UpperConceptType.METRIC.value in cog_types:
            score += 0.12
        if UpperConceptType.HYPOTHESIS.value in cog_types:
            score -= 0.12

        if meta.get("pinned_cognitive") is True:
            score = max(score, 0.85)
        if meta.get("is_atomic_fact") is True:
            score += 0.08
        if meta.get("memory_type") == "procedural":
            score += 0.15
        if primary_abstraction.strip() and len(content_text.split()) >= 5:
            score += 0.05
        if author.lower() == "memory_compactor" or meta.get("is_summary") is True:
            score = max(score, 0.60)

        return round(min(1.0, max(0.05, score)), 4)

    @classmethod
    def initialize_episode_state(cls, ep: EpisodicRecord) -> EpisodicRecord:
        """
        Idempotently initializes ACT-R presentation history and intrinsic importance on an
        `EpisodicRecord` at ingestion time, synchronizing top-level fields and `ep.metadata`.
        """
        created_dt = (
            ep.created_at
            if ep.created_at.tzinfo is not None
            else ep.created_at.replace(tzinfo=timezone.utc)
        )
        created_epoch = round(created_dt.timestamp(), 3)

        meta = dict(ep.metadata or {})
        explicit_meta_imp = cls._resolve_explicit_importance(meta)
        if explicit_meta_imp is not None:
            imp = explicit_meta_imp
        elif _is_finite_number(ep.importance_score) and float(ep.importance_score) != 0.5:
            imp = round(min(1.0, max(0.0, float(ep.importance_score))), 4)
        else:
            imp = cls.compute_intrinsic_importance(
                content_text=ep.content_text,
                author=ep.author,
                namespace=ep.namespace,
                metadata=meta,
                primary_abstraction=ep.primary_abstraction,
            )

        raw_ts = meta.get("access_timestamps")
        clean_ts: list[float] = []
        if isinstance(raw_ts, Sequence) and not isinstance(raw_ts, (str, bytes)):
            for item in raw_ts:
                ep_val = cls._to_utc_epoch(item, -1.0)
                if ep_val > 0.0:
                    clean_ts.append(round(ep_val, 3))
        if not clean_ts:
            clean_ts = [created_epoch]
        clean_ts.sort()
        if len(clean_ts) > cls.MAX_RECENT_TIMESTAMPS:
            clean_ts = clean_ts[-cls.MAX_RECENT_TIMESTAMPS :]

        meta_acc = meta.get("access_count")
        ep_acc_num = int(ep.access_count) if _is_finite_number(ep.access_count) else 1
        meta_acc_num = int(meta_acc) if _is_finite_number(meta_acc) else 1
        acc_cnt = max(1, ep_acc_num, meta_acc_num, len(clean_ts))
        last_iso = ep.last_accessed_at or (
            str(meta["last_accessed_at"]) if meta.get("last_accessed_at") else None
        )

        meta["importance_score"] = imp
        meta["access_count"] = acc_cnt
        meta["access_timestamps"] = clean_ts
        if last_iso:
            meta["last_accessed_at"] = last_iso

        ep.importance_score = imp
        ep.access_count = acc_cnt
        ep.last_accessed_at = last_iso
        ep.metadata = meta
        return ep

    @classmethod
    def build_rehearsal_patch(
        cls,
        *,
        existing_metadata: dict[str, Any] | None,
        created_at: datetime | str | float | None,
        existing_access_count: int = 1,
        accessed_at: datetime | str | float | int | None = None,
        max_recent_timestamps: int | None = None,
    ) -> tuple[int, str, list[float], dict[str, Any]]:
        """
        Computes `(new_access_count, accessed_at_iso, bounded_timestamps, metadata_patch)`
        for a single read or write-reinforcement presentation in strict O(1) space.
        """
        k = max(1, int(max_recent_timestamps or cls.MAX_RECENT_TIMESTAMPS))
        now_dt = datetime.now(timezone.utc)
        if isinstance(accessed_at, datetime):
            acc_dt = (
                accessed_at
                if accessed_at.tzinfo is not None
                else accessed_at.replace(tzinfo=timezone.utc)
            )
        elif accessed_at is not None and not isinstance(accessed_at, bool):
            parsed_epoch = cls._to_utc_epoch(accessed_at, -1.0)
            if parsed_epoch <= 0.0:
                raise ValueError(f"Invalid ACT-R accessed_at timestamp: {accessed_at!r}")
            acc_dt = datetime.fromtimestamp(parsed_epoch, tz=timezone.utc)
        else:
            acc_dt = now_dt

        acc_epoch = round(acc_dt.timestamp(), 3)
        acc_iso = acc_dt.isoformat()
        created_epoch = round(cls._to_utc_epoch(created_at, acc_epoch), 3)

        meta = dict(existing_metadata or {})
        raw_ts = meta.get("access_timestamps")
        ts_list: list[float] = []
        if isinstance(raw_ts, Sequence) and not isinstance(raw_ts, (str, bytes)):
            for item in raw_ts:
                val = cls._to_utc_epoch(item, -1.0)
                if val > 0.0:
                    ts_list.append(round(val, 3))
        if not ts_list:
            ts_list.append(created_epoch)

        prev_meta_cnt = meta.get("access_count")
        ex_cnt_num = (
            int(existing_access_count) if _is_finite_number(existing_access_count) else 1
        )
        meta_cnt_num = int(prev_meta_cnt) if _is_finite_number(prev_meta_cnt) else 1
        prev_cnt = max(1, ex_cnt_num, meta_cnt_num, len(ts_list))
        new_cnt = prev_cnt + 1
        ts_list.append(acc_epoch)
        ts_list.sort()
        if len(ts_list) > k:
            ts_list = ts_list[-k:]

        prev_last_epoch = cls._to_utc_epoch(meta.get("last_accessed_at"), -1.0)
        eff_last_iso = (
            str(meta["last_accessed_at"])
            if prev_last_epoch > acc_epoch and meta.get("last_accessed_at")
            else acc_iso
        )

        patch = {
            "access_count": new_cnt,
            "last_accessed_at": eff_last_iso,
            "access_timestamps": ts_list,
        }
        return new_cnt, eff_last_iso, ts_list, patch

    @classmethod
    def record_episode_presentation_in_place(
        cls,
        ep: EpisodicRecord,
        *,
        accessed_at: datetime | str | float | int | None = None,
        max_recent_timestamps: int | None = None,
    ) -> EpisodicRecord:
        """Mutates `ep` in-place to record one presentation rehearsal and returns `ep`."""
        new_cnt, acc_iso, _ts_list, patch = cls.build_rehearsal_patch(
            existing_metadata=ep.metadata,
            created_at=ep.created_at,
            existing_access_count=ep.access_count,
            accessed_at=accessed_at,
            max_recent_timestamps=max_recent_timestamps,
        )
        ep.access_count = new_cnt
        ep.last_accessed_at = acc_iso
        ep.metadata.update(patch)
        return ep

    @classmethod
    def compute_activation(
        cls,
        episode: EpisodicRecord,
        *,
        now_dt: datetime | None = None,
        decay_d: float = 0.5,
        threshold_tau: float = -4.5,
        noise_s: float = 1.2,
        importance_weight: float = 1.5,
        max_recent_timestamps: int | None = None,
    ) -> ActRActivationResult:
        """
        Evaluates Petrov (2006) Bounded-O(1) Hybrid ACT-R Base-Level Activation and
        Boltzmann retrieval probability for `episode` at reference time `now_dt`.
        """
        if not _is_finite_number(decay_d) or float(decay_d) <= 0.0:
            raise ValueError(f"ACT-R decay_d must be finite and > 0.0, got {decay_d!r}")
        if not _is_finite_number(noise_s) or float(noise_s) <= 0.0:
            raise ValueError(f"ACT-R noise_s must be finite and > 0.0, got {noise_s!r}")
        if not _is_finite_number(threshold_tau):
            raise ValueError(f"ACT-R threshold_tau must be finite, got {threshold_tau!r}")
        if not _is_finite_number(importance_weight) or float(importance_weight) < 0.0:
            raise ValueError(
                f"ACT-R importance_weight must be finite and >= 0.0, got {importance_weight!r}"
            )

        d_val = float(decay_d)
        tau_val = float(threshold_tau)
        s_val = float(noise_s)
        beta_val = float(importance_weight)

        ref_dt = now_dt or datetime.now(timezone.utc)
        if ref_dt.tzinfo is None:
            ref_dt = ref_dt.replace(tzinfo=timezone.utc)
        now_epoch = ref_dt.timestamp()

        created_dt = (
            episode.created_at
            if episode.created_at.tzinfo is not None
            else episode.created_at.replace(tzinfo=timezone.utc)
        )
        created_epoch = created_dt.timestamp()
        age_sec = max(0.0, now_epoch - created_epoch)

        meta = episode.metadata or {}
        k = max(1, int(max_recent_timestamps or cls.MAX_RECENT_TIMESTAMPS))

        raw_ts = meta.get("access_timestamps")
        all_parsed_ts: list[float] = []
        if isinstance(raw_ts, Sequence) and not isinstance(raw_ts, (str, bytes)):
            for item in raw_ts:
                val = cls._to_utc_epoch(item, -1.0)
                if val > 0.0:
                    all_parsed_ts.append(val)

        # Ignore presentations occurring strictly after `now_dt` (e.g. historical evaluation)
        future_count = sum(1 for ts in all_parsed_ts if ts > now_epoch + 1e-3)
        parsed_ts = [ts for ts in all_parsed_ts if ts <= now_epoch + 1e-3]

        meta_cnt = meta.get("access_count")
        ep_cnt_num = int(episode.access_count) if _is_finite_number(episode.access_count) else 1
        meta_cnt_num = int(meta_cnt) if _is_finite_number(meta_cnt) else 1
        raw_total_n = max(1, ep_cnt_num, meta_cnt_num, len(all_parsed_ts))
        n = max(1, raw_total_n - future_count, len(parsed_ts))

        if not parsed_ts:
            last_raw = episode.last_accessed_at or meta.get("last_accessed_at")
            last_epoch = cls._to_utc_epoch(last_raw, -1.0)
            eff_created = min(created_epoch, now_epoch)
            if 0.0 < last_epoch <= now_epoch + 1e-3 and n >= 2:
                parsed_ts = [eff_created, last_epoch]
            else:
                parsed_ts = [eff_created]

        # Sort descending: t_1 >= t_2 >= ... >= t_m (most recent k presentations)
        parsed_ts.sort(reverse=True)
        m = min(n, len(parsed_ts), k)
        recent_ts = parsed_ts[:m]

        dt_min = cls.MIN_ELAPSED_SECONDS
        recent_lags = [max(now_epoch - ts, dt_min) for ts in recent_ts]
        s_recent = sum(math.pow(lag, -d_val) for lag in recent_lags)

        s_older = 0.0
        if n > m:
            older_count = float(n - m)
            t_m_lag = recent_lags[-1]
            t_n_lag = max(now_epoch - created_epoch, t_m_lag, dt_min)
            span = t_n_lag - t_m_lag
            if span <= 1e-6:
                s_older = older_count * math.pow(t_n_lag, -d_val)
            elif abs(1.0 - d_val) <= 1e-6:
                s_older = older_count * math.log(t_n_lag / t_m_lag) / span
            else:
                one_minus_d = 1.0 - d_val
                s_older = (
                    older_count
                    * math.pow(t_m_lag, one_minus_d)
                    * math.expm1(one_minus_d * math.log(t_n_lag / t_m_lag))
                    / (one_minus_d * span)
                )
            s_older = max(0.0, s_older)

        base_b = math.log(max(1e-15, s_recent + s_older))

        # Precedence:
        # 1) Explicit caller override `meta["importance"]`
        # 2) Top-level `episode.importance_score` if explicitly modified from default/meta
        # 3) `meta["importance_score"]`
        # 4) Deterministic Layer-0 cognitive taxonomy computation
        raw_explicit_imp = meta.get("importance")
        raw_meta_score = meta.get("importance_score")
        if _is_finite_number(raw_explicit_imp):
            imp = min(1.0, max(0.0, float(raw_explicit_imp)))
        elif (
            _is_finite_number(episode.importance_score)
            and float(episode.importance_score) != 0.5
            and (
                not _is_finite_number(raw_meta_score)
                or float(episode.importance_score) != float(raw_meta_score)
            )
        ):
            imp = min(1.0, max(0.0, float(episode.importance_score)))
        elif _is_finite_number(raw_meta_score):
            imp = min(1.0, max(0.0, float(raw_meta_score)))
        else:
            imp = cls.compute_intrinsic_importance(
                content_text=episode.content_text,
                author=episode.author,
                namespace=episode.namespace,
                metadata=meta,
                primary_abstraction=episode.primary_abstraction,
            )

        imp_offset = beta_val * (imp - 0.5)
        total_b = base_b + imp_offset

        logit = max(-60.0, min(60.0, (total_b - tau_val) / max(0.01, s_val)))
        prob = 1.0 / (1.0 + math.exp(-logit))

        return ActRActivationResult(
            base_level_b=round(base_b, 6),
            importance_score=round(imp, 4),
            importance_offset=round(imp_offset, 6),
            total_activation=round(total_b, 6),
            retrieval_probability=round(prob, 6),
            access_count=n,
            stored_recent_count=m,
            age_seconds=round(age_sec, 3),
        )


__all__ = [
    "ActRActivationEngine",
    "ActRActivationResult",
]
