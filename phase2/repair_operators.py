"""Repair layer reusing the Phase 1 candidate generator.

Provides a composable ALNS repair framework: pending-block ordering,
lazy/filtered candidate generation, multi-criteria candidate evaluation,
and pluggable insertion strategies (greedy, regret-k, beam, adaptive),
all orchestrated behind a small set of stable public operator classes.

Architectural boundaries
------------------------
Three concerns are deliberately kept separate, and none of them owns
another's job:

    * `CandidateGenerator` (imported, not reimplemented here) is the sole
      source of candidate placements. Nothing in this module recomputes a
      candidate's geometry or feasibility from scratch.
    * `MoveEvaluator` (imported when available; see "Evaluation delegation"
      below) is the sole source of a candidate's raw quality metrics — cost
      delta, workload impact, congestion, and so on. `CandidateEvaluator`
      only combines those metrics into one weighted score; it does not
      reimplement per-move cost calculations itself. Until a `MoveEvaluator`
      implementation is available/injected, a single built-in extractor
      (`_builtin_candidate_metrics`) stands in for it — that is the one and
      only place such logic lives, so there is never a second, drifting copy
      of "how to read a candidate's cost."
    * `RepairOperator` and its `InsertionStrategy` implementations construct
      solutions — they decide which pending block to insert next and which
      candidate to use for it. They do not own adaptive, cross-call memory.
      An operator's only per-instance data is its immutable configuration
      (`config`, `generator`, `name`, and the `InsertionStrategy` built from
      that configuration). Every call to `repair()` starts from a fresh,
      call-scoped `RepairStatistics`/`Diagnostics` unless the caller
      explicitly hands one in via the `history=`/`diagnostics=` parameters —
      in which case *the caller* owns accumulating it across calls (e.g. an
      ALNS controller tracking acceptance history to drive
      `AdaptiveRepairPolicy`). The operator itself never decides to persist
      or reset that history on its own; it only reads/updates whatever
      object it is given for the duration of one `repair()` call.
      `self.statistics` / `self.diagnostics` remain readable after a call
      purely as a convenience snapshot of that call's outcome — they are
      overwritten wholesale each call, never accumulated in place, and never
      fed back into a later call's decisions unless the caller opted in via
      `history=`.
"""
from __future__ import annotations

import bisect
import copy
import heapq
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from    phase1.candidate_generator import CandidateGenerator
from    phase1.solution import raw

try:
    from phase1.move_evaluator import MoveEvaluator
except ImportError:
    MoveEvaluator = None  # not available yet; CandidateEvaluator falls back
    # to `_builtin_candidate_metrics` until this phase lands or a compatible
    # evaluator is injected explicitly.


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------

class OrderingPolicy(str, Enum):
    RELEASE_TIME = "release_time"
    DURATION = "duration"
    WORKLOAD = "workload"
    CRITICALITY = "criticality"
    FLEXIBILITY = "flexibility"
    ADAPTIVE = "adaptive"
    GRAPH_AWARE = "graph_aware"


class SchedulingPolicy(str, Enum):
    EARLIEST_FEASIBLE = "earliest_feasible"
    BEST_FEASIBLE = "best_feasible"
    MIN_DELAY = "min_delay"
    SLACK_AWARE = "slack_aware"
    CONFLICT_AWARE = "conflict_aware"


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EvaluationWeights:
    """Weights for weighted, normalized multi-criteria candidate scoring."""

    objective: float = 1.0
    workload_balance: float = 0.0
    congestion: float = 0.0
    utilization: float = 0.0
    fragmentation: float = 0.0
    support_quality: float = 0.0
    preference: float = 0.0
    temporal_feasibility: float = 0.0
    spatial_quality: float = 0.0
    future_conflict: float = 0.0
    """Weight for the future-aware metric: how much placing a candidate
    here preserves (vs. forecloses) flexibility for the remaining pending
    blocks. Stored so that, like every other metric, higher is better;
    see `_future_conflict_metric`. Defaults to 0.0 (opt-in), matching every
    other non-`objective` weight."""

    def as_dict(self) -> Dict[str, float]:
        return {
            "objective": self.objective,
            "workload_balance": self.workload_balance,
            "congestion": self.congestion,
            "utilization": self.utilization,
            "fragmentation": self.fragmentation,
            "support_quality": self.support_quality,
            "preference": self.preference,
            "temporal_feasibility": self.temporal_feasibility,
            "spatial_quality": self.spatial_quality,
            "future_conflict": self.future_conflict,
        }


@dataclass(frozen=True)
class RegretConfig:
    k: int = 2


@dataclass(frozen=True)
class BeamConfig:
    width: int = 5
    max_candidates_per_block: int = 8


@dataclass(frozen=True)
class FilteringConfig:
    max_candidates: Optional[int] = None
    dominance_pruning: bool = True
    feasibility_only: bool = True
    dominance_top_k: int = 3
    """When `dominance_pruning` is enabled, keep the best `dominance_top_k`
    candidates per location instead of collapsing each location down to a
    single survivor. `top_k=1` reproduces the previous keep-one behaviour
    exactly."""


@dataclass(frozen=True)
class DiagnosticsConfig:
    enabled: bool = False


@dataclass(frozen=True)
class RCLConfig:
    """GRASP-style Restricted Candidate List configuration for controlled
    diversification of candidate selection.

    `alpha` is the fraction of the [worst, best] score range, measured from
    the best score, that defines the restricted candidate list at each
    selection point: a candidate qualifies if its score is within
    `alpha * (best - worst)` of the best score. `alpha=0.0` (the default)
    restricts the list to just the best candidate, which is exactly the
    previous deterministic behaviour. `alpha=1.0` admits every candidate.

    `rng` is injected (not module-global `random`) so that a caller -- the
    ALNS controller, a test, or a reproducibility harness -- controls the
    random stream and can replay a run exactly. `rng=None` behaves as
    `alpha=0.0` regardless of the configured `alpha`, since there is then
    nothing to sample with."""

    alpha: float = 0.0
    rng: Optional[random.Random] = None


@dataclass(frozen=True)
class RepairConfig:
    weights: EvaluationWeights = field(default_factory=EvaluationWeights)
    regret: RegretConfig = field(default_factory=RegretConfig)
    beam: BeamConfig = field(default_factory=BeamConfig)
    filtering: FilteringConfig = field(default_factory=FilteringConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    diversification: RCLConfig = field(default_factory=RCLConfig)
    ordering: OrderingPolicy = OrderingPolicy.RELEASE_TIME
    scheduling: SchedulingPolicy = SchedulingPolicy.EARLIEST_FEASIBLE


# ---------------------------------------------------------------------------
# Statistics and diagnostics
#
# Both classes are plain data holders. Nothing in this module requires a
# given instance to be reused across multiple repair() calls -- see the
# module docstring's "Architectural boundaries" section. Whether an instance
# ends up representing one call or many is entirely up to whoever creates
# and holds onto it (RepairOperator, by default, uses a fresh one per call).
# ---------------------------------------------------------------------------

@dataclass
class RepairStatistics:
    """Repair statistics for one or more repair() calls.

    Whether this represents a single call or an accumulated history across
    many is determined by the caller, not by this class or by
    `RepairOperator`: pass the same instance back in via `history=` on
    successive `repair()` calls to accumulate it yourself (e.g. to drive
    `AdaptiveRepairPolicy`'s stagnation detection across an ALNS run).
    """

    repaired_blocks: int = 0
    failed_insertions: int = 0
    candidate_count: int = 0
    candidate_evaluations: int = 0
    beam_expansions: int = 0
    rollback_count: int = 0
    retry_count: int = 0
    runtime_seconds: float = 0.0
    regret_samples: List[float] = field(default_factory=list)
    objective_history: List[float] = field(default_factory=list)
    consecutive_no_improvement: int = 0
    acceptance_history: List[bool] = field(default_factory=list)
    candidate_generation_time: float = 0.0

    def reset_run(self) -> None:
        """Clear counters scoped to a single repair() invocation."""
        self.regret_samples = []

    def average_regret(self) -> float:
        return sum(self.regret_samples) / len(self.regret_samples) if self.regret_samples else 0.0

    def recent_acceptance_ratio(self, window: int = 10) -> float:
        recent = self.acceptance_history[-window:]
        return (sum(recent) / len(recent)) if recent else 1.0

    def record_repair_outcome(self, objective_before: float, objective_after: float) -> None:
        improved = objective_after < objective_before
        self.acceptance_history.append(improved)
        self.objective_history.append(objective_after)
        if improved:
            self.consecutive_no_improvement = 0
        else:
            self.consecutive_no_improvement += 1

    def export(self) -> Dict[str, Any]:
        return {
            "repaired_blocks": self.repaired_blocks,
            "failed_insertions": self.failed_insertions,
            "candidate_count": self.candidate_count,
            "candidate_evaluations": self.candidate_evaluations,
            "average_regret": self.average_regret(),
            "beam_expansions": self.beam_expansions,
            "runtime_seconds": self.runtime_seconds,
            "rollback_count": self.rollback_count,
            "retry_count": self.retry_count,
            "consecutive_no_improvement": self.consecutive_no_improvement,
            "recent_acceptance_ratio": self.recent_acceptance_ratio(),
        }


@dataclass
class Diagnostics:
    """Optional, low-overhead tracing. No-op unless explicitly enabled."""

    enabled: bool = False
    rankings: List[Any] = field(default_factory=list)
    insertions: List[Tuple[int, Any]] = field(default_factory=list)
    rejections: List[Tuple[int, str]] = field(default_factory=list)

    def record_insertion(self, block_id: int, candidate: Any) -> None:
        if self.enabled:
            self.insertions.append((block_id, candidate))

    def record_ranking(self, block_id: int, ranked: Sequence[Tuple[Any, float]]) -> None:
        if self.enabled:
            self.rankings.append((block_id, list(ranked)))

    def record_rejection(self, block_id: int, reason: str) -> None:
        if self.enabled:
            self.rejections.append((block_id, reason))


# ---------------------------------------------------------------------------
# Low-level helpers
#
# `_metric` is the single, shared way to pull a named numeric value out of
# either an object (candidate/solution, via getattr) or a mapping (a raw
# block dict, via __getitem__) -- one implementation, not two, regardless of
# which shape the caller happens to have.
# ---------------------------------------------------------------------------

def _metric(obj: Any, names: Sequence[str], default: float) -> float:
    is_mapping = isinstance(obj, dict)
    for name in names:
        if is_mapping:
            if name not in obj:
                continue
            value = obj[name]
        else:
            if not hasattr(obj, name):
                continue
            value = getattr(obj, name)
        try:
            return float(value)
        except (TypeError, ValueError):
            continue
    return default


def _exit_time(placement: Any) -> float:
    return _metric(placement, ("exit_time",), 0.0)


def _current_clock(s: Any) -> float:
    if not s.assignments:
        return 0.0
    return max(_exit_time(p) for p in s.assignments.values())


def _objective(s: Any) -> float:
    return _metric(s, ("objective", "cost", "total_cost", "value"), 0.0)


def _snapshot(s: Any) -> Dict[str, Any]:
    return copy.deepcopy(s.__dict__)


def _restore(s: Any, snapshot: Dict[str, Any]) -> None:
    s.__dict__.clear()
    s.__dict__.update(copy.deepcopy(snapshot))


def _clone(s: Any) -> Any:
    return copy.deepcopy(s)


def _finalize(s: Any) -> None:
    validate = getattr(s, "validate", None)
    if callable(validate):
        validate()
    evaluate = getattr(s, "evaluate", None)
    if callable(evaluate):
        evaluate()


def _graph_node(block_id: int, graph: Any) -> Optional[Any]:
    """Look up a block's node/record in whatever shape `graph` happens to
    be: a mapping keyed by int or str block id, or an object exposing
    `.node(block_id)` / `.get_node(block_id)`. Returns `None` if `graph`
    doesn't expose the block at all, which callers treat as "no graph data
    for this block" rather than an error."""
    if graph is None:
        return None
    if isinstance(graph, dict):
        return graph.get(block_id, graph.get(str(block_id)))
    for accessor_name in ("node", "get_node"):
        accessor = getattr(graph, accessor_name, None)
        if callable(accessor):
            try:
                return accessor(block_id)
            except (KeyError, IndexError):
                return None
    return None


def _graph_importance(block_id: int, graph: Any) -> Optional[float]:
    """Structural-importance score for graph-aware ordering: the sum of a
    block's interaction degree, temporal conflict degree, crane dependency,
    and bay competition, each read defensively via `_metric` so differently
    named or partially populated graph nodes still contribute whatever they
    have. Returns `None` (rather than 0.0) when there's no node at all for
    this block, so the caller can fall back cleanly instead of silently
    treating "no data" as "zero importance"."""
    node = _graph_node(block_id, graph)
    if node is None:
        return None
    return (
        _metric(node, ("interaction_degree", "interaction", "degree"), 0.0)
        + _metric(node, ("temporal_conflict_degree", "temporal_degree", "temporal_conflicts"), 0.0)
        + _metric(node, ("crane_dependency", "crane_degree", "crane_dependencies"), 0.0)
        + _metric(node, ("bay_competition", "bay_degree", "bay_conflicts"), 0.0)
    )


def _fallback_order_key(blocks: Sequence[Dict[str, Any]]):
    """The ADAPTIVE ordering key, reused as the graceful fallback for
    GRAPH_AWARE when no graph data is available at all."""
    return lambda i: (blocks[i].get("release_time", 0), -blocks[i].get("processing_time", 0))


def _order_pending(
    policy: OrderingPolicy,
    pending: Sequence[int],
    blocks: Sequence[Dict[str, Any]],
    graph: Optional[Any] = None,
) -> List[int]:
    if policy is OrderingPolicy.RELEASE_TIME:
        key = lambda i: blocks[i].get("release_time", 0)
    elif policy is OrderingPolicy.DURATION:
        key = lambda i: -blocks[i].get("processing_time", 0)
    elif policy is OrderingPolicy.WORKLOAD:
        key = lambda i: -_metric(blocks[i], ("workload", "weight"), 0.0)
    elif policy is OrderingPolicy.CRITICALITY:
        key = lambda i: -_metric(blocks[i], ("criticality", "priority"), 0.0)
    elif policy is OrderingPolicy.FLEXIBILITY:
        key = lambda i: _metric(blocks[i], ("flexibility", "slack"), 0.0)
    elif policy is OrderingPolicy.GRAPH_AWARE:
        if graph is None:
            # No graph information available at all: fall back to the
            # existing ADAPTIVE ordering rather than inventing scores.
            key = _fallback_order_key(blocks)
        else:
            fallback_key = _fallback_order_key(blocks)

            def key(i: int):
                importance = _graph_importance(i, graph)
                if importance is None:
                    # This particular block has no graph node: rank it
                    # after every block that does have structural
                    # information, ordered among themselves by the
                    # existing fallback policy.
                    return (1, fallback_key(i), 0.0)
                return (0, (0, 0), -importance)
    else:  # ADAPTIVE: earliest release first, longer jobs first as tiebreak
        key = _fallback_order_key(blocks)
    return sorted(pending, key=key)


def _scheduling_window(policy: SchedulingPolicy, block: Dict[str, Any], clock: float) -> Tuple[int, int]:
    release = int(block.get("release_time", 0))
    duration = int(block.get("processing_time", 0))
    if policy is SchedulingPolicy.MIN_DELAY:
        start = release
    elif policy is SchedulingPolicy.SLACK_AWARE and block.get("due_time") is not None:
        due = int(block["due_time"])
        latest_start = max(release, due - duration)
        start = min(max(int(clock), release), max(latest_start, release))
    else:
        # EARLIEST_FEASIBLE, BEST_FEASIBLE and CONFLICT_AWARE all fall back to
        # the earliest time consistent with the current schedule and release
        # time absent richer conflict information from the candidate layer.
        start = max(int(clock), release)
    return start, start + duration


def _metric_key(candidate: Any) -> Any:
    for name in ("position", "bay", "slot", "location"):
        if hasattr(candidate, name):
            return (name, getattr(candidate, name))
    return id(candidate)


def _candidate_cost(candidate: Any) -> float:
    return _metric(candidate, ("objective_delta", "cost_delta", "delta_cost", "cost", "score"), 0.0)


def _prune_dominated(candidates: Sequence[Any], top_k: int = 3) -> List[Any]:
    """Dominance pruning: group candidates by location (`_metric_key`) and
    keep the `top_k` cheapest per location instead of collapsing each
    location down to a single survivor. `top_k=1` reproduces the previous
    keep-one behaviour exactly; larger `top_k` preserves near-tied
    alternatives at the same location for downstream strategies (e.g. RCL
    selection, regret-k, beam expansion) to actually choose among."""
    top_k = max(1, top_k)
    grouped: Dict[Any, List[Tuple[float, Any]]] = {}
    for c in candidates:
        key = _metric_key(c)
        grouped.setdefault(key, []).append((_candidate_cost(c), c))
    result: List[Any] = []
    for entries in grouped.values():
        entries.sort(key=lambda t: t[0])
        result.extend(c for _, c in entries[:top_k])
    return result


def _normalize_columns(rows: List[Dict[str, float]]) -> List[Dict[str, float]]:
    if not rows:
        return []
    keys = rows[0].keys()
    mins = {k: min(r[k] for r in rows) for k in keys}
    maxs = {k: max(r[k] for r in rows) for k in keys}
    normalized: List[Dict[str, float]] = []
    for r in rows:
        norm = {}
        for k in keys:
            lo, hi = mins[k], maxs[k]
            span = hi - lo
            norm[k] = 0.5 if span == 0 else (r[k] - lo) / span
        normalized.append(norm)
    return normalized


def _builtin_candidate_metrics(candidate: Any) -> Dict[str, float]:
    """Fallback raw-metric extraction, used only when no `MoveEvaluator` is
    available (injected or importable). This is the single place such logic
    lives in this module -- `CandidateEvaluator` never duplicates it, and it
    is superseded entirely once a real `MoveEvaluator` is supplied."""
    return {
        "objective": -_candidate_cost(candidate),
        "workload_balance": _metric(candidate, ("workload_balance", "workload_score"), 0.0),
        "congestion": -_metric(candidate, ("congestion", "congestion_score", "congestion_cost"), 0.0),
        "utilization": _metric(candidate, ("utilization", "utilization_score"), 0.0),
        "fragmentation": -_metric(candidate, ("fragmentation", "fragmentation_score"), 0.0),
        "support_quality": _metric(candidate, ("support_quality", "support_score"), 0.0),
        "preference": _metric(candidate, ("preference_score", "preference"), 0.0),
        "temporal_feasibility": _metric(candidate, ("temporal_feasibility", "temporal_score"), 0.0),
        "spatial_quality": _metric(candidate, ("spatial_quality", "spatial_score"), 0.0),
    }


def _candidate_footprint(candidate: Any) -> float:
    """Rough space-time footprint of a candidate placement: spatial extent
    (falling back to 1.0 if no spatial fields are present at all) times
    occupied duration (falling back to entry/exit span). Used only to
    normalize `_future_conflict` into a ratio -- never to judge
    feasibility, which remains `CandidateGenerator`'s job alone."""
    length = _metric(candidate, ("length", "bay_length", "span"), 0.0)
    width = _metric(candidate, ("width", "bay_width"), 0.0)
    area = length * width if length > 0 and width > 0 else max(length, width, 1.0)

    entry = _metric(candidate, ("entry_time",), 0.0)
    exit_ = _metric(candidate, ("exit_time",), entry)
    duration = max(exit_ - entry, 1.0)

    footprint = area * duration
    return footprint if footprint > 0 else 1.0


def _future_conflict(candidate: Any, ctx: "RepairContext", remaining: Sequence[int]) -> float:
    """Estimate how much placing `candidate` now forecloses options for the
    still-pending blocks in `remaining`.

    This deliberately uses only `ctx.blocks` (release times / durations
    already loaded for the repair call) and the candidate's own reported
    window/location -- no `CandidateGenerator.generate` call is made here.
    For each remaining block, it measures the time-window overlap between
    that block's earliest feasible window and the candidate's occupied
    window, weighted up when the two additionally compete for the same bay
    or crane (when that information is present on both sides). The result
    is a same-cost proxy for "how many other blocks would have to contend
    with this placement," not an exact conflict count -- exactness would
    require querying the generator, which this metric is explicitly
    forbidden from doing.
    """
    entry = _metric(candidate, ("entry_time",), 0.0)
    exit_ = _metric(candidate, ("exit_time",), entry)
    if exit_ <= entry:
        return 0.0

    cand_bay = None
    for name in ("bay", "location", "position"):
        if hasattr(candidate, name):
            cand_bay = getattr(candidate, name)
            break
    cand_crane = _metric(candidate, ("crane_id", "crane"), None) if hasattr(candidate, "crane_id") or hasattr(candidate, "crane") else None

    conflict = 0.0
    for block_id in remaining:
        block = ctx.blocks[block_id]
        release = block.get("release_time", 0)
        duration = block.get("processing_time", 0)
        b_start, b_end = release, release + duration
        overlap = min(exit_, b_end) - max(entry, b_start)
        if overlap <= 0:
            continue
        weight = 1.0
        if cand_bay is not None and block.get("bay") is not None and block.get("bay") == cand_bay:
            weight += 1.0
        if cand_crane is not None and block.get("crane_id") is not None and block.get("crane_id") == cand_crane:
            weight += 1.0
        conflict += overlap * weight
    return conflict


def _future_conflict_metric(candidate: Any, ctx: Optional["RepairContext"], remaining: Optional[Sequence[int]]) -> float:
    """`future_conflict / footprint`, sign-flipped so that -- like every
    other raw metric in this module -- higher is always better (here:
    less future conflict per unit of footprint). Returns 0.0 whenever
    there is no context/remaining set to estimate against, so this metric
    is a pure no-op unless a strategy opts in by passing them."""
    if ctx is None or not remaining:
        return 0.0
    footprint = _candidate_footprint(candidate)
    conflict = _future_conflict(candidate, ctx, remaining)
    return -(conflict / footprint)


def _default_move_evaluator() -> Optional[Any]:
    """Best-effort default `MoveEvaluator` instance, when the shared module
    is importable and constructible with no arguments. Returns None
    (meaning: fall back to `_builtin_candidate_metrics`) otherwise -- e.g.
    before that phase lands, or if it requires explicit construction
    arguments this module has no basis to guess."""
    if MoveEvaluator is None:
        return None
    try:
        return MoveEvaluator()
    except TypeError:
        return None


# ---------------------------------------------------------------------------
# Candidate filtering and evaluation
# ---------------------------------------------------------------------------

class CandidateFilter:
    """Feasibility filtering, dominance pruning and candidate-count limits."""

    def __init__(self, config: FilteringConfig):
        self.config = config

    def filter(self, candidates: Sequence[Any]) -> List[Any]:
        result: List[Any] = list(candidates)
        if self.config.feasibility_only:
            result = [c for c in result if _metric(c, ("feasible",), 1.0) != 0.0]
        if self.config.dominance_pruning and len(result) > 1:
            result = _prune_dominated(result, top_k=self.config.dominance_top_k)
        if self.config.max_candidates is not None and len(result) > self.config.max_candidates:
            result = heapq.nsmallest(self.config.max_candidates, result, key=_candidate_cost)
        return result


class CandidateEvaluator:
    """Weighted, per-batch normalized multi-criteria candidate scoring.

    Raw per-candidate metrics (cost delta, workload impact, congestion,
    etc.) are this class's *input*, not something it derives itself: they
    come from a `MoveEvaluator`, injected explicitly or obtained from the
    shared `phase1.move_evaluator` module when importable. This class's own
    job is limited to combining those metrics into one weighted, normalized
    score -- it does not reimplement move-cost logic. See
    `_builtin_candidate_metrics` for the sole fallback used when no
    `MoveEvaluator` is available.
    """

    def __init__(self, weights: EvaluationWeights, move_evaluator: Optional[Any] = None):
        self.weights = weights
        self._move_evaluator = move_evaluator if move_evaluator is not None else _default_move_evaluator()
        # Per-candidate memo caches, keyed by object identity. Scoped to
        # this CandidateEvaluator instance -- a fresh one is built per
        # RepairOperator.repair() call (see RepairOperator.repair()), so
        # there is no cross-call staleness risk from id() reuse after GC.
        # Only metrics that do NOT depend on the mutable `remaining`
        # pending set are memoized here; `future_conflict` is recomputed
        # every call since it depends on that set, but its own inputs
        # (footprint) are still memoized.
        self._metrics_cache: Dict[int, Dict[str, float]] = {}
        self._footprint_cache: Dict[int, float] = {}

    def _raw_metrics(self, candidate: Any) -> Dict[str, float]:
        if self._move_evaluator is not None:
            metrics = self._move_evaluator.metrics(candidate)
            return {k: float(v) for k, v in metrics.items()}
        return _builtin_candidate_metrics(candidate)

    def _raw_metrics_cached(self, candidate: Any) -> Dict[str, float]:
        key = id(candidate)
        cached = self._metrics_cache.get(key)
        if cached is not None:
            return cached
        metrics = self._raw_metrics(candidate)
        self._metrics_cache[key] = metrics
        return metrics

    def _footprint_cached(self, candidate: Any) -> float:
        key = id(candidate)
        cached = self._footprint_cache.get(key)
        if cached is not None:
            return cached
        footprint = _candidate_footprint(candidate)
        self._footprint_cache[key] = footprint
        return footprint

    def _future_conflict_cached(
        self,
        candidate: Any,
        ctx: Optional["RepairContext"],
        remaining: Optional[Sequence[int]],
    ) -> float:
        if ctx is None or not remaining:
            return 0.0
        conflict = _future_conflict(candidate, ctx, remaining)
        footprint = self._footprint_cached(candidate)
        return -(conflict / footprint)

    def rank(
        self,
        candidates: Sequence[Any],
        *,
        ctx: Optional["RepairContext"] = None,
        block_id: Optional[int] = None,
        remaining: Optional[Sequence[int]] = None,
    ) -> List[Tuple[Any, float]]:
        """Rank candidates by weighted, batch-normalized score (highest
        first).

        `ctx`/`block_id`/`remaining` are optional and only needed to
        activate the future-aware `future_conflict` metric (see
        `EvaluationWeights.future_conflict`): pass the current
        `RepairContext` and the other still-pending block ids (i.e.
        pending minus `block_id`) to have it estimate, from information
        already in `ctx` alone, how much each candidate would foreclose
        options for the rest of the batch. Omitting them (the default)
        leaves `future_conflict` at a neutral 0.0 for every candidate, so
        existing callers are unaffected.
        """
        if not candidates:
            return []
        raw_rows = [self._raw_metrics_cached(c) for c in candidates]
        if self.weights.future_conflict:
            for row, c in zip(raw_rows, candidates):
                row["future_conflict"] = self._future_conflict_cached(c, ctx, remaining)
        normalized = _normalize_columns(raw_rows)
        weights = self.weights.as_dict()
        scored = [
            (c, sum(weights[k] * metrics.get(k, 0.0) for k in weights))
            for c, metrics in zip(candidates, normalized)
        ]
        scored.sort(key=lambda t: t[1], reverse=True)
        return scored

    def best(
        self,
        candidates: Sequence[Any],
        *,
        ctx: Optional["RepairContext"] = None,
        block_id: Optional[int] = None,
        remaining: Optional[Sequence[int]] = None,
    ) -> Optional[Tuple[Any, float]]:
        ranked = self.rank(candidates, ctx=ctx, block_id=block_id, remaining=remaining)
        return ranked[0] if ranked else None


# ---------------------------------------------------------------------------
# Repair context and candidate generation
# ---------------------------------------------------------------------------

@dataclass
class RepairContext:
    solution: Any
    blocks: List[Dict[str, Any]]
    generator: CandidateGenerator
    evaluator: CandidateEvaluator
    filter_: CandidateFilter
    scheduling: SchedulingPolicy
    ordering: OrderingPolicy
    statistics: RepairStatistics
    diagnostics: Diagnostics
    original_assignments: Dict[int, Any]

def _occupancy_events(s: Any) -> List[float]:
    """Sorted, distinct entry/exit timestamps of every placement currently
    on the schedule.

    These are the only points in time at which the feasible landscape for a
    *new* placement can change (a bay/crane/support frees up or gets taken).
    They are therefore the natural, non-arbitrary steps to advance an
    earliest-feasible search to -- as opposed to a fixed time increment,
    which either overshoots gaps or wastes queries re-probing a window
    whose feasibility hasn't changed since the last probe.
    """
    events = set()
    for placement in s.assignments.values():
        for t in (_metric(placement, ("entry_time",), None), _metric(placement, ("exit_time",), None)):
            if t is not None:
                events.add(t)
    return sorted(events)


def _next_event_after(events: Sequence[float], after: float) -> Optional[float]:
    """Smallest occupancy-change timestamp strictly greater than `after`, or
    `None` if there isn't one. `events` must already be sorted."""
    idx = bisect.bisect_right(events, after)
    return events[idx] if idx < len(events) else None


def _earliest_probe_start(ctx: RepairContext, block_id: int, release: int) -> int:
    """Seed time for the earliest-feasible search: the block's own prior
    placement (as captured in `ctx.original_assignments` before the destroy
    operator removed it), if it still respects the release time, else the
    release time itself.

    This is only a *starting point* to probe -- it is not assumed feasible.
    CandidateGenerator is the only thing that decides that, once this (or
    any later) window is actually queried.
    """
    original = ctx.original_assignments.get(block_id)
    if original is not None:
        original_start = _metric(original, ("entry_time",), None)
        if original_start is not None and original_start >= release:
            return int(original_start)
    return release


def _search_earliest_feasible_candidates(ctx: RepairContext, block_id: int) -> Tuple[List[Any], int, int]:
    """Event-driven earliest-feasible search for a placement window.

    The previous implementation always queried `CandidateGenerator` at
    ``max(global_makespan, release)``: since the makespan only ever grows as
    blocks are inserted, every repaired block was forced after the last one,
    regardless of gaps the destroy operator had opened up earlier in the
    schedule. That produced the append-only ``49 -> 56 -> 62 -> 71 -> ...``
    behavior and the resulting tardiness blow-up.

    This function instead starts from the earliest meaningful time for
    *this* block -- its previous placement if it had one, else its release
    time -- queries `CandidateGenerator` there, and only advances if that
    query comes back empty. Each advance jumps straight to the next
    occupancy-change event (`_next_event_after`) rather than a fixed step,
    so the search neither overshoots available gaps nor stalls on windows
    that cannot have changed. It stops the moment a query returns feasible
    candidates.

    `CandidateGenerator.generate` remains the sole authority on feasibility:
    this function only ever decides *which window to ask it about next* --
    it never fabricates a candidate, never bypasses `CandidateFilter`, and
    never treats an unqueried window as feasible.

    To guarantee this can never behave worse than the previous
    implementation, the legacy ``max(global_makespan, release)`` window is
    always tried too (as the last resort, if nothing earlier worked and the
    search hasn't already queried it) -- so repair still succeeds in every
    case it used to, and only additionally finds earlier, gap-filling
    placements when they exist.
    """
    block = ctx.blocks[block_id]
    release = int(block.get("release_time", 0))
    scheduling = ctx.scheduling

    legacy_window = _scheduling_window(scheduling, block, _current_clock(ctx.solution))

    probe = _earliest_probe_start(ctx, block_id, release)
    horizon = max(legacy_window[0], probe)
    events = _occupancy_events(ctx.solution)

    seen_windows = set()
    while probe <= horizon:
        window = _scheduling_window(scheduling, block, probe)
        if window not in seen_windows:
            seen_windows.add(window)
        t0 = time.perf_counter()

        candidates = ctx.generator.generate(
            ctx.solution,
            block_id,
            window[0],
            window[1],
        )

        ctx.statistics.candidate_generation_time += (
            time.perf_counter() - t0
        )
        ctx.statistics.candidate_count += len(candidates)
        filtered = ctx.filter_.filter(candidates)
        if filtered:
                ctx.statistics.candidate_evaluations += len(filtered)
                return filtered, window[0], window[1]

        next_event = _next_event_after(events, probe)
        if next_event is None or next_event > horizon:
            break
        probe = int(next_event)

    if legacy_window not in seen_windows:
        t0 = time.perf_counter()
        candidates = ctx.generator.generate(ctx.solution, block_id, legacy_window[0], legacy_window[1])
        ctx.statistics.candidate_generation_time += (
            time.perf_counter() - t0
        )
        ctx.statistics.candidate_count += len(candidates)
        filtered = ctx.filter_.filter(candidates)
        ctx.statistics.candidate_evaluations += len(filtered)
        return filtered, legacy_window[0], legacy_window[1]

    return [], legacy_window[0], legacy_window[1]


def _generate_candidates(ctx: RepairContext, block_id: int) -> List[Any]:
    """Candidate placements come entirely from `CandidateGenerator`; nothing
    here recomputes geometry or feasibility. The window offered to it comes
    from the earliest-feasible search in
    `_search_earliest_feasible_candidates`, not from a global clock."""
    filtered, _start, _end = _search_earliest_feasible_candidates(ctx, block_id)
    return filtered


# ---------------------------------------------------------------------------
# Insertion strategies
#
# Every strategy here constructs (repairs) a solution: given pending block
# ids and a context, it decides what to insert and inserts it. None of them
# hold state beyond their own immutable `config` -- any information a
# strategy needs about prior calls (e.g. `AdaptiveRepairPolicy`'s stagnation
# check) comes from `ctx.statistics`, which is owned by whoever calls
# `RepairOperator.repair()`, not by the strategy itself.
# ---------------------------------------------------------------------------

class InsertionStrategy(ABC):
    def __init__(self, config: RepairConfig):
        self.config = config

    @abstractmethod
    def repair(self, pending: List[int], ctx: RepairContext) -> List[int]:
        """Insert as many pending blocks as feasible; return inserted ids."""


class GreedyInsertionStrategy(InsertionStrategy):
    """At every step, insert the globally best (block, candidate) pair among
    all currently pending blocks, recomputing after each insertion."""

    def repair(self, pending: List[int], ctx: RepairContext) -> List[int]:
        remaining = list(pending)
        inserted: List[int] = []
        while remaining:
            best: Optional[Tuple[float, int, Any]] = None
            for block_id in remaining:
                candidates = _generate_candidates(ctx, block_id)
                if not candidates:
                    ctx.diagnostics.record_rejection(block_id, "no_feasible_candidates")
                    continue
                cand, score = ctx.evaluator.best(candidates)
                if best is None or score > best[0]:
                    best = (score, block_id, cand)
            if best is None:
                break
            _, block_id, cand = best
            ctx.solution.insert(cand.placement)
            inserted.append(block_id)
            remaining.remove(block_id)
            ctx.statistics.repaired_blocks += 1
            ctx.diagnostics.record_insertion(block_id, cand)
        return inserted


class RegretInsertionStrategy(InsertionStrategy):
    """Generalized regret-k: insert the block whose regret (sum of gaps
    between its best and next (k-1) alternatives) is largest."""

    def __init__(self, config: RepairConfig, k: Optional[int] = None):
        super().__init__(config)
        self.k = max(2, k or config.regret.k)

    def repair(self, pending: List[int], ctx: RepairContext) -> List[int]:
        remaining = list(pending)
        inserted: List[int] = []
        while remaining:
            best: Optional[Tuple[float, int, Any]] = None
            for block_id in remaining:
                candidates = _generate_candidates(ctx, block_id)
                if not candidates:
                    ctx.diagnostics.record_rejection(block_id, "no_feasible_candidates")
                    continue
                ranked = ctx.evaluator.rank(candidates)
                ctx.diagnostics.record_ranking(block_id, ranked)
                top = ranked[: self.k]
                best_score = top[0][1]
                if len(top) > 1:
                    regret = sum(best_score - score for _, score in top[1:])
                else:
                    regret = float("inf")  # only one feasible option: insert eagerly
                ctx.statistics.regret_samples.append(regret if regret != float("inf") else best_score)
                if best is None or regret > best[0]:
                    best = (regret, block_id, top[0][0])
            if best is None:
                break
            _, block_id, cand = best
            ctx.solution.insert(cand.placement)
            inserted.append(block_id)
            remaining.remove(block_id)
            ctx.statistics.repaired_blocks += 1
            ctx.diagnostics.record_insertion(block_id, cand)
        return inserted


@dataclass
class _BeamNode:
    inserted: Tuple[int, ...]
    remaining: Tuple[int, ...]
    score: float
    solution: Any


def _deduplicate_beam(nodes: Sequence[_BeamNode]) -> List[_BeamNode]:
    best_by_set: Dict[Any, _BeamNode] = {}
    for node in nodes:
        key = frozenset(node.inserted)
        current = best_by_set.get(key)
        if current is None or node.score > current.score:
            best_by_set[key] = node
    return list(best_by_set.values())


class BeamInsertionStrategy(InsertionStrategy):
    """Genuine beam search over insertion sequences: at each depth every
    surviving partial solution is expanded with its top-scoring candidates
    for each still-pending block, duplicate insertion sets are collapsed,
    and the frontier is pruned back to the configured beam width."""

    def repair(self, pending: List[int], ctx: RepairContext) -> List[int]:
        width = max(1, self.config.beam.width)
        per_block_limit = max(1, self.config.beam.max_candidates_per_block)
        frontier = [_BeamNode(inserted=(), remaining=tuple(pending), score=0.0, solution=ctx.solution)]
        best_complete: Optional[_BeamNode] = None
        depth = 0
        max_depth = len(pending)

        while frontier and depth < max_depth:
            depth += 1
            children: List[_BeamNode] = []
            for node in frontier:
                if not node.remaining:
                    continue
                node_ctx = replace(ctx, solution=node.solution)
                for block_id in node.remaining:
                    candidates = _generate_candidates(node_ctx, block_id)
                    if not candidates:
                        continue
                    ranked = ctx.evaluator.rank(candidates)[:per_block_limit]
                    for cand, score in ranked:
                        child_solution = _clone(node.solution)
                        child_solution.insert(cand.placement)
                        new_remaining = tuple(b for b in node.remaining if b != block_id)
                        children.append(_BeamNode(
                            inserted=node.inserted + (block_id,),
                            remaining=new_remaining,
                            score=node.score + score,
                            solution=child_solution,
                        ))
            if not children:
                break
            children = _deduplicate_beam(children)
            children.sort(key=lambda n: n.score, reverse=True)
            frontier = children[:width]
            ctx.statistics.beam_expansions += len(children)

            complete = [n for n in frontier if not n.remaining]
            for node in complete:
                if best_complete is None or node.score > best_complete.score:
                    best_complete = node
            frontier = [n for n in frontier if n.remaining]

        result = best_complete
        if result is None and frontier:
            result = max(frontier, key=lambda n: n.score)
        if result is None:
            return []

        _restore(ctx.solution, _snapshot(result.solution))
        for block_id in result.inserted:
            ctx.statistics.repaired_blocks += 1
            ctx.diagnostics.record_insertion(block_id, None)
        return list(result.inserted)


class AdaptiveRepairPolicy(InsertionStrategy):
    """Switches between greedy, regret and beam insertion based on the
    `RepairStatistics` it is handed for the current call.

    This class makes no decision about *whose* history that is: if the
    caller passes a fresh, empty `RepairStatistics` (the `RepairOperator`
    default), the stagnation/acceptance-ratio checks below simply never
    trigger and only instance size (`len(pending)`) drives selection. Real
    cross-call adaptivity requires the caller to pass the same
    `RepairStatistics` back in on successive `RepairOperator.repair()` calls
    via `history=` -- that object, and the decision to keep or discard it
    between calls, belongs to the caller (e.g. an ALNS controller), not to
    this policy or to `RepairOperator`.
    """

    def __init__(self, config: RepairConfig):
        super().__init__(config)
        self._greedy = GreedyInsertionStrategy(config)
        self._regret = RegretInsertionStrategy(config, k=max(3, config.regret.k))
        self._beam = BeamInsertionStrategy(config)

    def select(self, pending: Sequence[int], stats: RepairStatistics) -> InsertionStrategy:
        if len(pending) <= 3:
            return self._beam
        if stats.consecutive_no_improvement > 5 or stats.recent_acceptance_ratio() < 0.2:
            return self._regret
        return self._greedy

    def repair(self, pending: List[int], ctx: RepairContext) -> List[int]:
        strategy = self.select(pending, ctx.statistics)
        return strategy.repair(pending, ctx)


# ---------------------------------------------------------------------------
# Public repair operators
# ---------------------------------------------------------------------------

class RepairOperator(ABC):
    """Base class for all repair operators.

    Orchestrates: pending-block ordering, transaction-safe insertion via a
    configured `InsertionStrategy`, and statistics/diagnostics collection.
    Subclasses configure behavior by overriding `_default_config` and/or
    `_build_strategy` rather than implementing independent insertion
    algorithms.

    Statelessness: the only data an operator instance carries between calls
    is its immutable configuration (`generator`, `config`, `name`, and the
    `InsertionStrategy` built from that configuration once at construction
    time). `repair()` builds a fresh, call-scoped `RepairStatistics` and
    `Diagnostics` on every invocation and does not carry either forward to
    the next call, unless the caller explicitly supplies persistent ones via
    `history=`/`diagnostics=` -- in which case the caller owns updating and
    resetting them across calls. `self.statistics` / `self.diagnostics`
    remain available after a call as a read-only snapshot of that call's
    outcome for convenience, but the operator itself never reads them back
    in on a later call.
    """

    def __init__(
        self,
        generator: Optional[CandidateGenerator] = None,
        *,
        config: Optional[RepairConfig] = None,
        move_evaluator: Optional[Any] = None,
    ):
        self.generator = generator or CandidateGenerator()
        self.name = self.__class__.__name__
        self.config = config or self._default_config()
        self._move_evaluator = move_evaluator
        self._strategy = self._build_strategy()
        # Placeholders only, representing "no call yet" -- overwritten
        # wholesale (never mutated in place across calls) by repair().
        self.statistics = RepairStatistics()
        self.diagnostics = Diagnostics(enabled=self.config.diagnostics.enabled)

    def _default_config(self) -> RepairConfig:
        return RepairConfig()

    def _build_strategy(self) -> InsertionStrategy:
        return GreedyInsertionStrategy(self.config)

    def repair(
        self,
        s: Any,
        removed: Optional[Sequence[int]] = None,
        *,
        history: Optional[RepairStatistics] = None,
        diagnostics: Optional[Diagnostics] = None,
    ) -> Any:
        """Repair ``s`` by inserting every pending block.

        ``history`` and ``diagnostics`` are optional caller-owned objects:
        pass the same instance across successive calls to accumulate
        cross-call history (e.g. to drive `AdaptiveRepairPolicy`). If
        omitted, a fresh instance is used for this call only and discarded
        afterwards -- this operator never retains it.
        """
        stats = history if history is not None else RepairStatistics()
        stats.reset_run()
        diag = diagnostics if diagnostics is not None else Diagnostics(enabled=self.config.diagnostics.enabled)

        started = time.perf_counter()

        data = raw(s.instance)
        blocks = data["blocks"]
        pending = list(removed) if removed is not None else [
            i for i in range(len(blocks)) if i not in s.assignments
        ]
        if not pending:
            self.statistics, self.diagnostics = stats, diag
            return s
        for block_id in pending:
            if block_id < 0 or block_id >= len(blocks):
                raise ValueError(f"invalid block id: {block_id}")

        pending = _order_pending(self.config.ordering, pending, blocks)
        objective_before = _objective(s)
        snapshot = _snapshot(s)
        original_assignments = copy.deepcopy(s.assignments)

        ctx = RepairContext(
            solution=s,
            blocks=blocks,
            generator=self.generator,
            evaluator=CandidateEvaluator(self.config.weights, move_evaluator=self._move_evaluator),
            filter_=CandidateFilter(self.config.filtering),
            scheduling=self.config.scheduling,
            ordering=self.config.ordering,
            statistics=stats,
            diagnostics=diag,
            original_assignments=original_assignments,
        )

        try:
            inserted = self._strategy.repair(pending, ctx)
            failed = [b for b in pending if b not in inserted]
            if failed:
                stats.failed_insertions += len(failed)
                stats.rollback_count += 1
                _restore(s, snapshot)
                self.statistics, self.diagnostics = stats, diag
                return s
            stats.repaired_blocks += len(inserted)
            _finalize(s)
        except Exception:
            stats.rollback_count += 1
            _restore(s, snapshot)
            self.statistics, self.diagnostics = stats, diag
            raise
        finally:
            stats.runtime_seconds += time.perf_counter() - started

        objective_after = _objective(s)
        stats.record_repair_outcome(objective_before, objective_after)
        self.statistics, self.diagnostics = stats, diag
        return s


class GreedyRepair(RepairOperator):
    """Always inserts the globally best (block, candidate) pair available."""


class Regret2Repair(RepairOperator):
    def _default_config(self) -> RepairConfig:
        return RepairConfig(regret=RegretConfig(k=2))

    def _build_strategy(self) -> InsertionStrategy:
        return RegretInsertionStrategy(self.config, k=2)


class Regret3Repair(RepairOperator):
    def _default_config(self) -> RepairConfig:
        return RepairConfig(regret=RegretConfig(k=3))

    def _build_strategy(self) -> InsertionStrategy:
        return RegretInsertionStrategy(self.config, k=3)


class RegretKRepair(RepairOperator):
    def __init__(self, generator: Optional[CandidateGenerator] = None, k: int = 3, **kwargs: Any):
        self._k = max(2, k)
        super().__init__(generator, **kwargs)

    def _default_config(self) -> RepairConfig:
        return RepairConfig(regret=RegretConfig(k=self._k))

    def _build_strategy(self) -> InsertionStrategy:
        return RegretInsertionStrategy(self.config, k=self.config.regret.k)


class BeamRepair(RepairOperator):
    def _build_strategy(self) -> InsertionStrategy:
        return BeamInsertionStrategy(self.config)


class PackingAwareRepair(RepairOperator):
    def _default_config(self) -> RepairConfig:
        return RepairConfig(weights=EvaluationWeights(
            objective=0.5, fragmentation=0.2, spatial_quality=0.2, utilization=0.1,
        ))


class CongestionAwareRepair(RepairOperator):
    def _default_config(self) -> RepairConfig:
        return RepairConfig(
            weights=EvaluationWeights(objective=0.5, congestion=0.3, temporal_feasibility=0.2),
            scheduling=SchedulingPolicy.CONFLICT_AWARE,
        )


class WorkloadAwareRepair(RepairOperator):
    def _default_config(self) -> RepairConfig:
        return RepairConfig(weights=EvaluationWeights(
            objective=0.5, workload_balance=0.4, utilization=0.1,
        ))


class PreferenceAwareRepair(RepairOperator):
    def _default_config(self) -> RepairConfig:
        return RepairConfig(weights=EvaluationWeights(objective=0.5, preference=0.5))


class AdaptiveRepair(RepairOperator):
    def _build_strategy(self) -> InsertionStrategy:
        return AdaptiveRepairPolicy(self.config)