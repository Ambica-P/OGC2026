"""
Destroy layer: production-quality, competition-grade ALNS destroy operator
framework with configurable ranking/selection strategies, exception safety,
comprehensive statistics, and optional diagnostics.

Public API (frozen – backward-compatible with all callers):
    DestroyOperator         – abstract base; .destroy(), .rank(), .count()
    RandomRemoval           – uniform random selection
    WorstRemoval            – duration-ranked worst-first
    RelatedRemoval          – relatedness-based cluster removal
    ShawRemoval             – multi-component similarity removal
    CongestionRemoval       – multi-indicator congestion removal
    SpatialClusterRemoval   – nearest-neighbour region-growing removal
    TemporalClusterRemoval  – temporal interval clustering
    HighWorkloadRemoval     – workload-ranked removal
    LargeBlockRemoval       – geometry-ranked removal
    CriticalBlockRemoval    – solution-importance removal
    WorstPreferenceRemoval  – preference-loss removal
    WorstTardinessRemoval   – tardiness-ranked removal
    BayRemoval              – bay-targeted adaptive removal
    OrientationRemoval      – orientation-imbalance removal
    CraneConflictRemoval    – crane-conflict removal
    FragmentationRemoval    – spatial fragmentation removal
    AdaptiveRandomRemoval   – adaptively randomised removal

    GraphExpansionRemoval        – seed + weighted expansion over any
                                    precomputed PreprocessedInstance graph
    HighInteractionRemoval       – highest total InteractionGraph weight
    TemporalGraphClusterRemoval  – cluster expansion over the precomputed
                                    TemporalConflictGraph
    CraneGraphClusterRemoval     – cluster expansion over the precomputed
                                    CraneDependencyGraph
    BayCompetitionClusterRemoval – cluster expansion over the precomputed
                                    BayCompetitionGraph

Internal strategy interfaces (non-public, no callers should reference):
    RankingStrategy, SimilarityStrategy, SelectionStrategy,
    NeighborhoodPolicy, AdaptiveRemovalPolicy

Configuration:
    DestroyConfig  – dataclass controlling all tunable knobs

Statistics:
    OperatorStats  – per-operator execution statistics with .export()

Search context:
    SearchContext  – snapshot of ALNS loop state, passed as an explicit
                    *runtime parameter* to count()/rank()/destroy().

Statelessness contract
----------------------
Every destroy operator implements a **neighborhood transformation** only:
given a `Solution` and (optionally) a `SearchContext` snapshot, it removes a
set of blocks and returns the result. Operators depend on nothing but:

  * the `Solution` passed to `destroy()` (and, through it, the
    `PreprocessedInstance` reachable via ``s.instance`` — see ``_raw()``),
  * runtime parameters supplied at construction (``fraction``, ``seed``,
    ``cfg``) or per-call (``context``).

No operator accumulates history, learns weights, or otherwise changes its
own future behavior based on the outcome of a previous ``destroy()`` call:

  * `OperatorStats` / `diagnostics()` are **write-only telemetry**. They are
    exported for an external orchestration layer (e.g. adaptive
    operator-selection in the ALNS loop) to consume — an operator never
    reads its own stats to change how it ranks or counts blocks.
  * `SearchContext` is a **per-call input**, not learned state. Every
    `count()`/`rank()`/`destroy()` call accepts an explicit ``context=``
    argument; nothing about a past context is merged, averaged, or
    remembered across calls.
  * `update_context(ctx)` is a **legacy convenience** for callers using the
    historical two-call pattern (``update_context()`` then ``destroy(s)``
    with no explicit ``context=``). It simply overwrites a single stored
    snapshot — never accumulates — and new code should prefer passing
    ``context=`` explicitly for fully stateless operator usage.

Adaptive *operator selection* (deciding which operator to run next, or
re-weighting operators from their stats) is explicitly out of scope here —
that belongs in the ALNS orchestration layer, not in this module.
"""
from __future__ import annotations

import dataclasses
import heapq
import math
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import (
    Any, Callable, Dict, List, Optional, Set, Tuple,
)

# ---------------------------------------------------------------------------
# Instance accessor (mirrors solution.raw())
#
# This is the single seam through which any operator reaches
# PreprocessedInstance-derived static data. No operator parses raw instance
# data any other way.
# ---------------------------------------------------------------------------

def _raw(instance: Any) -> dict:
    """Return the unwrapped raw instance dict, stripping any proxy wrapper."""
    return getattr(instance, 'raw_instance', instance)


# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

BlockId = int
BayId = int
Score = float
RankedList = List[BlockId]


# ═══════════════════════════════════════════════════════════════════════════
# Search context
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class SearchContext:
    """Snapshot of ALNS search-loop state consumed by adaptive strategies.

    All fields are optional; operators must tolerate their default values
    and fall back to sensible non-adaptive behavior when context is absent.

    Pass ``context=ctx`` directly to ``count()``/``rank()``/``destroy()``
    before each destroy call. (``operator.update_context(ctx)`` remains
    available as a legacy convenience — see the module-level statelessness
    contract above.) Adaptive strategies consult it for:
        - phase  (early exploration vs late exploitation)
        - stagnation  (consecutive non-improving iterations)
        - acceptance_ratio  (fraction of recent solutions accepted)
        - improvement_rate  (fraction that improved the incumbent)
        - restart_count  (how many times search restarted)
        - operator_performance  (recent ALNS reward signal for this operator)
    """

    iteration: int = 0
    max_iterations: int = 1
    stagnation_count: int = 0
    acceptance_ratio: float = 1.0
    improvement_rate: float = 0.0
    restart_count: int = 0
    operator_performance: float = 0.0


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class DestroyConfig:
    """Immutable configuration for a destroy operator.

    All fields have defaults that reproduce the original skeleton behavior;
    override only the fields you wish to change.

    Invariants:
        min_fraction ≤ fraction ≤ max_fraction (enforced in count()).
        0 ≤ rcl_alpha ≤ 1.
        tournament_size ≥ 1.
        biased_exponent > 0.
    """

    # ── Neighborhood size ────────────────────────────────────────────────
    # Kept at 5-20% (was 5-30%): the wider ceiling let AdaptiveFractionPolicy
    # (see below) balloon removal size well past what a single repair pass
    # can profitably fix, which both slows each destroy+repair round down
    # and hands the repair phase a harder, less local neighborhood to patch.
    # 15-20% remains reachable, but only via stag_adj once stagnation is
    # actually prolonged -- see AdaptiveFractionPolicy.count().
    min_fraction: float = 0.05
    max_fraction: float = 0.20
    adaptive_size: bool = True          # adjust fraction with SearchContext

    # ── Selection policy ─────────────────────────────────────────────────
    # 'top_k' | 'random_top_k' | 'roulette' | 'rcl' |
    # 'tournament' | 'biased' | 'adaptive'
    selection_policy: str = 'top_k'
    rcl_alpha: float = 0.20             # RCL: fraction of best-score range kept
    tournament_size: int = 3
    biased_exponent: float = 2.0        # biased: weight ∝ 1/rank^exponent

    # ── Shaw similarity weights ──────────────────────────────────────────
    shaw_w_temporal: float = 1.0
    shaw_w_spatial: float = 1.0
    shaw_w_workload: float = 0.5
    shaw_w_duration: float = 0.5
    shaw_w_size: float = 0.5
    shaw_w_preference: float = 0.3
    shaw_w_congestion: float = 0.3
    shaw_w_orientation: float = 0.2

    # ── Congestion indicator weights ─────────────────────────────────────
    cong_w_utilization: float = 1.0
    cong_w_workload: float = 0.8
    cong_w_overlap_density: float = 0.6
    cong_w_fragmentation: float = 0.4
    cong_w_idle: float = 0.3

    # ── Adaptive-random tuning ───────────────────────────────────────────
    ar_stagnation_boost: float = 0.5   # randomness added per stagnation unit
    ar_stagnation_scale: float = 100.0  # divisor for stagnation signal

    # ── Diagnostics ──────────────────────────────────────────────────────
    diagnostics: bool = False


# ═══════════════════════════════════════════════════════════════════════════
# Statistics
# ═══════════════════════════════════════════════════════════════════════════

@dataclass
class OperatorStats:
    """Per-operator statistics accumulated across destroy() calls.

    Pure telemetry: this object records what happened, and nothing in this
    module ever reads it back to change a future ``rank()``/``count()``/
    ``destroy()`` decision. Any adaptive re-weighting built on these numbers
    (e.g. an ALNS loop favoring operators with better ``average_obj_
    improvement``) belongs entirely in that external orchestration layer.

    Call ``export()`` to obtain a JSON-serialisable dict.
    Call ``record_improvement(delta)`` after a paired repair to record the
    objective-improvement signal.
    """

    executions: int = 0
    removed_blocks: int = 0
    rollbacks: int = 0
    failures: int = 0
    total_runtime: float = 0.0
    total_obj_improvement: float = 0.0
    obj_improvement_count: int = 0
    neighborhood_sizes: List[int] = field(default_factory=list)

    # Diagnostic snapshot storage (populated only when cfg.diagnostics=True)
    _score_snapshots: List[Dict[BlockId, Score]] = field(
        default_factory=list, repr=False
    )

    # ── Derived properties ───────────────────────────────────────────────

    @property
    def average_removal_size(self) -> float:
        """Mean number of blocks removed per destroy() call."""
        return self.removed_blocks / max(1, self.executions)

    @property
    def average_runtime(self) -> float:
        """Mean wall-clock seconds per destroy() call."""
        return self.total_runtime / max(1, self.executions)

    @property
    def average_obj_improvement(self) -> float:
        """Mean objective improvement recorded via record_improvement()."""
        return self.total_obj_improvement / max(1, self.obj_improvement_count)

    def record_improvement(self, delta: float) -> None:
        """Accumulate an objective-improvement observation from the repair phase."""
        if delta != 0.0:
            self.total_obj_improvement += delta
            self.obj_improvement_count += 1

    def export(self) -> Dict[str, Any]:
        """Return a JSON-serialisable statistics dict."""
        return {
            'executions': self.executions,
            'removed_blocks': self.removed_blocks,
            'average_removal_size': self.average_removal_size,
            'rollbacks': self.rollbacks,
            'failures': self.failures,
            'average_runtime_s': self.average_runtime,
            'average_obj_improvement': self.average_obj_improvement,
            'neighborhood_sizes': list(self.neighborhood_sizes),
        }


# ═══════════════════════════════════════════════════════════════════════════
# Strategy protocols (ABCs)
#
# NOTE: RankingStrategy, SimilarityStrategy and AdaptiveRemovalPolicy are
# declared as documented extension points but are not currently instantiated
# anywhere in this module (concrete ranking/similarity logic lives in the
# free functions and DestroyOperator.rank() overrides below instead). They
# are kept as part of the documented (non-public) interface surface for
# future concrete strategies and are not "dead code" in the sense of being
# unreachable — just not yet implemented against.
# ═══════════════════════════════════════════════════════════════════════════

class RankingStrategy(ABC):
    """Assign a scalar removal-priority score to each candidate block.

    Higher score ↔ higher removal priority.
    """

    @abstractmethod
    def scores(
        self, s: Any, candidates: List[BlockId]
    ) -> Dict[BlockId, Score]:
        """Return {block_id: score} for every id in *candidates*."""


class SimilarityStrategy(ABC):
    """Measure relatedness between a seed block and a candidate block.

    Returns a value in [0, 1].  Higher → more similar → higher removal priority
    in Shaw-style operators.
    """

    @abstractmethod
    def similarity(
        self, s: Any, seed: BlockId, candidate: BlockId
    ) -> float:
        """Normalized similarity in [0, 1]."""


class SelectionStrategy(ABC):
    """Select k block_ids from a score-ranked list.

    *ranked* is ordered descending by score.  Implementations may ignore
    *scores* and rely solely on rank position, or use both. *context*, if
    given, is the current `SearchContext` — a plain runtime parameter, not
    something implementations should retain between calls.
    """

    @abstractmethod
    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        """Return up to k distinct block_ids from *ranked*."""


class NeighborhoodPolicy(ABC):
    """Decide how many blocks to remove given current search state.

    *context*, if given, is the current `SearchContext` — a plain runtime
    parameter, not something implementations should retain between calls.
    """

    @abstractmethod
    def count(
        self,
        s: Any,
        fraction: float,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> int:
        """Return the target removal count (≥ 1)."""


class AdaptiveRemovalPolicy(ABC):
    """Adjust destroy randomness or fraction from a SearchContext.

    Unused in this module today (see the note above the strategy-protocol
    section) — reserved for a future policy that needs its own internal
    adaptation state, as opposed to `NeighborhoodPolicy`/`SelectionStrategy`,
    which now take `context` as a plain per-call parameter.
    """

    @abstractmethod
    def adapt(self, context: SearchContext) -> None:
        """Update internal state from *context*."""

    @abstractmethod
    def effective_fraction(self, base_fraction: float) -> float:
        """Return the fraction to use for this destroy call."""


# ═══════════════════════════════════════════════════════════════════════════
# Neighborhood policies
# ═══════════════════════════════════════════════════════════════════════════

class FixedFractionPolicy(NeighborhoodPolicy):
    """Remove round(n × fraction) blocks, clamped to [1, n]."""

    def count(
        self,
        s: Any,
        fraction: float,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> int:
        n = len(s.assignments)
        return max(1, min(n, round(n * fraction)))


class AdaptiveFractionPolicy(NeighborhoodPolicy):
    """Adjust fraction dynamically from an explicit SearchContext parameter.

    Adjustments applied to *base_fraction*:
        phase_adj    – reduces fraction late in search (exploitation bias)
        stag_adj     – increases fraction under stagnation (diversification)
        accept_adj   – increases fraction when acceptance rate is low
        restart_adj  – brief surge after a restart
    All adjustments are bounded by [cfg.min_fraction, cfg.max_fraction].

    Holds no context between calls — ``context`` is read fresh from the
    parameter on every ``count()`` call.
    """

    # Number of consecutive non-improving destroy/repair rounds tolerated
    # before stagnation starts widening the removal fraction at all. Below
    # this, stag_adj is 0 and the effective fraction is governed by
    # phase/accept/restart adjustments alone.
    _STAGNATION_GRACE: int = 5

    def __init__(self, cfg: DestroyConfig) -> None:
        self._cfg = cfg

    def count(
        self,
        s: Any,
        fraction: float,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> int:
        n = len(s.assignments)
        if n == 0:
            return 0
        cfg = self._cfg
        f = fraction
        if context is not None:
            phase = context.iteration / max(1, context.max_iterations)
            phase_adj = -0.05 * phase
            # Only widen the neighborhood once stagnation is *prolonged*
            # (past `_STAGNATION_GRACE` non-improving destroy/repair
            # rounds); before that, stay at/near the base 5-10% fraction so
            # most iterations keep destroying small, cheaply-repairable
            # neighborhoods. Ramp is gradual (0.015/unit) so reaching the
            # 15-20% band takes sustained stagnation, not a couple of
            # unlucky iterations, and cfg.max_fraction still hard-caps it.
            excess_stagnation = max(0, context.stagnation_count - self._STAGNATION_GRACE)
            stag_adj = 0.015 * min(excess_stagnation, 10)
            accept_adj = 0.02 * (1.0 - context.acceptance_ratio)
            restart_adj = (
                0.05
                if context.restart_count > 0 and context.stagnation_count == 0
                else 0.0
            )
            f += phase_adj + stag_adj + accept_adj + restart_adj
        f = max(cfg.min_fraction, min(cfg.max_fraction, f))
        return max(1, min(n, round(n * f)))


# ═══════════════════════════════════════════════════════════════════════════
# Selection strategies
# ═══════════════════════════════════════════════════════════════════════════

def _sample_until_k_unique(
    k: int, rng: random.Random, pick_one: Callable[[], BlockId]
) -> List[BlockId]:
    """Repeatedly call ``pick_one()`` (a single-candidate rng-based picker),
    keeping only unique results, until *k* unique picks are gathered or an
    attempt budget (20 * k) is exhausted.

    Shared dedup-loop scaffold for every stochastic-without-replacement
    `SelectionStrategy` below (previously duplicated three times, once each
    in roulette, biased and tournament selection).
    """
    selected: List[BlockId] = []
    seen: Set[BlockId] = set()
    attempts = 0
    max_attempts = k * 20
    while len(selected) < k and attempts < max_attempts:
        bid = pick_one()
        if bid not in seen:
            selected.append(bid)
            seen.add(bid)
        attempts += 1
    return selected


def _sample_without_replacement_cumulative(
    ranked: RankedList, weights: List[float], k: int, rng: random.Random
) -> List[BlockId]:
    """Weighted sampling without replacement via cumulative-distribution
    search: build a CDF from *weights* (aligned with *ranked*), then repeatedly
    draw a uniform random number and binary-scan (linear here) the CDF for a
    hit, skipping already-picked ids.

    Shared by `RouletteSelection` and `BiasedRandomSelection` — the only
    difference between those two strategies is how ``weights`` is derived
    (raw scores vs. rank-based power law), not how the sampling loop works.
    """
    if not ranked:
        return []
    total = sum(weights)
    if total <= 0:
        return []
    cum: List[float] = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cum.append(acc)

    def _pick() -> BlockId:
        r = rng.random()
        idx = next((i for i, c in enumerate(cum) if c >= r), len(cum) - 1)
        return ranked[idx]

    return _sample_until_k_unique(k, rng, _pick)


class DeterministicTopK(SelectionStrategy):
    """Always return the k highest-scoring candidates."""

    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        return ranked[:k]


class RandomizedTopK(SelectionStrategy):
    """Randomly sample k from the top-2k candidates."""

    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        pool = ranked[: max(k, 2 * k)]
        return rng.sample(pool, min(k, len(pool)))


class RouletteSelection(SelectionStrategy):
    """Fitness-proportionate (roulette-wheel) selection without replacement."""

    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        if not ranked:
            return []
        weights = [max(0.0, scores.get(b, 0.0)) + 1e-9 for b in ranked]
        return _sample_without_replacement_cumulative(ranked, weights, k, rng)


class RCLSelection(SelectionStrategy):
    """Restricted Candidate List: only consider blocks within alpha of best.

    Invariant: rcl_alpha ∈ [0, 1].  0 → deterministic top-1; 1 → uniform.
    """

    def __init__(self, alpha: float = 0.20) -> None:
        self._alpha = max(0.0, min(1.0, alpha))

    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        if not ranked:
            return []
        best = scores.get(ranked[0], 0.0)
        worst = scores.get(ranked[-1], 0.0)
        threshold = best - self._alpha * (best - worst)
        rcl = [b for b in ranked if scores.get(b, 0.0) >= threshold - 1e-12]
        if not rcl:
            rcl = ranked[:1]
        return rng.sample(rcl, min(k, len(rcl)))


class TournamentSelection(SelectionStrategy):
    """Run k independent tournaments each of size t; winner = highest score."""

    def __init__(self, t: int = 3) -> None:
        self._t = max(1, t)

    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        if not ranked:
            return []
        t = min(self._t, len(ranked))

        def _pick() -> BlockId:
            contestants = rng.sample(ranked, t)
            return max(contestants, key=lambda b: scores.get(b, 0.0))

        return _sample_until_k_unique(k, rng, _pick)


class BiasedRandomSelection(SelectionStrategy):
    """Power-law biased selection: weight ∝ 1 / rank^exponent.

    Rank 1 (best score) has weight 1; rank n has weight 1/n^exp.
    Higher exponent concentrates selection on top candidates.
    """

    def __init__(self, exponent: float = 2.0) -> None:
        self._exp = max(0.01, exponent)

    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        if not ranked:
            return []
        weights = [1.0 / (i + 1) ** self._exp for i in range(len(ranked))]
        return _sample_without_replacement_cumulative(ranked, weights, k, rng)


class AdaptiveRandomSelection(SelectionStrategy):
    """Noise-widened selection: expands the candidate pool under stagnation.

    Under zero stagnation the pool is exactly the top-k candidates
    (deterministic).  As stagnation grows, the pool widens to include
    lower-ranked candidates proportionally.

    Holds no context between calls — ``context`` is read fresh from the
    parameter on every ``select()`` call.
    """

    def __init__(self, cfg: DestroyConfig) -> None:
        self._cfg = cfg

    def select(
        self,
        ranked: RankedList,
        scores: Dict[BlockId, Score],
        k: int,
        rng: random.Random,
        context: Optional[SearchContext] = None,
    ) -> List[BlockId]:
        if not ranked:
            return []
        stag = context.stagnation_count if context else 0
        noise = min(
            0.9,
            stag * self._cfg.ar_stagnation_boost
            / max(1.0, self._cfg.ar_stagnation_scale),
        )
        pool_size = max(k, round(k + noise * (len(ranked) - k)))
        pool_size = min(pool_size, len(ranked))
        pool = ranked[:pool_size]
        return rng.sample(pool, min(k, len(pool)))


def _build_selection_strategy(cfg: DestroyConfig) -> SelectionStrategy:
    """Instantiate the SelectionStrategy named in ``cfg.selection_policy``."""
    p = cfg.selection_policy
    if p == 'top_k':
        return DeterministicTopK()
    if p == 'random_top_k':
        return RandomizedTopK()
    if p == 'roulette':
        return RouletteSelection()
    if p == 'rcl':
        return RCLSelection(cfg.rcl_alpha)
    if p == 'tournament':
        return TournamentSelection(cfg.tournament_size)
    if p == 'biased':
        return BiasedRandomSelection(cfg.biased_exponent)
    if p == 'adaptive':
        return AdaptiveRandomSelection(cfg)
    raise ValueError(f"Unknown selection_policy: {p!r}")


# ═══════════════════════════════════════════════════════════════════════════
# Geometry helpers
# ═══════════════════════════════════════════════════════════════════════════

def _geom_bbox(
    state: Any, p: Any
) -> Tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) for Placement *p* using the geometry cache.

    Falls back to unit footprint (x, y, x+1, y+1) on any error.
    """
    try:
        fi = state._geom.get(p.block_id, p.orient_idx)
        return (p.x, p.y, p.x + fi.width, p.y + fi.height)
    except Exception:
        return (p.x, p.y, p.x + 1, p.y + 1)


def _bbox_area(bbox: Tuple[int, int, int, int]) -> int:
    """Return the area of an axis-aligned bbox (x0, y0, x1, y1)."""
    return max(0, (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))


def _bbox_distance(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> float:
    """L1 distance between the centres of two bboxes."""
    ax = (a[0] + a[2]) * 0.5
    ay = (a[1] + a[3]) * 0.5
    bx = (b[0] + b[2]) * 0.5
    by_ = (b[1] + b[3]) * 0.5
    return abs(ax - bx) + abs(ay - by_)


def _bbox_overlap(
    a: Tuple[int, int, int, int],
    b: Tuple[int, int, int, int],
) -> bool:
    """True when two bboxes (exclusive upper bound) genuinely overlap."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


# ═══════════════════════════════════════════════════════════════════════════
# Scoring helpers
# ═══════════════════════════════════════════════════════════════════════════

class _WeightedAverageAccumulator:
    """Accumulates a weighted average of indicators clamped to [0, 1].

    Shared by `_shaw_similarity` and `_bay_congestion_scores`, which both
    used to implement this exact clamp-and-accumulate pattern as a local
    ``nonlocal``-closure (``_add`` / ``_add_cong``) — now a single reusable
    utility instead of two duplicated copies.
    """

    __slots__ = ("total_weight", "total_value")

    def __init__(self) -> None:
        self.total_weight = 0.0
        self.total_value = 0.0

    def add(self, weight: float, value: float) -> None:
        self.total_weight += weight
        self.total_value += weight * max(0.0, min(1.0, value))

    def result(self) -> float:
        return self.total_value / max(self.total_weight, 1e-12)


def _normalize_scores(
    scores: Dict[BlockId, Score],
) -> Dict[BlockId, Score]:
    """Min-max normalize *scores* to [0, 1] in-place (returns new dict).

    If all values are equal, every entry maps to 1.0.
    """
    if not scores:
        return {}
    lo = min(scores.values())
    hi = max(scores.values())
    span = hi - lo
    if span < 1e-12:
        return {k: 1.0 for k in scores}
    return {k: (v - lo) / span for k, v in scores.items()}


def _top_k_ids(
    scores: Dict[BlockId, Score], k: int
) -> RankedList:
    """Return up to k block_ids sorted descending by score (partial sort).

    Uses heapq.nlargest when k < n for O(n + k log n) complexity instead
    of O(n log n) full sort.
    """
    n = len(scores)
    if n == 0:
        return []
    if k >= n:
        return sorted(scores, key=scores.__getitem__, reverse=True)
    return heapq.nlargest(k, scores, key=scores.__getitem__)


def _combine_scores(
    components: List[Tuple[float, Dict[BlockId, Score]]],
    candidates: Optional[Set[BlockId]] = None,
) -> Dict[BlockId, Score]:
    """Weighted sum of independently normalized score dicts.

    Each component dict is min-max normalized to [0, 1] before weighting.
    Missing block_ids in a component contribute 0 for that component.

    Args:
        components: list of (weight, raw_score_dict).
        candidates: if provided, only these block_ids are included in output.
    """
    result: Dict[BlockId, float] = {}
    for w, raw_scores in components:
        if not raw_scores or w == 0.0:
            continue
        norm = _normalize_scores(raw_scores)
        for bid, v in norm.items():
            if candidates is not None and bid not in candidates:
                continue
            result[bid] = result.get(bid, 0.0) + w * v
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Graph helpers
# ═══════════════════════════════════════════════════════════════════════════

def _build_contact_graph(s: Any) -> Dict[BlockId, Set[BlockId]]:
    """Return spatial-adjacency graph: blocks touching or overlapping.

    Uses AdaptiveSpatialIndex when available (O(n × bucket_size)); falls
    back to O(n²) per-bay pairwise check when the index is absent.

    Touching is defined as bboxes overlapping when each is expanded by 1
    in each direction.
    """
    adj: Dict[BlockId, Set[BlockId]] = {bid: set() for bid in s.assignments}
    state = s.state
    for j, placements in state.bay_occupancy.items():
        if len(placements) < 2:
            continue
        spatial = state.spatial_idx.get(j)
        for p in placements:
            if p.block_id not in adj:
                adj[p.block_id] = set()
            try:
                bbox = _geom_bbox(state, p)
                ex = (bbox[0] - 1, bbox[1] - 1, bbox[2] + 1, bbox[3] + 1)
                if spatial is not None:
                    neighbours = spatial.candidates(
                        ex[0], ex[1], ex[2], ex[3]
                    )
                    for nbid in neighbours:
                        if nbid != p.block_id and nbid in s.assignments:
                            adj[p.block_id].add(nbid)
                            adj.setdefault(nbid, set()).add(p.block_id)
                else:
                    for q in placements:
                        if q.block_id == p.block_id:
                            continue
                        qbbox = _geom_bbox(state, q)
                        if _bbox_overlap(ex, qbbox):
                            adj[p.block_id].add(q.block_id)
                            adj.setdefault(q.block_id, set()).add(p.block_id)
            except Exception:
                pass
    return adj


def _build_temporal_conflict_graph(
    s: Any,
) -> Dict[BlockId, Set[BlockId]]:
    """Return temporal-overlap graph: blocks whose [entry, exit) intervals intersect.

    Uses AugmentedTemporalIndex.overlapping() for O(log n + k) per block.
    """
    adj: Dict[BlockId, Set[BlockId]] = {bid: set() for bid in s.assignments}
    temporal = s.state.temporal_idx
    for bid, p in s.assignments.items():
        try:
            overlapping = temporal.overlapping(p.entry_time, p.exit_time)
            for other in overlapping:
                if other != bid and other in s.assignments:
                    adj[bid].add(other)
                    adj.setdefault(other, set()).add(bid)
        except Exception:
            pass
    return adj


# ═══════════════════════════════════════════════════════════════════════════
# Preprocessing-graph accessors
#
# TemporalConflictGraph, CraneDependencyGraph, BayCompetitionGraph,
# SpatialInteractionGraph, ObjectiveInteractionGraph, and InteractionGraph
# (see graphs.py) are each computed exactly once by GraphBuilder ahead of
# the search and are reachable off the PreprocessedInstance associated
# with a Solution. The accessors below let operators consult that static,
# already-paid-for relatedness data instead of re-deriving it from live
# solution state on every destroy() call (as `_build_contact_graph` /
# `_build_temporal_conflict_graph` above must, since those graphs *do*
# depend on live placement). Every accessor is read-only and degrades to
# `None` / an empty mapping rather than raising, so graph-driven operators
# remain safe against test doubles that only populate `s.assignments` /
# `s.state` and never wire up a full PreprocessedInstance.
# ═══════════════════════════════════════════════════════════════════════════

def _preprocessed_instance(s: Any) -> Optional[Any]:
    """Return the PreprocessedInstance reachable from *s*, or None.

    Tries, in order: `s.instance` itself (if it already exposes
    `interaction_graph`, i.e. it *is* a PreprocessedInstance), a small set
    of conventional unwrap attributes on a proxy wrapper, and a dict-style
    raw payload carrying the instance under a conventional key. Mirrors
    the defensive-unwrap style of `_raw()` above but for the *graph* view
    of the instance rather than the flat `{'blocks': [...], 'bays': [...]}`
    view. Never raises.
    """
    instance = getattr(s, 'instance', None)
    if instance is None:
        return None
    if hasattr(instance, 'interaction_graph'):
        return instance
    for attr in ('preprocessed', 'preprocessed_instance', 'raw_instance'):
        candidate = getattr(instance, attr, None)
        if candidate is not None and hasattr(candidate, 'interaction_graph'):
            return candidate
    raw = _raw(instance)
    if isinstance(raw, dict):
        for key in ('preprocessed', 'preprocessed_instance', 'instance'):
            candidate = raw.get(key)
            if candidate is not None and hasattr(candidate, 'interaction_graph'):
                return candidate
    return None


def _block_index_map(pre: Any) -> Dict[BlockId, int]:
    """Return ``{block_id: graph_node_index}`` for every id in
    ``pre.block_ids``.

    Built once per call site in O(n) rather than via repeated
    ``PreprocessedInstance.index_of()`` lookups, each of which is an O(n)
    linear scan — looping that per candidate block would make any ranking
    pass O(n^2).
    """
    try:
        return {bid: i for i, bid in enumerate(pre.block_ids)}
    except Exception:
        return {}


def _present_index_map(
    s: Any, pre: Any
) -> Tuple[Dict[BlockId, int], Dict[int, BlockId]]:
    """Return ``(block_id -> graph_index, graph_index -> block_id)``
    restricted to blocks currently in ``s.assignments``.

    Blocks already removed from the solution (mid-ALNS-iteration) simply
    have no entry in either direction, so downstream expansion never
    walks onto an unassigned block.
    """
    id_to_idx = _block_index_map(pre)
    fwd: Dict[BlockId, int] = {}
    rev: Dict[int, BlockId] = {}
    for bid in s.assignments:
        idx = id_to_idx.get(bid)
        if idx is not None:
            fwd[bid] = idx
            rev[idx] = bid
    return fwd, rev


def _graph_node_scores(
    graph: Any, rev: Dict[int, BlockId]
) -> Dict[BlockId, float]:
    """Score every present block by its total incident weight in *graph*.

    Works uniformly across every precomputed graph type: the three
    combination graphs (Spatial/Objective/InteractionGraph) expose
    ``node_score``; ``TemporalConflictGraph`` exposes the equivalent
    ``weighted_degree``. Either way, a higher score means the block
    participates in more / stronger edges — a genuine interaction hub.
    """
    node_score = getattr(graph, 'node_score', None)
    if node_score is None:
        node_score = getattr(graph, 'weighted_degree', None)
    if node_score is None:
        return {}
    scores: Dict[BlockId, float] = {}
    for idx, bid in rev.items():
        if 0 <= idx < len(node_score):
            scores[bid] = float(node_score[idx])
    return scores


def _graph_weighted_neighbors(
    graph: Any, idx: int
) -> Tuple[Tuple[int, float], ...]:
    """Return ``(neighbor_index, weight)`` pairs for node *idx* in *graph*,
    pre-sorted descending by weight (as every graphs.py structure
    guarantees), or ``()`` if unavailable / out of range.
    """
    wn = getattr(graph, 'weighted_neighbors', None)
    if wn is None or not (0 <= idx < len(wn)):
        return ()
    return wn[idx]


def _graph_cluster_expand(
    graph: Any,
    seed_idx: int,
    rev: Dict[int, BlockId],
    rng: random.Random,
    randomize: bool = True,
) -> RankedList:
    """Grow a removal-priority ordering from ``seed_idx`` by weighted graph
    expansion (Prim-style frontier growth) over *graph*, restricted to the
    blocks present in ``rev`` (graph indices with a live assignment).

    At each step every unvisited neighbour of the current cluster is a
    candidate, weighted by its cumulative edge strength into the cluster
    so far. The strongest candidate wins deterministically when
    ``randomize`` is False; when True (the default — keeps diversification
    alive across repeated destroy() calls from the same seed) a candidate
    is drawn by roulette selection over those cumulative strengths, so the
    operator does not collapse onto an identical neighbourhood every time.

    Any present block never reached by expansion (a disconnected
    component in *graph*, e.g. a block sharing no bay/time/objective
    similarity with the seed's component) is appended afterwards in
    random order, so the returned list always covers every currently
    assigned block — ``rank()`` callers never need a separate fallback
    pass to fill out the tail of the ranking.
    """
    if seed_idx not in rev:
        ids = list(rev.values())
        rng.shuffle(ids)
        return ids

    visited: Set[int] = {seed_idx}
    ordered: List[BlockId] = [rev[seed_idx]]
    frontier: Dict[int, float] = {}

    def _absorb(idx: int) -> None:
        for nb, w in _graph_weighted_neighbors(graph, idx):
            if nb in visited or nb not in rev:
                continue
            frontier[nb] = frontier.get(nb, 0.0) + float(w)

    _absorb(seed_idx)

    while frontier:
        candidates = list(frontier.items())
        if randomize and len(candidates) > 1:
            weights = [max(w, 1e-9) for _, w in candidates]
            total = sum(weights)
            r = rng.random() * total
            acc = 0.0
            next_idx = candidates[-1][0]
            for (idx, _), w in zip(candidates, weights):
                acc += w
                if acc >= r:
                    next_idx = idx
                    break
        else:
            next_idx = max(candidates, key=lambda kv: kv[1])[0]

        frontier.pop(next_idx, None)
        visited.add(next_idx)
        ordered.append(rev[next_idx])
        _absorb(next_idx)

    remaining = [bid for idx, bid in rev.items() if idx not in visited]
    rng.shuffle(remaining)
    return ordered + remaining


# ═══════════════════════════════════════════════════════════════════════════
# Multi-component Shaw similarity
# ═══════════════════════════════════════════════════════════════════════════

def _shaw_similarity(
    s: Any,
    seed_id: BlockId,
    candidate_id: BlockId,
    cfg: DestroyConfig,
) -> float:
    """Compute normalized similarity between *seed_id* and *candidate_id*.

    Components (each normalized to [0, 1]; zero weight omits component):
        temporal   – closeness of entry times relative to horizon length
        spatial    – same-bay + inverse spatial distance in bay
        workload   – |Δworkload| / max(workload)
        duration   – |Δduration| / max(duration)
        size       – |Δarea| / max(area)
        preference – cosine-style dot product of bay-preference vectors
        congestion – |Δcongestion| between assigned bays
        orientation – exact match (1.0) or mismatch (0.0)

    Returns weighted average ∈ [0, 1].  Identity (seed == candidate) = 1.0.
    """
    if seed_id == candidate_id:
        return 1.0
    sp = s.assignments.get(seed_id)
    cp = s.assignments.get(candidate_id)
    if sp is None or cp is None:
        return 0.0

    data = _raw(s.instance)
    blocks = data.get('blocks', [])
    bays = data.get('bays', [])
    state = s.state

    acc = _WeightedAverageAccumulator()

    # Temporal similarity
    if cfg.shaw_w_temporal > 0.0:
        t_span = max(
            (p.exit_time for p in s.assignments.values()), default=1
        )
        t_span = max(t_span, 1)
        t_dist = abs(sp.entry_time - cp.entry_time) / t_span
        acc.add(cfg.shaw_w_temporal, 1.0 - t_dist)

    # Spatial similarity
    if cfg.shaw_w_spatial > 0.0:
        same_bay = 1.0 if sp.bay_id == cp.bay_id else 0.0
        if sp.bay_id == cp.bay_id:
            sbbox = _geom_bbox(state, sp)
            cbbox = _geom_bbox(state, cp)
            d = _bbox_distance(sbbox, cbbox)
            if sp.bay_id < len(bays):
                b = bays[sp.bay_id]
                diag = math.hypot(
                    float(b.get('width', 1)), float(b.get('height', 1))
                )
            else:
                diag = 1.0
            prox = max(0.0, 1.0 - d / max(diag, 1.0))
        else:
            prox = 0.0
        acc.add(cfg.shaw_w_spatial, 0.5 * same_bay + 0.5 * prox)

    # Workload similarity
    if cfg.shaw_w_workload > 0.0:
        sb = blocks[seed_id] if seed_id < len(blocks) else {}
        cb = blocks[candidate_id] if candidate_id < len(blocks) else {}
        sw = float(sb.get('workload', 0.0))
        cw = float(cb.get('workload', 0.0))
        mx = max(sw, cw, 1e-9)
        acc.add(cfg.shaw_w_workload, 1.0 - abs(sw - cw) / mx)

    # Duration similarity
    if cfg.shaw_w_duration > 0.0:
        sd = sp.exit_time - sp.entry_time
        cd = cp.exit_time - cp.entry_time
        mx = max(sd, cd, 1)
        acc.add(cfg.shaw_w_duration, 1.0 - abs(sd - cd) / mx)

    # Size (footprint area) similarity
    if cfg.shaw_w_size > 0.0:
        sa = _bbox_area(_geom_bbox(state, sp))
        ca = _bbox_area(_geom_bbox(state, cp))
        mx = max(sa, ca, 1)
        acc.add(cfg.shaw_w_size, 1.0 - abs(sa - ca) / mx)

    # Bay-preference similarity
    if cfg.shaw_w_preference > 0.0:
        sb = blocks[seed_id] if seed_id < len(blocks) else {}
        cb = blocks[candidate_id] if candidate_id < len(blocks) else {}
        sp_prefs = sb.get('bay_preferences', [])
        cp_prefs = cb.get('bay_preferences', [])
        if sp_prefs and cp_prefs:
            n = min(len(sp_prefs), len(cp_prefs))
            diff = sum(abs(sp_prefs[j] - cp_prefs[j]) for j in range(n))
            max_val = max(
                max(sp_prefs, default=1.0),
                max(cp_prefs, default=1.0),
                1.0,
            )
            acc.add(cfg.shaw_w_preference, 1.0 - diff / max(n * max_val, 1.0))

    # Congestion similarity
    if cfg.shaw_w_congestion > 0.0:
        sc = (
            state.congestion[sp.bay_id]
            if sp.bay_id < len(state.congestion)
            else 0.0
        )
        cc = (
            state.congestion[cp.bay_id]
            if cp.bay_id < len(state.congestion)
            else 0.0
        )
        acc.add(cfg.shaw_w_congestion, 1.0 - abs(sc - cc))

    # Orientation similarity
    if cfg.shaw_w_orientation > 0.0:
        acc.add(
            cfg.shaw_w_orientation,
            1.0 if sp.orient_idx == cp.orient_idx else 0.0,
        )

    return acc.result()


# ═══════════════════════════════════════════════════════════════════════════
# Multi-indicator bay congestion
# ═══════════════════════════════════════════════════════════════════════════

def _bay_congestion_scores(
    s: Any, cfg: DestroyConfig
) -> Dict[BayId, float]:
    """Compute a multi-indicator congestion score for each bay.

    Indicators (each normalized per-bay, then weighted):
        utilization   – workload / area (from state.congestion)
        workload      – absolute workload normalized by area
        overlap_density – pairwise overlapping-block count / n² (via spatial index)
        fragmentation – fraction of free rects that are tiny × dead-space fraction
        idle          – idle fraction of bay area (inverse of utilization)

    Returns a normalized Dict[BayId, float] where 1.0 = most congested.
    """
    state = s.state
    data = _raw(s.instance)
    bays = data.get('bays', [])
    n_bays = len(bays)
    if n_bays == 0:
        return {}

    scores: Dict[BayId, float] = {}
    for j in range(n_bays):
        placements = state.bay_occupancy.get(j, [])
        area = state._bay_areas[j] if j < len(state._bay_areas) else 1.0
        wl = state.workload[j] if j < len(state.workload) else 0.0
        cong = state.congestion[j] if j < len(state.congestion) else 0.0

        acc = _WeightedAverageAccumulator()
        acc.add(cfg.cong_w_utilization, cong)
        acc.add(cfg.cong_w_workload, wl / max(area, 1.0))

        if cfg.cong_w_overlap_density > 0.0 and len(placements) > 1:
            spatial = state.spatial_idx.get(j)
            overlap_count = 0
            if spatial is not None:
                for p in placements:
                    try:
                        bbox = _geom_bbox(state, p)
                        hits = spatial.exact_overlaps(
                            bbox[0], bbox[1], bbox[2], bbox[3]
                        )
                        overlap_count += max(0, len(hits) - 1)
                    except Exception:
                        pass
            n2 = max(len(placements) ** 2, 1)
            acc.add(cfg.cong_w_overlap_density, overlap_count / n2)

        if cfg.cong_w_fragmentation > 0.0:
            fr_obj = state.free_rects.get(j)
            if fr_obj is not None:
                try:
                    frs = fr_obj.free_rects()
                    if frs:
                        fr_areas = [
                            (r[2] - r[0]) * (r[3] - r[1]) for r in frs
                        ]
                        total_fr = sum(fr_areas)
                        tiny = sum(1 for a in fr_areas if a < 4)
                        frag = (tiny / len(frs)) * (
                            1.0 - total_fr / max(area, 1.0)
                        )
                        acc.add(cfg.cong_w_fragmentation, frag)
                except Exception:
                    pass

        if cfg.cong_w_idle > 0.0:
            idle = max(0.0, 1.0 - wl / max(area, 1.0))
            acc.add(cfg.cong_w_idle, idle)

        scores[j] = acc.result()

    return _normalize_scores(scores)


# ═══════════════════════════════════════════════════════════════════════════
# Per-block fragmentation contribution
# ═══════════════════════════════════════════════════════════════════════════

def _block_fragmentation_scores(s: Any) -> Dict[BlockId, float]:
    """Score each block by how much its bay suffers from fragmentation.

    Fragmentation is measured by:
        - Skyline roughness: normalised standard deviation of skyline heights.
        - Free-rectangle quality: fraction of very small free rects relative
          to the largest rect in that bay.

    All blocks in the same bay receive the same bay-level fragmentation score;
    the caller may mix in per-block attributes as a tie-breaker.
    """
    state = s.state

    scores: Dict[BlockId, float] = {}
    for j, placements in state.bay_occupancy.items():
        if not placements:
            continue

        # Skyline roughness
        sky = state.skyline.get(j)
        sky_roughness = 0.0
        if sky is not None:
            try:
                segs = sky.segments()
                if segs:
                    heights = [float(h) for _, h in segs]
                    mean_h = sum(heights) / len(heights)
                    if mean_h > 1e-9:
                        sky_roughness = math.sqrt(
                            sum((h - mean_h) ** 2 for h in heights)
                            / len(heights)
                        ) / mean_h
            except Exception:
                pass

        # Free-rectangle quality
        fr_obj = state.free_rects.get(j)
        fr_quality = 0.0
        if fr_obj is not None:
            try:
                frs = fr_obj.free_rects()
                if frs:
                    fr_areas = [(r[2] - r[0]) * (r[3] - r[1]) for r in frs]
                    max_a = max(fr_areas, default=1)
                    tiny = sum(1 for a in fr_areas if a < max_a * 0.1)
                    fr_quality = tiny / len(fr_areas)
            except Exception:
                pass

        bay_score = 0.55 * min(1.0, sky_roughness) + 0.45 * fr_quality
        for p in placements:
            if p.block_id in s.assignments:
                scores[p.block_id] = bay_score

    return scores


# ═══════════════════════════════════════════════════════════════════════════
# Tardiness scoring
# ═══════════════════════════════════════════════════════════════════════════

def _block_tardiness_scores(s: Any) -> Dict[BlockId, float]:
    """Score each block by scheduling tardiness indicators.

    Indicators:
        delay             – max(0, exit_time - due_time) / horizon
        slack_pressure    – max(0, 1 - slack / horizon)
        duration_pressure – duration / horizon
    """
    data = _raw(s.instance)
    blocks_data = data.get('blocks', [])
    horizon = max(
        (p.exit_time for p in s.assignments.values()), default=1
    )
    horizon = max(horizon, 1)

    scores: Dict[BlockId, float] = {}
    for bid, p in s.assignments.items():
        bd = blocks_data[bid] if bid < len(blocks_data) else {}
        due = float(
            bd.get('due_time', bd.get('deadline', p.exit_time))
        )
        delay = max(0.0, p.exit_time - due) / horizon
        slack = (due - p.exit_time) / horizon
        slack_pressure = max(0.0, 1.0 - slack) if slack >= 0.0 else 1.0
        duration = (p.exit_time - p.entry_time) / horizon
        scores[bid] = 0.50 * delay + 0.30 * slack_pressure + 0.20 * duration

    return scores


# ═══════════════════════════════════════════════════════════════════════════
# Abstract base class
# ═══════════════════════════════════════════════════════════════════════════

class DestroyOperator(ABC):
    """Abstract base for all destroy operators.

    ═══════════════════════════════════════════════════════════════════════
    Public API (frozen – backward-compatible)
    ═══════════════════════════════════════════════════════════════════════
        __init__(fraction, seed)
        count(s, context=None)   → int
        rank(s, context=None)    → List[block_id]   (override in subclasses)
        destroy(s, context=None) → (partial_copy, removed_ids)

    ``context`` is new and optional on all three — omitting it reproduces
    the exact previous call signature and behavior.

    ═══════════════════════════════════════════════════════════════════════
    Extension points
    ═══════════════════════════════════════════════════════════════════════
        update_context(ctx)   – legacy convenience, see statelessness note
                                 in the module docstring
        record_improvement(δ) – report objective improvement after repair
        export_stats()        – JSON-serialisable statistics dict
        diagnostics()         – per-call diagnostic records

    ═══════════════════════════════════════════════════════════════════════
    Design for future operators
    ═══════════════════════════════════════════════════════════════════════
        Override rank() to provide a new removal heuristic — it should
        remain a pure function of (s, context): no new instance state.
        Override count() only when the sizing rule itself must change.
        Compose strategies via cfg fields rather than overriding destroy().

    ═══════════════════════════════════════════════════════════════════════
    Extension hooks (not implemented; override freely)
    ═══════════════════════════════════════════════════════════════════════
        _on_before_destroy(s, k)        – called before copy; s is original
        _on_after_destroy(p, removed)   – called on success; p is copy
        _on_rollback(exc)               – called on exception before re-raise

    Future operators to compose here:
        HistoryBasedRemoval, ConflictBasedRemoval, PathRelinkingDestroy,
        EliteGuidedDestroy, LearningGuidedDestroy, GraphBasedDestroy,
        BeamGuidedDestroy.
    """

    def __init__(
        self,
        # 0.07 (was 0.15): keeps default removal inside the 5-10% band that
        # repair can usually patch in one cheap pass; AdaptiveFractionPolicy
        # still widens this toward 15-20% under prolonged stagnation only.
        fraction: float = 0.07,
        seed: Optional[int] = None,
        cfg: Optional[DestroyConfig] = None,
    ) -> None:
        self.fraction: float = fraction
        self.rng: random.Random = random.Random(seed)
        self.name: str = self.__class__.__name__
        self._cfg: DestroyConfig = cfg if cfg is not None else DestroyConfig()
        self._stats: OperatorStats = OperatorStats()
        # Legacy-only: last SearchContext supplied via update_context(), used
        # solely as a fallback when count()/rank()/destroy() are called
        # without an explicit `context=`. Never accumulated/merged — see
        # the module-level statelessness contract.
        self._ctx: Optional[SearchContext] = None
        self._diag: List[Dict[str, Any]] = []

        # Neighborhood size policy
        if self._cfg.adaptive_size:
            policy: NeighborhoodPolicy = AdaptiveFractionPolicy(self._cfg)
        else:
            policy = FixedFractionPolicy()
        self._size_policy: NeighborhoodPolicy = policy

        # Selection strategy
        self._selection: SelectionStrategy = _build_selection_strategy(self._cfg)

    # ------------------------------------------------------------------
    # Context feed (legacy convenience — see module statelessness note)
    # ------------------------------------------------------------------

    def update_context(self, ctx: SearchContext) -> None:
        """Store *ctx* as the fallback used by the next count()/rank()/
        destroy() call that does not receive an explicit ``context=``
        argument. Overwrites any previously stored context — nothing here
        is accumulated or learned. Prefer passing ``context=`` explicitly
        for fully stateless operator usage.
        """
        self._ctx = ctx

    def _resolve_context(
        self, context: Optional[SearchContext]
    ) -> Optional[SearchContext]:
        return context if context is not None else self._ctx

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def count(self, s: Any, context: Optional[SearchContext] = None) -> int:
        """Return the number of blocks to remove.

        Respects cfg.min_fraction and cfg.max_fraction.  Delegates to the
        configured NeighborhoodPolicy for the raw count, then clamps.
        """
        n = len(s.assignments)
        if n == 0:
            return 0
        cfg = self._cfg
        ctx = self._resolve_context(context)
        raw_k = self._size_policy.count(s, self.fraction, self.rng, ctx)
        lo = max(1, round(n * cfg.min_fraction))
        hi = max(lo, round(n * cfg.max_fraction))
        return max(lo, min(hi, raw_k))

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        """Return block_ids ordered descending by removal priority.

        Default implementation shuffles uniformly (RandomRemoval behavior).
        Subclasses override this method to implement their specific heuristic.
        """
        ids = list(s.assignments)
        self.rng.shuffle(ids)
        return ids

    def destroy(
        self, s: Any, context: Optional[SearchContext] = None
    ) -> Tuple[Any, List[BlockId]]:
        """Copy *s*, remove the ranked top-k blocks, and return (copy, ids).

        ``context``, if given, is used for this call only (and passed to
        ``count()``/``rank()``/the selection strategy); if omitted, the
        legacy stored context from ``update_context()`` (or None) is used.

        Exception safety:
            The original solution *s* is never modified (we operate on a
            copy).  If any removal on the copy raises, the partial copy is
            discarded, the rollback counter is incremented, and the
            exception propagates unchanged.  Callers must never observe a
            partial-destroy state.

        Raises:
            ValueError: empty solution, empty rank, or zero successful removals.
            Any exception from Solution.remove() propagates after rollback.

        Returns:
            (partial_solution, removed_block_ids)
        """
        t0 = time.perf_counter()
        self._stats.executions += 1

        n = len(s.assignments)
        if n == 0:
            raise ValueError(
                f'{self.name}.destroy() called on empty solution.'
            )

        ctx = self._resolve_context(context)
        k = self.count(s, ctx)
        ranked = self.rank(s, ctx)

        if not ranked:
            raise ValueError(
                f'{self.name}.rank() returned an empty list.'
            )

        # Validate and deduplicate the ranked list
        valid_ids: Set[BlockId] = set(s.assignments)
        seen_rank: Set[BlockId] = set()
        cleaned: List[BlockId] = []
        for b in ranked:
            if b in valid_ids and b not in seen_rank:
                cleaned.append(b)
                seen_rank.add(b)
        ranked = cleaned

        if not ranked:
            raise ValueError(
                f'{self.name}.rank() returned no valid block_ids.'
            )

        # Build ordinal score dict for selection (rank 0 = best → score = n)
        scores: Dict[BlockId, float] = {
            b: float(len(ranked) - i) for i, b in enumerate(ranked)
        }

        # Selection strategy chooses k from ranked list
        k = min(k, len(ranked))
        selected = self._selection.select(ranked, scores, k, self.rng, ctx)
        if not selected:
            selected = ranked[:k]

        # Deduplicate selection and cap at k
        seen_sel: Set[BlockId] = set()
        deduped: List[BlockId] = []
        for b in selected:
            if b not in seen_sel:
                deduped.append(b)
                seen_sel.add(b)
        selected = deduped[:k]

        # Extension hook
        self._on_before_destroy(s, len(selected))

        # Copy → incremental remove on copy
        p_copy = s.copy()
        removed: List[BlockId] = []
        try:
            for bid in selected:
                if bid not in p_copy.assignments:
                    continue          # already removed (shouldn't happen)
                p_copy.remove(bid)
                removed.append(bid)
        except Exception as exc:
            # Discard partial copy; original s is intact
            self._stats.rollbacks += 1
            self._stats.failures += 1
            elapsed = time.perf_counter() - t0
            self._stats.total_runtime += elapsed
            self._on_rollback(exc)
            raise

        if not removed:
            self._stats.failures += 1
            elapsed = time.perf_counter() - t0
            self._stats.total_runtime += elapsed
            raise ValueError(
                f'{self.name}: zero blocks successfully removed '
                f'(selected={selected}).'
            )

        # Commit statistics
        elapsed = time.perf_counter() - t0
        self._stats.removed_blocks += len(removed)
        self._stats.total_runtime += elapsed
        self._stats.neighborhood_sizes.append(len(removed))

        # Diagnostics (zero overhead when disabled)
        if self._cfg.diagnostics:
            self._diag.append({
                'selected': list(selected),
                'removed': list(removed),
                'scores': dict(scores),
            })

        self._on_after_destroy(p_copy, removed)
        return p_copy, removed

    # ------------------------------------------------------------------
    # Statistics / diagnostics
    # ------------------------------------------------------------------

    @property
    def stats(self) -> OperatorStats:
        """Live statistics object."""
        return self._stats

    def export_stats(self) -> Dict[str, Any]:
        """Return a JSON-serialisable statistics dict."""
        return {'name': self.name, **self._stats.export()}

    def record_improvement(self, delta: float) -> None:
        """Record objective-improvement signal after a paired repair call."""
        self._stats.record_improvement(delta)

    def diagnostics(self) -> List[Dict[str, Any]]:
        """Return per-call diagnostic records (non-empty only when cfg.diagnostics=True)."""
        return list(self._diag)

    # ------------------------------------------------------------------
    # Extension hooks (no-op stubs; override in subclasses)
    # ------------------------------------------------------------------

    def _on_before_destroy(self, s: Any, k: int) -> None:
        """Called before copying *s*.  Override for pre-destroy instrumentation."""

    def _on_after_destroy(
        self, p_copy: Any, removed: List[BlockId]
    ) -> None:
        """Called after successful destroy.  *p_copy* is the partial solution."""

    def _on_rollback(self, exc: BaseException) -> None:
        """Called before re-raising *exc* after a failed removal."""


# ═══════════════════════════════════════════════════════════════════════════
# Concrete operators
#
# Every rank() below is a pure function of (s, context): it reads only the
# Solution passed in (and, through it, the PreprocessedInstance via
# `_raw(s.instance)`) plus the operator's construction-time parameters
# (`self._cfg`, `self.fraction`) and `self.rng` (seeded once at
# construction — a runtime parameter, not learned state). None of them
# store per-call results for reuse in a later call.
# ═══════════════════════════════════════════════════════════════════════════

class RandomRemoval(DestroyOperator):
    """Uniform random removal: all placed blocks are equiprobable.

    Invariant: every block has equal selection probability regardless of
    its spatial, temporal, or workload characteristics.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        ids = list(s.assignments)
        self.rng.shuffle(ids)
        return ids


class WorstRemoval(DestroyOperator):
    """Remove blocks with the longest occupancy duration (worst-first).

    Scoring: duration = exit_time − entry_time, descending.
    Uses heapq.nlargest for O(n + k log n) partial sort.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []
        scores: Dict[BlockId, float] = {
            bid: float(p.exit_time - p.entry_time)
            for bid, p in assignments.items()
        }
        return _top_k_ids(scores, len(scores))


class RelatedRemoval(DestroyOperator):
    """Relatedness-based cluster removal.

    Selects a random seed then scores every other block by relatedness:
        contact-graph membership  (blocks physically adjacent to seed)
        temporal-conflict         (interval overlaps seed's interval)
        same-bay bonus
        workload similarity       (|Δworkload| / max_workload)
        spatial proximity         (inverse normalised L1 distance in same bay)

    Implements genuine graph-based relatedness rather than inheriting from
    WorstRemoval.  Contact and temporal graphs are built once per call.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []
        ids = list(assignments)
        if len(ids) == 1:
            return ids

        seed_id = self.rng.choice(ids)
        seed_p = assignments[seed_id]
        state = s.state
        data = _raw(s.instance)
        blocks = data.get('blocks', [])
        bays = data.get('bays', [])

        contact_adj = _build_contact_graph(s)
        temporal_adj = _build_temporal_conflict_graph(s)

        seed_bbox = _geom_bbox(state, seed_p)
        seed_wl = (
            float(blocks[seed_id].get('workload', 0.0))
            if seed_id < len(blocks)
            else 0.0
        )

        scores: Dict[BlockId, float] = {}
        for bid in ids:
            if bid == seed_id:
                scores[bid] = 10.0
                continue
            p = assignments[bid]
            v = 0.0

            # Same-bay bonus
            if p.bay_id == seed_p.bay_id:
                v += 0.30

            # Contact-graph adjacency
            if bid in contact_adj.get(seed_id, frozenset()):
                v += 0.40

            # Temporal conflict
            if bid in temporal_adj.get(seed_id, frozenset()):
                v += 0.30

            # Workload similarity
            bwl = (
                float(blocks[bid].get('workload', 0.0))
                if bid < len(blocks)
                else 0.0
            )
            mx = max(seed_wl, bwl, 1e-9)
            v += 0.20 * (1.0 - abs(seed_wl - bwl) / mx)

            # Spatial proximity (same bay only)
            if p.bay_id == seed_p.bay_id:
                bbox = _geom_bbox(state, p)
                if p.bay_id < len(bays):
                    b = bays[p.bay_id]
                    diag = math.hypot(
                        float(b.get('width', 1)), float(b.get('height', 1))
                    )
                else:
                    diag = 1.0
                d = _bbox_distance(seed_bbox, bbox)
                v += 0.20 * max(0.0, 1.0 - d / max(diag, 1.0))

            scores[bid] = v

        return _top_k_ids(scores, len(scores))


class ShawRemoval(DestroyOperator):
    """Multi-component randomised similarity removal (Shaw 1997, extended).

    Selects a seed block uniformly at random, then ranks all others by their
    normalized similarity to the seed across eight independently-weighted
    components: temporal, spatial, workload, duration, size, bay-preference,
    congestion, and orientation.

    Similarity weights are configurable via DestroyConfig.shaw_w_* fields.
    The selection strategy (default 'top_k') controls how k candidates are
    drawn from the similarity-ranked list; use 'biased' for stochastic Shaw.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []
        ids = list(assignments)
        if len(ids) == 1:
            return ids

        seed_id = self.rng.choice(ids)
        cfg = self._cfg

        scores: Dict[BlockId, float] = {
            bid: _shaw_similarity(s, seed_id, bid, cfg) for bid in ids
        }
        scores[seed_id] = 2.0   # seed always first
        return _top_k_ids(scores, len(scores))


class CongestionRemoval(DestroyOperator):
    """Multi-indicator congestion removal.

    Bay congestion is scored from five independently weighted indicators:
        utilization   (workload / area from state.congestion)
        workload      (absolute workload per unit area)
        overlap_density (pairwise spatial overlaps / n²)
        fragmentation (tiny free-rect fraction × dead-space fraction)
        idle          (unused fraction of bay area)

    Each block is scored as 0.7 × bay_congestion + 0.3 × workload_fraction
    within its bay.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        cfg = self._cfg
        bay_scores = _bay_congestion_scores(s, cfg)
        state = s.state
        data = _raw(s.instance)
        blocks = data.get('blocks', [])

        block_scores: Dict[BlockId, float] = {}
        for bid, p in assignments.items():
            bay_v = bay_scores.get(p.bay_id, 0.0)
            bwl = (
                float(blocks[bid].get('workload', 0.0))
                if bid < len(blocks)
                else 0.0
            )
            bay_wl = (
                state.workload[p.bay_id]
                if p.bay_id < len(state.workload)
                else 1.0
            )
            wl_frac = bwl / max(bay_wl, 1e-9)
            block_scores[bid] = 0.70 * bay_v + 0.30 * wl_frac

        return _top_k_ids(block_scores, len(block_scores))


class SpatialClusterRemoval(DestroyOperator):
    """Nearest-neighbour region-growing spatial cluster removal.

    Algorithm:
        1. Score bays by congestion; pick a seed block from the top bay.
        2. Grow a cluster iteratively: at each step add the spatially nearest
           unvisited block to the current cluster bounding box.  Uses the
           AdaptiveSpatialIndex candidate query with an expanding margin.
        3. Cross-bay spill is supported: when the intra-bay pool is exhausted,
           unvisited blocks from all other bays are added in distance order.

    Implements genuine spatial clustering rather than inheriting from ShawRemoval.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        state = s.state
        cfg = self._cfg

        # Select seed from the most congested bay
        bay_scores = _bay_congestion_scores(s, cfg)
        ordered_bays = sorted(
            state.bay_occupancy.keys(),
            key=lambda j: bay_scores.get(j, 0.0),
            reverse=True,
        )

        seed_p = None
        for j in ordered_bays:
            occ = state.bay_occupancy.get(j, [])
            if occ:
                seed_p = self.rng.choice(occ)
                break

        if seed_p is None:
            ids = list(assignments)
            self.rng.shuffle(ids)
            return ids

        visited: Set[BlockId] = {seed_p.block_id}
        ordered: List[BlockId] = [seed_p.block_id]
        cluster_bbox = list(_geom_bbox(state, seed_p))   # mutable [x0,y0,x1,y1]

        all_ids = set(assignments)
        while len(ordered) < len(all_ids):
            j = assignments.get(ordered[-1], seed_p).bay_id
            spatial = state.spatial_idx.get(j)
            candidates: Set[BlockId] = set()

            if spatial is not None:
                margin = max(
                    1, (cluster_bbox[2] - cluster_bbox[0]) // 4
                )
                hits = spatial.candidates(
                    cluster_bbox[0] - margin,
                    cluster_bbox[1] - margin,
                    cluster_bbox[2] + margin,
                    cluster_bbox[3] + margin,
                )
                candidates = {
                    b for b in hits if b not in visited and b in assignments
                }

            if not candidates:
                # Cross-bay fallback
                candidates = all_ids - visited

            if not candidates:
                break

            cx = (cluster_bbox[0] + cluster_bbox[2]) * 0.5
            cy = (cluster_bbox[1] + cluster_bbox[3]) * 0.5
            best_bid = min(
                candidates,
                key=lambda b: _bbox_distance(
                    _geom_bbox(state, assignments[b]), (cx, cy, cx, cy)
                ),
            )
            visited.add(best_bid)
            ordered.append(best_bid)

            bp = assignments[best_bid]
            if bp.bay_id == seed_p.bay_id:
                bbox = _geom_bbox(state, bp)
                cluster_bbox[0] = min(cluster_bbox[0], bbox[0])
                cluster_bbox[1] = min(cluster_bbox[1], bbox[1])
                cluster_bbox[2] = max(cluster_bbox[2], bbox[2])
                cluster_bbox[3] = max(cluster_bbox[3], bbox[3])

        remaining = list(all_ids - visited)
        self.rng.shuffle(remaining)
        return ordered + remaining


class TemporalClusterRemoval(DestroyOperator):
    """Temporal-clustering removal based on peak-load interval detection.

    Algorithm:
        1. Partition the time horizon into n_slots sliding windows and count
           the number of active blocks per slot.
        2. Identify the peak slot (highest simultaneous occupancy).
        3. Score each block by the fraction of its interval overlapping the
           peak window (primary) and by its temporal proximity to the window
           centre (secondary).

    Implements genuine temporal clustering (interval overlap + sliding window)
    rather than inheriting from ShawRemoval.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        t_min = min(p.entry_time for p in assignments.values())
        t_max = max(p.exit_time for p in assignments.values())
        span = max(float(t_max - t_min), 1.0)

        n_slots = max(10, min(200, int(span)))
        slot_size = span / n_slots
        counts = [0] * n_slots

        for p in assignments.values():
            s0 = int((p.entry_time - t_min) / slot_size)
            s1 = int((p.exit_time - t_min) / slot_size)
            for sl in range(max(0, s0), min(n_slots, s1 + 1)):
                counts[sl] += 1

        peak_slot = counts.index(max(counts))
        win_start = t_min + peak_slot * slot_size
        win_end = win_start + slot_size
        win_centre = (win_start + win_end) * 0.5

        scores: Dict[BlockId, float] = {}
        for bid, p in assignments.items():
            overlap = max(
                0.0,
                min(float(p.exit_time), win_end)
                - max(float(p.entry_time), win_start),
            )
            duration = max(float(p.exit_time - p.entry_time), 1.0)
            frac = overlap / duration
            block_centre = (p.entry_time + p.exit_time) * 0.5
            prox = 1.0 - abs(block_centre - win_centre) / span
            scores[bid] = 0.60 * frac + 0.40 * prox

        return _top_k_ids(scores, len(scores))


class HighWorkloadRemoval(DestroyOperator):
    """Remove blocks with highest individual workload attribute.

    Ranking is purely by the 'workload' field of each block in the raw
    instance.  Uses heapq.nlargest for partial sort efficiency.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []
        data = _raw(s.instance)
        blocks = data.get('blocks', [])
        scores: Dict[BlockId, float] = {
            bid: (
                float(blocks[bid].get('workload', 0.0))
                if bid < len(blocks)
                else 0.0
            )
            for bid in assignments
        }
        return _top_k_ids(scores, len(scores))


class LargeBlockRemoval(DestroyOperator):
    """Remove geometrically large or handling-complex blocks.

    Weighted criteria:
        footprint area  (0.40) – actual bbox area from geometry cache
        duration        (0.25) – exit_time − entry_time
        workload        (0.20) – block workload attribute
        flexibility     (0.15) – number of available orientations (more = easier
                                 to reinsert elsewhere, so lower penalty)

    Each criterion is independently min-max normalized before weighting.
    Uses _combine_scores() to avoid repeated sorting.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []
        state = s.state
        data = _raw(s.instance)
        blocks = data.get('blocks', [])

        area_scores: Dict[BlockId, float] = {
            bid: float(_bbox_area(_geom_bbox(state, p)))
            for bid, p in assignments.items()
        }
        duration_scores: Dict[BlockId, float] = {
            bid: float(p.exit_time - p.entry_time)
            for bid, p in assignments.items()
        }
        workload_scores: Dict[BlockId, float] = {
            bid: (
                float(blocks[bid].get('workload', 0.0))
                if bid < len(blocks)
                else 0.0
            )
            for bid in assignments
        }
        flexibility_scores: Dict[BlockId, float] = {
            bid: float(
                len(blocks[bid].get('orientations', [None]))
                if bid < len(blocks)
                else 1
            )
            for bid in assignments
        }

        combined = _combine_scores([
            (0.40, area_scores),
            (0.25, duration_scores),
            (0.20, workload_scores),
            (0.15, flexibility_scores),
        ])
        return _top_k_ids(combined, len(combined))


class CriticalBlockRemoval(DestroyOperator):
    """Remove blocks whose removal most improves solution quality.

    Importance measures (all normalized, then weighted):
        contact-graph degree   (0.30) – structural adjacency impact
        congestion contribution (0.25) – block workload / bay total workload
        temporal-conflict degree (0.25) – number of temporal conflicts
        objective contribution  (0.20) – congestion × workload

    Implements genuine criticality analysis rather than inheriting from
    WorstRemoval.  Both contact and temporal conflict graphs are built once.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []
        state = s.state
        data = _raw(s.instance)
        blocks = data.get('blocks', [])

        contact_adj = _build_contact_graph(s)
        temporal_adj = _build_temporal_conflict_graph(s)

        contact_deg: Dict[BlockId, float] = {
            bid: float(len(contact_adj.get(bid, frozenset())))
            for bid in assignments
        }
        temporal_deg: Dict[BlockId, float] = {
            bid: float(len(temporal_adj.get(bid, frozenset())))
            for bid in assignments
        }
        cong_contrib: Dict[BlockId, float] = {}
        obj_contrib: Dict[BlockId, float] = {}

        for bid, p in assignments.items():
            bwl = (
                float(blocks[bid].get('workload', 0.0))
                if bid < len(blocks)
                else 0.0
            )
            bay_wl = (
                state.workload[p.bay_id]
                if p.bay_id < len(state.workload)
                else 1.0
            )
            cong = (
                state.congestion[p.bay_id]
                if p.bay_id < len(state.congestion)
                else 0.0
            )
            cong_contrib[bid] = bwl / max(bay_wl, 1e-9)
            obj_contrib[bid] = cong * bwl

        combined = _combine_scores([
            (0.30, contact_deg),
            (0.25, cong_contrib),
            (0.25, temporal_deg),
            (0.20, obj_contrib),
        ])
        return _top_k_ids(combined, len(combined))


class WorstPreferenceRemoval(DestroyOperator):
    """Remove blocks placed furthest from their preferred bay.

    Scoring:
        preference_loss (0.70) – (best_pref − current_pref) / pref_range,
                                  normalized to [0, 1].
        alt_bonus       (0.30) – fraction of bays with better preference than
                                  current (blocks with many alternatives are
                                  easier to move and thus better candidates).

    When no bay-preference data is available the block receives score 0.0.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []
        data = _raw(s.instance)
        blocks = data.get('blocks', [])
        n_bays = max(len(data.get('bays', [])), 1)

        scores: Dict[BlockId, float] = {}
        for bid, p in assignments.items():
            bd = blocks[bid] if bid < len(blocks) else {}
            prefs = bd.get('bay_preferences', [])
            if not prefs:
                scores[bid] = 0.0
                continue
            best = max(prefs)
            worst = min(prefs)
            span = best - worst
            current = prefs[p.bay_id] if p.bay_id < len(prefs) else worst
            pref_loss = (best - current) / max(span, 1e-9)
            n_better = sum(1 for pv in prefs if pv > current)
            alt_bonus = n_better / n_bays
            scores[bid] = 0.70 * pref_loss + 0.30 * alt_bonus

        return _top_k_ids(scores, len(scores))


class WorstTardinessRemoval(DestroyOperator):
    """Remove blocks contributing most to scheduling tardiness.

    Tardiness indicators (via _block_tardiness_scores()):
        delay             (0.50) – max(0, exit − due) / horizon
        slack_pressure    (0.30) – tightness of remaining slack
        duration_pressure (0.20) – block duration as fraction of horizon

    Downstream conflict pressure (temporal-conflict degree) contributes
    a further 30% weight, supplementing the tardiness score.

    Implements genuine tardiness ranking rather than inheriting from
    WorstRemoval.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        td = _block_tardiness_scores(s)
        temporal_adj = _build_temporal_conflict_graph(s)
        conflict_deg: Dict[BlockId, float] = {
            bid: float(len(temporal_adj.get(bid, frozenset())))
            for bid in assignments
        }
        combined = _combine_scores([
            (0.70, td),
            (0.30, conflict_deg),
        ])
        return _top_k_ids(combined, len(combined))


class BayRemoval(DestroyOperator):
    """Adaptive bay-targeted removal.

    Strategy:
        - Score bays by multi-indicator congestion.
        - Emit blocks in decreasing bay-congestion order; within each bay,
          blocks are ordered by decreasing individual workload contribution.
        - Partial-bay mode: only the top-k blocks across all bays are selected;
          the destroy() call naturally handles the count limit.
        - Entire-bay mode: when k ≥ bay population, the full bay is cleared
          before spilling into the next-worst bay.

    Implements genuine bay-aware removal rather than sorting by congestion
    across the entire assignment pool indiscriminately.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        cfg = self._cfg
        state = s.state
        data = _raw(s.instance)
        blocks = data.get('blocks', [])

        bay_scores = _bay_congestion_scores(s, cfg)
        ordered_bays: List[BayId] = sorted(
            bay_scores, key=bay_scores.__getitem__, reverse=True
        )

        result: List[BlockId] = []
        seen: Set[BlockId] = set()

        for j in ordered_bays:
            occ = state.bay_occupancy.get(j, [])
            if not occ:
                continue
            bay_ids = sorted(
                (p.block_id for p in occ if p.block_id in assignments),
                key=lambda b: (
                    float(blocks[b].get('workload', 0.0))
                    if b < len(blocks)
                    else 0.0
                ),
                reverse=True,
            )
            for bid in bay_ids:
                if bid not in seen:
                    result.append(bid)
                    seen.add(bid)

        # Safety net: include any block not yet ranked
        for bid in assignments:
            if bid not in seen:
                result.append(bid)

        return result


class OrientationRemoval(DestroyOperator):
    """Remove blocks based on orientation imbalance and rotation conflicts.

    Scoring (weighted components):
        imbalance  (0.40) – rarity of the block's orientation across all placed
                             blocks; less-frequent orientations → higher score.
        rotation_penalty (0.30) – 1 / n_orientations: blocks with few alternatives
                             are more critical to orientation balance.
        conflict   (0.30) – fraction of spatially adjacent neighbours using a
                             different orientation.

    Implements genuine orientation-aware scoring rather than random removal.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        data = _raw(s.instance)
        blocks = data.get('blocks', [])
        state = s.state

        # Orientation frequency distribution
        orient_counts: Dict[int, int] = {}
        for p in assignments.values():
            orient_counts[p.orient_idx] = (
                orient_counts.get(p.orient_idx, 0) + 1
            )
        total = max(len(assignments), 1)

        contact_adj = _build_contact_graph(s)

        scores: Dict[BlockId, float] = {}
        for bid, p in assignments.items():
            bd = blocks[bid] if bid < len(blocks) else {}

            # Orientation rarity
            freq = orient_counts.get(p.orient_idx, 1) / total
            imbalance = 1.0 - freq

            # Rotation inflexibility
            n_orients = max(len(bd.get('orientations', [None])), 1)
            rotation_penalty = 1.0 / n_orients

            # Orientation conflict with neighbours
            neighbours = contact_adj.get(bid, frozenset())
            if neighbours:
                conflicts = sum(
                    1
                    for nb in neighbours
                    if nb in assignments
                    and assignments[nb].orient_idx != p.orient_idx
                )
                conflict_score = conflicts / len(neighbours)
            else:
                conflict_score = 0.0

            scores[bid] = (
                0.40 * imbalance
                + 0.30 * rotation_penalty
                + 0.30 * conflict_score
            )

        return _top_k_ids(scores, len(scores))


class CraneConflictRemoval(DestroyOperator):
    """Remove blocks most involved in crane handling conflicts.

    Conflict indicators (weighted):
        same-bay temporal conflicts (0.45) – simultaneous occupancy of the
            same bay strains crane scheduling; blocks with more same-bay
            temporal neighbours score higher.
        total temporal conflicts    (0.30) – cross-bay crane schedule pressure.
        bay congestion at block time (0.25) – high congestion during the block's
            active window indicates crane interference.

    Implements genuine crane-conflict analysis (temporal + spatial overlap)
    rather than inheriting from ShawRemoval.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        state = s.state
        temporal_adj = _build_temporal_conflict_graph(s)

        same_bay: Dict[BlockId, float] = {}
        total_conflict: Dict[BlockId, float] = {}
        cong_scores: Dict[BlockId, float] = {}

        for bid, p in assignments.items():
            neighbours = temporal_adj.get(bid, frozenset())
            same_bay[bid] = float(
                sum(
                    1
                    for nb in neighbours
                    if nb in assignments
                    and assignments[nb].bay_id == p.bay_id
                )
            )
            total_conflict[bid] = float(len(neighbours))
            cong_scores[bid] = (
                state.congestion[p.bay_id]
                if p.bay_id < len(state.congestion)
                else 0.0
            )

        combined = _combine_scores([
            (0.45, same_bay),
            (0.30, total_conflict),
            (0.25, cong_scores),
        ])
        return _top_k_ids(combined, len(combined))


class FragmentationRemoval(DestroyOperator):
    """Remove blocks that contribute most to spatial fragmentation.

    Per-block fragmentation score is the bay-level score from
    _block_fragmentation_scores(), blended with the block's footprint area
    (larger blocks create and preserve larger fragmentation patterns).

    Fragmentation is measured via:
        - OwnershipSkyline roughness: normalised height std-dev.
        - MaxRects quality: fraction of very small free rectangles.

    Implements genuine fragmentation analysis rather than inheriting from
    CongestionRemoval.
    """

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        assignments = s.assignments
        if not assignments:
            return []

        frag = _block_fragmentation_scores(s)
        state = s.state
        size_scores: Dict[BlockId, float] = {
            bid: float(_bbox_area(_geom_bbox(state, p)))
            for bid, p in assignments.items()
        }
        combined = _combine_scores([
            (0.70, frag),
            (0.30, size_scores),
        ])
        return _top_k_ids(combined, len(combined))


class AdaptiveRandomRemoval(DestroyOperator):
    """Truly adaptive randomised removal.

    Adapts three dimensions based on the SearchContext supplied to
    ``count()``/``rank()``/``destroy()`` (as an explicit ``context=``
    parameter, or via the legacy ``update_context()`` fallback):
        1. Neighborhood size  – AdaptiveFractionPolicy widens the removal
           fraction under stagnation and late-restart conditions.
        2. Candidate pool     – AdaptiveRandomSelection expands the pool from
           top-k towards all n candidates proportionally to stagnation.
        3. Ranking noise      – Gaussian noise scaled by stagnation is injected
           into a lightweight congestion-based base score, preventing the
           operator from becoming deterministic under low stagnation.

    None of this is *learned*: every adjustment is a deterministic function
    of the context passed in for that call, not of this operator's own
    history. Selection policy is forced to 'adaptive' regardless of any
    supplied config.
    """

    def __init__(
        self,
        fraction: float = 0.07,
        seed: Optional[int] = None,
        cfg: Optional[DestroyConfig] = None,
    ) -> None:
        if cfg is None:
            cfg = DestroyConfig(selection_policy='adaptive')
        elif cfg.selection_policy != 'adaptive':
            cfg = dataclasses.replace(cfg, selection_policy='adaptive')
        super().__init__(fraction=fraction, seed=seed, cfg=cfg)
        # Ensure the selection strategy is the adaptive variant
        if not isinstance(self._selection, AdaptiveRandomSelection):
            self._selection = AdaptiveRandomSelection(self._cfg)

    def rank(self, s: Any, context: Optional[SearchContext] = None) -> RankedList:
        """Light congestion base-score with stagnation-scaled Gaussian noise."""
        assignments = s.assignments
        if not assignments:
            return []

        state = s.state
        bay_cong = state.congestion

        ctx = self._resolve_context(context)
        stag = ctx.stagnation_count if ctx else 0
        noise_scale = min(
            1.0,
            stag * self._cfg.ar_stagnation_boost
            / max(1.0, self._cfg.ar_stagnation_scale),
        )

        scores: Dict[BlockId, float] = {}
        for bid, p in assignments.items():
            base = (
                bay_cong[p.bay_id] if p.bay_id < len(bay_cong) else 0.0
            )
            noise = noise_scale * self.rng.gauss(0.0, 0.2)
            scores[bid] = base + noise

        return _top_k_ids(scores, len(scores))