from __future__ import annotations

import math
import random
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .solution import Solution, raw
except ImportError:
    from   .solution import Solution, raw

try:
    from  preprocessing import PreprocessedInstance, preprocessed
except ImportError:
    from  preprocessing import PreprocessedInstance, preprocessed


# =============================================================================
# Primitive feature keys (intrinsic quantities only — no composite scores)
# =============================================================================

_FEATURE_KEYS: Tuple[str, ...] = (
    "area",
    "processing_time",
    "workload",
    "critical_ratio",
    "due_date",
    "release_time",
    "preference_count",
    "orientation_count",
    "geometric_complexity",
)

# Per-field defaults used only when a descriptor omits a key outright. Kept
# separate from the extraction loop so an explicit 0 in the data is never
# confused with "field absent" (e.g. orientation_count must default to 1,
# not 0, since 0 valid orientations would make a block unplaceable).
_FEATURE_DEFAULTS: Dict[str, float] = {key: 0.0 for key in _FEATURE_KEYS}
_FEATURE_DEFAULTS["orientation_count"] = 1.0


def _normalize(value: float, value_range: Tuple[float, float]) -> float:
    """Min-max normalize `value` into roughly [0, 1] given `value_range`.

    Shared utility for any runtime policy (e.g. a `CompositePriorityRule`)
    that needs to compare primitives on a common scale. Ranges are supplied
    by preprocessing (`InstanceMetadata.feature_ranges`); this function does
    not compute ranges itself.
    """
    lo, hi = value_range
    span = hi - lo
    if span <= 1e-12:
        return 0.5
    return (value - lo) / span


@dataclass
class HybridWeights:
    """Relative weight of each factor in the composite hybrid ordering score.

    This is a *policy* configuration object consumed by `HybridPriority` at
    query time — it has no bearing on preprocessing or on `BlockMetadata`.
    """

    due_urgency: float = 0.5
    workload: float = 0.3
    processing_time: float = 0.2

    def compute(self, raw_fields: Dict[str, float], ranges: Dict[str, Tuple[float, float]]) -> float:
        """Lower return values are scheduled earlier."""
        due_n = _normalize(raw_fields["due_date"], ranges["due_date"])
        workload_n = _normalize(raw_fields["workload"], ranges["workload"])
        proc_n = _normalize(raw_fields["processing_time"], ranges["processing_time"])
        return self.due_urgency * due_n + self.workload * (1.0 - workload_n) + self.processing_time * proc_n


DEFAULT_HYBRID_WEIGHTS = HybridWeights()


# =============================================================================
# Instance metadata cache — intrinsic primitives only, sourced from
# PreprocessedInstance. No composite/heuristic score is stored here.
# =============================================================================

@dataclass(frozen=True)
class BlockMetadata:
    """Precomputed, reusable per-block *primitive* features.

    Every field here is an intrinsic quantity the preprocessing layer
    already computed — nothing on this class is a heuristic judgment about
    how "hard" or "urgent" a block is. Composite scores are computed on
    demand by priority rules (see `CompositePriorityRule`) and are
    deliberately not represented here.

    `area` is the block's footprint size — the two are the same primitive;
    this class does not carry a separate "footprint_size" field, to avoid
    the duplicate state a second name for the same value would create.
    """

    index: int
    area: float
    processing_time: float
    due_date: float
    release_time: float
    workload: float
    critical_ratio: float
    preference_count: int
    orientation_count: int
    geometric_complexity: float
    compatible_bays: Tuple[Any, ...]
    raw: Dict[str, float]


@dataclass
class InstanceMetadata:
    """Instance-wide cached primitive metadata reused across priority rules.

    ``horizon`` is a generous, computed-once upper bound on how late an
    ENTRY may ever need to be searched for *any* block in this instance.
    It is NOT a due date and is never used to reject a candidate -- it
    only bounds the adaptive temporal search in `PriorityConstructor` /
    `CandidateGenerator.generate_over_horizon` so that search doesn't run
    away indefinitely on a congested instance. See `_compute_horizon`.
    """

    raw_ref: Any
    blocks: List[BlockMetadata]
    feature_ranges: Dict[str, Tuple[float, float]]
    horizon: float = 0.0


_METADATA_CACHE: "OrderedDict[int, InstanceMetadata]" = OrderedDict()
_METADATA_CACHE_MAXSIZE = 8


def _fallback_feature_ranges(blocks: Sequence[BlockMetadata]) -> Dict[str, Tuple[float, float]]:
    """Defensive fallback only: derive ranges from block primitives when a
    `PreprocessedInstance` does not supply `feature_ranges`.

    This is not the primary path — preprocessing is expected to own
    normalization constants — but keeps this module robust against a
    partially populated `PreprocessedInstance` during migration.
    """
    ranges: Dict[str, Tuple[float, float]] = {}
    for key in _FEATURE_KEYS:
        values = [b.raw[key] for b in blocks] if blocks else [0.0]
        ranges[key] = (min(values), max(values))
    return ranges


def _compute_horizon(blocks: Sequence[BlockMetadata], ranges: Dict[str, Tuple[float, float]]) -> float:
    """Compute a generous, one-time upper bound on how late ENTRY may need
    to be searched for any block in this instance.

    This is deliberately generous rather than tight: it only bounds an
    *adaptive* search (see `CandidateGenerator.generate_over_horizon`,
    which stops far earlier in practice once it finds enough good
    candidates), so overestimating costs nothing but a slightly larger
    search space, while underestimating would silently reintroduce the
    "construction gives up on tight instances" failure mode this exists
    to prevent.

    Rationale: in the worst case a single bay could end up serializing
    every block that (in principle) could use it -- e.g. everything is
    release-compatible with bay 0 and bay 0 is the only bay any of them
    fit in. In that worst case, the last block to get a turn cannot
    possibly need to wait longer than the sum of every other block's
    processing time, on top of the latest due date and release time
    already in play. That sum is a safe (if pessimistic) ceiling.
    """
    if not blocks:
        return 0.0
    due_hi = ranges.get("due_date", (0.0, 0.0))[1]
    release_hi = ranges.get("release_time", (0.0, 0.0))[1]
    proc_hi = ranges.get("processing_time", (0.0, 0.0))[1]
    total_processing = sum(b.processing_time for b in blocks)
    return max(due_hi, release_hi) + max(proc_hi, 1.0) + total_processing


def _build_instance_metadata(instance: Any) -> InstanceMetadata:
    pre: PreprocessedInstance = preprocessed(instance)
    descriptors = pre.block_descriptors
    block_ids = tuple(getattr(pre, "block_ids", range(len(descriptors))))
    ranges = dict(getattr(pre, "feature_ranges", None) or {})

    blocks: List[BlockMetadata] = []
    for i, block_id in enumerate(block_ids):
        descriptor = descriptors[block_id] if isinstance(descriptors, dict) else descriptors[i]
        raw_fields = {
            "area": descriptor.footprint_area,
            "processing_time": descriptor.processing_time,
            "workload": descriptor.workload,
            "critical_ratio": descriptor.critical_ratio,
            "due_date": descriptor.due_date,
            "release_time": descriptor.release_time,
            "orientation_count": descriptor.orientation_count,
            "geometric_complexity": descriptor.compactness,
        }

        raw_fields["preference_count"] = len(descriptor.preferred_bays)
        compatible_bays = tuple(descriptor.compatible_bays)

        blocks.append(
            BlockMetadata(
                index=i,
                area=raw_fields["area"],
                processing_time=raw_fields["processing_time"],
                due_date=raw_fields["due_date"],
                release_time=raw_fields["release_time"],
                workload=raw_fields["workload"],
                critical_ratio=raw_fields["critical_ratio"],
                preference_count=int(raw_fields["preference_count"]),
                orientation_count=int(raw_fields["orientation_count"]),
                geometric_complexity=raw_fields["geometric_complexity"],
                compatible_bays=tuple(compatible_bays),
                raw=raw_fields,
            )
        )

    if not ranges:
        ranges = _fallback_feature_ranges(blocks)

    return InstanceMetadata(
        raw_ref=pre,
        blocks=blocks,
        feature_ranges=ranges,
        horizon=_compute_horizon(blocks, ranges),
    )


def get_instance_metadata(instance: Any) -> InstanceMetadata:
    """Return cached, precomputed per-block primitive metadata for ``instance``.

    The cache is keyed by the identity of the resolved `PreprocessedInstance`
    and bounded in size so repeated calls to `preprocessed()` are avoided
    without the cache growing unboundedly across independent optimization
    runs.
    """
    pre = preprocessed(instance)
    key = id(pre)
    cached = _METADATA_CACHE.get(key)
    if cached is not None and cached.raw_ref is pre:
        _METADATA_CACHE.move_to_end(key)
        return cached
    metadata = _build_instance_metadata(instance)
    _METADATA_CACHE[key] = metadata
    _METADATA_CACHE.move_to_end(key)
    if len(_METADATA_CACHE) > _METADATA_CACHE_MAXSIZE:
        _METADATA_CACHE.popitem(last=False)
    return metadata


# =============================================================================
# Priority rule framework
# =============================================================================

class PriorityRuleRegistry:
    """Registry allowing new priority rules — including composite,
    runtime-computed ones — to be added without editing this module.

    This is the sanctioned extension point referenced in the module
    docstring: an ALNS repair operator (or any other caller) can register a
    fully custom `PriorityRule` (often a `CompositePriorityRule`) under a
    new name without subclassing or modifying anything here.
    """

    _registry: Dict[str, Callable[..., "PriorityRule"]] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[Callable[..., "PriorityRule"]], Callable[..., "PriorityRule"]]:
        def _decorator(factory: Callable[..., "PriorityRule"]) -> Callable[..., "PriorityRule"]:
            cls._registry[name] = factory
            return factory

        return _decorator

    @classmethod
    def create(cls, name: str, *args: Any, **kwargs: Any) -> "PriorityRule":
        return cls._registry[name](*args, **kwargs)

    @classmethod
    def names(cls) -> List[str]:
        return list(cls._registry.keys())


class PriorityRule(ABC):
    """Base class for block-ordering strategies used during construction.

    A priority rule is an optimization-layer runtime policy, not a
    preprocessing concept: it decides *how* to order blocks using primitives
    it reads from `InstanceMetadata`, but it never mutates or caches
    anything back onto block metadata. All priority rules — simple
    single-primitive rules and composite multi-primitive rules alike — are
    interchangeable plugins; none is treated as the framework default.
    """

    @abstractmethod
    def order(self, instance: Any) -> List[int]:
        """Return block indices in the order they should be constructed."""
        raise NotImplementedError


class MetadataPriorityRule(PriorityRule):
    """Priority rule driven by cached `InstanceMetadata` primitives rather
    than repeated calls to `preprocessed()`."""

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def order(self, instance: Any) -> List[int]:
        metadata = get_instance_metadata(instance)
        return sorted(range(len(metadata.blocks)), key=lambda i: self.key(metadata, i))

    @abstractmethod
    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        """Return the ascending sort key for block ``index``."""
        raise NotImplementedError


@PriorityRuleRegistry.register("edd")
class EDDPriority(MetadataPriorityRule):
    """Earliest-due-date-first ordering."""

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (metadata.blocks[index].due_date, index)


@PriorityRuleRegistry.register("critical_ratio")
class CriticalRatioPriority(MetadataPriorityRule):
    """Smallest-critical-ratio-first ordering (tight slack goes first)."""

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (metadata.blocks[index].critical_ratio, index)


@PriorityRuleRegistry.register("area")
class AreaPriority(MetadataPriorityRule):
    """Largest-footprint-first ordering."""

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (-metadata.blocks[index].area, index)


@PriorityRuleRegistry.register("flexibility")
class FlexibilityPriority(MetadataPriorityRule):
    """Least-flexible-first ordering (fewest bay-preference options placed first)."""

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (metadata.blocks[index].preference_count, index)


@PriorityRuleRegistry.register("workload")
class WorkloadPriority(MetadataPriorityRule):
    """Largest-workload-first ordering."""

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (-metadata.blocks[index].workload, index)


@PriorityRuleRegistry.register("random")
class RandomPriority(MetadataPriorityRule):
    """Uniform random ordering using a constructor-local RNG."""

    def order(self, instance: Any) -> List[int]:
        metadata = get_instance_metadata(instance)
        indices = list(range(len(metadata.blocks)))
        self.rng.shuffle(indices)
        return indices

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (0.0, index)


class CompositePriorityRule(MetadataPriorityRule):
    """Runtime policy that orders blocks by an arbitrary, caller-supplied
    scoring function computed fresh on every `order()` call.

    This is the sanctioned extension point for composite heuristics —
    including future ALNS repair operators that need their own blended
    score. Because the score is policy, not intrinsic block data, it is
    computed here on demand and is never written back into `BlockMetadata`
    or `InstanceMetadata`.

    Example: build a "difficulty"-style rule without modifying this module:

        def score(metadata, index):
            block = metadata.blocks[index]
            area_n = _normalize(block.area, metadata.feature_ranges["area"])
            workload_n = _normalize(block.workload, metadata.feature_ranges["workload"])
            return 0.5 * area_n + 0.5 * workload_n

        rule = CompositePriorityRule(score, ascending=False)  # highest first
    """

    def __init__(
        self,
        scorer: Callable[[InstanceMetadata, int], float],
        seed: Optional[int] = None,
        ascending: bool = True,
    ):
        super().__init__(seed)
        self._scorer = scorer
        self._sign = 1.0 if ascending else -1.0

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (self._sign * self._scorer(metadata, index), index)


@PriorityRuleRegistry.register("hybrid")
class HybridPriority(CompositePriorityRule):
    """Configurable weighted blend of urgency, workload and processing time.

    Kept as a first-class example rule (not a framework default): its score
    is a runtime policy computed on demand from primitive `BlockMetadata`
    fields, never cached as part of block metadata.
    """

    def __init__(self, seed: Optional[int] = None, weights: Optional[HybridWeights] = None):
        self.weights = weights or DEFAULT_HYBRID_WEIGHTS
        super().__init__(scorer=self._score, seed=seed, ascending=True)

    def _score(self, metadata: InstanceMetadata, index: int) -> float:
        block = metadata.blocks[index]
        return self.weights.compute(block.raw, metadata.feature_ranges)


@dataclass
class UrgencyWeights:
    """Relative weight of due-date pressure vs. critical-ratio slack in
    :class:`UrgencyPriority`. Deliberately distinct from `HybridWeights`:
    urgency blends only the two timing-related primitives, so its ordering
    is not a strict subset of `EDDPriority` or `CriticalRatioPriority`
    alone.
    """

    due_urgency: float = 0.6
    slack_urgency: float = 0.4

    def compute(self, raw_fields: Dict[str, float], ranges: Dict[str, Tuple[float, float]]) -> float:
        due_n = _normalize(raw_fields["due_date"], ranges["due_date"])
        slack_n = _normalize(raw_fields["critical_ratio"], ranges["critical_ratio"])
        return self.due_urgency * due_n + self.slack_urgency * slack_n


DEFAULT_URGENCY_WEIGHTS = UrgencyWeights()


@PriorityRuleRegistry.register("urgency")
class UrgencyPriority(CompositePriorityRule):
    """Blends due-date pressure and critical-ratio slack into a single
    "how soon must this be dealt with" ordering.

    Distinct from `EDDPriority` (due date only) and `CriticalRatioPriority`
    (slack only): a block that is not the earliest-due but has very little
    slack left is moved earlier here than either single-primitive rule
    would place it, and vice versa.
    """

    def __init__(self, seed: Optional[int] = None, weights: Optional[UrgencyWeights] = None):
        self.weights = weights or DEFAULT_URGENCY_WEIGHTS
        super().__init__(scorer=self._score, seed=seed, ascending=True)

    def _score(self, metadata: InstanceMetadata, index: int) -> float:
        block = metadata.blocks[index]
        return self.weights.compute(block.raw, metadata.feature_ranges)


@PriorityRuleRegistry.register("compatibility")
class CompatibilityPriority(MetadataPriorityRule):
    """Fewest-compatible-bays-first ordering.

    Distinct from `FlexibilityPriority`, which orders by *preferred* bay
    count: a block can have many preferred bays but few (or many)
    structurally *compatible* ones, and the two counts are not
    interchangeable. Placing the most bay-constrained blocks first reduces
    the chance a late, hard-to-place block finds every compatible bay
    already occupied.
    """

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        return (len(metadata.blocks[index].compatible_bays), index)


@dataclass
class GeometricDifficultyWeights:
    """Relative weight of each factor in `GeometricDifficultyPriority`'s
    composite "hard to place" score. Larger, more irregular blocks with
    fewer valid orientations are harder to slot in late, so they are
    weighted to move earlier.
    """

    area: float = 0.4
    geometric_complexity: float = 0.4
    orientation_scarcity: float = 0.2

    def compute(self, raw_fields: Dict[str, float], ranges: Dict[str, Tuple[float, float]]) -> float:
        area_n = _normalize(raw_fields["area"], ranges["area"])
        complexity_n = _normalize(raw_fields["geometric_complexity"], ranges["geometric_complexity"])
        orientation_n = _normalize(raw_fields["orientation_count"], ranges["orientation_count"])
        return (
            self.area * area_n
            + self.geometric_complexity * complexity_n
            + self.orientation_scarcity * (1.0 - orientation_n)
        )


DEFAULT_GEOMETRIC_DIFFICULTY_WEIGHTS = GeometricDifficultyWeights()


@PriorityRuleRegistry.register("geometric_difficulty")
class GeometricDifficultyPriority(CompositePriorityRule):
    """Hardest-to-place-first ordering from geometric primitives alone
    (area, compactness/complexity, orientation count) — no timing or
    workload primitives involved, making it structurally complementary to
    `HybridPriority`/`UrgencyPriority` rather than a re-blend of the same
    inputs.
    """

    def __init__(
        self,
        seed: Optional[int] = None,
        weights: Optional[GeometricDifficultyWeights] = None,
    ):
        self.weights = weights or DEFAULT_GEOMETRIC_DIFFICULTY_WEIGHTS
        super().__init__(scorer=self._score, seed=seed, ascending=False)

    def _score(self, metadata: InstanceMetadata, index: int) -> float:
        block = metadata.blocks[index]
        return self.weights.compute(block.raw, metadata.feature_ranges)


# =============================================================================
# Construction configuration
# =============================================================================

class SchedulingPolicy(str, Enum):
    """How a block's [start, end) scheduling window is determined."""

    SERIAL = "serial"
    EARLIEST_FEASIBLE = "earliest_feasible"


class SelectionStrategy(str, Enum):
    """How a candidate is chosen from the generated, score-sorted list."""

    GREEDY = "greedy"
    RANDOM_TOP_K = "random_top_k"
    REGRET_K = "regret_k"
    SOFTMAX = "softmax"
    TOURNAMENT = "tournament"
    ROULETTE = "roulette"
    EPSILON_GREEDY = "epsilon_greedy"


class FailurePolicy(str, Enum):
    """What to do when no feasible candidate exists for a block."""

    ABORT = "abort"
    SKIP_BLOCK = "skip_block"
    RETRY_SCHEDULE = "retry_schedule"
    RETRY_ORIENTATION = "retry_orientation"
    RETRY_PRIORITY = "retry_priority"


@dataclass
class ConstructorConfig:
    """Configurable behavior for :class:`PriorityConstructor` and subclasses."""

    scheduling_policy: SchedulingPolicy = SchedulingPolicy.EARLIEST_FEASIBLE
    selection_strategy: SelectionStrategy = SelectionStrategy.GREEDY
    rcl_alpha: float = 1.0
    rcl_size: int = 4
    epsilon: float = 0.1
    tournament_size: int = 3
    softmax_temperature: float = 1.0
    max_retries: int = 2
    failure_policy: FailurePolicy = FailurePolicy.ABORT
    candidate_limit: int = 32
    rollback_initial_k: int = 1
    rollback_max_k: int = 8


@dataclass
class ConstructionStats:
    """Lightweight statistics captured for a single :meth:`construct` call."""

    blocks_placed: int = 0
    failed_insertions: int = 0
    retries: int = 0
    candidates_generated: int = 0
    construction_time: float = 0.0
    objective: Optional[float] = None
    feasible: bool = False
    # Blocks placed via CandidateGenerator's absolute-last-resort FORCED
    # fallback (bay-contained but not guaranteed collision/crane-feasible;
    # see candidate_generator.py's `_forced_fallback_candidate`). Non-empty
    # here means `construct()` kept going instead of aborting the whole
    # attempt, but these specific blocks still need `_repair_forced_placements`
    # (or a later ALNS repair) before the solution can be trusted feasible.
    forced_block_ids: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "blocks_placed": self.blocks_placed,
            "failed_insertions": self.failed_insertions,
            "retries": self.retries,
            "candidates_generated": self.candidates_generated,
            "construction_time": self.construction_time,
            "objective": self.objective,
            "feasible": self.feasible,
            "forced_block_ids": list(self.forced_block_ids),
        }


@dataclass
class _ScheduleState:
    """Mutable scheduling bookkeeping local to a single construction run."""

    global_clock: float = 0.0


# =============================================================================
# Construction framework
# =============================================================================

class Constructor(ABC):
    """Base class for construction heuristics that build a full solution."""

    def __init__(self, priority: PriorityRule, generator: Any, randomized: bool = False):
        self.priority = priority
        self.generator = generator
        self.randomized = randomized

    @abstractmethod
    def construct(self, instance: Any) -> Any:
        """Build and return a (possibly infeasible) solution for ``instance``."""
        raise NotImplementedError


class PriorityConstructor(Constructor):
    """Visits blocks in priority order and inserts a placement for each one.

    Behavior is controlled by a :class:`ConstructorConfig`: which scheduling
    policy determines each block's time window, which selection strategy
    (optionally over a Restricted Candidate List) picks among the generated
    placements, and which failure policy governs what happens when a block
    has no feasible placement.
    """

    def __init__(
        self,
        priority: PriorityRule,
        generator: Any,
        randomized: bool = False,
        config: Optional[ConstructorConfig] = None,
        seed: Optional[int] = None,
    ):
        super().__init__(priority, generator, randomized)
        self.config = config or self._default_config(randomized)
        self.rng = random.Random(seed)
        self.last_stats: ConstructionStats = ConstructionStats()

    # -- extension point for subclasses --------------------------------------
    def _default_config(self, randomized: bool) -> ConstructorConfig:
        """Default configuration when the caller does not supply one.

        Preserves the historical behavior: ``randomized=True`` draws from a
        restricted top-K pool, ``randomized=False`` is strictly greedy.
        """
        if randomized:
            return ConstructorConfig(selection_strategy=SelectionStrategy.RANDOM_TOP_K, rcl_size=4)
        return ConstructorConfig(selection_strategy=SelectionStrategy.GREEDY)

    # -- public API (preserved) ----------------------------------------------
    def construct(self, instance: Any, deadline: Optional[float] = None) -> Any:
        """Build a complete solution by inserting every block in sequence."""
        start_time = time.perf_counter()
        stats = ConstructionStats()

        solution = self._initialize_solution(instance)
        metadata = get_instance_metadata(instance)
        schedule_state = _ScheduleState()

        pending = list(self._determine_sequence(instance))
        retry_budget = self.config.max_retries

        while pending:
            if deadline is not None and time.perf_counter() >= deadline:
                break
            block_id = pending.pop(0)
            block_meta = metadata.blocks[block_id]
            placed = self._place_block(solution, block_id, block_meta, schedule_state, stats)
            if placed:
                continue

            stats.failed_insertions += 1
            # NOTE: by the time `_place_block` returns False, it has already
            # exhausted a horizon-widening temporal search *and* a maximum-
            # effort exhaustive spatial fallback (see `_place_block`) -- this
            # is only reached for a block that is genuinely unplaceable in
            # any bay, any orientation, at any time up to the instance
            # horizon. `failure_policy` below only controls what the outer
            # sequence does about that rare case; it is never the reason a
            # block fails to fit at its *natural* time anymore.
            if self.config.failure_policy is FailurePolicy.ABORT:
                break
            if self.config.failure_policy is FailurePolicy.SKIP_BLOCK:
                continue
            if retry_budget > 0 and self.config.failure_policy in (
                FailurePolicy.RETRY_PRIORITY,
                FailurePolicy.RETRY_SCHEDULE,
                FailurePolicy.RETRY_ORIENTATION,
            ):
                # Re-queue behind the rest of `pending`: occupancy will have
                # changed by the time we get back to this block (other
                # blocks placed, schedule_state advanced), so this is a
                # cheap extra safety net rather than a guaranteed fix.
                retry_budget -= 1
                stats.retries += 1
                pending.append(block_id)
                continue
            # Genuinely exhausted every option: leave unplaced. `evaluate()`
            # below will correctly mark this solution infeasible; it is not
            # silently swallowed.

        if stats.forced_block_ids:
            self._repair_forced_placements(solution, metadata, stats)

        self._finalize_solution(solution, stats)
        stats.construction_time = time.perf_counter() - start_time
        self.last_stats = stats
        return solution

    # -- construction steps (small, focused, independently overridable) -----
    def _initialize_solution(self, instance: Any) -> Any:
        """Create the empty solution shell that placements are inserted into."""
        return Solution(instance)

    def _determine_sequence(self, instance: Any) -> List[int]:
        """Return the block visitation order for this construction run."""
        return self.priority.order(instance)

    def _place_block(
        self,
        solution: Any,
        block_id: int,
        block_meta: BlockMetadata,
        schedule_state: _ScheduleState,
        stats: ConstructionStats,
    ) -> bool:
        """Attempt to find and insert a placement for a single block.

        This treats scheduling as an *optimization* problem, not a
        feasibility gate: a block is never rejected merely because
        satisfying it without delay is impossible. Each attempt hands the
        candidate generator a full search *horizon* (see
        `_determine_window`), not a single fixed [entry, entry+processing)
        instant, so the generator's own adaptive temporal expansion (see
        `CandidateGenerator.generate_over_horizon`) can find a later entry
        time -- incurring positive tardiness, which is only ever a soft
        scoring cost (see `CandidateEvaluator._due_penalty_raw`), never a
        hard rejection -- whenever the earliest window is unavailable.

        Only once several such horizon-widening attempts *and* a final,
        maximum-effort exhaustive attempt all come back completely empty
        do we report failure to the caller. At that point the block is
        genuinely spatially infeasible (it cannot fit in any bay, in any
        orientation, at any time up to the instance horizon) rather than
        merely "inconvenient at the times tried so far".
        """
        max_attempts = 1 + max(0, self.config.max_retries)

        for attempt in range(max_attempts):
            candidates = self._generate_attempt_candidates(solution, block_id, block_meta, schedule_state, attempt)
            stats.candidates_generated += len(candidates)

            if candidates:
                chosen = self._choose_candidate(candidates)
                self._insert_placement(solution, chosen)
                self._advance_schedule(schedule_state, chosen.placement.entry_time, chosen.placement.exit_time)
                stats.blocks_placed += 1
                if getattr(chosen, "kind", None) == "forced":
                    stats.forced_block_ids.append(block_id)
                return True

            stats.retries += 1

        # Completeness-escalation last resort: hand the generator the full
        # instance horizon, a much larger candidate cap, and permission to
        # fall back to its unfiltered exhaustive spatial scan (see
        # `CandidateGenerator._generate_exhaustive_over_times`). This is
        # deliberately expensive and is only ever reached after every
        # cheaper attempt above found *nothing at all* -- the common case
        # never pays for it.
        candidates = self._generate_attempt_candidates(
            solution, block_id, block_meta, schedule_state, max_attempts, exhaustive=True
        )
        stats.candidates_generated += len(candidates)
        if candidates:
            chosen = self._choose_candidate(candidates)
            self._insert_placement(solution, chosen)
            self._advance_schedule(schedule_state, chosen.placement.entry_time, chosen.placement.exit_time)
            stats.blocks_placed += 1
            # `CandidateGenerator`'s absolute-last-resort fallback (see
            # `_forced_fallback_candidate`) tags its output with kind
            # "forced": bay-contained but not guaranteed collision/crane-
            # feasible. Record it so `_repair_forced_placements` can try
            # again once every block has a position, and so `evaluate()`'s
            # infeasibility (if it stays forced) is traceable to a specific
            # block instead of a generic Stage 4/5 violation.
            if getattr(chosen, "kind", None) == "forced":
                stats.forced_block_ids.append(block_id)
            return True

        return False

    def _repair_forced_placements(
        self,
        solution: Any,
        metadata: InstanceMetadata,
        stats: ConstructionStats,
    ) -> None:
        """Second-pass repair for blocks the FORCED fallback had to place.

        `_place_block` never leaves a block unplaced if it can help it, but
        `CandidateGenerator`'s absolute-last-resort FORCED candidate (see
        `_forced_fallback_candidate`) only guarantees bay containment, not
        collision/crane feasibility -- it exists so construction keeps
        moving instead of aborting the whole attempt over one hard block.

        By the time every other block has a final position, the occupancy
        picture is as complete as it will ever get for this attempt, so a
        spot that genuinely didn't exist earlier (mid-sequence, with many
        blocks still unplaced) may exist now, or a later ENTRY (positive
        tardiness, still only a soft cost) may clear a path that a same-day
        attempt could not. This removes each forced block and retries a
        full exhaustive search for it; if a genuinely feasible candidate
        turns up, it replaces the forced one and the block is dropped from
        `stats.forced_block_ids`. If not, the original forced placement is
        restored (never left unplaced) and stays flagged, so `evaluate()`'s
        infeasibility is traceable back to specific blocks instead of a
        generic Stage 4/5 violation.
        """
        still_forced: List[int] = []
        for block_id in stats.forced_block_ids:
            old_p = solution.remove(block_id)
            block_meta = metadata.blocks[block_id]
            horizon = max(metadata.horizon, old_p.entry_time + block_meta.processing_time)
            candidates = self.generator.generate_over_horizon(
                solution,
                block_id,
                release=block_meta.release_time,
                processing_time=block_meta.processing_time,
                horizon=horizon,
                limit=self.config.candidate_limit * 4,
                exhaustive=True,
            )
            stats.candidates_generated += len(candidates)
            genuine = [c for c in candidates if getattr(c, "kind", None) != "forced"]
            if genuine:
                chosen = self._choose_candidate(genuine)
                self._insert_placement(solution, chosen)
            else:
                # No better spot found even with full occupancy visibility;
                # put the block back exactly where it was rather than
                # leaving it unplaced.
                solution.insert(old_p)
                still_forced.append(block_id)
        stats.forced_block_ids = still_forced

    def _generate_attempt_candidates(
        self,
        solution: Any,
        block_id: int,
        block_meta: BlockMetadata,
        schedule_state: _ScheduleState,
        attempt: int,
        exhaustive: bool = False,
    ) -> List[Any]:
        """Extracted from :meth:`_place_block` so any subclass (e.g.
        :class:`RegretInsertionConstructor`) can pull a single attempt's
        worth of score-sorted candidates for one block without
        reimplementing the window/candidate-limit bookkeeping.

        Behavior-preserving: computes exactly the ``(release, horizon)``
        and ``candidate_limit`` that inline attempts in `_place_block`
        computed before this extraction.
        """
        release, horizon = self._determine_window(solution.instance, block_meta, schedule_state, attempt)
        candidate_limit = self.config.candidate_limit
        if attempt > 0:
            candidate_limit *= attempt + 1
        if exhaustive:
            candidate_limit = max(self.config.candidate_limit * 4, 64)
        return self._generate_candidates(
            solution, block_id, block_meta, release, horizon, candidate_limit, exhaustive=exhaustive
        )

    def _determine_window(
        self,
        instance: Any,
        block_meta: BlockMetadata,
        schedule_state: _ScheduleState,
        attempt: int = 0,
    ) -> Tuple[float, float]:
        """Compute the ``(release, horizon)`` search bounds for this block.

        ``release`` is the earliest ENTRY may occur (respecting the release
        date and, under `SchedulingPolicy.SERIAL`, the running clock).
        ``horizon`` is only an upper bound on how late ENTRY may be pushed
        while *searching* -- it is derived from `InstanceMetadata.horizon`
        (a generous, instance-wide ceiling computed once in
        `_build_instance_metadata`), never from the block's own due date.
        In particular ``horizon`` is routinely far later than
        ``block_meta.due_date``: EXIT is allowed to exceed the due date
        (positive tardiness), and this function must never conflate "late"
        with "infeasible". Widening ``horizon`` further on repeated
        whole-block failure (``attempt > 0``) only gives the adaptive
        temporal search more room to look; it does not change what counts
        as a valid placement.
        """
        if self.config.scheduling_policy is SchedulingPolicy.SERIAL:
            release = max(schedule_state.global_clock, block_meta.release_time)
        else:
            release = block_meta.release_time

        metadata = get_instance_metadata(instance)
        horizon = max(metadata.horizon, release + block_meta.processing_time)

        if attempt > 0:
            horizon += attempt * max(1.0, block_meta.processing_time) * 4.0

        return release, horizon

    def _advance_schedule(self, schedule_state: _ScheduleState, entry_time: float, exit_time: float) -> None:
        """Update scheduling state after a successful insertion.

        Uses the placement's *actual* chosen entry/exit (which may differ
        from the naive [release, release+processing) window if the block
        had to wait), so `SchedulingPolicy.SERIAL`'s running clock reflects
        reality rather than an idealized schedule.
        """
        if self.config.scheduling_policy is SchedulingPolicy.SERIAL:
            schedule_state.global_clock = exit_time

    def _generate_candidates(
        self,
        solution: Any,
        block_id: int,
        block_meta: BlockMetadata,
        release: float,
        horizon: float,
        limit: int,
        exhaustive: bool = False,
    ) -> List[Any]:
        """Delegate to the shared candidate generator's adaptive temporal
        search (already score-sorted): every spatial placement is tried
        against multiple ENTRY alternatives from ``release`` up to
        ``horizon``, not just the earliest instant.
        """
        return self.generator.generate_over_horizon(
            solution,
            block_id,
            release=release,
            processing_time=block_meta.processing_time,
            horizon=horizon,
            limit=limit,
            exhaustive=exhaustive,
        )

    def _choose_candidate(self, candidates: List[Any]) -> Any:
        """Select a candidate from an already score-sorted (best-first) list."""
        strategy = self.config.selection_strategy
        if strategy is SelectionStrategy.GREEDY:
            return candidates[0]

        rcl = self._build_restricted_candidate_list(candidates)
        if strategy is SelectionStrategy.RANDOM_TOP_K:
            return self.rng.choice(rcl)
        if strategy is SelectionStrategy.REGRET_K:
            return self._select_regret_k(rcl)
        if strategy is SelectionStrategy.SOFTMAX:
            return self._select_softmax(rcl)
        if strategy is SelectionStrategy.TOURNAMENT:
            return self._select_tournament(rcl)
        if strategy is SelectionStrategy.ROULETTE:
            return self._select_roulette(rcl)
        if strategy is SelectionStrategy.EPSILON_GREEDY:
            if self.rng.random() < self.config.epsilon:
                return self.rng.choice(rcl)
            return candidates[0]
        return candidates[0]

    def _insert_placement(self, solution: Any, candidate: Any) -> None:
        """Insert the chosen candidate's placement into the solution."""
        solution.insert(candidate.placement)

    def _finalize_solution(self, solution: Any, stats: ConstructionStats) -> None:
        """Run the (potentially expensive) full evaluation exactly once."""
        total_blocks = len(solution.instance.blocks)   # or len(solution.instance.B) depending on your instance class
        print(f"Placed {stats.blocks_placed}/{total_blocks} blocks")

        solution.evaluate()
        stats.feasible = bool(getattr(solution, "feasible", False))
        try:
            stats.objective = float(solution.objective())
        except Exception:
            stats.objective = None

    # -- Restricted Candidate List & selection strategies --------------------
    def _build_restricted_candidate_list(self, candidates: List[Any]) -> List[Any]:
        """Build a GRASP-style RCL: score <= best + alpha * span, capped in size."""
        if not candidates:
            return []
        best_score = candidates[0].score
        worst_score = candidates[-1].score
        span = worst_score - best_score
        threshold = best_score + self.config.rcl_alpha * span
        within_threshold = [c for c in candidates if c.score <= threshold]
        size = max(1, min(self.config.rcl_size, len(within_threshold)))
        return within_threshold[:size]

    def _select_regret_k(self, rcl: List[Any]) -> Any:
        """Bias toward candidates whose omission would carry the most regret."""
        if len(rcl) == 1:
            return rcl[0]
        best_score = rcl[0].score
        weights = [max(1e-9, c.score - best_score) for c in rcl]
        weights[0] = max(weights[0], 1e-9)
        total = sum(weights)
        pick = self.rng.uniform(0, total)
        upto = 0.0
        for candidate, weight in zip(rcl, weights):
            upto += weight
            if upto >= pick:
                return candidate
        return rcl[0]

    def _select_softmax(self, rcl: List[Any]) -> Any:
        """Sample proportionally to exp(-score / temperature)."""
        temperature = max(1e-6, self.config.softmax_temperature)
        best_score = rcl[0].score
        weights = [math.exp(-(c.score - best_score) / temperature) for c in rcl]
        total = sum(weights)
        pick = self.rng.uniform(0, total)
        upto = 0.0
        for candidate, weight in zip(rcl, weights):
            upto += weight
            if upto >= pick:
                return candidate
        return rcl[-1]

    def _select_tournament(self, rcl: List[Any]) -> Any:
        """Pick the best of a randomly drawn tournament subset."""
        size = max(1, min(self.config.tournament_size, len(rcl)))
        contenders = self.rng.sample(rcl, size)
        return min(contenders, key=lambda c: c.score)

    def _select_roulette(self, rcl: List[Any]) -> Any:
        """Sample proportionally to inverse score."""
        best_score = rcl[0].score
        weights = [1.0 / (1.0 + (c.score - best_score)) for c in rcl]
        total = sum(weights)
        pick = self.rng.uniform(0, total)
        upto = 0.0
        for candidate, weight in zip(rcl, weights):
            upto += weight
            if upto >= pick:
                return candidate
        return rcl[-1]


# =============================================================================
# Concrete constructor aliases (behavior-preserving subclasses)
# =============================================================================

class EarliestDueDateConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`EDDPriority`."""


class CriticalRatioConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`CriticalRatioPriority`."""


class LeastFlexibleConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`FlexibilityPriority`."""


class LargestAreaConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`AreaPriority`."""


class LargestWorkloadConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`WorkloadPriority`."""


class LargestProcessingTimeConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with a processing-time rule."""


class SmallestProcessingTimeConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with a processing-time rule."""


class HighestPreferenceConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with a bay-preference rule."""


class MostDifficultConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with a composite,
    difficulty-style priority rule.

    No such rule ships with this module anymore (see the module docstring):
    build one as a :class:`CompositePriorityRule` and pass it in as
    ``priority``. This constructor itself is unaffected by that removal —
    it works with whatever `PriorityRule` it is given.
    """


class RandomPriorityConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`RandomPriority`."""


class HybridPriorityConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`HybridPriority`."""


class AdaptiveRandomizedConstructor(PriorityConstructor):
    """GRASP-style adaptive randomized construction.

    Defaults to softmax selection over an alpha-controlled Restricted
    Candidate List rather than a fixed greedy or first-four choice, giving a
    genuine adaptive randomized construction heuristic out of the box.
    """

    def _default_config(self, randomized: bool) -> ConstructorConfig:
        return ConstructorConfig(
            selection_strategy=SelectionStrategy.SOFTMAX,
            rcl_alpha=0.3,
            rcl_size=6,
            softmax_temperature=1.0,
        )


class UrgencyConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`UrgencyPriority`."""


class CompatibilityConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`CompatibilityPriority`."""


class GeometricDifficultyConstructor(PriorityConstructor):
    """PriorityConstructor conventionally paired with :class:`GeometricDifficultyPriority`."""


class RegretConstructor(PriorityConstructor):
    """Regret-k construction: orders blocks by :class:`UrgencyPriority` but,
    unlike a plain greedy `PriorityConstructor`, picks *among placements*
    using the existing :attr:`SelectionStrategy.REGRET_K` strategy — i.e.
    the placement whose omission would cost the most is favored, not
    simply the single best-scoring one.

    Regret is fundamentally a per-candidate (online) concept — how much
    worse off a block would be if its best placement were skipped for its
    second-best — so it belongs in candidate *selection*
    (`_select_regret_k`, already part of the existing framework), not in
    the static block *ordering*. This class exists to make that pairing a
    first-class, nameable constructor rather than requiring callers to
    assemble `ConstructorConfig(selection_strategy=REGRET_K)` by hand.
    """

    def _default_config(self, randomized: bool) -> ConstructorConfig:
        return ConstructorConfig(
            selection_strategy=SelectionStrategy.REGRET_K,
            rcl_alpha=1.0,
            rcl_size=4,
        )


class RegretInsertionConstructor(PriorityConstructor):
    """Regret-insertion construction: no fixed block visitation order at
    all.

    Unlike :class:`RegretConstructor` — which fixes a static priority
    *order* up front (`UrgencyPriority`) and only applies regret when
    *selecting among a single block's candidates* — this constructor
    applies regret at the *block-selection* level. On every iteration it:

        1. generates candidates for every still-unplaced block,
        2. computes each block's regret (best candidate score minus
           second-best; a block with only one feasible candidate is
           treated as having unbounded regret, since skipping it now
           risks losing its only option),
        3. inserts the single unplaced block with the highest regret,
        4. recomputes regret for every remaining block before the next
           insertion, since occupancy just changed.

    Reuses `PriorityConstructor._generate_attempt_candidates` for the
    per-block candidate generation (see that method's extraction from
    `_place_block`) rather than reimplementing window/limit bookkeeping.
    """

    def construct(self, instance: Any, deadline: Optional[float] = None) -> Any:
        start_time = time.perf_counter()
        stats = ConstructionStats()

        solution = self._initialize_solution(instance)
        metadata = get_instance_metadata(instance)
        schedule_state = _ScheduleState()

        pending = set(self._determine_sequence(instance))

        while pending:
            if deadline is not None and time.perf_counter() >= deadline:
                break

            best_block_id, best_candidates = self._select_max_regret_block(
                solution, pending, metadata, schedule_state, stats
            )
            if best_block_id is None:
                # Nothing remaining in `pending` produced a single
                # candidate this pass -- every block left is genuinely
                # unplaceable right now, so stop rather than spin.
                break

            chosen = self._choose_candidate(best_candidates)
            self._insert_placement(solution, chosen)
            self._advance_schedule(schedule_state, chosen.placement.entry_time, chosen.placement.exit_time)
            stats.blocks_placed += 1
            pending.discard(best_block_id)

        stats.failed_insertions = len(pending)

        self._finalize_solution(solution, stats)
        stats.construction_time = time.perf_counter() - start_time
        self.last_stats = stats
        return solution

    def _select_max_regret_block(
        self,
        solution: Any,
        pending: "set[int]",
        metadata: InstanceMetadata,
        schedule_state: _ScheduleState,
        stats: ConstructionStats,
    ) -> Tuple[Optional[int], Optional[List[Any]]]:
        """Recompute regret for every block in `pending` and return the
        block (and its already score-sorted candidates) with the highest
        regret, or ``(None, None)`` if nothing in `pending` is currently
        placeable."""
        best_block_id: Optional[int] = None
        best_regret: Optional[float] = None
        best_candidates: Optional[List[Any]] = None

        for block_id in pending:
            block_meta = metadata.blocks[block_id]
            candidates = self._generate_attempt_candidates(solution, block_id, block_meta, schedule_state, attempt=0)
            stats.candidates_generated += len(candidates)
            if not candidates:
                continue

            regret = self._compute_regret(candidates)
            if best_regret is None or regret > best_regret:
                best_regret = regret
                best_block_id = block_id
                best_candidates = candidates

        return best_block_id, best_candidates

    def _compute_regret(self, candidates: List[Any]) -> float:
        """Second-best score minus best score; unbounded (float('inf'))
        when there is only one candidate, so a block with no fallback
        option is never starved by blocks that merely look attractive."""
        if len(candidates) == 1:
            return float("inf")
        return candidates[1].score - candidates[0].score


@dataclass
class ConflictAwareWeights:
    """Relative weight of each factor in :class:`ConflictAwarePriority`'s
    composite "how constrained is this block right now" score.

    Distinct from `GeometricDifficultyWeights` and `UrgencyWeights`: this
    is the only weighting here that also folds in structural bay-
    compatibility scarcity alongside geometric difficulty, workload, and
    urgency, so it captures placement conflict risk that none of the
    single-purpose weight classes see on its own.
    """

    bay_scarcity: float = 0.30
    orientation_scarcity: float = 0.15
    workload: float = 0.20
    urgency: float = 0.20
    geometric_difficulty: float = 0.15


DEFAULT_CONFLICT_AWARE_WEIGHTS = ConflictAwareWeights()


class ConflictAwarePriority(MetadataPriorityRule):
    """Dynamic "how constrained is this block" ordering used by
    :class:`ConflictAwareConstructor`.

    Combines, into one runtime score recomputed fresh on every call to
    `order()` (never cached onto `BlockMetadata`):

        * compatible-bay count (scarcer compatible bays => harder)
        * orientation scarcity (fewer valid orientations => harder)
        * workload (heavier => harder)
        * urgency (`UrgencyWeights`' due-date/slack blend)
        * geometric difficulty (`GeometricDifficultyWeights`' area/
          complexity/orientation blend)

    Compatible-bay count is not itself one of `_FEATURE_KEYS` /
    `feature_ranges` (preprocessing tracks primitives, not this
    composite's inputs), so its scarcity is normalized here against the
    instance's own compatible-bay-count distribution rather than a
    precomputed range -- this is the "dynamic" part: the score reflects
    this instance's actual bay-compatibility spread, not a static
    per-block judgment.
    """

    def __init__(self, seed: Optional[int] = None, weights: Optional[ConflictAwareWeights] = None):
        super().__init__(seed)
        self.weights = weights or DEFAULT_CONFLICT_AWARE_WEIGHTS

    def order(self, instance: Any) -> List[int]:
        metadata = get_instance_metadata(instance)
        bay_range = self._bay_count_range(metadata)
        scored = [(self._score(metadata, i, bay_range), i) for i in range(len(metadata.blocks))]
        # Most-constrained (highest score) first.
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        return [index for _, index in scored]

    def key(self, metadata: InstanceMetadata, index: int) -> Tuple[float, int]:
        """Present to satisfy `MetadataPriorityRule`'s abstract contract;
        `order()` is overridden above so the bay-count range is computed
        once per call rather than once per block."""
        bay_range = self._bay_count_range(metadata)
        return (-self._score(metadata, index, bay_range), index)

    def _bay_count_range(self, metadata: InstanceMetadata) -> Tuple[float, float]:
        counts = [len(b.compatible_bays) for b in metadata.blocks]
        return (min(counts), max(counts)) if counts else (0.0, 0.0)

    def _score(self, metadata: InstanceMetadata, index: int, bay_range: Tuple[float, float]) -> float:
        block = metadata.blocks[index]
        ranges = metadata.feature_ranges
        w = self.weights

        bay_scarcity_n = 1.0 - _normalize(len(block.compatible_bays), bay_range)
        orientation_scarcity_n = 1.0 - _normalize(block.orientation_count, ranges["orientation_count"])
        workload_n = _normalize(block.workload, ranges["workload"])
        urgency_n = DEFAULT_URGENCY_WEIGHTS.compute(block.raw, ranges)
        geometric_n = DEFAULT_GEOMETRIC_DIFFICULTY_WEIGHTS.compute(block.raw, ranges)

        return (
            w.bay_scarcity * bay_scarcity_n
            + w.orientation_scarcity * orientation_scarcity_n
            + w.workload * workload_n
            + w.urgency * urgency_n
            + w.geometric_difficulty * geometric_n
        )


class ConflictAwareConstructor(PriorityConstructor):
    """PriorityConstructor that always attempts the most structurally and
    temporally constrained block first, per :class:`ConflictAwarePriority`.

    No new construction machinery: it reuses `PriorityConstructor` end to
    end and only supplies a default priority rule when the caller doesn't
    pass one, so `ConflictAwarePriority`'s dynamic difficulty score (not
    a caller-chosen single-primitive rule) drives visitation order out of
    the box.
    """

    def __init__(
        self,
        priority: Optional[PriorityRule] = None,
        generator: Any = None,
        randomized: bool = False,
        config: Optional[ConstructorConfig] = None,
        seed: Optional[int] = None,
        weights: Optional[ConflictAwareWeights] = None,
    ):
        super().__init__(
            priority or ConflictAwarePriority(seed=seed, weights=weights),
            generator,
            randomized,
            config,
            seed,
        )


class RollbackConstructor(PriorityConstructor):
    """Priority-ordered construction with bounded backtracking.

    When a block cannot be inserted, this does not simply record failure
    the way `PriorityConstructor.construct` does. Instead it:

        1. rolls back the ``K`` most recently committed insertions
           (``K`` starting at ``config.rollback_initial_k``),
        2. rebuilds those ``K`` blocks plus the failed block (``K + 1``
           total) against the rolled-back solution state,
        3. continues normal construction if the rebuild seats all
           ``K + 1`` blocks,
        4. otherwise increases ``K`` and retries, up to
           ``config.rollback_max_k``,
        5. only leaves the block genuinely unplaced once that rollback
           budget is exhausted -- at which point the solution is restored
           to exactly the state it had before this block was attempted,
           so a failed rollback never leaves partial rebuild debris
           behind.

    Every single-block insertion -- both normal-flow insertions and every
    insertion attempted inside a rebuild -- goes through the unmodified
    `PriorityConstructor._place_block`. This class's own `construct()`
    only adds the rollback/rebuild control flow around that reused
    insertion code; it does not reimplement candidate generation,
    selection, or placement.
    """

    def construct(self, instance: Any, deadline: Optional[float] = None) -> Any:
        start_time = time.perf_counter()
        stats = ConstructionStats()

        metadata = get_instance_metadata(instance)
        pending = list(self._determine_sequence(instance))
        total_blocks = len(pending)

        # `committed` mirrors, in commit order, every block currently
        # inserted into `solution` -- the state a rollback rewinds to.
        committed: List[int] = []
        solution, schedule_state = self._replay(instance, committed, stats)

        while pending:
            if deadline is not None and time.perf_counter() >= deadline:
                break

            block_id = pending.pop(0)
            block_meta = metadata.blocks[block_id]
            placed = self._place_block(solution, block_id, block_meta, schedule_state, stats)
            if placed:
                committed.append(block_id)
                continue

            # Rollback budget exhausted for this block leaves `committed`
            # (and `solution`) exactly at their pre-attempt state, per
            # `_recover`'s contract -- the block is simply not appended.
            _, solution, schedule_state, committed = self._recover(
                instance, block_id, committed, metadata, stats
            )

        # `_place_block` runs many extra times inside `_replay`/`_recover`
        # while rebuilding already-committed blocks after a rollback, so
        # `stats.blocks_placed`/`failed_insertions` accumulated during the
        # loop above conflate retry effort with final outcome. Derive the
        # outward-facing counts from `committed` -- the actual final
        # solution -- instead; `candidates_generated` and `retries` are
        # left as cumulative effort totals, which is what they mean
        # everywhere else in this module.
        stats.blocks_placed = len(committed)
        stats.failed_insertions = total_blocks - len(committed)

        self._finalize_solution(solution, stats)
        stats.construction_time = time.perf_counter() - start_time
        self.last_stats = stats
        return solution

    # -- rollback machinery ---------------------------------------------
    def _replay(
        self, instance: Any, block_ids: List[int], stats: ConstructionStats
    ) -> Tuple[Any, _ScheduleState]:
        """Rebuild a fresh solution by re-inserting `block_ids`, in order,
        through the same `_place_block` normal insertion uses. This is how
        a "rollback" is realized: rather than requiring a domain-specific
        undo/remove operation on `Solution` (not part of the reused
        insertion interface), a rollback is simply "replay everything up
        to the point being rolled back to"."""
        metadata = get_instance_metadata(instance)
        solution = self._initialize_solution(instance)
        schedule_state = _ScheduleState()
        for block_id in block_ids:
            block_meta = metadata.blocks[block_id]
            self._place_block(solution, block_id, block_meta, schedule_state, stats)
        return solution, schedule_state

    def _recover(
        self,
        instance: Any,
        failed_block_id: int,
        committed: List[int],
        metadata: InstanceMetadata,
        stats: ConstructionStats,
    ) -> Tuple[bool, Any, _ScheduleState, List[int]]:
        """Try increasingly deep rollbacks until `failed_block_id` plus the
        K most recently committed blocks can all be reseated together, or
        `config.rollback_max_k` is exhausted.

        Returns ``(recovered, solution, schedule_state, committed)`` --
        on success `committed` includes the rebuilt blocks; on failure it
        is exactly the `committed` this was called with, and `solution` /
        `schedule_state` reflect that same pre-attempt state.
        """
        k = self.config.rollback_initial_k
        while k <= self.config.rollback_max_k:
            depth = min(k, len(committed))
            split = len(committed) - depth
            rollback_ids = committed[split:]
            kept = committed[:split]
            to_rebuild = rollback_ids + [failed_block_id]

            solution, schedule_state = self._replay(instance, kept, stats)
            stats.retries += 1

            new_committed = list(kept)
            all_placed = True
            for block_id in to_rebuild:
                block_meta = metadata.blocks[block_id]
                placed = self._place_block(solution, block_id, block_meta, schedule_state, stats)
                if placed:
                    new_committed.append(block_id)
                else:
                    all_placed = False
                    break

            if all_placed:
                return True, solution, schedule_state, new_committed

            k += 1

        solution, schedule_state = self._replay(instance, committed, stats)
        return False, solution, schedule_state, committed


# =============================================================================
# Constructor registry — named, ready-to-run constructors
# =============================================================================
#
# Additive to the framework above: nothing here changes how any existing
# `Constructor` subclass behaves. A registry entry is a small factory that
# wires a named constructor (priority rule + candidate generator, with an
# optional seed) so it can be looked up and run by name from the adaptive
# selection layer below, or by any other caller that wants a constructor
# "by name" instead of constructing it by hand.

ConstructorFactory = Callable[..., "Constructor"]


class ConstructorRegistry:
    """Registry of named constructor factories.

    Distinct from :class:`PriorityRuleRegistry`: a priority rule is just an
    ordering policy, while an entry here produces a fully wired
    :class:`Constructor` — priority rule *and* candidate generator — ready
    to call ``.construct(instance)``. The candidate generator is
    solution/domain-specific and supplied by the caller at creation time
    (mirroring how :class:`Constructor` is normally built), so factories
    take ``generator`` (and an optional ``seed``) as arguments rather than
    being zero-argument.
    """

    _registry: Dict[str, ConstructorFactory] = {}

    @classmethod
    def register(cls, name: str) -> Callable[[ConstructorFactory], ConstructorFactory]:
        def _decorator(factory: ConstructorFactory) -> ConstructorFactory:
            cls._registry[name] = factory
            return factory

        return _decorator

    @classmethod
    def create(cls, name: str, generator: Any, seed: Optional[int] = None) -> "Constructor":
        return cls._registry[name](generator, seed=seed)

    @classmethod
    def names(cls) -> List[str]:
        return list(cls._registry.keys())


@ConstructorRegistry.register("edd")
def _make_edd_constructor(generator: Any, seed: Optional[int] = None) -> EarliestDueDateConstructor:
    return EarliestDueDateConstructor(EDDPriority(seed=seed), generator)


@ConstructorRegistry.register("critical_ratio")
def _make_critical_ratio_constructor(generator: Any, seed: Optional[int] = None) -> CriticalRatioConstructor:
    return CriticalRatioConstructor(CriticalRatioPriority(seed=seed), generator)


@ConstructorRegistry.register("area")
def _make_area_constructor(generator: Any, seed: Optional[int] = None) -> LargestAreaConstructor:
    return LargestAreaConstructor(AreaPriority(seed=seed), generator)


@ConstructorRegistry.register("flexibility")
def _make_flexibility_constructor(generator: Any, seed: Optional[int] = None) -> LeastFlexibleConstructor:
    return LeastFlexibleConstructor(FlexibilityPriority(seed=seed), generator)


@ConstructorRegistry.register("workload")
def _make_workload_constructor(generator: Any, seed: Optional[int] = None) -> LargestWorkloadConstructor:
    return LargestWorkloadConstructor(WorkloadPriority(seed=seed), generator)


@ConstructorRegistry.register("random")
def _make_random_constructor(generator: Any, seed: Optional[int] = None) -> RandomPriorityConstructor:
    return RandomPriorityConstructor(RandomPriority(seed=seed), generator, randomized=True)


@ConstructorRegistry.register("hybrid")
def _make_hybrid_constructor(generator: Any, seed: Optional[int] = None) -> HybridPriorityConstructor:
    return HybridPriorityConstructor(HybridPriority(seed=seed), generator)


@ConstructorRegistry.register("grasp")
def _make_grasp_constructor(generator: Any, seed: Optional[int] = None) -> AdaptiveRandomizedConstructor:
    return AdaptiveRandomizedConstructor(HybridPriority(seed=seed), generator, randomized=True, seed=seed)


@ConstructorRegistry.register("urgency")
def _make_urgency_constructor(generator: Any, seed: Optional[int] = None) -> UrgencyConstructor:
    return UrgencyConstructor(UrgencyPriority(seed=seed), generator)


@ConstructorRegistry.register("compatibility")
def _make_compatibility_constructor(generator: Any, seed: Optional[int] = None) -> CompatibilityConstructor:
    return CompatibilityConstructor(CompatibilityPriority(seed=seed), generator)


@ConstructorRegistry.register("geometric_difficulty")
def _make_geometric_difficulty_constructor(
    generator: Any, seed: Optional[int] = None
) -> GeometricDifficultyConstructor:
    return GeometricDifficultyConstructor(GeometricDifficultyPriority(seed=seed), generator)


@ConstructorRegistry.register("regret")
def _make_regret_constructor(generator: Any, seed: Optional[int] = None) -> RegretConstructor:
    return RegretConstructor(UrgencyPriority(seed=seed), generator, seed=seed)


@ConstructorRegistry.register("regret_insertion")
def _make_regret_insertion_constructor(
    generator: Any, seed: Optional[int] = None
) -> RegretInsertionConstructor:
    # The priority rule here only seeds the initial unplaced-block set
    # (a set is order-independent); block visitation order itself is
    # decided dynamically by regret, not by this rule.
    return RegretInsertionConstructor(UrgencyPriority(seed=seed), generator, seed=seed)


@ConstructorRegistry.register("conflict_aware")
def _make_conflict_aware_constructor(generator: Any, seed: Optional[int] = None) -> ConflictAwareConstructor:
    return ConflictAwareConstructor(ConflictAwarePriority(seed=seed), generator, seed=seed)


@ConstructorRegistry.register("rollback")
def _make_rollback_constructor(generator: Any, seed: Optional[int] = None) -> RollbackConstructor:
    return RollbackConstructor(UrgencyPriority(seed=seed), generator, seed=seed)


# =============================================================================
# Instance profiling — the "instance characteristics" axis of selection
# =============================================================================
#
# A constructor's relative strength is not a fixed, global property: a rule
# tuned for tight-deadline instances may be mediocre on slack-heavy ones.
# `InstanceProfile` gives the adaptive layer a coarse, cheap-to-compute
# fingerprint of *which kind* of instance this is, so performance history
# (see `ConstructorPerformanceTracker`) can be kept — and competed on — per
# profile bucket rather than lumped into one global ranking per constructor.

class InstanceSize(str, Enum):
    """Coarse instance-size bucket driving how many constructors compete."""

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"


@dataclass
class InstanceSizeThresholds:
    """Block-count boundaries used to classify an instance's size.

    ``medium_at`` / ``large_at`` are the first block count classified as
    MEDIUM / LARGE respectively; counts below ``medium_at`` are SMALL.
    Tune these per deployment — what counts as "large" is a fleet-specific,
    not universal, judgment.
    """

    medium_at: int = 50
    large_at: int = 300

    def classify(self, num_blocks: int) -> InstanceSize:
        if num_blocks >= self.large_at:
            return InstanceSize.LARGE
        if num_blocks >= self.medium_at:
            return InstanceSize.MEDIUM
        return InstanceSize.SMALL


DEFAULT_SIZE_THRESHOLDS = InstanceSizeThresholds()


@dataclass(frozen=True)
class InstanceProfile:
    """Cheap, descriptive fingerprint of one instance.

    ``urgency_level`` is "tight" when the instance's mean critical ratio
    sits at or below the midpoint of the observed critical-ratio range
    (i.e. the fleet as a whole has little slack), else "loose".
    ``difficulty_level`` is "complex" when mean geometric complexity sits
    at or above its range midpoint, else "simple". These are intentionally
    coarse (two levels each) — enough to separate genuinely different
    competitive landscapes without fragmenting history into buckets too
    small to say anything statistically useful.
    """

    size: InstanceSize
    num_blocks: int
    urgency_level: str
    difficulty_level: str
    mean_critical_ratio: float
    mean_geometric_complexity: float

    def bucket_key(self) -> Tuple[str, str, str]:
        """Key used to segment performance history (see
        `ConstructorPerformanceTracker`)."""
        return (self.size.value, self.urgency_level, self.difficulty_level)


def profile_instance(instance: Any, thresholds: Optional[InstanceSizeThresholds] = None) -> InstanceProfile:
    """Build an `InstanceProfile` for ``instance`` from cached
    `InstanceMetadata` — no new preprocessing, just a summary of primitives
    preprocessing already computed.
    """
    thresholds = thresholds or DEFAULT_SIZE_THRESHOLDS
    metadata = get_instance_metadata(instance)
    n = len(metadata.blocks)
    size = thresholds.classify(n)

    if n == 0:
        return InstanceProfile(
            size=size, num_blocks=0, urgency_level="loose", difficulty_level="simple",
            mean_critical_ratio=0.0, mean_geometric_complexity=0.0,
        )

    mean_cr = sum(b.critical_ratio for b in metadata.blocks) / n
    mean_gc = sum(b.geometric_complexity for b in metadata.blocks) / n

    cr_lo, cr_hi = metadata.feature_ranges.get("critical_ratio", (mean_cr, mean_cr))
    gc_lo, gc_hi = metadata.feature_ranges.get("geometric_complexity", (mean_gc, mean_gc))
    cr_mid = (cr_lo + cr_hi) / 2.0
    gc_mid = (gc_lo + gc_hi) / 2.0

    urgency_level = "tight" if mean_cr <= cr_mid else "loose"
    difficulty_level = "complex" if mean_gc >= gc_mid else "simple"

    return InstanceProfile(
        size=size,
        num_blocks=n,
        urgency_level=urgency_level,
        difficulty_level=difficulty_level,
        mean_critical_ratio=mean_cr,
        mean_geometric_complexity=mean_gc,
    )


# =============================================================================
# Constructor performance tracking
# =============================================================================

@dataclass
class ConstructorPerformanceRecord:
    """Rolling historical performance for one (constructor name, profile
    bucket) pair.

    Two quantities are tracked instead of raw runtime/objective, precisely
    because raw values are not comparable across differently sized or
    differently scaled instances:

        * ``cost_per_block`` — construction time divided by block count, so
          a constructor's cost can be compared meaningfully across
          instances of different sizes.
        * ``relative_quality`` — how much worse (as a fraction) this run's
          objective was than the best objective achieved *in the same
          run's batch of constructors on the same instance*; 0.0 means it
          tied the best. This makes quality comparable across instances of
          different absolute objective scale, which a raw mean objective
          would not be.
    """

    name: str
    bucket: Tuple[str, ...]
    runs: int = 0
    feasible_runs: int = 0
    cost_per_block_sum: float = 0.0
    cost_per_block_count: int = 0
    relative_quality_sum: float = 0.0
    relative_quality_count: int = 0
    consecutive_failures: int = 0
    disabled: bool = False

    @property
    def feasibility_rate(self) -> float:
        return self.feasible_runs / self.runs if self.runs else 0.0

    @property
    def mean_cost_per_block(self) -> Optional[float]:
        return self.cost_per_block_sum / self.cost_per_block_count if self.cost_per_block_count else None

    @property
    def mean_relative_quality(self) -> Optional[float]:
        return self.relative_quality_sum / self.relative_quality_count if self.relative_quality_count else None

    def update(self, feasible: bool, cost_per_block: float, relative_quality: Optional[float]) -> None:
        self.runs += 1
        if feasible:
            self.feasible_runs += 1
            self.consecutive_failures = 0
            self.cost_per_block_sum += cost_per_block
            self.cost_per_block_count += 1
            if relative_quality is not None:
                self.relative_quality_sum += relative_quality
                self.relative_quality_count += 1
        else:
            self.consecutive_failures += 1

    def to_dict(self) -> Dict[str, Any]:
        return {
            "runs": self.runs,
            "feasibility_rate": self.feasibility_rate,
            "mean_cost_per_block": self.mean_cost_per_block,
            "mean_relative_quality": self.mean_relative_quality,
            "disabled": self.disabled,
        }


class ConstructorPerformanceTracker:
    """Owns one :class:`ConstructorPerformanceRecord` per (name, profile
    bucket) pair. Pure bookkeeping and disable policy — it does not weigh
    or combine metrics into a single score; that competitive judgment
    belongs to :class:`AdaptiveConstructorPortfolio`, which is the layer
    that actually knows the current call's trade-off weights and its
    sibling candidates.

    Disabling is bucket-scoped and reversible: a constructor is disabled
    for a given bucket once it accrues
    ``disable_after_consecutive_failures`` consecutive infeasible runs *in
    that bucket*, or once — after at least ``min_runs_before_disable`` runs
    in that bucket — its feasibility rate there drops below
    ``min_feasibility_rate``. A constructor can be fine in one bucket and
    disabled in another (e.g. reliable on small instances, unreliable on
    large ones).
    """

    def __init__(
        self,
        min_runs_before_disable: int = 3,
        min_feasibility_rate: float = 0.5,
        disable_after_consecutive_failures: int = 3,
    ):
        self._records: Dict[Tuple[str, Tuple[str, ...]], ConstructorPerformanceRecord] = {}
        self.min_runs_before_disable = min_runs_before_disable
        self.min_feasibility_rate = min_feasibility_rate
        self.disable_after_consecutive_failures = disable_after_consecutive_failures

    def record(self, name: str, bucket: Tuple[str, ...]) -> ConstructorPerformanceRecord:
        """Return (creating if necessary) the exact-bucket record."""
        key = (name, bucket)
        rec = self._records.get(key)
        if rec is None:
            rec = ConstructorPerformanceRecord(name=name, bucket=bucket)
            self._records[key] = rec
        return rec

    def update(
        self,
        name: str,
        bucket: Tuple[str, ...],
        feasible: bool,
        cost_per_block: float,
        relative_quality: Optional[float],
    ) -> None:
        rec = self.record(name, bucket)
        rec.update(feasible, cost_per_block, relative_quality)
        if rec.consecutive_failures >= self.disable_after_consecutive_failures:
            rec.disabled = True
        elif rec.runs >= self.min_runs_before_disable and rec.feasibility_rate < self.min_feasibility_rate:
            rec.disabled = True

    def is_enabled(self, name: str, bucket: Tuple[str, ...]) -> bool:
        """No exact-bucket history yet is treated as enabled by default —
        disabling is a judgment earned from evidence, never a starting
        assumption."""
        rec = self._records.get((name, bucket))
        return rec is None or not rec.disabled

    def enable(self, name: str, bucket: Tuple[str, ...]) -> None:
        rec = self._records.get((name, bucket))
        if rec is not None:
            rec.disabled = False
            rec.consecutive_failures = 0

    def reset(self) -> None:
        """Drop all accumulated history (e.g. between unrelated instance sets)."""
        self._records.clear()

    def effective_stats(self, name: str, bucket: Tuple[str, ...]) -> Optional[ConstructorPerformanceRecord]:
        """Hierarchical fallback used for scoring: exact-bucket history if
        there is any, else a synthetic record merged from every bucket
        this constructor has run in (better than nothing, worse than a
        real match), else ``None`` for a genuinely unseen constructor.
        """
        rec = self._records.get((name, bucket))
        if rec is not None and rec.runs > 0:
            return rec
        matches = [r for (n, _b), r in self._records.items() if n == name and r.runs > 0]
        if not matches:
            return None
        merged = ConstructorPerformanceRecord(name=name, bucket=())
        for r in matches:
            merged.runs += r.runs
            merged.feasible_runs += r.feasible_runs
            merged.cost_per_block_sum += r.cost_per_block_sum
            merged.cost_per_block_count += r.cost_per_block_count
            merged.relative_quality_sum += r.relative_quality_sum
            merged.relative_quality_count += r.relative_quality_count
        return merged

    def estimated_cost_per_block(self, name: str, bucket: Tuple[str, ...], default: float) -> float:
        stats = self.effective_stats(name, bucket)
        if stats is None or stats.cost_per_block_count == 0:
            return default
        return stats.mean_cost_per_block

    def to_dict(self) -> Dict[str, Dict[str, Any]]:
        return {f"{name}@{bucket}": rec.to_dict() for (name, bucket), rec in self._records.items()}


# =============================================================================
# Structural diversity — the "avoid redundant constructors" mechanism
# =============================================================================
#
# Running full construction just to compare two solutions for similarity
# would spend exactly the overhead this redesign is meant to cut. Instead,
# similarity is approximated from each candidate's block *order* — cheap
# to compute (`PriorityRule.order`, no placement or geometry work) and, in
# a priority-driven greedy framework, the leading segment of that order is
# what dominates the resulting solution's structure. Two constructors that
# agree on which blocks go first tend to converge on similar solutions
# regardless of how their scores were computed.

def _order_signature(order: Sequence[int], prefix_fraction: float, prefix_cap: int) -> frozenset:
    """Leading-segment fingerprint of a block order, used to detect
    near-duplicate constructors before they are ever run."""
    n = len(order)
    if n == 0:
        return frozenset()
    prefix_len = max(1, min(prefix_cap, math.ceil(n * prefix_fraction)))
    return frozenset(order[:prefix_len])


def _overlap_ratio(signature_a: frozenset, signature_b: frozenset) -> float:
    """Fraction of the smaller signature's blocks also present in the
    other — 1.0 means one leading segment is a subset of the other."""
    if not signature_a or not signature_b:
        return 0.0
    smaller = min(len(signature_a), len(signature_b))
    return len(signature_a & signature_b) / smaller


# =============================================================================
# Adaptive constructor portfolio
# =============================================================================

@dataclass
class PortfolioConfig:
    """Configuration for :meth:`AdaptiveConstructorPortfolio.run`.

    There is a single ``candidate_pool`` (all registered constructors, by
    default) rather than separate hand-picked lists per size: constructors
    *compete* for a slot via :meth:`AdaptiveConstructorPortfolio._score`,
    and it is that competition — not a hardcoded roster — that produces
    "EDD and Hybrid win on large instances" as an outcome rather than an
    assumption baked into configuration.

    Size only changes two things:
        * ``large_top_k`` caps how many of the top-scoring candidates are
          even considered once an instance is classified LARGE (``None``
          for small/medium — no such cap).
        * ``large_time_budget`` bounds total predicted *and* actual
          wall-clock construction time on a large instance, so the bulk of
          the time budget is preserved for ALNS.
          ``small_medium_time_budget`` is the equivalent knob for
          small/medium, left ``None`` (no cap) by default since
          diversification is more valuable than speed there.

    ``diversity_threshold`` is the leading-segment overlap ratio (see
    `_overlap_ratio`) at or above which a candidate is treated as
    redundant with one already selected and dropped — this is what keeps
    "multiple constructors" from degenerating into "many near-identical
    constructors."

    ``quality_weight`` / ``cost_weight`` / ``feasibility_weight`` /
    ``exploration_weight`` control the competitive score (see
    `AdaptiveConstructorPortfolio._score`); they need not sum to 1 (they
    are relative weights, not probabilities).
    """

    size_thresholds: Optional[InstanceSizeThresholds] = None
    candidate_pool: Optional[Tuple[str, ...]] = None

    large_top_k: Optional[int] = 2
    large_time_budget: Optional[float] = 5.0
    small_medium_time_budget: Optional[float] = None
    max_pool_small: Optional[int] = None
    max_pool_medium: Optional[int] = None

    diversity_threshold: float = 0.6
    diversity_prefix_fraction: float = 0.25
    diversity_prefix_cap: int = 40

    quality_weight: float = 0.45
    cost_weight: float = 0.25
    feasibility_weight: float = 0.15
    exploration_weight: float = 0.15
    default_cost_estimate: float = 1e-4

    def __post_init__(self) -> None:
        if self.size_thresholds is None:
            self.size_thresholds = DEFAULT_SIZE_THRESHOLDS


DEFAULT_PORTFOLIO_CONFIG = PortfolioConfig()


@dataclass
class PortfolioRunResult:
    """Outcome of one :meth:`AdaptiveConstructorPortfolio.run` call.

    Keeps every constructed solution (keyed by constructor name), not just
    the best one, so a caller such as an ALNS driver can seed a diverse
    initial pool instead of a single starting point, while :meth:`best`
    covers the common single-solution case.
    """

    solutions: Dict[str, Any]
    stats: Dict[str, "ConstructionStats"]
    profile: InstanceProfile
    attempted: Tuple[str, ...]
    skipped_disabled: Tuple[str, ...]
    skipped_redundant: Tuple[str, ...]
    skipped_budget: Tuple[str, ...]

    def best(self, minimize: bool = True) -> Tuple[Optional[str], Optional[Any]]:
        """Return ``(name, solution)`` of the best feasible solution by
        objective, or ``(None, None)`` if nothing feasible was produced.
        """
        feasible = [
            name for name in self.attempted
            if self.stats[name].feasible and self.stats[name].objective is not None
        ]
        if not feasible:
            return None, None
        chooser = min if minimize else max
        name = chooser(feasible, key=lambda n: self.stats[n].objective)
        return name, self.solutions[name]


class AdaptiveConstructorPortfolio:
    """Adaptive driver over :class:`ConstructorRegistry` entries whose goal
    is the quality of the *pool* of solutions handed to ALNS — not the
    single best construction objective and not the largest constructor
    count.

    This is purely an orchestration layer: every constructor it runs is
    still an ordinary, unmodified :class:`Constructor` built and called
    exactly as `Constructor.construct` always has been. For a given
    instance, it:

        1. Builds an :class:`InstanceProfile` (size, urgency, geometric
           difficulty) and scores every enabled candidate in
           ``config.candidate_pool`` against that profile's history —
           blending relative construction quality, cost per block,
           feasibility reliability, and an exploration bonus for
           under-tried constructors (see :meth:`_score`).
        2. For LARGE instances, keeps only the top ``large_top_k``
           scorers as candidates at all — the "historically strongest
           subset" the redesign asks for.
        3. Walks the ranked candidates, instantiating each just long
           enough to compute its block order, and skips any whose leading
           order segment is too similar to one already selected
           (:func:`_order_signature` / :func:`_overlap_ratio`) — the
           redundancy guard.
        4. Greedily fills the pool under the size's time budget, using
           historical (or default) cost-per-block estimates to decide
           *before* running whether a candidate fits, then actually
           constructs the survivors, double-checking the real elapsed
           time as it goes.
        5. Feeds every run's stats back into the shared
           :class:`ConstructorPerformanceTracker`, converting raw
           objective/time into the cross-instance-comparable
           relative-quality and cost-per-block metrics described there.
    """

    def __init__(
        self,
        config: Optional[PortfolioConfig] = None,
        tracker: Optional[ConstructorPerformanceTracker] = None,
    ):
        self.config = config or PortfolioConfig()
        self.tracker = tracker or ConstructorPerformanceTracker()

    # -- public API --------------------------------------------------------
    def run(self, instance: Any, generator: Any, seed: Optional[int] = None) -> PortfolioRunResult:
        """Construct a pool of solutions for ``instance``, sized and
        composed adaptively. ``generator`` is the candidate generator
        wired into every constructor built this call.
        """
        profile = profile_instance(instance, self.config.size_thresholds)
        bucket = profile.bucket_key()
        pool, top_k_cap, time_budget, max_pool = self._pool_for(profile.size)

        registered = set(ConstructorRegistry.names())
        candidates = [name for name in pool if name in registered]
        enabled = [name for name in candidates if self.tracker.is_enabled(name, bucket)]
        skipped_disabled = tuple(name for name in candidates if name not in enabled)

        ranked = self._rank(enabled, bucket)
        if top_k_cap is not None:
            ranked = ranked[:top_k_cap]

        selected, constructors_by_name, skipped_redundant, skipped_budget_predicted = self._select(
            instance, generator, seed, ranked, bucket, time_budget, max_pool, profile.num_blocks
        )
        solutions, stats, attempted, skipped_budget_actual = self._execute(
            instance, selected, constructors_by_name, time_budget
        )
        self._update_tracker(attempted, stats, bucket, profile.num_blocks)

        return PortfolioRunResult(
            solutions=solutions,
            stats=stats,
            profile=profile,
            attempted=tuple(attempted),
            skipped_disabled=skipped_disabled,
            skipped_redundant=tuple(skipped_redundant),
            skipped_budget=tuple(skipped_budget_predicted) + tuple(skipped_budget_actual),
        )

    # -- pool selection by instance size ------------------------------------
    def _pool_for(
        self, size: InstanceSize
    ) -> Tuple[Tuple[str, ...], Optional[int], Optional[float], Optional[int]]:
        universe = self.config.candidate_pool or tuple(ConstructorRegistry.names())
        if size is InstanceSize.LARGE:
            return universe, self.config.large_top_k, self.config.large_time_budget, self.config.large_top_k
        if size is InstanceSize.MEDIUM:
            return universe, None, self.config.small_medium_time_budget, self.config.max_pool_medium
        return universe, None, self.config.small_medium_time_budget, self.config.max_pool_small

    # -- competitive scoring -------------------------------------------------
    def _rank(self, names: List[str], bucket: Tuple[str, ...]) -> List[str]:
        cost_estimates = [
            self.tracker.estimated_cost_per_block(name, bucket, self.config.default_cost_estimate)
            for name in names
        ]
        cost_range = (min(cost_estimates), max(cost_estimates)) if cost_estimates else (0.0, 0.0)
        return sorted(names, key=lambda name: self._score(name, bucket, cost_range), reverse=True)

    def _score(self, name: str, bucket: Tuple[str, ...], cost_range: Tuple[float, float]) -> float:
        """Higher is better. Blends four axes so no single one (in
        particular, raw construction objective) dominates what gets
        handed to ALNS:

            * quality  — inverse of historical relative-quality gap to the
              best peer in its runs (1.0 for an unseen constructor: an
              optimistic prior that gives it a chance to prove itself).
            * cost     — inverse of cost-per-block, normalized against the
              other candidates competing in this call.
            * feasibility — historical feasibility rate.
            * exploration — a UCB-style bonus that shrinks as evidence
              accumulates (``exploration_weight / sqrt(1 + runs)``), so
              under-tried constructors are not permanently starved by an
              early bad estimate.
        """
        stats = self.tracker.effective_stats(name, bucket)
        if stats is None or stats.runs == 0:
            quality = 1.0
            feasibility = 1.0
            cost = 1.0
            runs = 0
        else:
            relative_quality = stats.mean_relative_quality
            quality = 1.0 / (1.0 + relative_quality) if relative_quality is not None else 0.75
            feasibility = stats.feasibility_rate
            cost_per_block = stats.mean_cost_per_block
            if cost_per_block is None:
                cost = 1.0
            else:
                lo, hi = cost_range
                cost = 1.0 - _normalize(cost_per_block, (lo, hi)) if hi > lo else 1.0
            runs = stats.runs

        exploration = self.config.exploration_weight / math.sqrt(1.0 + runs)
        return (
            self.config.quality_weight * quality
            + self.config.cost_weight * cost
            + self.config.feasibility_weight * feasibility
            + exploration
        )

    # -- redundancy- and budget-aware selection ------------------------------
    def _select(
        self,
        instance: Any,
        generator: Any,
        seed: Optional[int],
        ranked: List[str],
        bucket: Tuple[str, ...],
        time_budget: Optional[float],
        max_pool: Optional[int],
        num_blocks: int,
    ) -> Tuple[List[str], Dict[str, "Constructor"], List[str], List[str]]:
        selected: List[str] = []
        signatures: List[frozenset] = []
        constructors_by_name: Dict[str, "Constructor"] = {}
        skipped_redundant: List[str] = []
        skipped_budget: List[str] = []
        predicted_cost = 0.0

        for name in ranked:
            if max_pool is not None and len(selected) >= max_pool:
                break

            constructor = ConstructorRegistry.create(name, generator, seed=seed)
            order = constructor.priority.order(instance)
            signature = _order_signature(
                order, self.config.diversity_prefix_fraction, self.config.diversity_prefix_cap
            )
            if signatures and max(_overlap_ratio(signature, s) for s in signatures) >= self.config.diversity_threshold:
                skipped_redundant.append(name)
                continue

            estimated_cost = self.tracker.estimated_cost_per_block(
                name, bucket, self.config.default_cost_estimate
            ) * max(1, num_blocks)
            if time_budget is not None and selected and predicted_cost + estimated_cost > time_budget:
                skipped_budget.append(name)
                continue

            constructors_by_name[name] = constructor
            selected.append(name)
            signatures.append(signature)
            predicted_cost += estimated_cost

        return selected, constructors_by_name, skipped_redundant, skipped_budget

    # -- actual construction --------------------------------------------------
    def _execute(
        self,
        instance: Any,
        selected: List[str],
        constructors_by_name: Dict[str, "Constructor"],
        time_budget: Optional[float],
    ) -> Tuple[Dict[str, Any], Dict[str, "ConstructionStats"], List[str], List[str]]:
        solutions: Dict[str, Any] = {}
        stats: Dict[str, ConstructionStats] = {}
        attempted: List[str] = []
        skipped_budget: List[str] = []
        elapsed = 0.0

        for name in selected:
            if time_budget is not None and attempted and elapsed >= time_budget:
                skipped_budget.append(name)
                continue

            constructor = constructors_by_name[name]
            solution = constructor.construct(instance)
            run_stats = constructor.last_stats

            solutions[name] = solution
            stats[name] = run_stats
            attempted.append(name)
            elapsed += run_stats.construction_time

        return solutions, stats, attempted, skipped_budget

    # -- feeding results back into history --------------------------------
    def _update_tracker(
        self,
        attempted: List[str],
        stats: Dict[str, "ConstructionStats"],
        bucket: Tuple[str, ...],
        num_blocks: int,
    ) -> None:
        """Convert this batch's raw stats into the cross-instance-
        comparable metrics `ConstructorPerformanceTracker` expects, using
        the best feasible objective *in this same batch* as the reference
        point for relative quality.
        """
        feasible_objectives = [
            stats[name].objective for name in attempted
            if stats[name].feasible and stats[name].objective is not None
        ]
        best_objective = min(feasible_objectives) if feasible_objectives else None

        for name in attempted:
            run_stats = stats[name]
            cost_per_block = run_stats.construction_time / max(1, num_blocks)
            relative_quality = None
            if run_stats.feasible and run_stats.objective is not None and best_objective is not None:
                relative_quality = (run_stats.objective - best_objective) / (abs(best_objective) + 1e-9)
            self.tracker.update(
                name, bucket,
                feasible=run_stats.feasible,
                cost_per_block=cost_per_block,
                relative_quality=relative_quality,
            )