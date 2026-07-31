from __future__ import annotations

import bisect
import json
import random
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from .constructors import *  
except ImportError:
    from .constructors import *  
try:
    from .candidate_generator import CandidateGenerator
except ImportError:
    from .candidate_generator import CandidateGenerator


# Purely-documentary type aliases: the concrete classes live outside this
# module. Treated as opaque here — see the module docstring above.
# PreprocessedInstance = Any
# Solution = Any


# =============================================================================
# Solution introspection helpers (defensive: solutions may not expose every
# piece of information, so every accessor here degrades gracefully to an
# empty / None result instead of raising).
# =============================================================================

def _get_assignments(solution: Solution) -> Dict[Any, Any]:
    return dict(getattr(solution, "assignments", None) or {})


def _iter_placements(solution: Solution) -> List[Any]:
    """Best-effort extraction of every placement record held by a solution."""
    state = getattr(solution, "state", None)
    if state is None:
        return []
    occupancy = getattr(state, "bay_occupancy", None)
    if not occupancy:
        return []
    out: List[Any] = []
    buckets = occupancy.values() if hasattr(occupancy, "values") else occupancy
    for bucket in buckets:
        out.extend(bucket)
    return out


def _placement_by_block(solution: Solution) -> Dict[Any, Any]:
    index: Dict[Any, Any] = {}
    for placement in _iter_placements(solution):
        block_id = getattr(placement, "block_id", None)
        if block_id is not None:
            index[block_id] = placement
    return index


def _get_workload(solution: Solution) -> List[float]:
    state = getattr(solution, "state", None)
    return list(getattr(state, "workload", None) or []) if state is not None else []


def _get_congestion(solution: Solution) -> List[float]:
    state = getattr(solution, "state", None)
    return list(getattr(state, "congestion", None) or []) if state is not None else []


def _get_objective_components(solution: Solution) -> Optional[Sequence[float]]:
    for attr in ("objective_components", "objective_breakdown", "objective_decomposition"):
        candidate = getattr(solution, attr, None)
        if candidate is None:
            continue
        try:
            value = candidate() if callable(candidate) else candidate
        except Exception:
            continue
        if value:
            if isinstance(value, dict):
                return [float(v) for v in value.values()]
            return [float(v) for v in value]
    return None


def _get_objective(solution: Solution) -> float:
    return float(solution.objective())


# =============================================================================
# Instance introspection helpers
#
# Best-effort, defensive like the solution accessors above: `instance` is
# treated as opaque everywhere else in this module, so these never assume a
# particular schema and degrade to `None` (meaning "no size hint available",
# i.e. don't scale) rather than raising.
# =============================================================================

def _estimate_instance_size(instance: "PreprocessedInstance") -> Optional[int]:
    """A rough "how big is this instance" scalar, used only to restrict the
    initial population size. Tries a handful of common attribute names
    before giving up."""
    for attr in ("num_blocks", "n_blocks", "block_count", "size"):
        value = getattr(instance, attr, None)
        if isinstance(value, int) and value > 0:
            return value
    blocks = getattr(instance, "blocks", None)
    if blocks is not None:
        try:
            return len(blocks)
        except TypeError:
            pass
    try:
        return len(instance)  # type: ignore[arg-type]
    except TypeError:
        return None


# =============================================================================
# Diversity metric — component-level distances
#
# Each function below computes ONE independent, [0, 1]-normalized (or None,
# meaning "not applicable / not available") distance signal between two
# solutions' already-extracted features. None of them assumes anything
# about the shape or meaning of the objective function beyond "a sequence of
# numbers that can be compared component-wise" (see `_normalized_l1`), so new
# objective decompositions need no changes here.
# =============================================================================

def _fraction_different(a: Dict[Any, Any], b: Dict[Any, Any]) -> Optional[float]:
    keys = set(a) | set(b)
    if not keys:
        return None
    return sum(1 for k in keys if a.get(k) != b.get(k)) / len(keys)


def _normalized_l1(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    if not a or not b:
        return None
    n = min(len(a), len(b))
    if n == 0:
        return None
    numer = sum(abs(a[i] - b[i]) for i in range(n))
    denom = sum(abs(a[i]) + abs(b[i]) for i in range(n))
    if denom <= 1e-12:
        return 0.0
    return min(1.0, numer / denom)


def _normalized_placement_distance(pa: Dict[Any, Any], pb: Dict[Any, Any]) -> Optional[float]:
    """Average, saturated coordinate distance between shared placements."""
    shared = set(pa) & set(pb)
    if not shared:
        return None
    scale = 1.0
    xs = [getattr(p, "x", 0.0) for p in list(pa.values()) + list(pb.values())]
    ys = [getattr(p, "y", 0.0) for p in list(pa.values()) + list(pb.values())]
    if xs and ys:
        scale = max(1.0, (max(xs) - min(xs)) + (max(ys) - min(ys)))
    total = 0.0
    for block_id in shared:
        p, q = pa[block_id], pb[block_id]
        dx = getattr(p, "x", 0.0) - getattr(q, "x", 0.0)
        dy = getattr(p, "y", 0.0) - getattr(q, "y", 0.0)
        dist = (dx * dx + dy * dy) ** 0.5
        total += min(1.0, dist / scale)
    return total / len(shared)


def _normalized_orientation_distance(pa: Dict[Any, Any], pb: Dict[Any, Any]) -> Optional[float]:
    shared = set(pa) & set(pb)
    if not shared:
        return None
    diff = sum(1 for k in shared if getattr(pa[k], "orient_idx", None) != getattr(pb[k], "orient_idx", None))
    return diff / len(shared)


def _normalized_time_distance(pa: Dict[Any, Any], pb: Dict[Any, Any]) -> Optional[float]:
    shared = set(pa) & set(pb)
    if not shared:
        return None
    horizon = 1.0
    entries = [getattr(p, "entry_time", 0.0) for p in list(pa.values()) + list(pb.values())]
    exits = [getattr(p, "exit_time", 0.0) for p in list(pa.values()) + list(pb.values())]
    times = entries + exits
    if times:
        horizon = max(1.0, max(times) - min(times))
    total = 0.0
    for block_id in shared:
        p, q = pa[block_id], pb[block_id]
        d_entry = abs(getattr(p, "entry_time", 0.0) - getattr(q, "entry_time", 0.0))
        d_exit = abs(getattr(p, "exit_time", 0.0) - getattr(q, "exit_time", 0.0))
        total += min(1.0, (d_entry + d_exit) / (2 * horizon))
    return total / len(shared)


def _objective_shape_distance(a: Optional[Sequence[float]], b: Optional[Sequence[float]]) -> Optional[float]:
    if not a or not b:
        return None
    return _normalized_l1(a, b)


@dataclass
class DiversityWeights:
    """Relative weight of each built-in diversity component. Renormalized
    over the components that are actually available for a given pair of
    solutions (see `DiversityMetric.distance_features`)."""

    assignment: float = 0.30
    placement: float = 0.20
    orientation: float = 0.10
    timing: float = 0.15
    workload: float = 0.10
    congestion: float = 0.10
    objective_shape: float = 0.05


@dataclass
class SolutionFeatures:
    """Cheap, reusable signals extracted once per solution.

    `ElitePool` computes this once per solution (at insertion time) and
    reuses it across every subsequent pairwise comparison, instead of
    re-deriving assignments/placements/workload/congestion from scratch on
    every `distance()` call — the dominant cost when computing diversity
    against every other member of a pool.
    """

    assignments: Dict[Any, Any]
    placements: Dict[Any, Any]
    workload: List[float]
    congestion: List[float]
    objective_components: Optional[Sequence[float]]


DiversityComponentFn = Callable[[SolutionFeatures, SolutionFeatures], Optional[float]]


class DiversityMetric:
    """Computes a composite, [0, 1]-normalized distance between two solutions.

    The metric is a weighted average of independent components, each a
    plain `(weight, fn(features_a, features_b) -> Optional[float] | None)`
    pair. Components that return ``None`` (signal not applicable to this
    pair) are dropped and the remaining weights renormalized — so adding a
    new component never requires touching `distance`/`distance_features`,
    and a component being unavailable for some solutions never skews the
    metric silently.
    """

    def __init__(self, weights: Optional[DiversityWeights] = None):
        self.weights = weights or DiversityWeights()
        self._components: List[Tuple[float, DiversityComponentFn]] = list(self._default_components())

    def _default_components(self) -> List[Tuple[float, DiversityComponentFn]]:
        w = self.weights
        return [
            (w.assignment, lambda fa, fb: _fraction_different(fa.assignments, fb.assignments)),
            (w.placement, lambda fa, fb: _normalized_placement_distance(fa.placements, fb.placements)),
            (w.orientation, lambda fa, fb: _normalized_orientation_distance(fa.placements, fb.placements)),
            (w.timing, lambda fa, fb: _normalized_time_distance(fa.placements, fb.placements)),
            (w.workload, lambda fa, fb: _normalized_l1(fa.workload, fb.workload)),
            (w.congestion, lambda fa, fb: _normalized_l1(fa.congestion, fb.congestion)),
            (w.objective_shape, lambda fa, fb: _objective_shape_distance(fa.objective_components, fb.objective_components)),
        ]

    def add_component(self, weight: float, fn: DiversityComponentFn) -> None:
        """Register an additional diversity component.

        ``fn`` receives the two solutions' cached `SolutionFeatures` bundles
        (not the raw solutions), so it stays cheap even under repeated
        pairwise comparisons, and returns ``None`` when the signal doesn't
        apply to this pair. This is the extension point for future,
        objective-specific diversity signals without modifying this class.
        """
        self._components.append((weight, fn))

    def features(self, solution: Solution) -> SolutionFeatures:
        """Extract the cheap, reusable signal bundle for one solution.

        Callers comparing one solution against many others (as `ElitePool`
        does) should call this once and reuse the bundle via
        `distance_features` instead of calling `distance(a, b)` repeatedly.
        """
        return SolutionFeatures(
            assignments=_get_assignments(solution),
            placements=_placement_by_block(solution),
            workload=_get_workload(solution),
            congestion=_get_congestion(solution),
            objective_components=_get_objective_components(solution),
        )

    def distance_features(self, fa: SolutionFeatures, fb: SolutionFeatures) -> float:
        """Composite distance from two already-extracted feature bundles."""
        present = [(w, v) for w, v in ((w, fn(fa, fb)) for w, fn in self._components) if v is not None]
        if not present:
            return 1.0
        total_weight = sum(w for w, _ in present)
        if total_weight <= 1e-12:
            return sum(v for _, v in present) / len(present)
        return sum(w * v for w, v in present) / total_weight

    def distance(self, a: Solution, b: Solution) -> float:
        """Backward-compatible entry point: extracts features fresh for both
        solutions. Prefer `distance_features` with cached bundles when
        comparing against many solutions (see `ElitePool`)."""
        return self.distance_features(self.features(a), self.features(b))


# =============================================================================
# Elite pool internals
# =============================================================================

class ReplacementPolicy(str, Enum):
    """Strategy used to make room in a full elite pool."""

    DOMINATED = "dominated"
    NEAREST_WORSE = "nearest_worse"
    DIVERSITY_AWARE = "diversity_aware"


class SampleBias(str, Enum):
    """Bias applied when drawing a random sample from the pool."""

    UNIFORM = "uniform"
    QUALITY = "quality"


@dataclass
class EliteEntry:
    """Metadata tracked for a single member of the elite pool."""

    solution: Solution
    objective: float
    insertion_index: int
    constructor: Optional[str] = None
    iteration: Optional[int] = None
    age: int = 0
    last_improvement: int = 0
    diversity_score: float = 0.0
    features: Optional[SolutionFeatures] = None

    def __lt__(self, other: "EliteEntry") -> bool:
        return self.objective < other.objective


@dataclass
class PoolStatistics:
    """Running counters describing elite-pool activity."""

    insertions: int = 0
    duplicate_rejections: int = 0
    dominance_replacements: int = 0
    diversity_replacements: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "insertions": self.insertions,
            "duplicate_rejections": self.duplicate_rejections,
            "dominance_replacements": self.dominance_replacements,
            "diversity_replacements": self.diversity_replacements,
        }


class ElitePool:
    """A capacity-bounded, diversity-preserving pool of elite solutions.

    Solutions are kept sorted by cached objective value (ascending — lower is
    better) using binary insertion, so a full re-sort is never required on
    update. Similarity is judged by :class:`DiversityMetric`; near-duplicates
    are resolved by keeping whichever solution has the better objective
    rather than blindly rejecting the newcomer.

    This class has no dependency on `ConstructionManager` or on how
    solutions are produced — it operates purely on `Solution` objects and
    is intended to be reused as-is by future search drivers (e.g. an ALNS
    loop) that maintain their own elite set.
    """

    def __init__(
        self,
        capacity: int = 20,
        distance_threshold: float = 0.05,
        seed: Optional[int] = None,
        replacement_policy: ReplacementPolicy = ReplacementPolicy.DIVERSITY_AWARE,
        diversity_metric: Optional[DiversityMetric] = None,
    ):
        self.capacity = capacity
        self.distance_threshold = distance_threshold
        self.replacement_policy = replacement_policy
        self.diversity_metric = diversity_metric or DiversityMetric()
        self.rng = random.Random(seed)

        self._entries: List[EliteEntry] = []
        self._next_index = 0
        self._iteration = 0
        self.stats = PoolStatistics()

    # -- basic container protocol -----------------------------------------
    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(entry.solution for entry in self._entries)

    @property
    def solutions(self) -> List[Solution]:
        """Backward-compatible view: solutions ordered best-to-worst."""
        return [entry.solution for entry in self._entries]

    # -- public API (preserved) ---------------------------------------------
    def insert(
        self,
        solution: Solution,
        constructor: Optional[str] = None,
        iteration: Optional[int] = None,
        objective: Optional[float] = None,
    ) -> bool:
        """Attempt to add ``solution`` to the pool.

        ``objective``, if the caller already computed it, is reused instead
        of calling ``solution.objective()`` a second time — callers such as
        `ConstructionManager` that need the objective for their own stats
        should pass it in here rather than let it be recomputed.

        Returns ``True`` if the solution was added (possibly replacing an
        existing member), ``False`` if it was rejected.
        """
        if not getattr(solution, "feasible", True):
            return False

        self._iteration += 1
        objective = objective if objective is not None else _get_objective(solution)
        features = self.diversity_metric.features(solution)
        nearest_entry, nearest_distance = self._nearest_entry(features)

        if nearest_entry is not None and nearest_distance < self.distance_threshold:
            if objective < nearest_entry.objective:
                self._replace_entry(nearest_entry, solution, objective, constructor, iteration, features)
                self.stats.dominance_replacements += 1
                return True
            self.stats.duplicate_rejections += 1
            return False

        if len(self._entries) < self.capacity:
            self._insert_new(solution, objective, constructor, iteration, features)
            return True

        return self._apply_replacement_policy(
            solution, objective, constructor, iteration, features, nearest_entry, nearest_distance
        )

    def replace(
        self,
        solution: Solution,
        constructor: Optional[str] = None,
        iteration: Optional[int] = None,
    ) -> bool:
        """Alias retained for backward compatibility with :meth:`insert`."""
        return self.insert(solution, constructor=constructor, iteration=iteration)

    def best(self) -> Optional[Solution]:
        return self._entries[0].solution if self._entries else None

    def worst(self) -> Optional[Solution]:
        return self._entries[-1].solution if self._entries else None

    def random(self) -> Optional[Solution]:
        if not self._entries:
            return None
        return self.rng.choice(self._entries).solution

    # -- additional elite operations -----------------------------------------
    def contains(self, solution: Solution) -> bool:
        return any(entry.solution is solution for entry in self._entries)

    def clear(self) -> None:
        self._entries.clear()
        self._next_index = 0
        self._iteration = 0

    def sample(self, n: int = 1, bias: SampleBias = SampleBias.UNIFORM) -> List[Solution]:
        """Draw ``n`` solutions, either uniformly or quality-biased."""
        if not self._entries:
            return []
        n = min(n, len(self._entries))
        if bias == SampleBias.UNIFORM:
            return [e.solution for e in self.rng.sample(self._entries, n)]
        weights = self._quality_weights()
        chosen = self._weighted_sample_without_replacement(self._entries, weights, n)
        return [e.solution for e in chosen]

    def sample_diverse(self, n: int = 1) -> List[Solution]:
        """Greedily draw ``n`` solutions that are mutually diverse."""
        if not self._entries:
            return []
        remaining = list(self._entries)
        chosen: List[EliteEntry] = [remaining.pop(self.rng.randrange(len(remaining)))]
        while remaining and len(chosen) < n:
            best_entry, best_dist = None, -1.0
            for entry in remaining:
                min_dist = min(
                    self.diversity_metric.distance_features(entry.features, c.features) for c in chosen
                )
                if min_dist > best_dist:
                    best_entry, best_dist = entry, min_dist
            remaining.remove(best_entry)
            chosen.append(best_entry)
        return [e.solution for e in chosen]

    def nearest(self, solution: Solution) -> Optional[Solution]:
        entry, _ = self._nearest_entry(self.diversity_metric.features(solution))
        return entry.solution if entry else None

    def diversity_summary(self) -> Dict[str, Optional[float]]:
        """Cheap summary of current pool diversity, for instrumentation.

        Reads the ``diversity_score`` already cached on each entry (kept
        current by `_refresh_diversity_scores` on every insert/replace) —
        no recomputation, so safe to call from a reporting/stats path.
        """
        if not self._entries:
            return {"average": None, "minimum": None, "maximum": None}
        scores = [e.diversity_score for e in self._entries]
        return {
            "average": sum(scores) / len(scores),
            "minimum": min(scores),
            "maximum": max(scores),
        }

    def most_diverse(self) -> Optional[Solution]:
        """The pool member whose average distance to the rest is greatest."""
        if not self._entries:
            return None
        best_entry, best_score = None, -1.0
        for entry in self._entries:
            score = self._diversity_contribution(entry)
            if score > best_score:
                best_entry, best_score = entry, score
        return best_entry.solution if best_entry else None

    def best_k(self, k: int) -> List[Solution]:
        return [entry.solution for entry in self._entries[: max(0, k)]]

    def remove(self, solution: Solution) -> bool:
        for i, entry in enumerate(self._entries):
            if entry.solution is solution:
                del self._entries[i]
                return True
        return False

    # -- metadata accessors ---------------------------------------------------
    def entry_for(self, solution: Solution) -> Optional[EliteEntry]:
        for entry in self._entries:
            if entry.solution is solution:
                return entry
        return None

    def nearest_distance(self, solution: Solution) -> float:
        _, dist = self._nearest_entry(self.diversity_metric.features(solution))
        return dist

    # -- validation -----------------------------------------------------------
    def validate(self) -> List[str]:
        """Return a list of human-readable problems found (empty = valid).

        Checks, in increasing cost:
          * capacity — the pool never exceeds ``self.capacity``.
          * ordering — entries are sorted ascending by cached objective.
          * duplicates — no two entries reference the same solution object.
          * cached objectives — each entry's cached ``objective`` still
            matches ``solution.objective()``.
          * diversity metadata — each entry's cached ``diversity_score``
            still matches a fresh `_diversity_contribution` recomputation.

        This is a diagnostic/test helper, not something to call on a hot
        path: the last two checks are O(n) and O(n^2) respectively (the
        diversity check is O(n^2) pairwise comparisons, though each
        comparison is cheap thanks to cached `SolutionFeatures`).
        """
        problems: List[str] = []

        if len(self._entries) > self.capacity:
            problems.append(f"pool exceeds capacity: {len(self._entries)} > {self.capacity}")

        seen_ids = set()
        for entry in self._entries:
            oid = id(entry.solution)
            if oid in seen_ids:
                problems.append("duplicate solution identity found in pool")
            seen_ids.add(oid)

        for prev, nxt in zip(self._entries, self._entries[1:]):
            if prev.objective > nxt.objective + 1e-9:
                problems.append(
                    f"ordering violated: objective {prev.objective} appears before {nxt.objective}"
                )

        for entry in self._entries:
            actual = _get_objective(entry.solution)
            if abs(actual - entry.objective) > 1e-6:
                problems.append(
                    f"stale cached objective (cached={entry.objective}, actual={actual})"
                )

        for entry in self._entries:
            if entry.features is None:
                problems.append("entry missing cached SolutionFeatures")
                continue
            expected = self._diversity_contribution(entry)
            if abs(expected - entry.diversity_score) > 1e-6:
                problems.append(
                    f"stale cached diversity_score (cached={entry.diversity_score}, actual={expected})"
                )

        return problems

    def is_valid(self) -> bool:
        return not self.validate()

    # -- internal mechanics -----------------------------------------------
    def _insert_new(
        self,
        solution: Solution,
        objective: float,
        constructor: Optional[str],
        iteration: Optional[int],
        features: SolutionFeatures,
    ) -> None:
        entry = EliteEntry(
            solution=solution,
            objective=objective,
            insertion_index=self._next_index,
            constructor=constructor,
            iteration=iteration if iteration is not None else self._iteration,
            last_improvement=self._iteration,
            features=features,
        )
        self._next_index += 1
        bisect.insort(self._entries, entry)
        self.stats.insertions += 1
        self._refresh_diversity_scores()

    def _replace_entry(
        self,
        old_entry: EliteEntry,
        solution: Solution,
        objective: float,
        constructor: Optional[str],
        iteration: Optional[int],
        features: SolutionFeatures,
    ) -> None:
        self._entries.remove(old_entry)
        self._insert_new(solution, objective, constructor, iteration, features)

    def _apply_replacement_policy(
        self,
        solution: Solution,
        objective: float,
        constructor: Optional[str],
        iteration: Optional[int],
        features: SolutionFeatures,
        nearest_entry: Optional[EliteEntry],
        nearest_distance: float,
    ) -> bool:
        """``nearest_entry``/``nearest_distance`` are the values already
        computed by :meth:`insert` for the near-duplicate check — reused
        here instead of re-scanning the pool a second time (this used to be
        a duplicated O(n) pass for ``NEAREST_WORSE``)."""
        if not self._entries:
            self._insert_new(solution, objective, constructor, iteration, features)
            return True

        if self.replacement_policy is ReplacementPolicy.DOMINATED:
            worst_entry = self._entries[-1]
            if objective < worst_entry.objective:
                self._entries.pop()
                self._insert_new(solution, objective, constructor, iteration, features)
                self.stats.dominance_replacements += 1
                return True
            return False

        if self.replacement_policy is ReplacementPolicy.NEAREST_WORSE:
            if nearest_entry is not None and objective < nearest_entry.objective:
                self._entries.remove(nearest_entry)
                self._insert_new(solution, objective, constructor, iteration, features)
                self.stats.dominance_replacements += 1
                return True
            return False

        # DIVERSITY_AWARE (default): among entries at least as bad as the
        # newcomer, drop whichever contributes the least diversity. Ties
        # resolve to the first such entry in pool order (deterministic,
        # since `self._entries` is itself deterministically ordered).
        candidates = [e for e in self._entries if e.objective >= objective]
        if not candidates:
            return False
        weakest = min(candidates, key=self._diversity_contribution)
        self._entries.remove(weakest)
        self._insert_new(solution, objective, constructor, iteration, features)
        self.stats.diversity_replacements += 1
        return True

    def _nearest_entry(self, features: SolutionFeatures) -> Tuple[Optional[EliteEntry], float]:
        best_entry, best_dist = None, float("inf")
        for entry in self._entries:
            dist = self.diversity_metric.distance_features(features, entry.features)
            if dist < best_dist:
                best_entry, best_dist = entry, dist
        return best_entry, best_dist

    def _diversity_contribution(self, entry: EliteEntry) -> float:
        others = [e for e in self._entries if e is not entry]
        if not others:
            return 1.0
        total = sum(self.diversity_metric.distance_features(entry.features, o.features) for o in others)
        return total / len(others)

    def _refresh_diversity_scores(self) -> None:
        # Inherently O(n^2) pairwise (a member's "diversity contribution" is
        # defined relative to every other member) — but each pairwise call
        # is now O(1)-ish thanks to cached `SolutionFeatures` instead of
        # re-deriving assignments/placements per call, so the constant
        # factor here is what actually shrank, not the asymptotic shape.
        for entry in self._entries:
            entry.diversity_score = self._diversity_contribution(entry)

    def _quality_weights(self) -> List[float]:
        if not self._entries:
            return []
        objectives = [e.objective for e in self._entries]
        worst = max(objectives)
        best = min(objectives)
        span = worst - best
        if span <= 1e-12:
            return [1.0] * len(self._entries)
        return [1.0 + (worst - o) / span for o in objectives]

    def _weighted_sample_without_replacement(
        self, entries: List[EliteEntry], weights: List[float], n: int
    ) -> List[EliteEntry]:
        pool = list(zip(entries, weights))
        chosen: List[EliteEntry] = []
        for _ in range(min(n, len(pool))):
            total = sum(w for _, w in pool)
            r = self.rng.uniform(0, total) if total > 0 else 0.0
            upto = 0.0
            for i, (entry, w) in enumerate(pool):
                upto += w
                if upto >= r:
                    chosen.append(entry)
                    pool.pop(i)
                    break
        return chosen


# =============================================================================
# Construction manager
#
# Responsibility: orchestration only. This class decides *which registered
# constructor to try next* (based on running feasibility/quality/diversity
# stats) and *when to stop* (attempt budget / target elite size). It holds
# no packing, priority, or geometric logic — that belongs to the
# constructors it invokes, and to the `CandidateGenerator` they use.
# =============================================================================

@dataclass
class ConstructorStats:
    """Running performance statistics for a single constructor."""

    name: str
    attempts: int = 0
    successes: int = 0
    failures: int = 0
    total_objective: float = 0.0
    total_runtime: float = 0.0
    total_diversity: float = 0.0
    consecutive_failures: int = 0
    failure_reasons: Dict[str, int] = field(default_factory=dict)

    @property
    def feasibility_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0

    @property
    def average_objective(self) -> float:
        return self.total_objective / self.successes if self.successes else float("inf")

    @property
    def average_runtime(self) -> float:
        return self.total_runtime / self.attempts if self.attempts else 0.0

    @property
    def average_diversity_contribution(self) -> float:
        return self.total_diversity / self.successes if self.successes else 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "attempts": self.attempts,
            "successes": self.successes,
            "failures": self.failures,
            "failure_reasons": dict(self.failure_reasons),
            "feasibility_rate": self.feasibility_rate,
            "average_objective": self.average_objective,
            "average_runtime": self.average_runtime,
            "average_diversity_contribution": self.average_diversity_contribution,
        }


@dataclass
class RestartEvent:
    """One 'shake up the search' event triggered by quality stagnation.

    ``best_objective_after`` is filled in retroactively — once the *next*
    restart fires, or once construction ends — so effectiveness can be
    judged by whether the best objective actually moved between restarts,
    not just whether attempts kept happening.
    """

    at_attempt: int
    at_seconds: float
    stagnant_attempts: int
    best_objective_before: Optional[float]
    best_objective_after: Optional[float] = None

    @property
    def improved(self) -> Optional[bool]:
        if self.best_objective_before is None or self.best_objective_after is None:
            return None
        return self.best_objective_after < self.best_objective_before - 1e-12

    def to_dict(self) -> Dict[str, Any]:
        return {
            "at_attempt": self.at_attempt,
            "at_seconds": self.at_seconds,
            "stagnant_attempts": self.stagnant_attempts,
            "best_objective_before": self.best_objective_before,
            "best_objective_after": self.best_objective_after,
            "improved": self.improved,
        }


@dataclass
class PopulationGenerationStats:
    """Detailed statistics for one call to ``generate_initial_population``.

    Meant to support profiling-driven tuning (of ``ConstructionManager``'s
    own knobs, and of upstream time-budget/instance-size decisions) rather
    than intuition — every adaptive decision the manager makes during the
    run (stopping early, restarting, shrinking the elite target) leaves a
    record here.
    """

    attempts: int = 0
    successes: int = 0
    duplicate_rejections: int = 0
    dominance_replacements: int = 0
    diversity_replacements: int = 0
    elapsed_seconds: float = 0.0

    # -- time budgeting -----------------------------------------------------
    time_budget_seconds: Optional[float] = None
    time_budget_exceeded: bool = False
    feasibility_grace_seconds: Optional[float] = None
    feasibility_grace_used: bool = False
    stop_reason: Optional[str] = None

    # -- runtime breakdown (should sum to ~elapsed_seconds) ------------------
    construction_seconds: float = 0.0
    pool_management_seconds: float = 0.0
    selection_seconds: float = 0.0

    # -- population/elite sizing ---------------------------------------------
    population_size_used: Optional[int] = None
    target_elite_size_initial: Optional[int] = None
    target_elite_size_final: Optional[int] = None
    elite_size_shrunk: bool = False

    # -- restarts -------------------------------------------------------------
    restart_events: List[RestartEvent] = field(default_factory=list)

    # -- final elite diversity --------------------------------------------------
    elite_diversity: Dict[str, Optional[float]] = field(default_factory=dict)

    # -- feasibility -------------------------------------------------------------
    feasibility_failures: int = 0
    any_feasible_found: bool = False

    constructor_stats: Dict[str, ConstructorStats] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempts": self.attempts,
            "successes": self.successes,
            "duplicate_rejections": self.duplicate_rejections,
            "dominance_replacements": self.dominance_replacements,
            "diversity_replacements": self.diversity_replacements,
            "elapsed_seconds": self.elapsed_seconds,
            "time_budget_seconds": self.time_budget_seconds,
            "time_budget_exceeded": self.time_budget_exceeded,
            "feasibility_grace_seconds": self.feasibility_grace_seconds,
            "feasibility_grace_used": self.feasibility_grace_used,
            "stop_reason": self.stop_reason,
            "runtime_breakdown": {
                "construction_seconds": self.construction_seconds,
                "pool_management_seconds": self.pool_management_seconds,
                "selection_seconds": self.selection_seconds,
                "unaccounted_seconds": max(
                    0.0,
                    self.elapsed_seconds
                    - self.construction_seconds
                    - self.pool_management_seconds
                    - self.selection_seconds,
                ),
            },
            "population_size_used": self.population_size_used,
            "target_elite_size_initial": self.target_elite_size_initial,
            "target_elite_size_final": self.target_elite_size_final,
            "elite_size_shrunk": self.elite_size_shrunk,
            "restarts": {
                "count": len(self.restart_events),
                "effective_count": sum(1 for r in self.restart_events if r.improved),
                "events": [r.to_dict() for r in self.restart_events],
            },
            "elite_diversity": self.elite_diversity,
            "feasibility_failures": self.feasibility_failures,
            "any_feasible_found": self.any_feasible_found,
            "constructors": {name: cs.to_dict() for name, cs in self.constructor_stats.items()},
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict())


class ConstructionManager:
    """Competition-oriented orchestration layer for building the initial
    elite pool ALNS improves from.

    The objective this class optimizes for is **final, post-ALNS solution
    quality under a fixed total runtime** — leaderboard performance — not
    how good construction's own output looks in isolation. Concretely,
    that shapes every adaptive decision it makes:

      * **Runtime is a shared, scarce resource.** Construction estimates
        its own marginal value (is another attempt likely to still find a
        meaningfully better/more-diverse solution?) against just handing
        the remaining clock to ALNS, and stops itself once that marginal
        value has collapsed — see `_check_diminishing_returns` — rather
        than mechanically spending its full nominal time budget.

      * **A feasible solution is non-negotiable.** If the instance is
        feasible, `generate_initial_population` always returns at least
        one feasible solution, even if that means briefly overrunning a
        very tight time budget (a bounded "feasibility grace" period).
        An empty pool handed to ALNS is a strictly worse outcome than a
        small, bounded budget overrun.

      * **Effort is reallocated, not just spent.** When the search
        stagnates (no improvement to the best-known objective for a
        while), construction restarts itself — reseeding constructors and
        temporarily widening exploration — rather than continuing to
        grind on a plateau. Every restart's before/after effect on
        quality is recorded, so restart *policy* itself is tunable from
        data (see `PopulationGenerationStats.restart_events`).

      * **The elite pool's target size is a ceiling, not a quota.** On
        large instances, or under a tight budget, chasing a large,
        diverse population can cost far more than it's worth — most
        attempts end up duplicate-rejected. Construction tracks the
        pool's *acceptance rate* and shrinks its own target size when
        that rate collapses, rather than continuing to burn attempts
        against a target the instance/budget can't sustain.

      * **Every one of the above is instrumented, not assumed.**
        `PopulationGenerationStats` records a runtime breakdown
        (construction vs. elite-pool management vs. selection overhead),
        per-constructor performance and failure-reason counts, restart
        effectiveness, final elite diversity, and why construction
        stopped — so future tuning is profiling-driven.

    Constructors are selected with weighted probabilities that favor those
    with a high feasibility rate, good average objective, and meaningful
    diversity contribution, while retaining a floor probability for weaker
    constructors so they continue to be explored (widened temporarily
    after a restart). This selection weighting is specific to *initial
    population generation* and is not an ALNS operator-selection
    mechanism; no search/repair loop lives here.

    Reusability: this class depends only on `ElitePool` and on whatever
    `constructor.construct(instance)` objects are registered. A future
    ALNS driver can construct its own `ElitePool` directly (bypassing this
    class entirely) or call `generate_initial_population(..., pool=...)`
    to seed/extend a pool it already owns, without any change to either
    class.
    """

    _MAX_CONSECUTIVE_FAILURES = 5
    _EXPLORATION_FLOOR = 0.05

    # Construction is meant to be a *small* slice of the total optimization
    # budget — the rest belongs to ALNS improvement search. Kept as a range
    # (not just a default) so callers/tests can sanity-check a configured
    # fraction against it; `construction_time_fraction` itself is still
    # freely configurable, this is guidance rather than a hard clamp.
    DEFAULT_CONSTRUCTION_TIME_FRACTION = 0.25
    _RECOMMENDED_CONSTRUCTION_TIME_FRACTION_RANGE = (0.20, 0.30)

    # How many *feasible* construction results to buffer before running them
    # through the (comparatively expensive) diversity-aware elite-pool
    # insertion in one batch. This is the knob that keeps elite-pool
    # management off the hot construction path.
    _DEFAULT_POOL_FLUSH_INTERVAL = 5

    # Feasibility guarantee: if we still have zero feasible solutions when
    # the nominal time budget runs out, we grant a grace period (a multiple
    # of the original budget, still bounded by `attempt_budget`) rather
    # than returning an empty pool.
    DEFAULT_FEASIBILITY_GRACE_MULTIPLIER = 3.0

    # Stagnation -> restart: consecutive attempts (feasible or not) with no
    # improvement to the best-known objective before we reseed constructors
    # and temporarily widen exploration.
    DEFAULT_RESTART_STAGNATION_ATTEMPTS = 15
    DEFAULT_RESTART_EXPLORATION_BOOST = 3.0
    _RESTART_EXPLORATION_BOOST_ATTEMPTS = 10

    # Diminishing-returns stopping: how many recent quality-improvement
    # events to compare, and how far the improvement rate has to fall
    # (relative to the earliest observed rate) before more construction
    # time is judged not worth it versus handing the clock to ALNS.
    DEFAULT_DIMINISHING_RETURNS_WINDOW = 3
    DEFAULT_DIMINISHING_RETURNS_RATE_RATIO = 0.1

    # Companion signal: if the *acceptance* rate (attempts that survive
    # into the elite pool rather than being duplicate-rejected) over a
    # trailing window collapses, the pool has likely saturated whatever
    # diversity this instance/budget combination can sustain.
    DEFAULT_MIN_ACCEPTANCE_RATE = 0.12

    # Neither the diminishing-returns nor the acceptance-collapse checks
    # are allowed to fire before at least this much evidence has
    # accumulated, to avoid bailing out on early noise.
    _MIN_ELAPSED_FRACTION_BEFORE_EARLY_STOP = 0.3
    _MIN_ATTEMPTS_BEFORE_EARLY_STOP = 10
    _MIN_FLUSHES_BEFORE_ACCEPTANCE_CHECK = 3

    def __init__(
        self,
        constructors: Optional[List[Any]] = None,
        elite_size: int = 20,
        seed: Optional[int] = None,
        construction_time_fraction: float = DEFAULT_CONSTRUCTION_TIME_FRACTION,
        pool_flush_interval: int = _DEFAULT_POOL_FLUSH_INTERVAL,
        feasibility_grace_multiplier: float = DEFAULT_FEASIBILITY_GRACE_MULTIPLIER,
        restart_stagnation_attempts: int = DEFAULT_RESTART_STAGNATION_ATTEMPTS,
        restart_exploration_boost: float = DEFAULT_RESTART_EXPLORATION_BOOST,
        diminishing_returns_window: int = DEFAULT_DIMINISHING_RETURNS_WINDOW,
        diminishing_returns_rate_ratio: float = DEFAULT_DIMINISHING_RETURNS_RATE_RATIO,
        min_acceptance_rate: float = DEFAULT_MIN_ACCEPTANCE_RATE,
    ):
        self.constructors: List[Any] = list(constructors) if constructors else []
        self.elite_size = elite_size
        self.rng = random.Random(seed)
        self.construction_time_fraction = construction_time_fraction
        self.pool_flush_interval = max(1, pool_flush_interval)
        self.feasibility_grace_multiplier = max(1.0, feasibility_grace_multiplier)
        self.restart_stagnation_attempts = max(1, restart_stagnation_attempts)
        self.restart_exploration_boost = max(1.0, restart_exploration_boost)
        self.diminishing_returns_window = max(2, diminishing_returns_window)
        self.diminishing_returns_rate_ratio = diminishing_returns_rate_ratio
        self.min_acceptance_rate = min_acceptance_rate
        self._stats: Dict[str, ConstructorStats] = {}
        self._shared_candidate_generator: Optional[CandidateGenerator] = None
        # Number of remaining `_select_constructor` calls that should use a
        # widened exploration floor, set by `_trigger_restart`.
        self._exploration_boost_remaining: int = 0

    # -- public API (preserved) ---------------------------------------------
    def register(self, constructor: Any) -> None:
        self.constructors.append(constructor)

    def generate_initial_population(
        self,
        instance: PreprocessedInstance,
        population_size: int = 50,
        elite_size: Optional[int] = None,
        max_attempts: Optional[int] = None,
        pool: Optional[ElitePool] = None,
        time_budget: Optional[float] = None,
        total_runtime_budget: Optional[float] = None,
        construction_time_fraction: Optional[float] = None,
        feasibility_grace_multiplier: Optional[float] = None,
    ) -> ElitePool:
        """Build an elite pool by adaptively invoking registered constructors.

        This is an *anytime* process from the caller's point of view: it
        can stop for several different reasons (see
        ``PopulationGenerationStats.stop_reason``), all of which leave the
        pool in a valid, usable state —

          * ``"target_reached"`` — the elite pool reached its target size.
          * ``"attempt_budget_exhausted"`` — the hard attempt ceiling was
            hit (a safety valve independent of time).
          * ``"time_budget_exceeded"`` — the (soft) time budget ran out
            *and* we already have at least one feasible solution.
          * ``"diminishing_returns"`` — construction judged further
            attempts unlikely to be worth more than giving that time to
            ALNS instead (see below).
          * ``"feasibility_grace_exhausted"`` — we never found a feasible
            solution even after overrunning the time budget by up to
            ``feasibility_grace_multiplier``x; the attempt budget is the
            only remaining backstop. This should only happen on a
            genuinely infeasible (or near-impossible) instance.

        Time budgeting: pass either ``time_budget`` (seconds allocated to
        construction directly) or ``total_runtime_budget`` (seconds for
        the *whole* run, i.e. construction + ALNS), in which case
        construction gets ``construction_time_fraction`` of it (falling
        back to ``self.construction_time_fraction``, default ~25%,
        recommended range 20-30%) — the remainder is implicitly reserved
        for ALNS and never touched here. If neither is given, construction
        runs uncapped by time (the attempt budget still applies, and the
        diminishing-returns/restart machinery below still runs off attempt
        counts). Whenever a time budget is in effect, ``population_size``
        and the initial elite target are also tapered by instance size and
        by the budget itself (`_scaled_population_targets`) — a large
        population a tight budget can't reach is just wasted attempts.

        Feasibility guarantee: if construction still has zero feasible
        solutions when the time budget runs out, it does *not* stop —
        it keeps going into a bounded grace period
        (``construction_budget * feasibility_grace_multiplier``, still
        capped by the attempt budget) specifically to find at least one
        feasible solution, since handing ALNS an empty pool is worse than
        a bounded overrun. Once at least one feasible solution exists, the
        time budget is enforced normally.

        Adaptive stopping (diminishing returns): once a time budget frame
        exists and enough evidence has accumulated, construction compares
        its *current* rate of quality improvement (best objective found
        per second) against its *early* rate, and its recent elite-pool
        *acceptance* rate (fraction of attempts that aren't duplicate-
        rejected). If quality has plateaued or the pool has saturated the
        diversity this instance/budget can sustain, construction stops
        early — banking the unused time for ALNS — rather than spending
        its full nominal budget by default.

        Restarts: if ``restart_stagnation_attempts`` consecutive attempts
        pass without the best-known objective improving, construction
        reseeds every constructor's own RNG (best-effort, via a
        ``reseed(seed)`` method or an ``.rng`` attribute if present),
        clears their failure counters, and temporarily widens exploration
        — logged as a `RestartEvent` with before/after quality so restart
        *effectiveness* itself is measurable.

        Adaptive elite sizing: the elite-pool target is a ceiling, not a
        quota. If the trailing elite-pool acceptance rate collapses (most
        attempts are being duplicate-rejected) construction shrinks its
        own target down to the pool's current size instead of continuing
        to chase a target the instance/budget can't sustain — recorded via
        ``elite_size_shrunk`` / ``target_elite_size_final``.

        Elite-pool management (`ElitePool.insert`, the expensive part of
        this whole process) stays off the per-attempt hot path: feasible
        results are buffered and only run through the pool in batches of
        ``self.pool_flush_interval`` (plus a final flush), so raw
        construction throughput isn't interrupted after every attempt.

        ``instance``/``pool`` behave exactly as before: ``instance`` is
        passed through to constructors unmodified (never inspected here),
        and ``pool``, if given, is extended in place rather than replaced.
        """
        construction_budget = self._resolve_construction_time_budget(
            time_budget, total_runtime_budget, construction_time_fraction
        )
        grace_multiplier = (
            feasibility_grace_multiplier
            if feasibility_grace_multiplier is not None
            else self.feasibility_grace_multiplier
        )

        target_elite_size, population_size = self._scaled_population_targets(
            instance, population_size, elite_size or self.elite_size, construction_budget
        )
        attempt_budget = max_attempts or max(population_size * 3, target_elite_size * 5)

        constructors = self.constructors or self._default_constructors()
        for constructor in constructors:
            name = self._constructor_name(constructor)
            self._stats.setdefault(name, ConstructorStats(name))

        if pool is None:
            pool = ElitePool(capacity=target_elite_size, seed=self.rng.randrange(1 << 30))
        gen_stats = PopulationGenerationStats(
            constructor_stats=self._stats,
            time_budget_seconds=construction_budget,
            population_size_used=population_size,
            target_elite_size_initial=target_elite_size,
        )

        # Cheap buffer of feasible (solution, objective, constructor name,
        # attempt index) tuples awaiting the next batch flush into `pool`.
        # Only `_flush_pending_into_pool` touches `pool` itself.
        pending: List[Tuple[Solution, float, str, int]] = []
        best_seen: Optional[Tuple[Solution, float]] = None
        attempts_since_best_improved = 0
        # (attempt, elapsed_seconds, objective) recorded on every quality
        # improvement — the trail `_check_diminishing_returns` reasons over.
        quality_events: List[Tuple[int, float, float]] = []
        # Rolling per-flush acceptance fractions (accepted / attempted).
        recent_flush_accept_fractions: List[float] = []

        start = time.perf_counter()
        deadline = start + construction_budget if construction_budget is not None else None
        grace_seconds = construction_budget * grace_multiplier if construction_budget is not None else None
        grace_deadline = start + grace_seconds if grace_seconds is not None else None
        gen_stats.feasibility_grace_seconds = grace_seconds

        stop_reason: Optional[str] = None

        while gen_stats.attempts < attempt_budget and len(pool) < target_elite_size:
            now = time.perf_counter()
            have_feasible = best_seen is not None

            if deadline is not None and now >= deadline:
                if have_feasible:
                    gen_stats.time_budget_exceeded = True
                    stop_reason = "time_budget_exceeded"
                    break
                gen_stats.feasibility_grace_used = True
                if grace_deadline is not None and now >= grace_deadline:
                    stop_reason = "feasibility_grace_exhausted"
                    break
                # Still inside the feasibility-grace window: keep going.

            if (
                have_feasible
                and deadline is not None
                and self._past_min_elapsed_for_early_stop(now - start, construction_budget, gen_stats.attempts)
                and self._check_diminishing_returns(quality_events, recent_flush_accept_fractions)
            ):
                stop_reason = "diminishing_returns"
                break

            if attempts_since_best_improved >= self.restart_stagnation_attempts:
                if gen_stats.restart_events:
                    gen_stats.restart_events[-1].best_objective_after = (
                        best_seen[1] if best_seen else None
                    )
                event = self._trigger_restart(
                    constructors,
                    gen_stats.attempts,
                    now - start,
                    attempts_since_best_improved,
                    best_seen[1] if best_seen else None,
                )
                gen_stats.restart_events.append(event)
                attempts_since_best_improved = 0

            t_sel0 = time.perf_counter()
            constructor = self._select_constructor(constructors)
            name = self._constructor_name(constructor)
            stats = self._stats[name]
            gen_stats.selection_seconds += time.perf_counter() - t_sel0
            if self._exploration_boost_remaining > 0:
                self._exploration_boost_remaining -= 1

            t0 = time.perf_counter()
            result = self._attempt_construction(constructor, instance)
            runtime = time.perf_counter() - t0
            gen_stats.construction_seconds += runtime

            if not (isinstance(result, tuple) and len(result) == 3):
                # Defensive: never let a malformed return value from a
                # constructor crash the whole population-generation loop.
                solution, feasible, reason = None, False, "malformed_result"
            else:
                solution, feasible, reason = result

            gen_stats.attempts += 1
            stats.attempts += 1
            stats.total_runtime += runtime
            attempts_since_best_improved += 1

            if not feasible:
                stats.failures += 1
                stats.consecutive_failures += 1
                stats.failure_reasons[reason] = stats.failure_reasons.get(reason, 0) + 1
                gen_stats.feasibility_failures += 1
                continue

            stats.successes += 1
            stats.consecutive_failures = 0
            objective = _get_objective(solution)
            stats.total_objective += objective

            if best_seen is None or objective < best_seen[1] - 1e-12:
                best_seen = (solution, objective)
                attempts_since_best_improved = 0
                quality_events.append((gen_stats.attempts, time.perf_counter() - start, objective))

            pending.append((solution, objective, name, gen_stats.attempts))
            if len(pending) >= self.pool_flush_interval:
                attempted = len(pending)
                accepted = self._flush_pending_into_pool(pool, pending, gen_stats)
                recent_flush_accept_fractions.append(accepted / attempted)
                if len(recent_flush_accept_fractions) > 5:
                    recent_flush_accept_fractions.pop(0)

                if self._should_shrink_target(recent_flush_accept_fractions, len(pool), target_elite_size):
                    new_target = max(1, len(pool))
                    if new_target < target_elite_size:
                        target_elite_size = new_target
                        pool.capacity = target_elite_size
                        gen_stats.elite_size_shrunk = True

        # Final flush: whatever's left in the buffer when the loop exits
        # still needs to go through elite-pool management once.
        self._flush_pending_into_pool(pool, pending, gen_stats)

        if gen_stats.restart_events:
            gen_stats.restart_events[-1].best_objective_after = best_seen[1] if best_seen else None

        if stop_reason is None:
            stop_reason = "target_reached" if len(pool) >= target_elite_size else "attempt_budget_exhausted"
        gen_stats.stop_reason = stop_reason

        # Last-resort feasibility guarantee: even after the grace period,
        # if we somehow have a best-known feasible solution that never
        # made it into the pool (e.g. it kept losing duplicate/dominance
        # checks against itself due to a flush boundary), or the pool is
        # simply empty, hand ALNS the single best feasible solution found
        # rather than nothing.
        if len(pool) == 0 and best_seen is not None:
            solution, objective = best_seen
            pool.insert(solution, constructor=None, iteration=gen_stats.attempts, objective=objective)

        gen_stats.any_feasible_found = len(pool) > 0
        gen_stats.target_elite_size_final = target_elite_size
        gen_stats.elite_diversity = pool.diversity_summary()
        gen_stats.duplicate_rejections += pool.stats.duplicate_rejections
        gen_stats.dominance_replacements += pool.stats.dominance_replacements
        gen_stats.diversity_replacements += pool.stats.diversity_replacements
        gen_stats.elapsed_seconds = time.perf_counter() - start
        self.last_generation_stats = gen_stats
        return pool

    def _flush_pending_into_pool(
        self,
        pool: ElitePool,
        pending: List[Tuple[Solution, float, str, int]],
        gen_stats: PopulationGenerationStats,
    ) -> int:
        """Run every buffered feasible result through `ElitePool.insert`,
        then clear the buffer. This is the one place the (expensive,
        diversity-aware) elite-pool machinery runs — batched, instead of
        after every single construction attempt. Returns how many of the
        buffered results were actually accepted (inserted or replaced
        something), for trailing-acceptance-rate bookkeeping."""
        t0 = time.perf_counter()
        accepted = 0
        for solution, objective, name, attempt in pending:
            stats = self._stats[name]
            before = len(pool)
            inserted = pool.insert(solution, constructor=name, iteration=attempt, objective=objective)
            if inserted:
                accepted += 1
                gen_stats.successes += 1
                if len(pool) > before:
                    diversity = pool.nearest_distance(solution)
                    stats.total_diversity += diversity
            else:
                gen_stats.duplicate_rejections += 1
        pending.clear()
        gen_stats.pool_management_seconds += time.perf_counter() - t0
        return accepted

    def _resolve_construction_time_budget(
        self,
        time_budget: Optional[float],
        total_runtime_budget: Optional[float],
        construction_time_fraction: Optional[float],
    ) -> Optional[float]:
        """Seconds allotted to construction, or ``None`` for "no time cap".

        ``time_budget`` (construction's own budget) wins if given.
        Otherwise, ``total_runtime_budget`` (the whole run's budget) is
        split by ``construction_time_fraction`` (falling back to
        ``self.construction_time_fraction``), reserving the rest for ALNS.
        """
        if time_budget is not None:
            return max(0.0, time_budget)
        if total_runtime_budget is not None:
            fraction = (
                construction_time_fraction
                if construction_time_fraction is not None
                else self.construction_time_fraction
            )
            return max(0.0, total_runtime_budget * fraction)
        return None

    def _scaled_population_targets(
        self,
        instance: PreprocessedInstance,
        population_size: int,
        target_elite_size: int,
        construction_budget: Optional[float],
    ) -> Tuple[int, int]:
        """Taper ``(target_elite_size, population_size)`` down when the
        instance is large and/or the construction time budget is tight, so
        we don't keep chasing a population size the budget can't reach.
        This is the *upfront* restriction; `_should_shrink_target` handles
        the same idea adaptively, mid-run, using observed acceptance rate
        rather than a size/budget heuristic.

        Purely a best-effort restriction — never raises, never increases
        the caller's requested sizes, and returns them unchanged when
        there's no size hint or no time budget to reason about.
        """
        size = max(1, population_size)
        elite = max(1, min(target_elite_size, size))

        instance_size = _estimate_instance_size(instance)
        if instance_size is not None:
            if instance_size > 500:
                scale = 0.25
            elif instance_size > 200:
                scale = 0.5
            elif instance_size > 50:
                scale = 0.75
            else:
                scale = 1.0
            size = max(1, min(size, round(population_size * scale)))
            elite = max(1, min(elite, size))

        if construction_budget is not None:
            # Conservative floor on how long a single construction attempt
            # takes; refined implicitly over the run by `ConstructorStats`
            # (used to pick constructors), but for sizing the *target* we
            # only need a cheap upper bound on how many attempts the
            # budget could possibly fit.
            assumed_attempt_seconds = 0.01
            max_attempts_in_budget = max(1, int(construction_budget / assumed_attempt_seconds))
            # Elite insertion needs some oversampling versus the target
            # size to have diverse candidates to choose among; a budget
            # that can't even afford a handful of attempts per elite slot
            # isn't going to fill a large population anyway.
            size = max(1, min(size, max_attempts_in_budget))
            elite = max(1, min(elite, size))

        return elite, size

    def _past_min_elapsed_for_early_stop(
        self, elapsed: float, construction_budget: Optional[float], attempts: int
    ) -> bool:
        """Gate for the diminishing-returns check: require enough evidence
        (time or attempts) before letting it fire, so it can't mistake
        early noise for a genuine plateau."""
        if construction_budget is not None and construction_budget > 0:
            return elapsed >= construction_budget * self._MIN_ELAPSED_FRACTION_BEFORE_EARLY_STOP
        return attempts >= self._MIN_ATTEMPTS_BEFORE_EARLY_STOP

    def _improvement_rate(self, window: List[Tuple[int, float, float]]) -> Optional[float]:
        """Objective-improvement-per-second across a window of quality
        events (positive = still improving; objective is minimized)."""
        if len(window) < 2:
            return None
        _, first_elapsed, first_obj = window[0]
        _, last_elapsed, last_obj = window[-1]
        dt = max(1e-9, last_elapsed - first_elapsed)
        return (first_obj - last_obj) / dt

    def _check_diminishing_returns(
        self,
        quality_events: List[Tuple[int, float, float]],
        recent_flush_accept_fractions: List[float],
    ) -> bool:
        """True if further construction effort looks unlikely to be worth
        more than handing the remaining time to ALNS.

        Two independent signals, either sufficient on its own:
          * the rate of quality improvement has collapsed relative to how
            fast we were improving early on;
          * the elite pool has stopped absorbing new diverse members
            (trailing acceptance rate has collapsed).
        """
        if len(quality_events) >= self.diminishing_returns_window:
            first_window = quality_events[: self.diminishing_returns_window]
            last_window = quality_events[-self.diminishing_returns_window :]
            early_rate = self._improvement_rate(first_window)
            recent_rate = self._improvement_rate(last_window)
            if early_rate is not None and early_rate > 1e-12:
                if recent_rate is None or recent_rate < early_rate * self.diminishing_returns_rate_ratio:
                    return True

        if len(recent_flush_accept_fractions) >= self._MIN_FLUSHES_BEFORE_ACCEPTANCE_CHECK:
            avg_acceptance = sum(recent_flush_accept_fractions) / len(recent_flush_accept_fractions)
            if avg_acceptance < self.min_acceptance_rate:
                return True

        return False

    def _should_shrink_target(
        self,
        recent_flush_accept_fractions: List[float],
        current_pool_size: int,
        target_elite_size: int,
    ) -> bool:
        """True if the elite-pool target should be reduced to the pool's
        current size: enough evidence has accumulated that the
        instance/budget combination can't sustain the original target, so
        continuing to chase it would just burn attempts for no benefit."""
        if current_pool_size >= target_elite_size or current_pool_size < 1:
            return False
        if len(recent_flush_accept_fractions) < self._MIN_FLUSHES_BEFORE_ACCEPTANCE_CHECK:
            return False
        window = recent_flush_accept_fractions[-self._MIN_FLUSHES_BEFORE_ACCEPTANCE_CHECK :]
        return (sum(window) / len(window)) < self.min_acceptance_rate

    def _trigger_restart(
        self,
        constructors: List[Any],
        attempt: int,
        elapsed: float,
        stagnant_attempts: int,
        best_objective: Optional[float],
    ) -> RestartEvent:
        """Reseed every constructor (best-effort) and clear their failure
        counters, giving previously de-prioritized constructors a fresh
        look, then temporarily widen exploration in `_constructor_weight`.
        Never assumes constructors expose any particular reseed hook —
        degrades to a no-op reseed (selection-weight reset still applies)
        if none is found, consistent with the defensive style used
        elsewhere for opaque solution/instance objects."""
        for constructor in constructors:
            name = self._constructor_name(constructor)
            self._stats[name].consecutive_failures = 0
            reseed = getattr(constructor, "reseed", None)
            if callable(reseed):
                try:
                    reseed(self.rng.randrange(1 << 30))
                    continue
                except Exception:
                    pass
            rng_attr = getattr(constructor, "rng", None)
            if isinstance(rng_attr, random.Random):
                rng_attr.seed(self.rng.randrange(1 << 30))

        self._exploration_boost_remaining = self._RESTART_EXPLORATION_BOOST_ATTEMPTS
        return RestartEvent(
            at_attempt=attempt,
            at_seconds=elapsed,
            stagnant_attempts=stagnant_attempts,
            best_objective_before=best_objective,
        )

    # -- statistics export -----------------------------------------------------
    def statistics(self) -> Dict[str, Any]:
        return {name: stats.to_dict() for name, stats in self._stats.items()}

    def statistics_json(self) -> str:
        return json.dumps(self.statistics())

    # -- internal helpers -----------------------------------------------------
    def _attempt_construction(
        self, constructor: Any, instance: PreprocessedInstance
    ) -> Tuple[Optional[Any], bool, str]:
        """Returns ``(solution, feasible, reason)``. ``reason`` is always
        populated (``"ok"`` on success) so callers can tally *why*
        construction failed — exception, no-result, or infeasible-result
        are meaningfully different failure modes for profiling — without
        needing to inspect the constructor itself."""
        try:
            solution = constructor.construct(instance)
        except Exception as exc:
            return None, False, f"exception:{type(exc).__name__}"
        if solution is None:
            # Some constructors can legitimately signal "no solution" by
            # returning None rather than raising — treat that the same as
            # a failed attempt instead of letting it propagate as a bare
            # None that the caller can't unpack.
            return None, False, "none_returned"
        if not bool(getattr(solution, "feasible", False)):
            return solution, False, "infeasible"
        return solution, True, "ok"

    def _constructor_name(self, constructor: Any) -> str:
        return getattr(constructor, "name", None) or type(constructor).__name__

    def _shared_generator(self) -> CandidateGenerator:
        if self._shared_candidate_generator is None:
            self._shared_candidate_generator = CandidateGenerator(seed=self.rng.randrange(1 << 30))
        return self._shared_candidate_generator

    def _default_constructors(self) -> List[Any]:
        """Ask the constructors module for its default heuristic set.

        This manager deliberately does not know which concrete priority
        rules exist, in what order they're built, or which get a randomized
        variant — that is heuristic-selection knowledge and belongs in the
        constructors module. If it exposes a
        ``default_priority_constructors(generator, rng) -> List[Any]``
        factory, that is used directly. Otherwise this falls back to the
        pre-refactor inline construction so older `constructors` modules
        keep working unmodified — prefer adding the factory there instead
        of relying on the fallback.
        """
        generator = self._shared_generator()
        factory = globals().get("default_priority_constructors")
        if callable(factory):
            built = factory(generator, self.rng)
        else:
            built = self._legacy_default_constructors(generator)
        self.constructors = built
        return built

    def _legacy_default_constructors(self, generator: CandidateGenerator) -> List[Any]:
        rule_types = [
            EDDPriority,
            CriticalRatioPriority,
            AreaPriority,
            FlexibilityPriority,
            # DifficultyPriority,
            WorkloadPriority,
            RandomPriority,
            HybridPriority,
        ]
        return [
            PriorityConstructor(
                rule(self.rng.randrange(1 << 30)),
                generator,
                randomized=i > 3,
            )
            for i, rule in enumerate(rule_types)
        ]

    def _select_constructor(self, constructors: List[Any]) -> Any:
        eligible = [
            c
            for c in constructors
            if self._stats[self._constructor_name(c)].consecutive_failures < self._MAX_CONSECUTIVE_FAILURES
        ]
        if not eligible:
            for c in constructors:
                self._stats[self._constructor_name(c)].consecutive_failures = 0
            eligible = list(constructors)

        weights = [self._constructor_weight(c) for c in eligible]
        total = sum(weights)
        if total <= 1e-12:
            return self.rng.choice(eligible)
        r = self.rng.uniform(0, total)
        upto = 0.0
        for constructor, weight in zip(eligible, weights):
            upto += weight
            if upto >= r:
                return constructor
        return eligible[-1]

    def _constructor_weight(self, constructor: Any) -> float:
        # After a stagnation-triggered restart, exploration is temporarily
        # widened (a higher floor) for a fixed number of subsequent
        # selections, so previously de-prioritized constructors get a
        # genuine chance rather than immediately falling back to their old
        # (low) weight the moment `consecutive_failures` resets.
        floor = self._EXPLORATION_FLOOR
        if self._exploration_boost_remaining > 0:
            floor = min(1.0, floor * self.restart_exploration_boost)

        stats = self._stats[self._constructor_name(constructor)]
        if stats.attempts == 0:
            return max(floor, 1.0)
        feasibility = stats.feasibility_rate
        quality = 1.0 / (1.0 + stats.average_objective) if stats.average_objective < float("inf") else 0.0
        diversity = stats.average_diversity_contribution
        score = (0.5 * feasibility) + (0.3 * quality) + (0.2 * diversity)
        return max(floor, score)