from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import math
import random
import time

try:
    from .solution import Placement, raw
except ImportError:
    from   .solution import Placement, raw
try:
    from utils import Bay, Block, check_entry, check_exit, check_collisions
except ImportError:
    from utils import Bay, Block, check_entry, check_exit, check_collisions

# Exact, precomputed polygon geometry (per-layer, non-convex-aware). This is
# the same machinery the evaluation server's check_feasibility() ultimately
# relies on. Optional at import time: if shapely / geometry_engine aren't
# available in a given environment, every consumer below degrades to the
# legacy AABB-only behavior rather than failing to import.
try:
    from  .phase0.geometry_engine import BlockGeometry, GeometryEngine, PlacedBlock, build_geometry
except ImportError:
    try:
        from  .phase0.geometry_engine import BlockGeometry, GeometryEngine, PlacedBlock, build_geometry
    except ImportError:
        BlockGeometry = GeometryEngine = PlacedBlock = build_geometry = None  # type: ignore

try:
    from shapely.geometry import box as _shapely_box
    from shapely.prepared import prep as _shapely_prep
except ImportError:
    _shapely_box = _shapely_prep = None  # type: ignore


Rect = Tuple[float, float, float, float]
Point3 = Tuple[float, float, str]


# =============================================================================
# Enums / simple value types (public API)
# =============================================================================

class CandidateKind(str, Enum):
    """Provenance tag for a generated candidate position.

    NOTE: CENTROID was removed. Centroid candidates rarely beat the
    touching/skyline/corner tiers and cost a full evaluation each, which
    is exactly the kind of "generate everything, sort it out later" work
    the anytime pipeline below is designed to avoid.
    """

    CORNER = "corner"
    WALL = "wall"
    TOUCHING = "touching"
    SKYLINE = "skyline"
    MER = "mer"
    GAP = "gap"
    RANDOM = "random"
    # Used only by the completeness-escalation fallback (see
    # `CandidateGenerator._generate_exhaustive_candidates`): a full,
    # unfiltered grid of every integer origin in-bounds. Never produced by
    # the normal tiered pass — only once it has failed to find anything.
    EXHAUSTIVE = "exhaustive"
    # Absolute last resort (see `CandidateGenerator._forced_fallback_candidate`):
    # produced only when every crane-feasible tier -- including the
    # exhaustive spatial/temporal scan -- has come back completely empty.
    # A FORCED candidate satisfies bay containment but is NOT guaranteed
    # collision/crane-feasible; it exists purely so construction always has
    # *something* to place instead of aborting the whole attempt, since a
    # non-empty low-quality solution is always a better starting point for
    # repair (ALNS) than a hard construction failure. Callers that care
    # about strict feasibility must check for this kind explicitly.
    FORCED = "forced"


@dataclass(frozen=True)
class Candidate:
    """A scored, ready-to-use placement candidate. Lower score is better."""

    placement: Placement
    score: float
    kind: str


# =============================================================================
# Geometry helpers (free functions: no state, cheap, hot-path friendly)
#
# These are the *only* place rectangle math is implemented. Every caller in
# this module (generation, evaluation, MER splitting) routes through these
# instead of re-deriving overlap/containment/edge-contact logic locally.
# =============================================================================

def _rect_area(r: Rect) -> float:
    w = r[2] - r[0]
    h = r[3] - r[1]
    return w * h if w > 0 and h > 0 else 0.0


def _rect_overlap_area(a: Rect, b: Rect) -> float:
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    if ox <= 1e-9 or oy <= 1e-9:
        return 0.0
    return ox * oy


def _rect_contains(outer: Rect, inner: Rect) -> bool:
    return (
        outer[0] <= inner[0] + 1e-9
        and outer[1] <= inner[1] + 1e-9
        and outer[2] >= inner[2] - 1e-9
        and outer[3] >= inner[3] - 1e-9
    )


def _shared_edge_length(a: Rect, b: Rect) -> float:
    """Length of the exact-contact (zero-overlap) border shared by two rects."""
    ax0, ay0, ax1, ay1 = a
    bx0, by0, bx1, by1 = b
    if math.isclose(ax1, bx0, abs_tol=1e-6) or math.isclose(ax0, bx1, abs_tol=1e-6):
        overlap = min(ay1, by1) - max(ay0, by0)
        if overlap > 0:
            return overlap
    if math.isclose(ay1, by0, abs_tol=1e-6) or math.isclose(ay0, by1, abs_tol=1e-6):
        overlap = min(ax1, bx1) - max(ax0, bx0)
        if overlap > 0:
            return overlap
    return 0.0


def _overlaps_any(rect: Rect, obstacles: Sequence[Rect]) -> bool:
    for o in obstacles:
        if _rect_overlap_area(rect, o) > 1e-9:
            return True
    return False


def _split_free_by_obstacle(free_rects: Sequence[Rect], obstacle: Rect) -> List[Rect]:
    """Split a set of free (empty) rectangles around a single obstacle.

    This is the incremental building block behind `_maximal_empty_rects`.
    Exposing it separately lets callers add *one* obstacle to an
    already-computed free-space partition in O(len(free_rects)) instead of
    recomputing the partition from scratch against every obstacle again
    (see `CandidateEvaluator._fragmentation_score` / `_dead_space_score`,
    which need "free space after this candidate" for many candidates that
    share the same underlying obstacle set).
    """
    next_free: List[Rect] = []
    for f in free_rects:
        if _rect_overlap_area(f, obstacle) <= 1e-9:
            next_free.append(f)
            continue
        fx0, fy0, fx1, fy1 = f
        ox0, oy0, ox1, oy1 = obstacle
        if ox0 > fx0:
            next_free.append((fx0, fy0, ox0, fy1))
        if ox1 < fx1:
            next_free.append((ox1, fy0, fx1, fy1))
        if oy0 > fy0:
            next_free.append((fx0, fy0, fx1, oy0))
        if oy1 < fy1:
            next_free.append((fx0, oy1, fx1, fy1))
    return [r for r in next_free if _rect_area(r) > 1e-9]


def _maximal_empty_rects(container: Rect, obstacles: Sequence[Rect]) -> List[Rect]:
    """Compute maximal empty rectangles inside ``container`` given obstacles.

    Uses the standard free-rectangle splitting approach from rectangle
    bin-packing: split each free rect around every intersecting obstacle
    (via `_split_free_by_obstacle`), then prune rectangles fully contained
    in another. O(len(obstacles) * len(free_rects)) to build, plus the
    O(len(free_rects)^2) prune below.
    """
    free: List[Rect] = [container]
    for obs in obstacles:
        free = _split_free_by_obstacle(free, obs)
    return _prune_contained(free)


def _prune_contained(rects: Sequence[Rect]) -> List[Rect]:
    """Drop rectangles that are fully contained within another (non-maximal)."""
    result: List[Rect] = []
    for i, r in enumerate(rects):
        dominated = False
        for j, s in enumerate(rects):
            if i == j:
                continue
            if _rect_contains(s, r) and (_rect_area(s) > _rect_area(r) or j < i):
                if s != r:
                    dominated = True
                    break
        if not dominated:
            result.append(r)
    # de-duplicate identical rects
    uniq: List[Rect] = []
    seen = set()
    for r in result:
        key = tuple(round(v, 6) for v in r)
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def _shared_support(candidate: Point3, obstacle_rects: Sequence[Rect], local_rect: Rect) -> float:
    """Width of obstacle top-edges directly supporting a skyline candidate."""
    x, y, _kind = candidate
    bx0, by0, bx1, by1 = local_rect
    left, right = x + bx0, x + bx1
    support_y = y + by0
    total = 0.0
    for (ox0, oy0, ox1, oy1) in obstacle_rects:
        if math.isclose(oy1, support_y, abs_tol=1e-6) and ox0 < right and left < ox1:
            total += min(right, ox1) - max(left, ox0)
    return total


# =============================================================================
# PreprocessedInstance / SolutionState integration
# =============================================================================
#
# NOTE FOR REVIEWERS: this module was not given the concrete definitions of
# `PreprocessedInstance` / `SolutionState`. `_InstanceView` below is a
# duck-typed adapter that:
#   * uses a real PreprocessedInstance's cached `.bay(j)`, `.local_block_rect`
#     and `.blocks` if the object passed in already exposes them (the
#     intended long-term path — no geometry is re-derived here), and
#   * otherwise falls back to the legacy raw-dict parsing that this module
#     used previously, so nothing breaks for callers not yet migrated.
#
# If your `PreprocessedInstance` uses different method/attribute names,
# update the three lines in `_InstanceView.__init__` that detect it and the
# three accessor methods below — that is the entire integration surface.

class _InstanceCache:
    """Legacy fallback: geometry derived from a raw instance dict.

    Only touched when the supplied instance does *not* look like a
    PreprocessedInstance. Rebuilt whenever a different raw instance dict
    is seen, so it never grows unbounded across independent runs.
    """

    __slots__ = ("instance_key", "bays", "local_block_rects")

    def __init__(self, instance_key: Any):
        self.instance_key = instance_key
        self.bays: Dict[int, Bay] = {}
        self.local_block_rects: Dict[Tuple[int, int], Rect] = {}


class _InstanceView:
    """Uniform, cached accessor over a PreprocessedInstance or a raw dict.

    Presents `.blocks`, `.n_bays`, `.bay(j)`, `.block(block_id)` and
    `.local_block_rect(block_id, o)` regardless of which underlying
    representation `solution.instance` uses. This is the single seam
    generation/evaluation code goes through for static geometry — no other
    code in this module should call `Bay.from_dict` or construct a
    zero-origin `Block` to get a bounding rect.
    """

    __slots__ = (
        "_instance", "_is_preprocessed", "_d", "_legacy",
        "_geom_cache", "_bay_poly_cache", "_exact_available",
        "_boundary_cache", "_area_cache",
    )

    def __init__(self, instance: Any):
        self._instance = instance
        self._is_preprocessed = (
            hasattr(instance, "bay")
            and hasattr(instance, "local_block_rect")
            and hasattr(instance, "blocks")
        )
        if self._is_preprocessed:
            self._d = None
            self._legacy = None
        else:
            self._d = raw(instance)
            self._legacy = _InstanceCache(id(self._d))
        # Exact polygon geometry, built/cached lazily per block on first
        # request (see `block_geometry`) rather than eagerly for every block
        # in the instance -- under the anytime budget many blocks are never
        # even considered in a given `generate()` call.
        self._geom_cache: Dict[int, Any] = {}
        self._bay_poly_cache: Dict[int, Tuple[Any, Any]] = {}
        self._exact_available = GeometryEngine is not None and build_geometry is not None
        # Per-(block_id, orientation) footprint boundary / area caches. Both
        # are static properties of a block's shape at a given orientation --
        # independent of where it's eventually placed -- so they are cached
        # here exactly like `local_block_rect`, populated lazily the first
        # time a given (block_id, o) pair is actually scored.
        self._boundary_cache: Dict[Tuple[int, int], Any] = {}
        self._area_cache: Dict[Tuple[int, int], float] = {}

    @property
    def blocks(self) -> Dict[int, Dict[str, Any]]:
        if self._is_preprocessed:
            return [b.block_data for b in self._instance.blocks]
        return self._d["blocks"]
    @property
    def n_bays(self) -> int:
        return len(self._instance.bays) if self._is_preprocessed else len(self._d["bays"])

    def block(self, block_id: int) -> Dict[str, Any]:
        return self.blocks[block_id]

    def bay(self, j: int) -> Bay:
        if self._is_preprocessed:
            return self._instance.bay(j)
        cache = self._legacy
        b = cache.bays.get(j)
        if b is None:
            b = Bay.from_dict(self._d["bays"][j], j)
            cache.bays[j] = b
        return b

    def local_block_rect(self, block_id: int, o: int) -> Rect:
        if self._is_preprocessed:
            return self._instance.local_block_rect(block_id, o)
        cache = self._legacy
        key = (block_id, o)
        r = cache.local_block_rects.get(key)
        if r is None:
            r = Block(block_id, self._d["blocks"][block_id], 0, 0, o).bounding_rect()
            cache.local_block_rects[key] = r
        return r

    # -- exact polygon geometry (optional; degrades gracefully) -------------

    @property
    def exact_geometry_available(self) -> bool:
        """Whether exact, per-layer polygon collision checks can be used.

        False only if shapely / geometry_engine aren't importable in this
        environment -- every caller that consults this must be prepared to
        fall back to the legacy AABB-only behavior.
        """
        return self._exact_available

    def block_geometry(self, block_id: int) -> Optional["BlockGeometry"]:
        """Exact, precomputed polygon geometry (per orientation, per layer)
        for a block.

        Prefers a PreprocessedInstance's own cached geometry when it exposes
        one (`.block_geometry(block_id)` or a `.geometries` mapping) -- the
        same "no geometry re-derived here" rule `local_block_rect` already
        follows. Otherwise builds it once, lazily, via
        `geometry_engine.build_geometry` from the raw block dict (the exact
        same construction the evaluation server uses), and caches the
        result for the lifetime of this view. Returns ``None`` if exact
        geometry is unavailable.
        """
        if not self._exact_available:
            return None
        cached = self._geom_cache.get(block_id)
        if cached is not None:
            return cached
        geom = None
        if self._is_preprocessed:
            getter = getattr(self._instance, "block_geometry", None)
            if callable(getter):
                try:
                    geom = getter(block_id)
                except Exception:
                    geom = None
            if geom is None:
                geometries = getattr(self._instance, "geometries", None)
                if geometries is not None:
                    geom = geometries.get(block_id)
        if geom is None:
            try:
                block_data = self.block(block_id)
                wrapper = Block(block_id, block_data, 0, 0, 0)
                geom = build_geometry([wrapper])[block_id]
            except Exception:
                geom = None
        if geom is not None:
            self._geom_cache[block_id] = geom
        return geom

    def bay_polygon(self, j: int) -> Tuple[Optional[Any], Optional[Any]]:
        """Exact bay-container polygon and its prepared form, cached per bay."""
        if _shapely_box is None:
            return None, None
        cached = self._bay_poly_cache.get(j)
        if cached is not None:
            return cached
        bay = self.bay(j)
        poly = _shapely_box(0.0, 0.0, float(bay.width), float(bay.height))
        prepared = _shapely_prep(poly)
        self._bay_poly_cache[j] = (poly, prepared)
        return poly, prepared

    # -- per-(block, orientation) static polygon properties ------------------
    def footprint_boundary(self, block_id: int, o: int) -> Optional[Any]:
        """Cached exterior boundary of a block's footprint at orientation `o`,
        at the origin (i.e. before translation to a candidate (x, y)).

        Static per (block_id, o) -- exactly like `local_block_rect` -- so it
        is computed once and reused by every candidate that shares the same
        (block_id, o), instead of being rebuilt from a translated
        `PlacedBlock` for each one.
        """
        if not self._exact_available:
            return None
        key = (block_id, o)
        cached = self._boundary_cache.get(key)
        if cached is not None:
            return cached
        geom = self.block_geometry(block_id)
        if geom is None:
            return None
        try:
            footprint = geom.orientation(o).footprint
            boundary = footprint.boundary
        except Exception:
            return None
        self._boundary_cache[key] = boundary
        return boundary

    def footprint_area(self, block_id: int, o: int) -> float:
        """Cached exact polygon area of a block's footprint at orientation
        `o`. Static per (block_id, o); falls back to the AABB area if exact
        geometry isn't available so callers never need a second code path.
        """
        key = (block_id, o)
        cached = self._area_cache.get(key)
        if cached is not None:
            return cached
        area = None
        if self._exact_available:
            geom = self.block_geometry(block_id)
            if geom is not None:
                try:
                    area = float(geom.orientation(o).footprint.area)
                except Exception:
                    area = None
        if area is None:
            area = _rect_area(self.local_block_rect(block_id, o))
        self._area_cache[key] = area
        return area


# =============================================================================
# Exact-polygon helpers
#
# The tier generators below (touching / skyline) still use cheap AABB math
# to *propose* candidate points -- that part is unchanged. What changes is
# how a proposed point is judged: an AABB overlap against present blocks is
# now only ever used to instantly *clear* a point (no rect overlap -> no
# polygon overlap either, no further work needed). It is never used, on its
# own, to *reject* one -- real block footprints are irregular and possibly
# non-convex, and two blocks can legitimately interlock with overlapping
# AABBs but collision-free layers (see Figure 7(a) of the problem
# statement). When rects do overlap, these helpers escalate to the exact,
# per-layer polygon predicate from `geometry_engine.GeometryEngine` --  the
# same ground truth `check_entry`/the evaluation server use -- instead of
# assuming a collision. If exact geometry isn't available for this instance
# (`_InstanceView.exact_geometry_available` is False), everything below
# degrades to the previous, conservative AABB rejection.
# =============================================================================

def _exterior_vertices(geom: Any) -> List[Tuple[float, float]]:
    """All exterior-ring vertices of a (possibly multi-part) geometry."""
    if geom is None or geom.is_empty:
        return []
    exterior = getattr(geom, "exterior", None)
    if exterior is not None:
        return list(exterior.coords)[:-1]
    coords: List[Tuple[float, float]] = []
    for part in getattr(geom, "geoms", ()):
        coords.extend(_exterior_vertices(part))
    return coords


def _placed_block(
    view: "_InstanceView", block_id: int, o: int, x: float, y: float
) -> Optional["PlacedBlock"]:
    """Build a `PlacedBlock` (exact polygon placement) for a candidate
    position, or ``None`` if exact geometry isn't available for it."""
    if PlacedBlock is None:
        return None
    geom = view.block_geometry(block_id)
    if geom is None:
        return None
    return PlacedBlock(block=geom, orientation_index=o, x=float(x), y=float(y))


def _exact_collision(candidate: "PlacedBlock", present: Sequence[Optional["PlacedBlock"]]) -> bool:
    """True if `candidate` truly collides (exact, per-layer polygons) with
    any already-placed block. Mirrors the problem statement's own
    layer-by-layer collision definition (§1.6.3), not a bounding-box
    approximation of it."""
    for pb in present:
        if pb is not None and GeometryEngine.layer_overlap(candidate, pb):
            return True
    return False


def _rect_and_exact_blocked(
    rect: Rect,
    obstacle_rects: Sequence[Rect],
    view: Optional["_InstanceView"],
    block_id: Optional[int],
    o: Optional[int],
    x: float,
    y: float,
    present_placed: Optional[Sequence[Optional["PlacedBlock"]]],
) -> bool:
    """Feasibility pre-filter for the touching/skyline tier generators.

    Returns True only if the candidate is genuinely blocked. AABB overlap
    is the fast path to "definitely clear"; it is escalated to an exact
    polygon test (falling back to the old conservative AABB rejection only
    when exact geometry truly isn't available) rather than ever being
    treated as proof of collision on its own.
    """
    if not _overlaps_any(rect, obstacle_rects):
        return False
    if view is None or not view.exact_geometry_available or block_id is None or o is None:
        return True
    if not present_placed:
        return True
    candidate = _placed_block(view, block_id, o, x, y)
    if candidate is None:
        return True
    return _exact_collision(candidate, present_placed)


# =============================================================================
# Call-level contexts (per-generate() and per-bay working state)
# =============================================================================

@dataclass
class _CallContext:
    """Values constant for the duration of a single ``generate()`` call."""

    view: _InstanceView
    block: Dict[str, Any]
    block_id: int
    workload_total: float
    workload_avg: float
    congestion_total: float
    bay_count: int


@dataclass
class _BayContext:
    """Per-bay geometry computed once and reused across every orientation
    and every candidate in that bay.

    `free_rects` is the maximal-empty-rectangle partition of the bay given
    *only* the currently-present obstacles (no candidate placed yet). It is
    computed exactly once per bay per `generate()` call and then reused by:
      * MER / gap candidate generation, and
      * the evaluator's fragmentation/dead-space terms, which cheaply
        extend it per-candidate via `_split_free_by_obstacle` instead of
        recomputing the full partition for every candidate.
    """

    bay: Bay
    present: List[Block]
    present_rects: List[Rect]
    container: Rect
    container_area: float
    free_rects: List[Rect] = field(default_factory=list)
    # Exact polygon placement (geometry_engine.PlacedBlock) for every block
    # in `present`, same order, aligned index-for-index with `present`/
    # `present_rects`. Built once per bay per generate() call (empty list
    # if exact geometry is unavailable for this instance) and reused by
    # every exact collision test issued while this bay context is alive.
    present_placed: List[Any] = field(default_factory=list)
    # Sum of the due/preference/load/balance score terms, which depend only
    # on (bay, block, entry/exit) and NOT on candidate (x, y, orientation).
    # Computed once per bay in `_build_bay_context` instead of being
    # recomputed by `CandidateEvaluator.score` for every single candidate.
    base_score: float = 0.0
    # -- polygon-consistent scoring additions --------------------------------
    # Exact bay-container polygon (and its prepared form), same object
    # `_InstanceView.bay_polygon` already caches per bay -- just wired into
    # the bay context so scoring never has to look it up through `view`
    # again per candidate.
    bay_polygon: Optional[Any] = None
    bay_polygon_prepared: Optional[Any] = None
    # Running sum of the *exact* polygon area of every block in `present`.
    # O(1) to build (one addition per neighbor, using each neighbor's
    # cached `footprint_area`) and O(1) to extend per candidate -- replaces
    # summing `_rect_area(o)` over `present_rects` for density/free-area.
    present_polygon_area: float = 0.0
    # The bay's true free-space polygon given only the present obstacles --
    # i.e. `bay_polygon` minus the union of every placed block's exact
    # footprint. Computed once per bay (the expensive part: one
    # `unary_union` + one `difference`), then reused by:
    #   * fragmentation / dead-space (via a single further `.difference`
    #     against just the one candidate under evaluation), and
    #   * MER / gap candidate generation (candidates drawn from this
    #     polygon's connected components instead of the rectangle
    #     `free_rects` partition).
    # `None` whenever exact geometry / shapely aren't available, or the
    # union/difference failed for any reason -- every consumer below must
    # fall back to the rectangle behavior in that case.
    free_polygon: Optional[Any] = None
    free_polygon_prepared: Optional[Any] = None


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class GenerationLimits:
    """Per-(bay, orientation) caps on how many raw points each tier may
    propose, before dedup / dominance filtering / evaluation.

    These bound the *shape* of each tier, not the overall stopping point
    of a `generate()` call — that's governed by `AdaptiveConfig` /
    `AdaptiveBudget` below. `total` is kept only as the default source for
    `AdaptiveConfig.base_total` when no adaptive config is supplied, for
    backward compatibility with callers that only set `GenerationLimits`.
    """

    total: int = 32
    touching: int = 16
    skyline: int = 8
    mer: int = 8
    gap: int = 8
    random: int = 4


@dataclass
class AdaptiveConfig:
    """Controls the adaptive, anytime candidate budget for a `generate()`
    call, replacing the old fixed per-category limits as the thing that
    decides *when to stop*.

    The total candidate budget is derived from two signals:
      * block urgency — how close the block is to its due date. Urgent
        blocks get a bigger budget so generation works harder to find a
        good placement for them.
      * time pressure — how little wall-clock time was allotted for this
        call (via `time_budget`/`deadline`). Under pressure the budget
        shrinks so generation degrades gracefully instead of overrunning
        its time box — the core anytime property.
    """

    base_total: Optional[int] = None       # None -> GenerationLimits.total
    min_total: int = 8
    max_total: int = 64
    urgency_horizon: float = 50.0          # slack (due - exit) considered "urgent" at 0
    comfortable_time_budget: float = 0.05  # seconds; below this, budget shrinks
    sufficiency_ratio: float = 0.6         # fraction of total that counts as "enough" from touching+skyline alone
    oversample: float = 2.5                # buffer factor before the results list is trimmed


@dataclass(frozen=True)
class AdaptiveBudget:
    """A resolved, per-call budget — a computed value, not configuration."""

    total: int
    sufficiency: int
    random: int


@dataclass
class TemporalSearchConfig:
    """Controls the adaptive ENTRY-time expansion used by
    `CandidateGenerator.generate_over_horizon`.

    A single `generate()` call only ever evaluates spatial placements for
    one fixed [entry, exit) window. `generate_over_horizon` is the layer
    that tries *several* ENTRY alternatives -- release, release+step,
    release+2*step, ... -- so that a block whose earliest window is
    unavailable can still be placed later (incurring tardiness, a soft
    cost, never a rejection) instead of construction giving up on it.

    This is deliberately NOT exhaustive: expansion stops as soon as
    `min_good_candidates` have been found, after `max_offsets` distinct
    ENTRY times have been tried, or once `horizon` is reached -- whichever
    comes first.
    """

    step: Optional[float] = None       # None -> max(1.0, processing_time)
    max_offsets: int = 6               # hard cap on distinct ENTRY times tried
    min_good_candidates: int = 3       # stop expanding once we have this many


DEFAULT_TEMPORAL_CONFIG = TemporalSearchConfig()


@dataclass
class ScoreWeights:
    """Weights for the modular, weighted-sum objective. Lower score is better."""

    due: float = 1000.0
    preference: float = 10.0
    load: float = 1.0
    balance: float = 2.0
    contact: float = 0.5
    support: float = 0.5
    wall: float = 0.2
    fragmentation: float = 0.3
    dead_space: float = 0.3
    free_area: float = 0.05
    density: float = 0.1


# =============================================================================
# Evaluator  (responsibility: EVALUATION only — no generation, no ranking)
# =============================================================================

class CandidateEvaluator:
    """Scores placements from weighted, packing-aware objective terms.

    Lower scores are better. The final score is a weighted sum of
    independent terms (see :class:`ScoreWeights`), each computed by its own
    private method with no knowledge of the others, so new criteria can be
    added without touching existing logic. No term here encodes
    solver-specific or adaptive behavior — weights are static configuration,
    not learned or mutated by this class.
    """

    def __init__(self, weights: Optional[ScoreWeights] = None):
        self.weights = weights or ScoreWeights()

    # -- public API (kept backward compatible: (solution, p, kind) still works)
    def score(
        self,
        solution: Any,
        p: Placement,
        kind: str = "corner",
        context: Optional[_CallContext] = None,
        bay_ctx: Optional[_BayContext] = None,
        block_rect: Optional[Rect] = None,
        candidate_placed: Optional[Any] = None,
    ) -> float:
        w = self.weights
        view = context.view if context is not None else _InstanceView(solution.instance)
        b = context.block if context is not None else view.block(p.block_id)

        # due/preference/load/balance depend only on (bay, block, exit) —
        # never on (x, y, orient_idx) — so `_build_bay_context` computes
        # them exactly once per bay and stashes the sum in `bay_ctx.base_score`.
        # Only fall back to recomputing here when called without a bay_ctx
        # (legacy path / direct unit-testing of `score()`).
        if bay_ctx is not None:
            base = bay_ctx.base_score
        else:
            base = (
                w.due * self._due_penalty_raw(p.exit_time, b)
                + w.preference * self._preference_penalty_raw(b, p.bay_id)
                + w.load * self._load_term_raw(solution, p.bay_id)
                + w.balance * self._balance_term_raw(solution, p.bay_id, b, context)
            )

        placement_rect = block_rect
        obstacles = bay_ctx.present_rects if bay_ctx is not None else self._fallback_obstacles(solution, p)
        if placement_rect is None:
            placement_rect = self._fallback_rect(view, p)
        container = bay_ctx.container if bay_ctx is not None else None
        free_rects = bay_ctx.free_rects if bay_ctx is not None else None

        return base + self._geometry_score(
            w, placement_rect, obstacles, container, free_rects,
            bay_ctx=bay_ctx, candidate_placed=candidate_placed, view=view,
        )

    # -- domain terms: raw (position-independent), cached once per bay ------
    @staticmethod
    def _due_penalty_raw(exit_time: float, b: Dict[str, Any]) -> float:
        return max(0, exit_time - b["due_date"])

    @staticmethod
    def _preference_penalty_raw(b: Dict[str, Any], bay_id: int) -> float:
        return max(b["bay_preferences"]) - b["bay_preferences"][bay_id]

    @staticmethod
    def _load_term_raw(solution: Any, bay_id: int) -> float:
        return solution.state.congestion[bay_id]

    @staticmethod
    def _balance_term_raw(
        solution: Any, bay_id: int, b: Dict[str, Any], context: Optional[_CallContext]
    ) -> float:
        loads = solution.state.workload
        work = loads[bay_id] + b.get("workload", 0)
        if context is not None:
            total = context.workload_total + b.get("workload", 0)
            avg = total / max(1, context.bay_count)
        else:
            total = sum(loads) + b.get("workload", 0)
            avg = total / max(1, len(loads))
        return abs(work - avg)

    # -- Placement-based wrappers (kept for backward compatibility) ---------
    @classmethod
    def _due_penalty(cls, p: Placement, b: Dict[str, Any]) -> float:
        return cls._due_penalty_raw(p.exit_time, b)

    @classmethod
    def _preference_penalty(cls, b: Dict[str, Any], p: Placement) -> float:
        return cls._preference_penalty_raw(b, p.bay_id)

    @classmethod
    def _load_term(cls, solution: Any, p: Placement, b: Dict[str, Any]) -> float:
        return cls._load_term_raw(solution, p.bay_id)

    @classmethod
    def _balance_term(
        cls, solution: Any, p: Placement, b: Dict[str, Any], context: Optional[_CallContext]
    ) -> float:
        return cls._balance_term_raw(solution, p.bay_id, b, context)

    # -- geometry terms: rectangle fallback (used only when exact polygon
    #    geometry is unavailable for this candidate/instance) ---------------
    @staticmethod
    def _geometry_contact(
        rect: Optional[Rect], obstacles: Sequence[Rect], container: Optional[Rect]
    ) -> Tuple[float, float, float]:
        """Returns (contact_score, wall_score, support_ratio).

        This is the legacy AABB-only computation. It remains the fallback
        for callers with no exact geometry available (`candidate_placed`
        is None / `view.exact_geometry_available` is False) -- see
        `_geometry_contact_dispatch` for the routing logic.
        """
        if rect is None:
            return 0.0, 0.0, 0.0
        perimeter = 2 * ((rect[2] - rect[0]) + (rect[3] - rect[1]))
        shared = 0.0
        supported_width = 0.0
        for o in obstacles:
            shared += _shared_edge_length(rect, o)
            if math.isclose(rect[1], o[3], abs_tol=1e-6):
                supported_width += max(0.0, min(rect[2], o[2]) - max(rect[0], o[0]))
        wall_contact = 0.0
        if container is not None:
            x0, y0, x1, y1 = rect
            cx0, cy0, cx1, cy1 = container
            if math.isclose(x0, cx0, abs_tol=1e-6):
                wall_contact += y1 - y0
            if math.isclose(x1, cx1, abs_tol=1e-6):
                wall_contact += y1 - y0
            if math.isclose(y0, cy0, abs_tol=1e-6):
                wall_contact += x1 - x0
        width = rect[2] - rect[0]
        support_ratio = supported_width / width if width > 0 else 0.0
        contact_score = shared / perimeter if perimeter > 0 else 0.0
        return contact_score, wall_contact, support_ratio

    # -- geometry terms: exact polygon versions ------------------------------
    @staticmethod
    def _boundary_intersection_length(a: Optional[Any], b: Optional[Any]) -> float:
        """Length of the shared (zero-area) boundary between two polygons.

        The polygon analogue of `_shared_edge_length`: instead of testing
        whether two AABB edges coincide, this intersects the actual
        exterior boundaries of the two footprints, which is well-defined
        (and non-zero) for non-convex shapes touching along an irregular
        edge -- exactly the case rectangle contact silently misses or
        over-counts.
        """
        if a is None or b is None:
            return 0.0
        try:
            if a.is_empty or b.is_empty:
                return 0.0
            inter = a.boundary.intersection(b.boundary)
            if inter.is_empty:
                return 0.0
            return float(inter.length)
        except Exception:
            return 0.0

    @staticmethod
    def _horizontal_touch_length(a: Optional[Any], b: Optional[Any], at_y: float) -> float:
        """Total horizontal length of the shared boundary between `a` and
        `b` that lies at (approximately) height ``at_y``.

        Used by `_polygon_support` to isolate genuine *resting* contact
        (candidate's lower boundary against a neighbor's upper boundary)
        from side contact, which the perimeter-normalized `contact` term
        already rewards on its own and shouldn't double-count here.
        """
        if a is None or b is None:
            return 0.0
        try:
            if a.is_empty or b.is_empty:
                return 0.0
            inter = a.boundary.intersection(b.boundary)
        except Exception:
            return 0.0
        if inter.is_empty:
            return 0.0
        parts = inter.geoms if hasattr(inter, "geoms") else [inter]
        total = 0.0
        for part in parts:
            coords = list(getattr(part, "coords", []))
            for i in range(len(coords) - 1):
                (x0, y0), (x1, y1) = coords[i], coords[i + 1]
                if abs(y1 - y0) < 1e-6 and math.isclose(y0, at_y, abs_tol=1e-6):
                    total += abs(x1 - x0)
        return total

    @classmethod
    def _polygon_contact_wall_support(
        cls,
        candidate_geom: Optional[Any],
        present_placed: Sequence[Optional[Any]],
        bay_polygon: Optional[Any],
    ) -> Tuple[float, float, float]:
        """Exact-polygon replacement for `_geometry_contact`.

        contact: fraction of the candidate's true perimeter that lies on a
        neighbor's true boundary (any orientation of touching, not just
        axis-aligned edges).
        wall: length of the candidate's true boundary lying on the bay's
        (exactly rectangular) boundary.
        support: fraction of the candidate's *resting* (lowest-y) width
        that is directly backed by a neighbor's boundary at that same
        height -- the polygon analogue of `_shared_support`, restricted to
        horizontal contact at the candidate's own base so side-contact
        isn't double-counted as support.
        """
        if candidate_geom is None or candidate_geom.is_empty:
            return 0.0, 0.0, 0.0
        try:
            perimeter = float(candidate_geom.boundary.length)
        except Exception:
            return 0.0, 0.0, 0.0
        if perimeter <= 0:
            return 0.0, 0.0, 0.0

        minx, miny, maxx, maxy = candidate_geom.bounds
        width = maxx - minx

        shared = 0.0
        supported_width = 0.0
        for pb in present_placed:
            if pb is None:
                continue
            try:
                other = pb.footprint()
            except Exception:
                continue
            shared += cls._boundary_intersection_length(candidate_geom, other)
            supported_width += cls._horizontal_touch_length(candidate_geom, other, miny)

        wall_contact = cls._boundary_intersection_length(candidate_geom, bay_polygon)

        contact_score = shared / perimeter
        support_ratio = supported_width / width if width > 0 else 0.0
        return contact_score, wall_contact, support_ratio

    @classmethod
    def _geometry_contact_dispatch(
        cls,
        rect: Optional[Rect],
        obstacles: Sequence[Rect],
        container: Optional[Rect],
        bay_ctx: Optional[_BayContext],
        candidate_placed: Optional[Any],
    ) -> Tuple[float, float, float]:
        """Routes to the exact-polygon contact/wall/support computation when
        a placed candidate polygon and bay context are available, otherwise
        falls back to the legacy rectangle computation unchanged.
        """
        if candidate_placed is not None and bay_ctx is not None:
            try:
                candidate_geom = candidate_placed.footprint()
            except Exception:
                candidate_geom = None
            if candidate_geom is not None:
                return cls._polygon_contact_wall_support(
                    candidate_geom, bay_ctx.present_placed, bay_ctx.bay_polygon
                )
        return cls._geometry_contact(rect, obstacles, container)

    # -- free-space partition: rectangle fallback ----------------------------
    @staticmethod
    def _remaining_free_rects(
        rect: Rect,
        obstacles: Sequence[Rect],
        container: Rect,
        free_rects: Optional[Sequence[Rect]],
    ) -> List[Rect]:
        """Free-space partition *after* placing ``rect``.

        If the caller already has the obstacle-only free-space partition
        (``free_rects``, cached once per bay in `_BayContext`), extend it by
        splitting around just this one candidate rect — O(len(free_rects)).
        Otherwise (legacy call path with no bay context), fall back to a
        full recomputation from ``obstacles`` — O(len(obstacles)^2), same
        cost as the original implementation.
        """
        if free_rects is not None:
            return _prune_contained(_split_free_by_obstacle(free_rects, rect))
        return _maximal_empty_rects(container, list(obstacles) + [rect])

    # -- free-space partition: exact polygon version -------------------------
    @staticmethod
    def _remaining_free_polygon(free_polygon: Optional[Any], candidate_geom: Optional[Any]) -> Optional[Any]:
        """Exact free-space polygon *after* placing ``candidate_geom``.

        `free_polygon` is `_BayContext.free_polygon` -- the bay's true free
        space given only the *already-present* obstacles, computed once per
        bay (`_build_bay_context`). This method pays only the one remaining
        `.difference()` against the single candidate, mirroring exactly how
        `_remaining_free_rects` extends `free_rects` incrementally rather
        than rebuilding the whole partition per candidate.
        """
        if free_polygon is None or candidate_geom is None:
            return None
        try:
            if free_polygon.is_empty:
                return free_polygon
            return free_polygon.difference(candidate_geom)
        except Exception:
            return None

    @staticmethod
    def _connected_parts(geom: Optional[Any]) -> List[Any]:
        if geom is None:
            return []
        try:
            if geom.is_empty:
                return []
        except Exception:
            return []
        parts = geom.geoms if hasattr(geom, "geoms") else [geom]
        return [p for p in parts if not p.is_empty and p.area > 1e-9]

    @classmethod
    def _fragmentation_from_polygon(cls, remaining: Optional[Any]) -> float:
        """Isoperimetric-deficit sliver score over the connected components
        of the exact remaining free-space polygon -- the polygon
        generalization of `_fragmentation_from_remaining`'s "count rectangle
        parts with aspect ratio > 8". A part with a small area-to-perimeter^2
        ratio (thin, elongated, or notch-shaped) scores close to 1
        (unusable); a compact part scores close to 0.
        """
        parts = cls._connected_parts(remaining)
        if not parts:
            return 0.0
        total = 0.0
        for part in parts:
            try:
                area = float(part.area)
                perim = float(part.boundary.length)
            except Exception:
                continue
            if perim <= 0:
                continue
            compactness = min(1.0, (4.0 * area) / (perim * perim))
            total += 1.0 - compactness
        return total / len(parts)

    @classmethod
    def _dead_space_from_polygon(cls, remaining: Optional[Any], container_area: float) -> float:
        """Fraction of the container rendered practically unusable by this
        placement -- the polygon analogue of `_dead_space_from_remaining`,
        summing the area of every connected free-space component below the
        usability threshold instead of every rectangle below it."""
        if container_area <= 0:
            return 0.0
        parts = cls._connected_parts(remaining)
        if not parts:
            return 0.0
        tiny = sum(p.area for p in parts if 0 < p.area < 0.05 * container_area)
        return tiny / container_area

    @classmethod
    def _fragmentation_from_remaining(cls, remaining: Optional[Sequence[Rect]]) -> float:
        """Rectangle fallback: penalize placements that slice remaining free
        space into slivers, by aspect ratio."""
        if not remaining:
            return 0.0
        sliver = 0
        for r in remaining:
            w, h = r[2] - r[0], r[3] - r[1]
            if w <= 0 or h <= 0:
                continue
            aspect = max(w, h) / max(1e-6, min(w, h))
            if aspect > 8:
                sliver += 1
        return sliver / max(1, len(remaining))

    @staticmethod
    def _dead_space_from_remaining(
        remaining: Optional[Sequence[Rect]], container: Optional[Rect]
    ) -> float:
        """Rectangle fallback: approximate area rendered practically
        unusable by this placement."""
        if not remaining or container is None:
            return 0.0
        container_area = _rect_area(container)
        if container_area <= 0:
            return 0.0
        tiny = sum(_rect_area(r) for r in remaining if 0 < _rect_area(r) < 0.05 * container_area)
        return tiny / container_area

    @classmethod
    def _geometry_score(
        cls,
        w: "ScoreWeights",
        rect: Optional[Rect],
        obstacles: Sequence[Rect],
        container: Optional[Rect],
        free_rects: Optional[Sequence[Rect]],
        bay_ctx: Optional[_BayContext] = None,
        candidate_placed: Optional[Any] = None,
        view: Optional[_InstanceView] = None,
    ) -> float:
        """All geometry-dependent score terms for one placement.

        Routes contact/wall/support and fragmentation/dead-space through
        the exact-polygon computations whenever `candidate_placed` (the
        candidate's placed exact polygon) and `bay_ctx` (carrying the bay's
        cached `present_placed`, `bay_polygon`, and `free_polygon`) are
        available; otherwise falls back unchanged to the legacy rectangle
        computations. free-area / density always use exact polygon area
        when `candidate_placed`/`bay_ctx.present_polygon_area` are
        available (an O(1) swap of the area operand, no fallback needed
        beyond the rect area already carried by `bay_ctx.container_area`
        and `_rect_area(rect)`), and fall back to rectangle area otherwise.

        `_remaining_free_polygon` (the free-space polygon *after* this
        placement) is the one expensive exact-geometry computation here —
        computed once and shared by both `fragmentation` and `dead_space`,
        exactly as the rectangle version already shares
        `_remaining_free_rects` between its two terms.
        """
        contact_term, wall_term, support_term = cls._geometry_contact_dispatch(
            rect, obstacles, container, bay_ctx, candidate_placed
        )

        candidate_geom = None
        if candidate_placed is not None:
            try:
                candidate_geom = candidate_placed.footprint()
            except Exception:
                candidate_geom = None

        use_polygon_free_space = (
            bay_ctx is not None
            and bay_ctx.free_polygon is not None
            and candidate_geom is not None
        )

        if use_polygon_free_space:
            remaining_poly = cls._remaining_free_polygon(bay_ctx.free_polygon, candidate_geom)
            fragmentation_term = cls._fragmentation_from_polygon(remaining_poly)
            dead_space_term = cls._dead_space_from_polygon(remaining_poly, bay_ctx.container_area)
        else:
            remaining_rects: Optional[List[Rect]] = None
            if rect is not None and container is not None:
                remaining_rects = cls._remaining_free_rects(rect, obstacles, container, free_rects)
            fragmentation_term = cls._fragmentation_from_remaining(remaining_rects)
            dead_space_term = cls._dead_space_from_remaining(remaining_rects, container)

        free_area_term = cls._free_area_score(rect, container, bay_ctx, candidate_geom)
        density_term = cls._density_score(rect, obstacles, container, bay_ctx, candidate_geom)

        return (
            -w.contact * contact_term
            - w.support * support_term
            - w.wall * wall_term
            + w.fragmentation * fragmentation_term
            + w.dead_space * dead_space_term
            - w.free_area * free_area_term
            - w.density * density_term
        )

    # -- kept for backward compatibility (each recomputes `remaining`; the
    #    fast path is `_geometry_score`, which computes it once) -----------
    @classmethod
    def _fragmentation_score(
        cls,
        rect: Optional[Rect],
        obstacles: Sequence[Rect],
        container: Optional[Rect],
        free_rects: Optional[Sequence[Rect]],
    ) -> float:
        if rect is None or container is None:
            return 0.0
        remaining = cls._remaining_free_rects(rect, obstacles, container, free_rects)
        return cls._fragmentation_from_remaining(remaining)

    @classmethod
    def _dead_space_score(
        cls,
        rect: Optional[Rect],
        obstacles: Sequence[Rect],
        container: Optional[Rect],
        free_rects: Optional[Sequence[Rect]],
    ) -> float:
        if rect is None or container is None:
            return 0.0
        remaining = cls._remaining_free_rects(rect, obstacles, container, free_rects)
        return cls._dead_space_from_remaining(remaining, container)

    @staticmethod
    def _free_area_score(
        rect: Optional[Rect],
        container: Optional[Rect],
        bay_ctx: Optional[_BayContext] = None,
        candidate_geom: Optional[Any] = None,
    ) -> float:
        """Remaining usable free area after placement (larger is better).

        Uses exact polygon area for both the container-area denominator and
        the placed-area numerator whenever `bay_ctx` (carrying
        `present_polygon_area`) and `candidate_geom` are available;
        otherwise falls back to rectangle area, unchanged.
        """
        if bay_ctx is not None and candidate_geom is not None:
            container_area = bay_ctx.container_area
            if container_area <= 0:
                return 0.0
            try:
                candidate_area = float(candidate_geom.area)
            except Exception:
                candidate_area = _rect_area(rect) if rect is not None else 0.0
            used = bay_ctx.present_polygon_area + candidate_area
            remaining_area = max(0.0, container_area - used)
            return remaining_area / container_area

        if rect is None or container is None:
            return 0.0
        container_area = _rect_area(container)
        if container_area <= 0:
            return 0.0
        remaining_area = max(0.0, container_area - _rect_area(rect))
        return remaining_area / container_area

    @staticmethod
    def _density_score(
        rect: Optional[Rect],
        obstacles: Sequence[Rect],
        container: Optional[Rect],
        bay_ctx: Optional[_BayContext] = None,
        candidate_geom: Optional[Any] = None,
    ) -> float:
        """Packing density achieved in the bay once this block is placed.

        Same exact-area / rectangle-area split as `_free_area_score`, using
        the same shared `bay_ctx.present_polygon_area` running sum so the
        two terms never disagree about how much area is actually occupied.
        """
        if bay_ctx is not None and candidate_geom is not None:
            container_area = bay_ctx.container_area
            if container_area <= 0:
                return 0.0
            try:
                candidate_area = float(candidate_geom.area)
            except Exception:
                candidate_area = _rect_area(rect) if rect is not None else 0.0
            used = bay_ctx.present_polygon_area + candidate_area
            return min(1.0, used / container_area)

        if rect is None or container is None:
            return 0.0
        container_area = _rect_area(container)
        if container_area <= 0:
            return 0.0
        used = sum(_rect_area(o) for o in obstacles) + _rect_area(rect)
        return min(1.0, used / container_area)

    # -- legacy fallbacks (only reached when called without bay_ctx/context) --
    @staticmethod
    def _fallback_obstacles(solution: Any, p: Placement) -> List[Rect]:
        occ = getattr(solution.state, "bay_occupancy", {}).get(p.bay_id, [])
        out = []
        for q in occ:
            if q.entry_time < p.exit_time and p.entry_time < q.exit_time:
                out.append((q.x, q.y, q.x + 1, q.y + 1))
        return out

    @staticmethod
    def _fallback_rect(view: _InstanceView, p: Placement) -> Rect:
        try:
            local = view.local_block_rect(p.block_id, p.orient_idx)
            return (local[0] + p.x, local[1] + p.y, local[2] + p.x, local[3] + p.y)
        except Exception:
            return (p.x, p.y, p.x + 1, p.y + 1)


# =============================================================================
# Incremental dominance filtering
# =============================================================================

class _CutoffTracker:
    """Tracks the score of the current worst-kept candidate so generation
    can discard obviously inferior points *before* scoring them.

    Once at least `budget` candidates have been fully evaluated, `value`
    holds the score of the budget-th best one seen so far. A new point can
    then be cheaply bounded (see `CandidateGenerator._evaluate_tier_points`):
    if even its best-possible full score can't beat `value`, it's dominated
    by what's already been kept and the expensive part of evaluation
    (the free-space split behind fragmentation/dead-space/density) is
    skipped for it entirely — this is the "incremental dominance filtering"
    replacing exhaustive evaluate-then-sort.
    """

    __slots__ = ("budget", "oversample", "value", "active")

    def __init__(self, budget: int, oversample: float):
        self.budget = max(1, budget)
        self.oversample = max(1.0, oversample)
        self.value: Optional[float] = None
        self.active = False

    def trim(self, results: List[Candidate]) -> None:
        """Sort+truncate `results` in place and refresh the cutoff value.

        Called periodically (not after every single append) so the O(n log n)
        sort cost stays amortized rather than per-candidate.
        """
        cap = max(self.budget, int(self.budget * self.oversample))
        if len(results) < self.budget:
            return
        results.sort(key=lambda c: c.score)
        if len(results) > cap:
            del results[cap:]
        self.value = results[self.budget - 1].score
        self.active = True


# =============================================================================
# Candidate generator  (responsibility: GENERATION, then hands off to
# evaluation, then performs RANKING — see `generate()` at the bottom)
# =============================================================================

class CandidateGenerator:
    """Produces bounded, priority-ordered placement candidates — anytime.

    Candidates are generated tier-by-tier in priority order:

        touching -> skyline -> corner -> MER -> gap -> random

    and generation stops as soon as any of the following becomes true,
    whichever comes first:

      * the adaptive candidate budget (`AdaptiveBudget.total`) is reached,
      * the wall-clock deadline passed via `time_budget`/`deadline` to
        `generate()` has been hit, or
      * every tier has been exhausted.

    Earlier tiers (touching, skyline, corner) are cheap and already
    geometry-aware, so in the common case they alone satisfy the budget
    and the expensive tiers are never generated at all. MER — the most
    expensive tier — only runs when touching+skyline didn't produce
    enough candidates. Whatever has been found by the time generation
    stops is a valid, fully ranked candidate list; it may just be shorter
    than requested under time pressure. That's the anytime property.
    """

    # Hard cap on how many times a candidate's EXIT may be postponed while
    # searching for a day check_exit() succeeds on. Bounds the search so a
    # permanently-obstructed exit can't spin forever; such a candidate is
    # simply rejected once the cap is hit.
    _MAX_EXIT_POSTPONE_ATTEMPTS: int = 64

    def __init__(
        self,
        evaluator: Optional[CandidateEvaluator] = None,
        seed: Optional[int] = None,
        limits: Optional[GenerationLimits] = None,
        adaptive: Optional[AdaptiveConfig] = None,
        temporal: Optional[TemporalSearchConfig] = None,
    ):
        self.evaluator = evaluator or CandidateEvaluator()
        self.rng = random.Random(seed)
        self.limits = limits or GenerationLimits()
        self.adaptive = adaptive or AdaptiveConfig()
        self.temporal = temporal or TemporalSearchConfig()
        self._view: Optional[_InstanceView] = None
        self._view_key: Optional[Any] = None

        # Backward-compatible plain attributes (kept in sync with self.limits).
        self.max_candidates = self.limits.total
        self.touching_candidates = self.limits.touching
        self.skyline_candidates = self.limits.skyline
        self.mer_candidates = self.limits.mer
        self.random_candidates = self.limits.random

        # -- perf: session-level (generator-lifetime) caches, keyed so they
        # invalidate themselves automatically -------------------------------
        # `generate()` is typically called many times in a row by the repair
        # operator -- once per block being reinserted, sometimes several
        # times for the *same* block as other insertions change occupancy
        # around it. Previously each such call rebuilt bay geometry (the
        # free-rectangle partition, exact-polygon union/difference, base
        # score) from scratch, and worse: because `generate()` never passed
        # a `bay_ctx_cache`, `_cached_bay_context` skipped caching entirely
        # even *within* one call, so a single `generate()` call revisiting
        # the same bay across multiple orientations/tiers rebuilt that bay's
        # context once per visit instead of once total. That's what made
        # `_build_bay_context` (the expensive part -- polygon union/
        # difference) the dominant repair-time cost.
        #
        # These three caches now live on the generator itself (not a fresh
        # per-call dict) and are used automatically whenever a caller
        # doesn't supply its own (see `_generate_impl`). Correctness is
        # preserved because every key already includes the occupancy
        # signature (see `_occupancy_signature`) — the moment a block is
        # placed/removed, the signature for the bays it touches changes and
        # a fresh entry is built; bays untouched by that change keep
        # reusing their cached entry, exactly like a correct memoization
        # table. `id(view)` and `block_id` are included so entries never
        # bleed across a different solved instance or a different block's
        # (block-specific) base score.
        self._session_bay_ctx_cache: Dict[Tuple[Any, int, int, Any, float], _BayContext] = {}
        self._session_infeasible_cache: set = set()
        self._session_zero_sig_cache: set = set()
        # Soft caps so a very long ALNS run can't grow these unboundedly;
        # purely a memory safety net -- exceeding the cap just clears the
        # cache (next lookups rebuild, same as a cold start) rather than
        # ever returning something wrong.
        self._SESSION_CACHE_CAP: int = 20000

        # -- perf: static geometry cache, valid for the lifetime of this
        # generator (keyed by instance identity, so a new instance never
        # sees stale bounds from a previous one) --------------------------
        # `(view_id, block_id, j, o) -> (lo_x, hi_x, lo_y, hi_y)`. Origin
        # bounds are a pure function of static geometry (bay size, block
        # footprint at orientation `o`) -- independent of occupancy, entry
        # time, or which `generate()`/`generate_over_horizon()` call is
        # asking. Computed once, reused forever after (see Goal 6).
        self._bounds_cache: Dict[Tuple[int, int, int, int], Tuple[int, int, int, int]] = {}

        # -- perf: optional debug timing (Goal 10). Off by default; flip
        # `generator.debug_timing = True` to have `generate()` /
        # `generate_over_horizon()` print a per-call breakdown of where
        # time went (bay context, temporal search, tier generation,
        # geometry/crane checks, evaluation, sorting).
        self.debug_timing: bool = False
        self._timing_stats: Dict[str, float] = {}
        self._timing_counts: Dict[str, int] = {}
        # Dimensionless event counters (cache hits/misses, etc.) -- see
        # `_count`. Separate from `_timing_stats` because these events have
        # no duration of their own.
        self._counter_stats: Dict[str, int] = {}

    # -- instance-view management --------------------------------------------
    def _view_for(self, instance: Any) -> _InstanceView:
        key = id(instance)
        if self._view is None or self._view_key != key:
            self._view = _InstanceView(instance)
            self._view_key = key
        return self._view

    def _origin_bounds(
        self, view: _InstanceView, block_id: int, j: int, o: int
    ) -> Tuple[int, int, int, int]:
        bay = view.bay(j)
        x0, y0, x1, y1 = view.local_block_rect(block_id, o)
        return (
            math.ceil(-x0),
            math.floor(bay.width - x1),
            math.ceil(-y0),
            math.floor(bay.height - y1),
        )

    def _cached_origin_bounds(
        self, view: _InstanceView, block_id: int, j: int, o: int
    ) -> Tuple[int, int, int, int]:
        """Memoized `_origin_bounds`.

        Bounds depend only on static geometry (bay `j`'s size and block
        `block_id`'s footprint at orientation `o`), never on occupancy or
        time, so they are safe to cache for the lifetime of this generator
        and reused across every bay/orientation/entry-time combination —
        including across separate `generate()` calls issued by the same
        `generate_over_horizon()` temporal sweep (Goal 6).
        """
        key = (id(view), block_id, j, o)
        cached = self._bounds_cache.get(key)
        if cached is None:
            self._count("bounds_cache_miss")
            cached = self._origin_bounds(view, block_id, j, o)
            self._bounds_cache[key] = cached
        else:
            self._count("bounds_cache_hit")
        return cached

    # -- perf: optional debug timing (Goal 16) --------------------------------
    def _time_start(self) -> float:
        return time.perf_counter() if self.debug_timing else 0.0

    def _time_add(self, label: str, start: float) -> None:
        if not self.debug_timing:
            return
        dt = time.perf_counter() - start
        self._timing_stats[label] = self._timing_stats.get(label, 0.0) + dt
        self._timing_counts[label] = self._timing_counts.get(label, 0) + 1

    def _count(self, label: str, n: int = 1) -> None:
        """Bump a dimensionless counter (cache hits/misses and similar
        events that have no meaningful duration of their own). Kept in a
        separate dict from `_timing_stats` so `_time_report` can print
        timings and counters in visually distinct sections; a no-op unless
        `debug_timing` is on, matching `_time_add`'s zero-overhead-by-
        default behavior.
        """
        if not self.debug_timing:
            return
        self._counter_stats[label] = self._counter_stats.get(label, 0) + n

    def _time_report(self, header: str) -> None:
        if not self.debug_timing or not (self._timing_stats or self._counter_stats):
            return
        parts = ", ".join(
            f"{label}={self._timing_stats[label]:.4f}s(x{self._timing_counts[label]})"
            for label in sorted(self._timing_stats)
        )
        if parts:
            print(f"[timing] {header}: {parts}")
        if self._counter_stats:
            counters = ", ".join(
                f"{label}={self._counter_stats[label]}" for label in sorted(self._counter_stats)
            )
            print(f"[counters] {header}: {counters}")

    # -- call-level context ---------------------------------------------------
    def _build_call_context(self, solution: Any, view: _InstanceView, block_id: int) -> _CallContext:
        loads = solution.state.workload
        congestion = solution.state.congestion
        return _CallContext(
            view=view,
            block=view.block(block_id),
            block_id=block_id,
            workload_total=float(sum(loads)),
            workload_avg=float(sum(loads)) / max(1, len(loads)),
            congestion_total=float(sum(congestion)),
            bay_count=len(loads),
        )

    def _build_bay_context(
        self,
        view: _InstanceView,
        solution: Any,
        j: int,
        entry: float,
        exit: float,
        block: Dict[str, Any],
        call_ctx: _CallContext,
    ) -> _BayContext:
        """Build (and the caller lazily caches) all per-bay state for this
        `generate()` call: geometry (`present_rects`/`free_rects`, and now
        their exact-polygon counterparts `present_polygon_area`/
        `free_polygon`) *and* the position-independent score terms
        (`base_score`). All of it is computed exactly once per bay actually
        visited — and under the anytime budget, many bays may never be
        visited at all.
        """
        bay = view.bay(j)
        occupancy = solution.state.bay_occupancy[j]
        present: List[Block] = []
        present_rects: List[Rect] = []
        present_placed: List[Any] = []
        exact_ok = view.exact_geometry_available
        present_polygon_area = 0.0
        for q in occupancy:
            if entry < q.exit_time and q.entry_time < exit:
                blk = Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx)
                present.append(blk)
                present_rects.append(blk.bounding_rect())
                if exact_ok:
                    pb = _placed_block(view, q.block_id, q.orient_idx, q.x, q.y)
                    present_placed.append(pb)
                    present_polygon_area += view.footprint_area(q.block_id, q.orient_idx)
        container = (0.0, 0.0, float(bay.width), float(bay.height))
        container_area = _rect_area(container)
        # Computed once per bay per generate() call, independent of block
        # orientation, and reused by every orientation loop iteration below
        # as well as by every candidate's fragmentation/dead-space scoring.
        free_rects = sorted(
            _maximal_empty_rects(container, present_rects), key=_rect_area, reverse=True
        )

        # -- exact-polygon bay geometry (degrades to None on any failure) ---
        bay_polygon, bay_polygon_prepared = (None, None)
        free_polygon, free_polygon_prepared = (None, None)
        if exact_ok and _shapely_box is not None:
            try:
                bay_polygon, bay_polygon_prepared = view.bay_polygon(j)
            except Exception:
                bay_polygon, bay_polygon_prepared = (None, None)
            if bay_polygon is not None:
                try:
                    neighbor_polys = [pb.footprint() for pb in present_placed if pb is not None]
                    if neighbor_polys:
                        occupied = neighbor_polys[0]
                        for poly in neighbor_polys[1:]:
                            occupied = occupied.union(poly)
                        free_polygon = bay_polygon.difference(occupied)
                    else:
                        free_polygon = bay_polygon
                    if free_polygon is not None:
                        free_polygon_prepared = _shapely_prep(free_polygon)
                except Exception:
                    free_polygon, free_polygon_prepared = (None, None)

        w = self.evaluator.weights
        base_score = (
            w.due * self.evaluator._due_penalty_raw(exit, block)
            + w.preference * self.evaluator._preference_penalty_raw(block, j)
            + w.load * self.evaluator._load_term_raw(solution, j)
            + w.balance * self.evaluator._balance_term_raw(solution, j, block, call_ctx)
        )

        return _BayContext(
            bay=bay,
            present=present,
            present_rects=present_rects,
            container=container,
            container_area=container_area,
            free_rects=free_rects,
            base_score=base_score,
            present_placed=present_placed,
            bay_polygon=bay_polygon,
            bay_polygon_prepared=bay_polygon_prepared,
            present_polygon_area=present_polygon_area,
            free_polygon=free_polygon,
            free_polygon_prepared=free_polygon_prepared,
        )

    # -- perf: incremental temporal search support (Goal 3 / Goal 6) ---------
    @staticmethod
    def _occupancy_signature(
        solution: Any, j: int, entry: float, exit: float
    ) -> Tuple[Tuple[int, float, float, float, float, int], ...]:
        """Cheap fingerprint of "who is physically present in bay `j` during
        [entry, exit)" -- the exact same predicate `_build_bay_context` uses
        to populate `present`/`present_rects`/`present_placed`.

        Two different ENTRY-time probes in `generate_over_horizon` very
        often see *identical* occupancy for a given bay (nothing entered or
        exited between them) even though `entry`/`exit` themselves differ.
        When the signature matches a previously built `_BayContext`, the
        (expensive) free-rectangle partition, polygon union/difference, and
        base score can be reused verbatim instead of recomputed -- this is
        what lets `generate_over_horizon` avoid rebuilding bay geometry from
        scratch on every temporal probe.
        """
        occupancy = solution.state.bay_occupancy[j]
        sig = tuple(
            sorted(
                (q.block_id, q.x, q.y, q.entry_time, q.exit_time, q.orient_idx)
                for q in occupancy
                if entry < q.exit_time and q.entry_time < exit
            )
        )
        return sig

    def _cached_bay_context(
        self,
        view: _InstanceView,
        solution: Any,
        j: int,
        entry: float,
        exit: float,
        block: Dict[str, Any],
        call_ctx: _CallContext,
        bay_ctx_cache: Optional[Dict[Tuple[Any, int, int, Any, float], _BayContext]],
    ) -> _BayContext:
        """`_build_bay_context`, memoized by (view, block, bay, occupancy
        signature, exit).

        `bay_ctx_cache` is owned by the caller. By default (see
        `_generate_impl`) this is the generator's own persistent
        `_session_bay_ctx_cache`, so identical occupancy windows are only
        ever built once *across the whole run* -- not just within one
        `generate()`/`generate_over_horizon()` call -- which is what lets
        a repair pass calling `generate()` many times in a row (once per
        block reinserted) skip rebuilding bay geometry for every bay that
        wasn't touched by the most recent placement. `None` disables
        caching and behaves exactly like calling `_build_bay_context`
        directly.
        """
        if bay_ctx_cache is None:
            return self._build_bay_context(view, solution, j, entry, exit, block, call_ctx)
        t0 = self._time_start()
        sig = self._occupancy_signature(solution, j, entry, exit)
        # `exit` also feeds `base_score`'s due-date term (via
        # `_due_penalty_raw(exit, block)`), so it must be part of the key
        # even when occupancy is identical -- two probes with the same
        # neighbors but different candidate exit times legitimately have
        # different base scores. `id(view)`/`block_id` are included because
        # this cache is now commonly shared across many `generate()` calls
        # for potentially different blocks and (in principle) different
        # solved instances -- without them, one block's base score could
        # be silently served for another.
        key = (id(view), call_ctx.block_id, j, sig, round(exit, 6))
        self._time_add("bay_ctx_signature", t0)
        ctx = bay_ctx_cache.get(key)
        if ctx is not None:
            self._count("bay_ctx_cache_hit")
            return ctx
        self._count("bay_ctx_cache_miss")
        t1 = self._time_start()
        ctx = self._build_bay_context(view, solution, j, entry, exit, block, call_ctx)
        self._time_add("bay_ctx_build", t1)
        if len(bay_ctx_cache) >= self._SESSION_CACHE_CAP:
            # Memory safety net only -- performance regresses to a cold
            # start for this cache, nothing becomes incorrect.
            bay_ctx_cache.clear()
        bay_ctx_cache[key] = ctx
        return ctx

    # -- dedicated candidate-position generators ------------------------------
    def _generate_corner_candidates(self, bounds: Tuple[int, int, int, int]) -> List[Point3]:
        lx, hx, ly, hy = bounds
        return [
            (lx, ly, CandidateKind.CORNER.value),
            (hx, ly, CandidateKind.CORNER.value),
            (lx, hy, CandidateKind.CORNER.value),
            (hx, hy, CandidateKind.CORNER.value),
        ]

    def _generate_wall_candidates(self, bounds: Tuple[int, int, int, int]) -> List[Point3]:
        lx, hx, ly, hy = bounds
        mx, my = (lx + hx) // 2, (ly + hy) // 2
        return [
            (mx, ly, CandidateKind.WALL.value),
            (mx, hy, CandidateKind.WALL.value),
            (lx, my, CandidateKind.WALL.value),
            (hx, my, CandidateKind.WALL.value),
        ]

    def _generate_random_candidates(
        self, bounds: Tuple[int, int, int, int], count: Optional[int] = None
    ) -> List[Point3]:
        lx, hx, ly, hy = bounds
        n = self.limits.random if count is None else count
        return [
            (self.rng.randint(lx, hx), self.rng.randint(ly, hy), CandidateKind.RANDOM.value)
            for _ in range(n)
        ]

    def _generate_exact_touch_points(
        self,
        view: "_InstanceView",
        block_id: int,
        o: int,
        bounds: Tuple[int, int, int, int],
        present_placed: Sequence[Optional["PlacedBlock"]],
    ) -> List[Point3]:
        """Vertex-to-vertex contact candidates from *exact* polygon
        boundaries (a bounded translational no-fit-polygon move).

        For each obstacle, the incoming block's footprint is translated so
        that one of its own vertices lands exactly on one of the obstacle's
        "extreme" vertices (leftmost/rightmost/bottommost/topmost) --
        cheap, O(#obstacles) rather than O(#obstacle_vertices), while still
        reaching the tight, interlocking positions a rectangle-only
        touching tier can never propose (irregular/non-convex footprints
        whose AABBs overlap but whose actual layers do not -- exactly
        Figure 7(a) of the problem statement). Every point produced here is
        re-validated exactly (see `_rect_and_exact_blocked`) before it's
        kept, so a bad guess here costs nothing beyond the check itself.
        """
        if not view.exact_geometry_available:
            return []
        geom = view.block_geometry(block_id)
        if geom is None:
            return []
        block_coords = _exterior_vertices(geom.orientation(o).footprint)
        if not block_coords:
            return []
        lx, hx, ly, hy = bounds
        out: List[Point3] = []
        for pb in present_placed:
            if pb is None:
                continue
            obs_coords = _exterior_vertices(pb.footprint())
            if not obs_coords:
                continue
            extremes = {
                min(obs_coords, key=lambda p: p[0]),
                max(obs_coords, key=lambda p: p[0]),
                min(obs_coords, key=lambda p: p[1]),
                max(obs_coords, key=lambda p: p[1]),
            }
            for (ox, oy) in extremes:
                for (bx, by) in block_coords:
                    x = int(round(ox - bx))
                    y = int(round(oy - by))
                    if lx <= x <= hx and ly <= y <= hy:
                        out.append((x, y, CandidateKind.TOUCHING.value))
        return out

    def _generate_touching_candidates(
        self,
        bounds: Tuple[int, int, int, int],
        local_rect: Rect,
        obstacle_rects: Sequence[Rect],
        *,
        view: Optional["_InstanceView"] = None,
        block_id: Optional[int] = None,
        o: Optional[int] = None,
        present_placed: Optional[Sequence[Optional["PlacedBlock"]]] = None,
    ) -> List[Point3]:
        """Geometry-aware contact generation: align edges & outside corners
        of AABBs (cheap, always run), plus -- when exact polygon geometry
        is available -- vertex-to-vertex contacts from the blocks' real,
        possibly non-convex footprints (`_generate_exact_touch_points`).
        Every point from either source is filtered the same way: an AABB
        overlap only ever instantly *clears* a point; an actual rect
        overlap escalates to an exact per-layer polygon test rather than
        an automatic rejection (see `_rect_and_exact_blocked`).
        """
        lx, hx, ly, hy = bounds
        bx0, by0, bx1, by1 = local_rect
        w, h = bx1 - bx0, by1 - by0
        out: List[Point3] = []
        for (ox0, oy0, ox1, oy1) in obstacle_rects:
            xs_touch = {ox1 - bx0, ox0 - bx1}          # left / right edge contact
            ys_touch = {oy1 - by0, oy0 - by1}          # bottom / top edge contact
            xs_align = {ox0 - bx0, ox1 - bx1, ((ox0 + ox1) - w) / 2.0}
            ys_align = {oy0 - by0, oy1 - by1, ((oy0 + oy1) - h) / 2.0}
            # edge contacts: touch one axis exactly, slide along the other
            for x in xs_touch:
                for y in ys_align:
                    out.append((x, y, CandidateKind.TOUCHING.value))
            for y in ys_touch:
                for x in xs_align:
                    out.append((x, y, CandidateKind.TOUCHING.value))
            # outside corners: touch both axes exactly (point contact)
            for x in xs_touch:
                for y in ys_touch:
                    out.append((x, y, CandidateKind.TOUCHING.value))
        if view is not None and block_id is not None and o is not None and present_placed:
            out.extend(
                self._generate_exact_touch_points(view, block_id, o, bounds, present_placed)
            )
        filtered = []
        seen_xy: set = set()
        for x, y, k in out:
            # Placements must be integer-valued (see problem statement §2); the
            # geometric contact math above can yield fractional midpoints
            # (e.g. via the "/2.0" centering terms), so snap to the nearest
            # integer here and re-validate against obstacles at that integer
            # position rather than letting fractional coordinates leak into
            # Placement / the spatial index downstream.
            x = int(round(x))
            y = int(round(y))
            if not (lx <= x <= hx and ly <= y <= hy):
                continue
            if (x, y) in seen_xy:
                continue
            rect = (x + bx0, y + by0, x + bx1, y + by1)
            if _rect_and_exact_blocked(rect, obstacle_rects, view, block_id, o, x, y, present_placed):
                continue
            seen_xy.add((x, y))
            filtered.append((x, y, k))
        return filtered[: self.limits.touching]

    def _generate_skyline_candidates(
        self,
        bounds: Tuple[int, int, int, int],
        local_rect: Rect,
        obstacle_rects: Sequence[Rect],
        *,
        view: Optional["_InstanceView"] = None,
        block_id: Optional[int] = None,
        o: Optional[int] = None,
        present_placed: Optional[Sequence[Optional["PlacedBlock"]]] = None,
    ) -> List[Point3]:
        """Real skyline: upper support surface with multiple breakpoints.

        The support surface itself is still derived from AABBs (cheap and a
        reasonable heuristic for "resting height"), but whether a resulting
        seat is actually free is decided the same exact-aware way as
        `_generate_touching_candidates`: an AABB overlap only clears a seat
        instantly, never rejects one outright once obstacles are irregular
        polygons (see `_rect_and_exact_blocked`).
        """
        lx, hx, ly, hy = bounds
        bx0, by0, bx1, by1 = local_rect
        width = bx1 - bx0
        if width <= 0:
            return []
        xs = {lx, hx}
        for (ox0, oy0, ox1, oy1) in obstacle_rects:
            xs.add(ox0 - bx0)
            xs.add(ox1 - bx1)
        candidates: List[Point3] = []
        seen_xy: set = set()
        for x_raw in xs:
            if not (lx <= x_raw <= hx):
                continue
            left, right = x_raw + bx0, x_raw + bx1
            support_y = 0.0
            for (ox0, oy0, ox1, oy1) in obstacle_rects:
                if ox0 < right and left < ox1 and oy1 > support_y:
                    support_y = oy1
            y_raw = support_y - by0

            # Placements must be integer-valued (see problem statement §2;
            # same rule `_generate_touching_candidates` snaps to). The
            # support-surface math above (obstacle-edge deltas, resting
            # height from obstacle top edges) can yield fractional x/y --
            # e.g. when a neighboring block's own edges are fractional --
            # so snap here and re-validate blocked-ness at the *integer*
            # position rather than letting a fractional (x, y) that was
            # only ever checked at its unrounded position leak into
            # Placement. Left unfixed, a candidate cleared here at, say,
            # x=12.6 gets rounded to x=13 by the time it's a committed
            # assignment (see utils.py's `int(round(a["x"]))` in Stage 4/5),
            # which can newly clip a neighbor that was never checked at
            # that shifted position -- a static collision construction
            # never sees but the offline validator does.
            x = int(round(x_raw))
            y = int(round(y_raw))
            if not (lx <= x <= hx and ly <= y <= hy):
                continue
            if (x, y) in seen_xy:
                continue
            rect = (x + bx0, y + by0, x + bx1, y + by1)
            if _rect_and_exact_blocked(
                rect, obstacle_rects, view, block_id, o, x, y, present_placed
            ):
                continue
            seen_xy.add((x, y))
            candidates.append((x, y, CandidateKind.SKYLINE.value))
        # prefer maximum support (wide, low) and minimal fragmentation
        candidates.sort(key=lambda c: (c[1], -_shared_support(c, obstacle_rects, local_rect)))
        return candidates[: self.limits.skyline]

    def _generate_mer_candidates(
        self,
        bounds: Tuple[int, int, int, int],
        local_rect: Rect,
        mer_rects: Sequence[Rect],
        obstacle_rects: Sequence[Rect],
        *,
        free_polygon: Optional[Any] = None,
        view: Optional["_InstanceView"] = None,
        block_id: Optional[int] = None,
        o: Optional[int] = None,
        present_placed: Optional[Sequence[Optional["PlacedBlock"]]] = None,
    ) -> List[Point3]:
        """Corners / centers of maximal empty rectangles that fit the block.

        When the bay's exact free-space polygon (`free_polygon`, i.e.
        `_BayContext.free_polygon`) is available, candidates are instead
        drawn from the minimum rotated bounding rectangle of each connected
        component of that polygon -- this is what lets MER reach genuine
        free pockets *inside* a concave neighbor's footprint, which the
        rectangle partition ``mer_rects`` structurally cannot represent
        (a concave obstacle's AABB already swallows its own concavity).
        ``mer_rects`` remains the fallback whenever exact free-space
        geometry isn't available, unchanged from before.
        """
        if free_polygon is not None:
            poly_points = self._generate_mer_candidates_from_polygon(
                bounds, local_rect, free_polygon,
                obstacle_rects, view=view, block_id=block_id, o=o, present_placed=present_placed,
            )
            if poly_points:
                return poly_points
        lx, hx, ly, hy = bounds
        bx0, by0, bx1, by1 = local_rect
        w, h = bx1 - bx0, by1 - by0
        out: List[Point3] = []
        seen_xy: set = set()
        for r in mer_rects:
            rw, rh = r[2] - r[0], r[3] - r[1]
            if rw < w or rh < h:
                continue
            corners_xy = [
                (r[0], r[1]),
                (r[2] - w, r[1]),
                (r[0], r[3] - h),
                (r[2] - w, r[3] - h),
                ((r[0] + r[2] - w) / 2.0, (r[1] + r[3] - h) / 2.0),
            ]
            for cx, cy in corners_xy:
                # Rounding a fractional MER-rect corner to the nearest
                # integer (placements must be integer-valued; see the same
                # note in `_generate_touching_candidates`) can shift the
                # block by up to 0.5 units in each axis -- enough to newly
                # clip an obstacle the *unrounded* corner never touched.
                # Re-validate at the rounded position rather than trusting
                # "came from inside a maximal empty rectangle" to still
                # hold true post-rounding.
                x, y = int(round(cx - bx0)), int(round(cy - by0))
                if not (lx <= x <= hx and ly <= y <= hy):
                    continue
                if (x, y) in seen_xy:
                    continue
                rect = (x + bx0, y + by0, x + bx1, y + by1)
                if _rect_and_exact_blocked(rect, obstacle_rects, view, block_id, o, x, y, present_placed):
                    continue
                seen_xy.add((x, y))
                out.append((x, y, CandidateKind.MER.value))
        return out[: self.limits.mer]

    def _generate_mer_candidates_from_polygon(
        self,
        bounds: Tuple[int, int, int, int],
        local_rect: Rect,
        free_polygon: Any,
        obstacle_rects: Sequence[Rect],
        *,
        view: Optional["_InstanceView"] = None,
        block_id: Optional[int] = None,
        o: Optional[int] = None,
        present_placed: Optional[Sequence[Optional["PlacedBlock"]]] = None,
    ) -> List[Point3]:
        """MER candidates drawn from the exact free-space polygon's
        connected components, via each component's minimum rotated bounding
        rectangle -- the polygon generalization of "corners/center of a
        maximal empty rectangle" for a non-rectangular free region.
        """
        lx, hx, ly, hy = bounds
        bx0, by0, bx1, by1 = local_rect
        w, h = bx1 - bx0, by1 - by0
        if w <= 0 or h <= 0:
            return []
        try:
            parts = free_polygon.geoms if hasattr(free_polygon, "geoms") else [free_polygon]
        except Exception:
            return []
        out: List[Point3] = []
        seen_xy: set = set()
        for part in parts:
            try:
                if part.is_empty or part.area <= 1e-9:
                    continue
                mrr = part.minimum_rotated_rectangle
                rx0, ry0, rx1, ry1 = mrr.bounds
            except Exception:
                continue
            rw, rh = rx1 - rx0, ry1 - ry0
            if rw < w or rh < h:
                continue
            corners_xy = [
                (rx0, ry0),
                (rx1 - w, ry0),
                (rx0, ry1 - h),
                (rx1 - w, ry1 - h),
                ((rx0 + rx1 - w) / 2.0, (ry0 + ry1 - h) / 2.0),
            ]
            for cx, cy in corners_xy:
                # Same rounding-then-revalidate rule as the rect-based path
                # above: a `minimum_rotated_rectangle` corner is essentially
                # always fractional, and the free-space polygon it was
                # drawn from offers no guarantee the *rounded* corner is
                # still inside it -- especially near a concave obstacle's
                # boundary, which is exactly the case this polygon path
                # exists to handle.
                x, y = int(round(cx - bx0)), int(round(cy - by0))
                if not (lx <= x <= hx and ly <= y <= hy):
                    continue
                if (x, y) in seen_xy:
                    continue
                rect = (x + bx0, y + by0, x + bx1, y + by1)
                if _rect_and_exact_blocked(rect, obstacle_rects, view, block_id, o, x, y, present_placed):
                    continue
                seen_xy.add((x, y))
                out.append((x, y, CandidateKind.MER.value))
        return out[: self.limits.mer]

    def _generate_gap_candidates(
        self,
        bounds: Tuple[int, int, int, int],
        local_rect: Rect,
        mer_rects: Sequence[Rect],
        obstacle_rects: Sequence[Rect],
        *,
        free_polygon: Optional[Any] = None,
        view: Optional["_InstanceView"] = None,
        block_id: Optional[int] = None,
        o: Optional[int] = None,
        present_placed: Optional[Sequence[Optional["PlacedBlock"]]] = None,
    ) -> List[Point3]:
        """Fill narrow cavities: components of the free-space region sized
        close to the block's footprint.

        Mirrors `_generate_mer_candidates`: prefers the exact free-space
        polygon's connected components (via minimum rotated rectangle
        slack) when available, so gap-filling can reach concave pockets;
        falls back to the rectangle `mer_rects` partition otherwise,
        unchanged from before.
        """
        if free_polygon is not None:
            poly_points = self._generate_gap_candidates_from_polygon(
                bounds, local_rect, free_polygon,
                obstacle_rects, view=view, block_id=block_id, o=o, present_placed=present_placed,
            )
            if poly_points:
                return poly_points
        lx, hx, ly, hy = bounds
        bx0, by0, bx1, by1 = local_rect
        w, h = bx1 - bx0, by1 - by0
        if w <= 0 or h <= 0:
            return []
        scored = []
        for r in mer_rects:
            rw, rh = r[2] - r[0], r[3] - r[1]
            if rw < w or rh < h:
                continue
            slack = (rw - w) + (rh - h)
            scored.append((slack, r))
        scored.sort(key=lambda t: t[0])
        out: List[Point3] = []
        seen_xy: set = set()
        for _, r in scored[: self.limits.gap]:
            # `r` is a maximal-empty-rectangle corner -- like the MER tier
            # above, this can be fractional and was never itself rounded
            # before (the pre-fix version appended `r[0] - bx0` raw). Snap
            # to integer and re-validate rather than trusting the fractional
            # MER rect's own free-ness to survive rounding.
            x, y = int(round(r[0] - bx0)), int(round(r[1] - by0))
            if not (lx <= x <= hx and ly <= y <= hy):
                continue
            if (x, y) in seen_xy:
                continue
            rect = (x + bx0, y + by0, x + bx1, y + by1)
            if _rect_and_exact_blocked(rect, obstacle_rects, view, block_id, o, x, y, present_placed):
                continue
            seen_xy.add((x, y))
            out.append((x, y, CandidateKind.GAP.value))
        return out

    def _generate_gap_candidates_from_polygon(
        self,
        bounds: Tuple[int, int, int, int],
        local_rect: Rect,
        free_polygon: Any,
        obstacle_rects: Sequence[Rect],
        *,
        view: Optional["_InstanceView"] = None,
        block_id: Optional[int] = None,
        o: Optional[int] = None,
        present_placed: Optional[Sequence[Optional["PlacedBlock"]]] = None,
    ) -> List[Point3]:
        lx, hx, ly, hy = bounds
        bx0, by0, bx1, by1 = local_rect
        w, h = bx1 - bx0, by1 - by0
        if w <= 0 or h <= 0:
            return []
        try:
            parts = free_polygon.geoms if hasattr(free_polygon, "geoms") else [free_polygon]
        except Exception:
            return []
        scored = []
        for part in parts:
            try:
                if part.is_empty or part.area <= 1e-9:
                    continue
                mrr = part.minimum_rotated_rectangle
                rx0, ry0, rx1, ry1 = mrr.bounds
            except Exception:
                continue
            rw, rh = rx1 - rx0, ry1 - ry0
            if rw < w or rh < h:
                continue
            slack = (rw - w) + (rh - h)
            scored.append((slack, (rx0, ry0, rx1, ry1)))
        scored.sort(key=lambda t: t[0])
        out: List[Point3] = []
        seen_xy: set = set()
        for _, r in scored[: self.limits.gap]:
            # Same rounding-then-revalidate rule as everywhere else in this
            # module: `mrr.bounds` is fractional, and the pre-fix version
            # appended `r[0] - bx0` raw with no rounding or re-check at all.
            x, y = int(round(r[0] - bx0)), int(round(r[1] - by0))
            if not (lx <= x <= hx and ly <= y <= hy):
                continue
            if (x, y) in seen_xy:
                continue
            rect = (x + bx0, y + by0, x + bx1, y + by1)
            if _rect_and_exact_blocked(rect, obstacle_rects, view, block_id, o, x, y, present_placed):
                continue
            seen_xy.add((x, y))
            out.append((x, y, CandidateKind.GAP.value))
        return out

    # -- tier dispatch ----------------------------------------------------------
    _TIER_ORDER: Tuple[str, ...] = ("touching", "skyline", "corner", "mer", "gap", "random")

    def _tier_points(
        self,
        tier: str,
        bounds: Tuple[int, int, int, int],
        local_rect: Rect,
        bay_ctx: _BayContext,
        budget: "AdaptiveBudget",
        *,
        view: Optional["_InstanceView"] = None,
        block_id: Optional[int] = None,
        o: Optional[int] = None,
    ) -> List[Point3]:
        obstacle_rects = bay_ctx.present_rects
        mer_rects = bay_ctx.free_rects
        if tier == "touching":
            return self._generate_touching_candidates(
                bounds, local_rect, obstacle_rects,
                view=view, block_id=block_id, o=o, present_placed=bay_ctx.present_placed,
            )
        if tier == "skyline":
            return self._generate_skyline_candidates(
                bounds, local_rect, obstacle_rects,
                view=view, block_id=block_id, o=o, present_placed=bay_ctx.present_placed,
            )
        if tier == "corner":
            # Wall midpoints are folded into the corner tier: like corners
            # they're O(1) and obstacle-independent, so they don't need
            # their own slot in the priority order.
            return self._generate_corner_candidates(bounds) + self._generate_wall_candidates(bounds)
        if tier == "mer":
            return self._generate_mer_candidates(
                bounds, local_rect, mer_rects, obstacle_rects,
                free_polygon=bay_ctx.free_polygon,
                view=view, block_id=block_id, o=o, present_placed=bay_ctx.present_placed,
            )
        if tier == "gap":
            return self._generate_gap_candidates(
                bounds, local_rect, mer_rects, obstacle_rects,
                free_polygon=bay_ctx.free_polygon,
                view=view, block_id=block_id, o=o, present_placed=bay_ctx.present_placed,
            )
        if tier == "random":
            return self._generate_random_candidates(bounds, budget.random)
        return []

    # -- adaptive budget ----------------------------------------------------
    def _block_urgency(self, block: Dict[str, Any], exit_time: float) -> float:
        """0 (plenty of slack) .. 1 (at/past due) — bigger budget when urgent."""
        due = block.get("due_date")
        if due is None:
            return 0.5
        slack = due - exit_time
        horizon = max(1e-6, self.adaptive.urgency_horizon)
        return max(0.0, min(1.0, 1.0 - slack / horizon))

    def _time_pressure(self, time_budget: Optional[float]) -> float:
        """0 (comfortable time_budget or none given) .. 1 (very little time)."""
        if time_budget is None:
            return 0.0
        comfortable = max(1e-6, self.adaptive.comfortable_time_budget)
        if time_budget >= comfortable:
            return 0.0
        return 1.0 - max(0.0, time_budget) / comfortable

    def _compute_budget(self, urgency: float, time_pressure: float) -> AdaptiveBudget:
        """Resolve the adaptive per-call budget from urgency + time pressure,
        replacing the old fixed `GenerationLimits.total`."""
        cfg = self.adaptive
        base = cfg.base_total if cfg.base_total is not None else self.limits.total
        total = base * (1.0 + 0.5 * urgency) * (1.0 - 0.5 * time_pressure)
        total = int(round(max(cfg.min_total, min(cfg.max_total, total))))
        sufficiency = max(1, int(round(total * cfg.sufficiency_ratio)))
        rnd = max(1, min(self.limits.random, max(1, total // 8)))
        return AdaptiveBudget(total=total, sufficiency=sufficiency, random=rnd)

    @staticmethod
    def _deadline_hit(deadline: Optional[float]) -> bool:
        return deadline is not None and time.monotonic() >= deadline

    # -- crane ENTRY/EXIT feasibility, matching check_feasibility()'s Stage 2/3 occupancy --
    def _crane_feasibility(
        self,
        view: "_InstanceView",
        solution: Any,
        j: int,
        block_data: Dict[str, Any],
        candidate_block: Block,
        entry_time: float,
        exit_time: float,
        processing_time: float,
    ) -> Optional[Tuple[float, float]]:
        """Crane ENTRY/EXIT feasibility for one candidate placement.

        Builds the same occupancy snapshots `check_feasibility()` builds for
        its Stage 2 (ENTRY) and Stage 3 (EXIT) checks -- strict-interval
        "who else is physically in the bay at this instant" sets -- and
        hands them to `utils.check_entry` / `utils.check_exit` unchanged.
        This method decides *which* blocks belong in each snapshot; it does
        not evaluate geometry itself.

        ENTRY is a hard constraint: any obstruction rejects the candidate
        outright (returns None), exactly as Stage 2 would fail the solution.

        EXIT is postponed rather than rejected: if the crane can't lift the
        block out at `exit_time`, this tries later integer days -- jumping
        straight to the next moment any bay-occupant's own EXIT could
        change the obstruction, same idea as `_next_occupancy_event` -- and
        stops at the first day `check_exit` accepts. `processing_time` is
        preserved as a floor throughout. If no feasible EXIT day is found
        within `_MAX_EXIT_POSTPONE_ATTEMPTS`, the candidate is rejected.

        RETROACTIVE check (both directions matter): construction commits one
        block at a time, so an already-committed occupant `q` was only ever
        checked against blocks present *at the time q was placed*. If this
        new candidate's own window [entry_time, candidate_exit) overlaps
        `q.entry_time` or `q.exit_time`, `q`'s own ENTRY/EXIT was verified
        without the candidate in the picture -- silently accepting the
        candidate here could invalidate `q`'s already-accepted placement
        even though the candidate's own ENTRY/EXIT (checked above) is fine.
        This is exactly the failure mode `check_feasibility()`'s Stage 2/3
        catches after the fact (e.g. a later-committed block obstructing an
        earlier one's crane path) and that a one-block-at-a-time occupancy
        check cannot see without explicitly re-verifying the other
        direction. So for every occupant `q` whose entry or exit falls
        inside the candidate's window, this replays `check_entry`/
        `check_exit` for `q` with the candidate spliced into `q`'s own
        present-set, exactly as `check_feasibility` would -- and rejects
        the candidate outright if that replay now fails. There is no repair
        path here (an already-committed block can't be moved from inside
        candidate generation for a *different* block); the candidate is
        simply not viable in this bay/position and the caller moves on.

        Returns `(final_exit_time, tardiness)` on success, where tardiness
        is `max(0, final_exit_time - due_date)` computed for the (possibly
        postponed) exit -- or `None` if infeasible.
        """
        bay = view.bay(j)
        occupancy = solution.state.bay_occupancy[j]

        def _present_at(t: float, exclude_id: Optional[int] = None) -> List[Block]:
            out: List[Block] = []
            for q in occupancy:
                if exclude_id is not None and q.block_id == exclude_id:
                    continue
                if q.entry_time < t < q.exit_time:
                    out.append(Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx))
            return out

        def _time_overlaps(a1: float, e1: float, a2: float, e2: float) -> bool:
            """Stage-4-equivalent: True if [a1, e1) and [a2, e2) overlap.

            Unlike `_present_at` (which deliberately excludes same-instant
            entries/exits -- that ordering is a Stage-2/3 concern), this
            matches utils.py's own `_time_overlaps` used by Stage 4's static
            footprint check: any two blocks whose windows overlap for a
            nonzero duration -- including a tied entry_time -- must not
            share footprint area for as long as they coexist. Stage 2/3's
            instant-based checks only catch this when one block's own
            entry/exit instant falls strictly inside the other's window;
            a tied entry_time falls on neither boundary and slips through
            both `_present_at` and the retroactive loop below unless this
            check catches it explicitly.
            """
            return a1 < e2 and a2 < e1

        # -- Stage-2-equivalent: crane ENTRY feasibility ---------------------
        # BUGFIX: `_present_at` uses a strict `q.entry_time < t` lower bound,
        # so an already-committed occupant that ALSO enters on this exact
        # same day (a tied entry_time) is silently excluded here. That tie
        # is not a "not yet present" case: `solution.py`'s EventLog *appends*
        # ENTRY events in commit order, so an existing occupant (committed
        # earlier than this candidate) is always listed -- and therefore
        # physically already in the bay -- before this candidate's own
        # ENTRY on a shared day. Missing this let the generator accept
        # candidates that `check_feasibility()`'s Stage 5 replay then
        # correctly rejects (observed as "ENTRY block X obstructed by
        # block Y (collision)" at a shared day t). Add those tied
        # co-entrants explicitly before the crane check.
        present_at_entry = _present_at(entry_time)
        present_at_entry += [
            Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx)
            for q in occupancy
            if q.entry_time == entry_time and q.exit_time > entry_time
        ]
        if check_entry(bay, present_at_entry, candidate_block):
            return None

        # -- Stage-4-equivalent: static footprint overlap for the candidate's
        #    full [entry_time, exit_time) window against every occupant it
        #    time-overlaps, independent of where either one's entry/exit
        #    instant falls. Closes the tied-entry_time gap described above.
        t_coll = self._time_start()
        collided = False
        for q in occupancy:
            if not _time_overlaps(entry_time, exit_time, q.entry_time, q.exit_time):
                continue
            q_block = Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx)
            if check_collisions(bay, [candidate_block, q_block]):
                collided = True
                break
        self._time_add("collision_checking", t_coll)
        if collided:
            return None

        # -- Stage-3-equivalent: crane EXIT feasibility, postponed as needed -
        candidate_exit = exit_time
        attempts = 0
        while True:
            present_at_exit = _present_at(candidate_exit)
            # BUGFIX (symmetric to the ENTRY tie above): `_present_at` uses a
            # strict `t < q.exit_time` upper bound, so an existing occupant
            # whose EXIT also falls on this exact day is excluded here. But
            # `solution.py`'s EventLog *prepends* EXIT events (LIFO), so this
            # not-yet-committed candidate will always be ordered BEFORE any
            # already-committed occupant on a shared exit day -- meaning
            # that occupant has NOT left yet when candidate's own EXIT
            # executes. Add such tied occupants explicitly so the crane
            # EXIT check sees them as still present.
            present_at_exit += [
                Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx)
                for q in occupancy
                if q.exit_time == candidate_exit and q.entry_time < candidate_exit
            ]
            present_at_exit.append(candidate_block)  # check_exit self-skips by block_id
            if not check_exit(bay, present_at_exit, candidate_block):
                break
            attempts += 1
            if attempts > self._MAX_EXIT_POSTPONE_ATTEMPTS:
                return None
            later_exits = [q.exit_time for q in occupancy if q.exit_time > candidate_exit]
            if later_exits:
                candidate_exit = math.floor(min(later_exits)) + 1.0
            else:
                candidate_exit = math.floor(candidate_exit) + 1.0

        candidate_exit = max(candidate_exit, entry_time + processing_time)

        # -- Stage-4-equivalent, re-run: EXIT postponement above may have
        #    pushed candidate_exit later than the exit_time originally
        #    checked, extending the candidate's occupancy window. Re-verify
        #    static overlap against that final window so a postponed exit
        #    can't reintroduce a tied/uncaught collision the first pass
        #    (checked against the pre-postponement window) wouldn't have seen.
        if candidate_exit > exit_time:
            for q in occupancy:
                if not _time_overlaps(entry_time, candidate_exit, q.entry_time, q.exit_time):
                    continue
                q_block = Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx)
                if check_collisions(bay, [candidate_block, q_block]):
                    return None

        # -- retroactive check: candidate must not break any already-
        #    committed occupant's own (already-verified) ENTRY or EXIT ------
        for q in occupancy:
            q_block = Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx)
            if entry_time < q.entry_time < candidate_exit:
                present = _present_at(q.entry_time, exclude_id=q.block_id)
                present.append(candidate_block)
                if check_entry(bay, present, q_block):
                    return None
            if entry_time < q.exit_time < candidate_exit:
                present = _present_at(q.exit_time, exclude_id=q.block_id)
                present.append(candidate_block)
                present.append(q_block)  # check_exit self-skips by block_id
                if check_exit(bay, present, q_block):
                    return None

        due_date = block_data.get("due_date")
        tardiness = max(0.0, candidate_exit - due_date) if due_date is not None else 0.0
        return candidate_exit, tardiness

    # -- evaluation with incremental dominance filtering ---------------------
    def _evaluate_tier_points(
        self,
        points: Sequence[Point3],
        solution: Any,
        block_id: int,
        block_data: Dict[str, Any],
        j: int,
        o: int,
        entry: float,
        exit: float,
        bounds: Tuple[int, int, int, int],
        bay_ctx: _BayContext,
        call_ctx: _CallContext,
        results: List[Candidate],
        seen: set,
        cutoff: _CutoffTracker,
    ) -> int:
        lo_x, hi_x, lo_y, hi_y = bounds
        w = self.evaluator.weights
        view = call_ctx.view
        exact_ok = view.exact_geometry_available and bay_ctx.bay_polygon is not None
        added = 0
        check_interval = max(4, cutoff.budget // 4)

        for x, y, kind in points:
            if not (lo_x <= x <= hi_x and lo_y <= y <= hi_y):
                continue
            identity = (j, x, y, o)
            if identity in seen:
                continue

            candidate_block = Block(block_id, block_data, x, y, o)
            block_rect = candidate_block.bounding_rect()

            # Exact placed polygon for this candidate -- built once here and
            # threaded through both the dominance bound below and the final
            # `evaluator.score()` call, so it's constructed at most once per
            # surviving candidate rather than separately in each place that
            # needs it.
            candidate_placed = _placed_block(view, block_id, o, x, y) if exact_ok else None

            # Incremental dominance filtering: bound the score using only
            # the cheap contact/wall/support terms (O(#obstacles), exact
            # polygon when available) before paying for the expensive
            # free-space computation behind fragmentation/dead-space/density.
            # If even the best possible outcome for this point can't beat
            # the current worst-kept candidate, it's dominated — skip both
            # the expensive geometry and the crane feasibility check
            # entirely.
            if cutoff.active:
                t_geom = self._time_start()
                contact, wall, support = self.evaluator._geometry_contact_dispatch(
                    block_rect, bay_ctx.present_rects, bay_ctx.container, bay_ctx, candidate_placed
                )
                self._time_add("geometry_checking", t_geom)
                partial = bay_ctx.base_score - w.contact * contact - w.support * support - w.wall * wall
                optimistic = partial - (w.free_area + w.density)
                if optimistic >= cutoff.value:
                    self._count("dominance_rejected")
                    continue

            # Crane ENTRY/EXIT feasibility, using the same occupancy rules
            # check_feasibility()'s Stage 2/3 apply. ENTRY obstruction is a
            # hard rejection; EXIT obstruction postpones the candidate's
            # exit_time (never below entry + processing_time) rather than
            # rejecting it outright.
            processing_time = block_data.get("processing_time", exit - entry)
            t_crane = self._time_start()
            crane = self._crane_feasibility(
                view, solution, j, block_data, candidate_block, entry, exit, processing_time,
            )
            self._time_add("crane_checking", t_crane)
            if crane is None:
                self._count("crane_rejected")
                continue
            final_exit, tardiness = crane

            seen.add(identity)
            placement = Placement(block_id, j, x, y, o, entry, final_exit)
            t_score = self._time_start()
            score = self.evaluator.score(
                solution, placement, kind, context=call_ctx, bay_ctx=bay_ctx, block_rect=block_rect,
                candidate_placed=candidate_placed,
            )
            self._time_add("candidate_scoring", t_score)
            if final_exit != exit:
                # bay_ctx.base_score's due term was computed for the bay's
                # original (unpostponed) exit; swap in the tardiness this
                # specific candidate actually incurs after postponement so
                # the score reflects what this candidate will really cost.
                original_due = self.evaluator._due_penalty_raw(exit, block_data)
                score += w.due * (tardiness - original_due)

            results.append(Candidate(placement, score, kind))
            added += 1

            if len(results) % check_interval == 0:
                cutoff.trim(results)

        return added

    # -- public API: generate --------------------------------------------------
    def generate(
        self,
        solution: Any,
        block_id: int,
        entry: float,
        exit: float,
        limit: int = 32,
        *,
        time_budget: Optional[float] = None,
        deadline: Optional[float] = None,
    ) -> List[Candidate]:
        """Generate, evaluate, and rank placement candidates — anytime.

        Tiers run in priority order (touching -> skyline -> corner -> MER
        -> gap -> random). Generation stops as soon as the adaptive
        candidate budget is reached, `deadline` (or `time_budget` added to
        "now") passes, or every tier is exhausted. Once touching+skyline
        alone have produced an adaptively-sufficient number of high-quality
        candidates, every remaining (and more expensive) tier — MER, gap,
        random — is skipped outright rather than explored exhaustively.
        Per-bay geometry (rectangle *and* exact-polygon) and the
        position-independent part of scoring are cached the first time a
        bay is actually visited (`_build_bay_context`); under the anytime
        budget, many bays may never be visited at all.

        Every surviving candidate has also passed the crane's ENTRY/EXIT
        feasibility check against the same occupancy snapshots
        `check_feasibility()` uses for its Stage 2/3 checks (see
        `_crane_feasibility`); a candidate's `exit_time` may be later than
        the requested `exit` if the crane's EXIT was postponed to find a
        feasible day, and its score reflects the resulting tardiness.
        `_crane_feasibility` also rejects a candidate that would retroactively
        break the already-verified ENTRY/EXIT of a block committed earlier in
        construction but whose time window overlaps the candidate's --
        one-block-at-a-time construction can only check a new block against
        what's already present, never the reverse, so this closes that gap
        from the generator side.

        `limit` is kept for backward compatibility as an upper cap on the
        adaptive budget's result; new callers should prefer sizing
        `AdaptiveConfig` and passing `time_budget`/`deadline` instead.

        This is a thin wrapper around `_generate_impl` with fresh,
        call-local caches — identical behavior to before this file's perf
        pass. `generate_over_horizon` calls `_generate_impl` directly with
        caches that persist *across* its ENTRY-time probes, which is where
        the actual cross-call reuse (Goal 1/3/6) happens; this public
        method's signature and single-call semantics are unchanged.
        """
        out = self._generate_impl(
            solution, block_id, entry, exit, limit,
            time_budget=time_budget, deadline=deadline,
        )
        if self.debug_timing:
            self._time_report(f"generate block={block_id}")
            self._timing_stats.clear()
            self._timing_counts.clear()
            self._counter_stats.clear()
        return out

    def _generate_impl(
        self,
        solution: Any,
        block_id: int,
        entry: float,
        exit: float,
        limit: int = 32,
        *,
        time_budget: Optional[float] = None,
        deadline: Optional[float] = None,
        bay_ctx_cache: Optional[Dict[Tuple[int, Any], _BayContext]] = None,
        infeasible_orient_cache: Optional[set] = None,
        zero_signature_cache: Optional[set] = None,
        quiet: bool = False,
    ) -> List[Candidate]:
        """Real implementation behind `generate()`.

        The three optional cache parameters are the perf hooks used to
        avoid redoing work across repeated calls for (possibly) the same
        block/bay. Callers that don't supply one (this includes
        `generate()` itself) get the generator's own persistent
        session-level cache instead of no caching at all -- see the
        `_session_*` attributes set up in `__init__`. `generate_over_horizon`
        still passes its own call-scoped dicts so a single temporal sweep's
        reuse doesn't depend on what's already in the session cache, but
        every entry it builds also uses the same key shape and so is safe
        to have been (or become) part of the session cache too.

          * `bay_ctx_cache` — memoizes `_build_bay_context` by
            (view, block, bay, occupancy signature, exit); see
            `_cached_bay_context`.
          * `infeasible_orient_cache` — `(view, block, j, o)` combinations
            already proven geometrically incapable of holding this block
            (bounds inverted) in ANY bay/orientation this generator has
            looked at. Purely static geometry, so once known infeasible it
            is skipped for every subsequent probe too, including probes
            from later, unrelated `generate()` calls.
          * `zero_signature_cache` — `(view, block, j, o, occupancy
            signature, exit)` tuples that were already searched (all
            tiers) and yielded zero feasible candidates. If a later call
            (from `generate_over_horizon` or a later plain `generate()`
            call issued by the repair operator) probes a window whose
            occupancy for that bay happens to match one already fully
            searched, it is skipped outright instead of re-running every
            tier against it again (Goal 1: never retry an identical search
            window, across the whole run -- not just within one call).
        """
        if bay_ctx_cache is None:
            bay_ctx_cache = self._session_bay_ctx_cache
        if infeasible_orient_cache is None:
            infeasible_orient_cache = self._session_infeasible_cache
        if zero_signature_cache is None:
            zero_signature_cache = self._session_zero_sig_cache

        call_start = time.monotonic()
        if deadline is None and time_budget is not None:
            deadline = call_start + time_budget

        view = self._view_for(solution.instance)
        call_ctx = self._build_call_context(solution, view, block_id)
        block = call_ctx.block

        urgency = self._block_urgency(block, exit)
        budget = self._compute_budget(urgency, self._time_pressure(time_budget))
        total_budget = max(1, min(limit, budget.total))
        cutoff = _CutoffTracker(total_budget, self.adaptive.oversample)

        results: List[Candidate] = []
        seen: set = set()

        def bay_context(j: int) -> _BayContext:
            return self._cached_bay_context(
                view, solution, j, entry, exit, block, call_ctx, bay_ctx_cache,
            )

        n_orientations = len(block["shape"])
        sufficient_after_touching_skyline = False
        # Local fallbacks so the loop body below never has to branch on
        # whether the caller passed persistent caches.
        infeasible = infeasible_orient_cache if infeasible_orient_cache is not None else set()
        zero_sig = zero_signature_cache if zero_signature_cache is not None else set()
        # Cumulative candidates found per (bay, orientation) window *across
        # every tier visited so far in this call* -- not just the tier
        # currently running. A window must only be stamped "proven empty"
        # in `zero_sig` once every tier that touched it collectively found
        # nothing; checking just the last tier's own `added` would falsely
        # mark a window empty when an earlier tier (touching/skyline/etc.)
        # already found real, legitimate candidates there.
        window_added: Dict[Tuple[int, int], int] = {}

        for tier in self._TIER_ORDER:
            if len(results) >= total_budget or self._deadline_hit(deadline):
                break
            # Once touching+skyline alone already produced enough
            # high-quality candidates, none of the strictly more expensive
            # tiers are worth their cost (Goal 2 / Goal 5).
            if tier in ("mer", "gap", "random") and sufficient_after_touching_skyline:
                continue

            for j in range(view.n_bays):
                if self._deadline_hit(deadline):
                    break

                for o in range(n_orientations):
                    orient_key = (id(view), block_id, j, o)
                    if orient_key in infeasible:
                        self._count("infeasible_orient_cache_hit")
                        continue  # proven impossible earlier -- never re-probe (Goal 1/7)

                    t_bounds = self._time_start()
                    bounds = self._cached_origin_bounds(view, block_id, j, o)
                    self._time_add("bounds", t_bounds)
                    lo_x, hi_x, lo_y, hi_y = bounds
                    if lo_x > hi_x or lo_y > hi_y:
                        if len(infeasible) >= self._SESSION_CACHE_CAP:
                            infeasible.clear()
                        infeasible.add(orient_key)
                        continue

                    t_bay = self._time_start()
                    bay_ctx = bay_context(j)
                    self._time_add("bay_context", t_bay)

                    local_rect = view.local_block_rect(block_id, o)

                    # Fast rejection (Goal 7) -- MER/gap tiers ONLY. Both
                    # already restrict their own point generation to
                    # `bay_ctx.free_rects`/`free_polygon`
                    # (`_generate_mer_candidates`/`_generate_gap_candidates`),
                    # so this is a pure early-exit that skips straight past
                    # a call that would return nothing anyway -- no
                    # feasibility change. Deliberately NOT applied to
                    # touching/skyline/corner/random: those tiers accept an
                    # AABB-overlapping point and only reject it after
                    # escalating to the exact per-layer polygon check
                    # (`_rect_and_exact_blocked`), so a candidate whose
                    # bounding box doesn't fit any single maximal free
                    # rectangle can still be genuinely collision-free for a
                    # non-convex footprint interlocking with a neighbor --
                    # gating those tiers on `free_rects` would silently
                    # weaken feasibility (reject reachable placements).
                    if tier in ("mer", "gap"):
                        need_w = local_rect[2] - local_rect[0]
                        need_h = local_rect[3] - local_rect[1]
                        fits_any = any(
                            (r[2] - r[0]) + 1e-6 >= need_w and (r[3] - r[1]) + 1e-6 >= need_h
                            for r in bay_ctx.free_rects
                        )
                        if not fits_any:
                            continue

                    sig_key = None
                    if zero_signature_cache is not None:
                        sig = self._occupancy_signature(solution, j, entry, exit)
                        sig_key = (id(view), block_id, j, o, sig, round(exit, 6))
                        if sig_key in zero_sig:
                            self._count("zero_signature_cache_hit")
                            continue  # identical search window already proven empty (Goal 1)

                    t_tier = self._time_start()
                    points = self._tier_points(
                        tier, bounds, local_rect, bay_ctx, budget,
                        view=view, block_id=block_id, o=o,
                    )
                    self._time_add(f"gen_{tier}", t_tier)

                    added = 0
                    if points:
                        t_eval = self._time_start()
                        added = self._evaluate_tier_points(
                            points, solution, block_id, block, j, o, entry, exit,
                            bounds, bay_ctx, call_ctx, results, seen, cutoff,
                        )
                        self._time_add(f"eval_{tier}", t_eval)

                    if sig_key is not None:
                        wkey = (j, o)
                        window_added[wkey] = window_added.get(wkey, 0) + added
                        if tier == self._TIER_ORDER[-1] and window_added[wkey] == 0:
                            # Only mark a window fully empty once the LAST
                            # tier in priority order has also failed for it
                            # AND no earlier tier found anything either --
                            # an earlier tier finding nothing doesn't mean a
                            # later (e.g. gap/random) tier would too, and an
                            # earlier tier finding something makes this
                            # window not-empty regardless of what the last
                            # tier itself adds (usually 0, since anything it
                            # would find is already deduped via `seen`).
                            if len(zero_sig) >= self._SESSION_CACHE_CAP:
                                zero_sig.clear()
                            zero_sig.add(sig_key)

                    if len(results) >= total_budget or self._deadline_hit(deadline):
                        break

                if len(results) >= total_budget or self._deadline_hit(deadline):
                    break

            if tier == "skyline":
                sufficient_after_touching_skyline = len(results) >= budget.sufficiency

        t_sort = self._time_start()
        results.sort(
            key=lambda c: (c.score, c.placement.bay_id, c.placement.orient_idx, c.placement.x, c.placement.y)
        )
        self._time_add("sort", t_sort)

        if not quiet:
            final_candidates = results[:budget.total]
            if final_candidates:
                print(
                    f"Block {block_id}: "
                    f"{len(final_candidates)} final candidates | "
                    f"Best score = {final_candidates[0].score:.4f} | "
                    f"Worst score = {final_candidates[-1].score:.4f}"
                )
            else:
                print(f"Block {block_id}: 0 final candidates")

        return results[:total_budget]
        
    # -- adaptive temporal search (multiple ENTRY alternatives) --------------
    def _next_occupancy_event(self, solution: Any, after: float) -> Optional[float]:
        """Earliest EXIT, across every bay, that occurs strictly after
        ``after`` — i.e. the next moment any bay's occupancy could change.

        Used to jump the temporal search directly to a moment that might
        actually free up space, instead of only ever nudging forward by a
        fixed ``step`` and hoping it lands somewhere useful. Cheap (O(number
        of currently placed blocks)) and only ever called a handful of times
        per block (bounded by `TemporalSearchConfig.max_offsets`).
        """
        occupancy = getattr(solution.state, "bay_occupancy", None)
        if not occupancy:
            return None
        best: Optional[float] = None
        for placements in occupancy.values():
            for q in placements:
                exit_time = q.exit_time
                if exit_time > after and (best is None or exit_time < best):
                    best = exit_time
        return best

    def generate_over_horizon(
        self,
        solution: Any,
        block_id: int,
        release: float,
        processing_time: float,
        horizon: float,
        limit: int = 32,
        time_budget: Optional[float] = None,
        deadline: Optional[float] = None,
        exhaustive: bool = False,
        temporal: Optional[TemporalSearchConfig] = None,
    ) -> List[Candidate]:
        """Adaptive ENTRY-time expansion around `generate()`.

        For every spatial placement, this tries multiple temporal
        alternatives -- ENTRY = ``release``, ``release + step``,
        ``release + 2*step``, ... -- rather than only the earliest
        instant, so that a block whose earliest window is unavailable can
        still be placed later (with EXIT computed as
        ``entry + processing_time`` for each attempt, i.e. ``EXIT >= ENTRY
        + processing`` is always satisfied, never forced to exact
        equality by a caller). Positive tardiness (EXIT past the block's
        due date) is never a rejection reason here or in `generate()` --
        `CandidateEvaluator._due_penalty_raw` only ever *scores* it, and
        `_crane_feasibility`'s own EXIT postponement (which can push a
        candidate's exit further still, when the crane path itself is
        obstructed) is folded into that same scored tardiness rather than
        treated separately.

        This is NOT brute force: expansion stops as soon as
        `TemporalSearchConfig.min_good_candidates` candidates have been
        found, after `max_offsets` distinct ENTRY times, or once
        ``horizon`` is passed -- whichever comes first. Where possible, the
        next ENTRY to try is the next moment any bay's occupancy actually
        changes (`_next_occupancy_event`) rather than a blind fixed
        increment, so expansion converges on genuinely useful times fast.
        Already-tried ENTRY values are never re-probed within one call.

        This is where cross-probe reuse actually happens (Goal 1 / 3 / 6):
        a single `bay_ctx_cache`, `infeasible_orient_cache`, and
        `zero_signature_cache` are created ONCE for this whole horizon
        sweep and threaded through every `_generate_impl` call it makes.
        A `(bay, orientation)` pair proven geometrically impossible for
        this block is never re-probed at any later ENTRY time; a bay whose
        occupancy is identical between two probed ENTRY times reuses its
        already-built free-space/polygon geometry instead of recomputing
        it; and a `(bay, orientation, occupancy)` window that was already
        fully searched (every tier) with zero results is skipped outright
        if the same window recurs. This is what eliminates the repeated
        "0 final candidates" churn for the same effectively-impossible
        block/time combination.

        Per Goal 8, this method must never come back empty while a
        feasible placement exists somewhere in the admissible spatial and
        temporal search space. So: while `collected` is still empty, the
        ENTRY sweep keeps going all the way to `horizon` even past
        `max_offsets` (there is nothing to lose by continuing to look
        when nothing has been found yet, and the caches above make each
        extra probe cheap); `max_offsets` and `min_good_candidates` only
        ever cut the search short once at least one candidate exists,
        which is exactly Goal 2's early-termination guarantee. If the
        sweep still finds nothing at all, this unconditionally falls back
        to `_generate_exhaustive_over_times` -- an unfiltered (but
        bounded) spatial grid scan across a few probed times -- regardless
        of the `exhaustive` flag, because only that scan (which itself
        only resorts to the FORCED placeholder once it too finds nothing)
        can actually certify the search space is exhausted. `exhaustive`
        is kept as an accepted parameter for backward compatibility but no
        longer gates this guarantee.
        """
        start_wall = time.monotonic()
        if deadline is None and time_budget is not None:
            deadline = start_wall + time_budget

        cfg = temporal or self.temporal
        step = cfg.step if cfg.step is not None else max(1.0, processing_time)
        horizon = max(horizon, release)

        collected: List[Candidate] = []
        tried: set = set()
        entry = release
        offsets_tried = 0

        # Cross-probe caches (Goal 1 / 3 / 6): built once for this whole
        # temporal sweep, not per ENTRY time.
        bay_ctx_cache: Dict[Tuple[int, Any], _BayContext] = {}
        infeasible_orient_cache: set = set()
        zero_signature_cache: set = set()

        t_temporal = self._time_start()
        while True:
            key = round(entry, 6)
            if key not in tried:
                tried.add(key)
                exit_time = entry + processing_time
                remaining_budget = None
                if deadline is not None:
                    remaining_budget = deadline - time.monotonic()
                    if remaining_budget <= 0:
                        break
                found = self._generate_impl(
                    solution, block_id, entry, exit_time,
                    limit=limit, time_budget=remaining_budget, deadline=deadline,
                    bay_ctx_cache=bay_ctx_cache,
                    infeasible_orient_cache=infeasible_orient_cache,
                    zero_signature_cache=zero_signature_cache,
                    quiet=True,
                )
                collected.extend(found)

            offsets_tried += 1
            have_results = len(collected) >= max(1, cfg.min_good_candidates)
            if (
                have_results
                or entry >= horizon
                or self._deadline_hit(deadline)
                # `max_offsets` is an early-termination cap (Goal 2): it
                # only cuts the sweep short once something has already
                # been found. While `collected` is empty, keep going --
                # the cross-probe caches above make each extra probe cheap
                # -- so the guarantee in Goal 8 actually holds.
                or (offsets_tried >= max(1, cfg.max_offsets) and collected)
            ):
                break

            next_event = self._next_occupancy_event(solution, entry)
            next_entry = entry + step
            if next_event is not None and entry < next_event < next_entry:
                next_entry = next_event
            if next_entry <= entry + 1e-9:
                next_entry = entry + max(1.0, step)
            entry = min(next_entry, horizon)
        self._time_add("temporal_sweep", t_temporal)

        if not collected:
            # Nothing found anywhere in the tiered, cached sweep above --
            # only the unfiltered exhaustive scan (which itself falls back
            # to the FORCED placeholder as an absolute last resort) can
            # certify there is truly no feasible placement (Goal 8).
            t_exhaustive = self._time_start()
            collected = self._generate_exhaustive_over_times(
                solution, block_id, release, processing_time, horizon, deadline, limit,
            )
            self._time_add("exhaustive_scan", t_exhaustive)

        self._time_report(f"generate_over_horizon block={block_id}")
        self._timing_stats.clear()
        self._timing_counts.clear()
        self._counter_stats.clear()

        collected.sort(
            key=lambda c: (
                c.score, c.placement.entry_time, c.placement.bay_id,
                c.placement.orient_idx, c.placement.x, c.placement.y,
            )
        )
        deduped: List[Candidate] = []
        seen_keys: set = set()
        for c in collected:
            p = c.placement
            k = (p.bay_id, p.x, p.y, p.orient_idx, round(p.entry_time, 6))
            if k in seen_keys:
                continue
            seen_keys.add(k)
            deduped.append(c)
        return deduped[: max(limit, cfg.min_good_candidates)]

    # -- completeness-escalation fallback (last resort only) ------------------
    def _generate_exhaustive_candidates(
        self, bounds: Tuple[int, int, int, int], max_points: int = 400
    ) -> List[Point3]:
        """Full grid of integer origins in-bounds, downsampled with a
        uniform stride so the point count never exceeds ``max_points``
        regardless of bay size. Never produced by the normal tiered pass —
        only reached once every cheaper tier has already found nothing.
        """
        lx, hx, ly, hy = bounds
        width = hx - lx + 1
        height = hy - ly + 1
        total = max(1, width) * max(1, height)
        step = 1
        if total > max_points:
            step = max(1, int(math.ceil(math.sqrt(total / max_points))))
        out: List[Point3] = []
        x = lx
        while x <= hx:
            y = ly
            while y <= hy:
                out.append((x, y, CandidateKind.EXHAUSTIVE.value))
                y += step
            x += step
        return out

    def _generate_exhaustive_over_times(
        self,
        solution: Any,
        block_id: int,
        release: float,
        processing_time: float,
        horizon: float,
        deadline: Optional[float],
        limit: int,
    ) -> List[Candidate]:
        """Maximum-effort last resort: an unfiltered (but bounded) spatial
        grid scan, repeated at a handful of probed ENTRY times (release,
        the next few bay-occupancy events, and the horizon itself) across
        every bay and orientation. Only ever called from
        `generate_over_horizon` when every adaptive attempt above returned
        completely empty.
        """
        view = self._view_for(solution.instance)
        call_ctx = self._build_call_context(solution, view, block_id)
        block = call_ctx.block
        n_orientations = len(block["shape"])

        times = [release]
        t = release
        for _ in range(4):
            nxt = self._next_occupancy_event(solution, t)
            if nxt is None or nxt > horizon:
                break
            times.append(nxt)
            t = nxt
        if horizon not in times:
            times.append(horizon)

        results: List[Candidate] = []
        seen: set = set()
        for entry in times:
            if self._deadline_hit(deadline):
                break
            exit_time = entry + processing_time
            for j in range(view.n_bays):
                bay_ctx = self._build_bay_context(view, solution, j, entry, exit_time, block, call_ctx)
                for o in range(n_orientations):
                    bounds = self._cached_origin_bounds(view, block_id, j, o)
                    lo_x, hi_x, lo_y, hi_y = bounds
                    if lo_x > hi_x or lo_y > hi_y:
                        continue
                    points = self._generate_exhaustive_candidates(bounds)
                    cutoff = _CutoffTracker(limit, 1.0)
                    self._evaluate_tier_points(
                        points, solution, block_id, block, j, o, entry, exit_time,
                        bounds, bay_ctx, call_ctx, results, seen, cutoff,
                    )
                    if len(results) >= limit:
                        break
                if len(results) >= limit:
                    break
            if len(results) >= limit:
                break

        if not results:
            results = self._forced_fallback_candidate(
                solution, block_id, release, processing_time, horizon,
            )
        return results

    # -- absolute last resort: guarantee a non-empty return ------------------
    def _forced_fallback_candidate(
        self,
        solution: Any,
        block_id: int,
        release: float,
        processing_time: float,
        horizon: float,
    ) -> List[Candidate]:
        """Guarantee `generate_over_horizon` never returns completely empty
        for a block that has at least one orientation fitting inside at
        least one bay's boundary.

        Every earlier tier -- including `_generate_exhaustive_over_times`'s
        unfiltered grid scan -- filters candidates through
        `_crane_feasibility`, so a genuinely packed bay (or a block that
        never has a clean crane path at any probed time) can legitimately
        come back with nothing. Handing that "nothing" straight back to
        the constructor means `_place_block` returns False, and enough of
        those in one attempt is exactly what starves `ConstructionManager`
        of any feasible solution at all (see solver.py's
        "Initial construction produced no feasible solution."). A
        low-quality placement a later repair pass (ALNS) can fix is
        strictly better than an empty attempt, so this method picks --
        across every bay, orientation, and a handful of cheap origin
        points -- whichever fits inside its bay's boundary and minimizes
        total AABB overlap against whatever is physically present at
        `release`, ignoring the crane rule entirely if it must.

        The returned candidate is tagged `CandidateKind.FORCED` and given
        a very large score so it is never preferred over any genuinely
        feasible candidate found by another tier. Callers that require
        strict feasibility must check for this tag explicitly and treat
        it as a placeholder for repair, not a finished placement.
        """
        view = self._view_for(solution.instance)
        block = view.block(block_id)
        n_orientations = len(block["shape"])
        entry = release
        exit_time = release + processing_time

        best: Optional[Tuple[float, int, int, int, int]] = None  # (overlap, j, o, x, y)
        for j in range(view.n_bays):
            occupancy = getattr(solution.state, "bay_occupancy", [[]] * view.n_bays)[j]
            present_rects = [
                Block(q.block_id, view.block(q.block_id), q.x, q.y, q.orient_idx).bounding_rect()
                for q in occupancy
                if q.entry_time < exit_time and entry < q.exit_time
            ]
            for o in range(n_orientations):
                bounds = self._cached_origin_bounds(view, block_id, j, o)
                lo_x, hi_x, lo_y, hi_y = bounds
                if lo_x > hi_x or lo_y > hi_y:
                    continue  # block cannot fit in this bay/orientation at all
                local_rect = view.local_block_rect(block_id, o)
                candidate_origins = {
                    (lo_x, lo_y), (hi_x, lo_y), (lo_x, hi_y), (hi_x, hi_y),
                    (lo_x, (lo_y + hi_y) // 2), ((lo_x + hi_x) // 2, lo_y),
                    ((lo_x + hi_x) // 2, (lo_y + hi_y) // 2),
                }
                for (x, y) in candidate_origins:
                    rect = (local_rect[0] + x, local_rect[1] + y,
                            local_rect[2] + x, local_rect[3] + y)
                    overlap = sum(_rect_overlap_area(rect, r) for r in present_rects)
                    if best is None or overlap < best[0]:
                        best = (overlap, j, o, x, y)
                    if overlap == 0.0:
                        break
                if best is not None and best[0] == 0.0:
                    break
            if best is not None and best[0] == 0.0:
                break

        if best is None:
            # Not even bay containment is achievable for any orientation --
            # this block genuinely cannot exist in this instance's bays.
            return []

        _overlap, j, o, x, y = best
        placement = Placement(block_id, j, x, y, o, entry, exit_time)
        return [Candidate(placement, score=1e12, kind=CandidateKind.FORCED.value)]


# =============================================================================
# Validation (new): cheap, local, non-global sanity check
# =============================================================================

def validate_candidate(candidate: Candidate, instance: Any) -> bool:
    """Cheap, local feasibility check for a single candidate.

    Checks, using only static geometry (no occupancy scan):
      * orientation validity — `orient_idx` is within the block's range
        of defined orientations,
      * bay containment — the block's footprint at (x, y, orient_idx)
        lies fully inside its bay's container rectangle,
      * temporal feasibility — `entry_time < exit_time` for the window
        itself (not overlap against other placements),
      * placement consistency — the placement's `block_id` matches the
        block whose geometry is being checked.

    This deliberately does NOT check for overlap against other placements
    in the bay: that is an O(n) global check already performed by
    `check_entry` during generation, and is out of scope for a cheap local
    validator meant for assertions/tests after construction or mutation.

    ``instance`` may be a `PreprocessedInstance` or a legacy raw instance;
    both are accepted via the same `_InstanceView` adapter used internally.
    """
    view = instance if isinstance(instance, _InstanceView) else _InstanceView(instance)
    p = candidate.placement

    block = view.block(p.block_id)
    n_orientations = len(block["shape"])
    if not (0 <= p.orient_idx < n_orientations):
        return False
    if not (p.entry_time < p.exit_time):
        return False

    bay = view.bay(p.bay_id)
    x0, y0, x1, y1 = view.local_block_rect(p.block_id, p.orient_idx)
    rx0, ry0, rx1, ry1 = x0 + p.x, y0 + p.y, x1 + p.x, y1 + p.y
    if rx0 < -1e-6 or ry0 < -1e-6:
        return False
    if rx1 > bay.width + 1e-6 or ry1 > bay.height + 1e-6:
        return False
    return True