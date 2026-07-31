
from __future__ import annotations

import math
import bisect
from dataclasses import dataclass, field
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

try:
    from .utils import Bay, Block, check_entry, check_exit, check_feasibility
except ImportError:
    from utils import Bay, Block, check_entry, check_exit, check_feasibility


# ═══════════════════════════════════════════════════════════════════════════════
# Public helper
# ═══════════════════════════════════════════════════════════════════════════════

def raw(instance: Any) -> dict:
    """Return the unwrapped raw instance dict, stripping any proxy wrapper."""
    return getattr(instance, 'raw_instance', instance)


# ═══════════════════════════════════════════════════════════════════════════════
# Placement  (public, immutable)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Placement:
    """Immutable record of a single block placement decision.

    Attributes:
        block_id:   Index into instance['blocks'].
        bay_id:     Index into instance['bays'].
        x:          Left edge of the footprint in bay-local coordinates.
        y:          Bottom edge of the footprint in bay-local coordinates.
        orient_idx: Index into the block's orientation list.
        entry_time: Time-step at which the block enters the bay.
        exit_time:  Time-step at which the block leaves the bay.
    """

    block_id: int
    bay_id: int
    x: int
    y: int
    orient_idx: int
    entry_time: int
    exit_time: int

    def __post_init__(self) -> None:
        # Defensive normalisation: x/y/entry_time/exit_time must be integers
        # (see problem statement §2 — fractional locations/times are invalid
        # and are silently mishandled by the spatial index / event log, which
        # assume integer semantics). round() first so a numerically-integer
        # float (e.g. 32.0) round-trips exactly, rather than truncating a
        # genuinely fractional value in an unexpected direction.
        object.__setattr__(self, 'x', int(round(self.x)))
        object.__setattr__(self, 'y', int(round(self.y)))
        object.__setattr__(self, 'entry_time', int(round(self.entry_time)))
        object.__setattr__(self, 'exit_time', int(round(self.exit_time)))

# ═══════════════════════════════════════════════════════════════════════════════
# Geometry cache  (thin adapter over frozen preprocessing geometry)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class FootprintInfo:
    """Cached geometry for a single (block_id, orient_idx) pair.

    Attributes:
        width:  Footprint width after applying the orientation.
        height: Footprint height after applying the orientation.
        area:   width × height (integer).
        cx:     Centroid x-offset from the placement origin.
        cy:     Centroid y-offset from the placement origin.
    """

    width: int
    height: int
    area: int
    cx: float
    cy: float


class GeometryCache:
    """Lazy, read-only adapter over a block's footprint geometry.

    GeometryCache owns *no* preprocessing logic of its own.  It is a thin
    memoization layer: on first access for a given ``(block_id, orient_idx)``
    it asks the frozen preprocessing layer for that footprint (if one was
    supplied) and memoizes the result; it never mutates and is safe to share
    between a Solution and all of its copies.

    Two geometry sources, tried in this order on a cache miss:

      1. ``engine`` — any object exposing ``footprint(block_id, orient_idx)``
         or ``get_footprint(block_id, orient_idx)`` returning a
         ``(width, height)`` pair. This is the adapter path onto a frozen
         ``GeometryEngine`` / ``PreprocessedInstance`` that already derived
         and validated orientation footprints once per instance. When such
         an engine is available, GeometryCache performs no geometry
         derivation of its own — it only memoizes the engine's answer.
      2. The raw instance dict — a compatibility fallback used only when no
         preprocessing engine is supplied (e.g. ad-hoc / test instances),
         preserving pre-existing behavior for all current callers.

    Design note:
        ``attach(external_cache)`` remains available to adopt precomputed
        footprints in bulk (e.g. from a CandidateGenerator) instead of
        populating the cache one lookup at a time.
    """

    __slots__ = ('_data', '_cache', '_engine')

    def __init__(self, data: dict, engine: Any = None) -> None:
        self._data: dict = data
        self._cache: Dict[Tuple[int, int], FootprintInfo] = {}
        # Adapter target: a frozen GeometryEngine / PreprocessedInstance.
        # Falls back to any `geometry_engine` attribute carried by `data`
        # itself (e.g. when `data` is actually a PreprocessedInstance-like
        # wrapper) so existing call sites that only ever passed `raw(instance)`
        # still pick up an attached engine automatically.
        self._engine: Any = engine if engine is not None else getattr(data, 'geometry_engine', None)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def get(self, block_id: int, orient_idx: int) -> FootprintInfo:
        """Return cached geometry, computing on first access."""
        key = (block_id, orient_idx)
        fi = self._cache.get(key)
        if fi is None:
            fi = self._from_engine(block_id, orient_idx)
            if fi is None:
                fi = self._build(block_id, orient_idx)
            self._cache[key] = fi
        return fi

    def bbox(self, p: Placement) -> Tuple[int, int, int, int]:
        """Return ``(x0, y0, x1, y1)`` for Placement *p*."""
        fi = self.get(p.block_id, p.orient_idx)
        return (p.x, p.y, p.x + fi.width, p.y + fi.height)

    def attach(self, external: Dict[Tuple[int, int], FootprintInfo]) -> None:
        """Adopt precomputed geometry from an external source (e.g. CandidateGenerator)."""
        self._cache.update(external)

    def validate(self) -> None:
        """Verify every currently cached entry is internally consistent.

        Local-only check: does not re-derive geometry, just confirms the
        memoized values are self-consistent (positive dimensions, area
        matches width × height). O(number of cached entries).
        """
        for (block_id, orient_idx), fi in self._cache.items():
            if fi.width <= 0 or fi.height <= 0:
                raise ValueError(
                    f'GeometryCache: non-positive footprint for block '
                    f'{block_id} orient {orient_idx}: {fi.width}x{fi.height}'
                )
            if fi.area != fi.width * fi.height:
                raise ValueError(
                    f'GeometryCache: cached area {fi.area} != '
                    f'{fi.width}*{fi.height} for block {block_id} orient {orient_idx}'
                )

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _from_engine(self, block_id: int, orient_idx: int) -> Optional[FootprintInfo]:
        """Ask the attached preprocessing engine for a footprint, if any.

        Returns None (never raises) when no engine is attached or the engine
        does not recognize the requested pair, so callers transparently fall
        back to `_build`.
        """
        engine = self._engine
        if engine is None:
            return None
        getter = getattr(engine, 'footprint', None) or getattr(engine, 'get_footprint', None)
        if getter is None:
            return None
        try:
            w, h = getter(block_id, orient_idx)
        except Exception:
            return None
        w, h = int(w), int(h)
        return FootprintInfo(width=w, height=h, area=w * h, cx=w * 0.5, cy=h * 0.5)

    def _build(self, block_id: int, orient_idx: int) -> FootprintInfo:
        """Compatibility fallback: derive geometry from the raw instance dict.

        Only exercised when no preprocessing engine is attached. Kept for
        backward compatibility with callers that construct a GeometryCache
        directly over a raw instance dict.
        """
        block = self._data['blocks'][block_id]
        orients = block.get('orientations', [block])
        o = orients[orient_idx] if orient_idx < len(orients) else orients[0]
        w = int(o.get('width', block.get('width', 1)))
        h = int(o.get('height', block.get('height', 1)))
        return FootprintInfo(width=w, height=h, area=w * h,
                             cx=w * 0.5, cy=h * 0.5)


# ═══════════════════════════════════════════════════════════════════════════════
# OwnershipSkyline  (strategy: SkylineManager)
# ═══════════════════════════════════════════════════════════════════════════════

class OwnershipSkyline:
    """Per-bay step-function skyline with O(k log n) incremental removal.

    Maintains two parallel structures:
      ``_segs``  – sorted list of (x, height) breakpoints (the step function).
                   Invariant: sorted by x; sentinel (bay_width, 0) closes the
                   list; no two adjacent segments share the same height.
      ``_owns``  – sorted list of (x0, x1, height, block_id) ownership records,
                   one per inserted block.  Sorted by (x0, x1, height, block_id)
                   for binary-search-backed remove.

    Insert: O(k log n) where k = segments touched by the new footprint.
    Remove: O(k log n) where k = blocks whose footprint overlaps the removed
            block's x-range.  Only the affected x-range is recomputed.

    Invariants:
        • _segs is strictly sorted by x with no equal-height neighbours.
        • _segs[-1] is always (bay_width, 0).
        • For every block b with footprint [bx0, bx1) at height bh, there is
          exactly one record (bx0, bx1, bh, b.block_id) in _owns.
    """

    __slots__ = ('_segs', '_owns', '_width')

    def __init__(self, bay_width: int) -> None:
        self._width: int = bay_width
        self._segs: List[Tuple[int, int]] = [(0, 0), (bay_width, 0)]
        self._owns: List[Tuple[int, int, int, int]] = []   # (x0,x1,height,bid)

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def height_at(self, x: int) -> int:
        """Return the skyline height at position *x*."""
        return self._segs[self._seg_idx(x)][1]

    def max_height(self) -> int:
        """Return the global maximum height across the entire bay width."""
        return max((h for _, h in self._segs[:-1]), default=0)

    def min_height_in_range(self, x0: int, x1: int) -> int:
        """Return the minimum skyline height in ``[x0, x1)``."""
        result = math.inf
        for i in range(len(self._segs) - 1):
            sx, sh = self._segs[i]
            ex = self._segs[i + 1][0]
            if ex <= x0:
                continue
            if sx >= x1:
                break
            result = min(result, sh)
        return int(result) if result != math.inf else 0

    def max_height_in_range(self, x0: int, x1: int) -> int:
        """Return the maximum skyline height in ``[x0, x1)``."""
        result = 0
        for i in range(len(self._segs) - 1):
            sx, sh = self._segs[i]
            ex = self._segs[i + 1][0]
            if ex <= x0:
                continue
            if sx >= x1:
                break
            result = max(result, sh)
        return result

    def segments(self) -> List[Tuple[int, int]]:
        """Return a defensive copy of the breakpoint list."""
        return list(self._segs)

    # ------------------------------------------------------------------
    # Write API
    # ------------------------------------------------------------------

    def raise_segment(self, x0: int, x1: int, height: int,
                      block_id: int = -1) -> None:
        """Register a block's height contribution and update *_segs*.

        Args:
            x0, x1:    Horizontal footprint extent.
            height:    Top edge (y + block_height) of the footprint.
            block_id:  Owning block (-1 for legacy/anonymous calls).

        Complexity: O(k log n) — k = breakpoints touched by [x0, x1).
        """
        if x0 >= x1:
            return
        if block_id >= 0:
            bisect.insort(self._owns, (x0, x1, height, block_id))
        self._segs_raise(x0, x1, height)

    def lower_segment(self, x0: int, x1: int, height: int,
                      block_id: int) -> None:
        """Remove a block's height contribution and recompute only [x0, x1).

        This is the key incremental remove operation.  Only the x-range
        [x0, x1) is touched; segments outside this range are unaffected.

        Complexity: O(k log n) where k = blocks overlapping [x0, x1).
        """
        if x0 >= x1:
            return
        # Remove ownership record
        item = (x0, x1, height, block_id)
        lo = bisect.bisect_left(self._owns, item)
        while lo < len(self._owns):
            if self._owns[lo] == item:
                del self._owns[lo]
                break
            if self._owns[lo][0] > x0:
                break
            lo += 1
        # Recompute _segs only in [x0, x1)
        self._recompute_range(x0, x1)

    def set_segment(self, x0: int, x1: int, height: int) -> None:
        """Set the skyline to *height* in ``[x0, x1)`` (anonymous, no ownership)."""
        self._update_range(x0, x1, height, mode='set')

    # ------------------------------------------------------------------
    # Legacy compatibility (called by rebuild_from_placements)
    # ------------------------------------------------------------------

    def rebuild_from_placements(
        self,
        placements: List[Placement],
        geom: GeometryCache,
    ) -> None:
        """Full reconstruction.  Only used as an emergency recovery path."""
        self._segs = [(0, 0), (self._width, 0)]
        self._owns = []
        for p in placements:
            fi = geom.get(p.block_id, p.orient_idx)
            self.raise_segment(p.x, p.x + fi.width, p.y + fi.height, p.block_id)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Verify local structural invariants (no full geometry recompute).

        Checks: terminal sentinel present, strictly increasing x with no
        duplicate/merge-able adjacent heights, _owns sorted with no
        duplicate or degenerate ownership ranges. O(len(_segs) + len(_owns)).
        """
        if not self._segs or self._segs[-1] != (self._width, 0):
            raise ValueError('OwnershipSkyline: missing/incorrect terminal sentinel')
        xs = [x for x, _ in self._segs]
        if xs != sorted(xs) or len(set(xs)) != len(xs):
            raise ValueError('OwnershipSkyline: _segs breakpoints not strictly increasing')
        for i in range(len(self._segs) - 2):
            if self._segs[i][1] == self._segs[i + 1][1]:
                raise ValueError(
                    f'OwnershipSkyline: adjacent segments at index {i}/{i+1} '
                    f'share height {self._segs[i][1]} (should have been merged)'
                )
        if self._owns != sorted(self._owns):
            raise ValueError('OwnershipSkyline: _owns is not sorted')
        seen: Set[int] = set()
        for x0, x1, _h, bid in self._owns:
            if x0 >= x1:
                raise ValueError(f'OwnershipSkyline: degenerate ownership range for block {bid}')
            if bid in seen:
                raise ValueError(f'OwnershipSkyline: duplicate ownership record for block {bid}')
            seen.add(bid)

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self) -> 'OwnershipSkyline':
        """Return an independent copy."""
        s = OwnershipSkyline.__new__(OwnershipSkyline)
        s._width = self._width
        s._segs = list(self._segs)
        s._owns = list(self._owns)
        return s

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _recompute_range(self, x0: int, x1: int) -> None:
        """Recompute _segs in [x0, x1) from surviving ownership records.

        Algorithm:
          1. Collect all ownership records that overlap [x0, x1).
          2. Collect all x-breakpoints from those records within [x0, x1).
          3. For each sub-interval between breakpoints, find the max height
             among overlapping ownership records.
          4. Apply those heights to _segs using set_segment.
        """
        # Collect overlapping ownership records
        relevant: List[Tuple[int, int, int]] = []  # (a0, a1, h)
        for a0, a1, h, _ in self._owns:
            if a0 < x1 and a1 > x0:
                relevant.append((a0, a1, h))

        # Collect breakpoints within [x0, x1]
        pts: Set[int] = {x0, x1}
        for a0, a1, _ in relevant:
            if x0 < a0 < x1:
                pts.add(a0)
            if x0 < a1 < x1:
                pts.add(a1)
        sorted_pts = sorted(pts)

        # Apply heights sub-interval by sub-interval
        for i in range(len(sorted_pts) - 1):
            sx, ex = sorted_pts[i], sorted_pts[i + 1]
            mid = (sx + ex) * 0.5
            new_h = max(
                (h for (a0, a1, h) in relevant if a0 <= mid < a1),
                default=0,
            )
            self._update_range(sx, ex, new_h, mode='set')

    def _seg_idx(self, x: int) -> int:
        """Binary-search for the segment containing position *x*."""
        lo, hi = 0, len(self._segs) - 2
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if self._segs[mid][0] <= x:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _insert_breakpoint(self, x: int) -> None:
        """Ensure a breakpoint at *x* exists, inheriting the enclosing height."""
        segs = self._segs
        lo, hi = 0, len(segs) - 1
        while lo < hi:
            mid = (lo + hi) >> 1
            if segs[mid][0] < x:
                lo = mid + 1
            else:
                hi = mid
        if segs[lo][0] == x:
            return
        inherit = segs[lo - 1][1] if lo > 0 else 0
        segs.insert(lo, (x, inherit))

    def _segs_raise(self, x0: int, x1: int, height: int) -> None:
        self._update_range(x0, x1, height, mode='raise')

    def _update_range(self, x0: int, x1: int, height: int, mode: str) -> None:
        """Core incremental update of _segs in [x0, x1)."""
        if x0 >= x1:
            return
        self._insert_breakpoint(x0)
        self._insert_breakpoint(x1)
        segs = self._segs
        i = 0
        while i < len(segs) - 1:
            sx = segs[i][0]
            ex = segs[i + 1][0]
            if ex <= x0:
                i += 1
                continue
            if sx >= x1:
                break
            sh = segs[i][1]
            new_h = max(sh, height) if mode == 'raise' else height
            segs[i] = (sx, new_h)
            i += 1
        self._merge_equal()

    def _merge_equal(self) -> None:
        """Remove redundant breakpoints where adjacent heights are equal."""
        segs = self._segs
        i = 0
        while i < len(segs) - 2:
            if segs[i][1] == segs[i + 1][1]:
                del segs[i + 1]
            else:
                i += 1


# Expose under the stable alias used by SolutionState
Skyline = OwnershipSkyline


# ═══════════════════════════════════════════════════════════════════════════════
# FreeRect helpers
# ═══════════════════════════════════════════════════════════════════════════════

# Axis-aligned rectangle stored as (x0, y0, x1, y1)
FreeRect = Tuple[int, int, int, int]


def _rects_overlap(a: FreeRect, b: FreeRect) -> bool:
    """True when two open-interval rectangles have a non-empty intersection."""
    return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]


def _split_rect(rect: FreeRect, placed: FreeRect) -> List[FreeRect]:
    """Split *rect* around *placed*, yielding up to four sub-rectangles."""
    rx0, ry0, rx1, ry1 = rect
    px0, py0, px1, py1 = placed
    out: List[FreeRect] = []
    if px0 > rx0: out.append((rx0, ry0, px0, ry1))
    if px1 < rx1: out.append((px1, ry0, rx1, ry1))
    if py0 > ry0: out.append((rx0, ry0, rx1, py0))
    if py1 < ry1: out.append((rx0, py1, rx1, ry1))
    return [(x0, y0, x1, y1) for x0, y0, x1, y1 in out if x1 > x0 and y1 > y0]


def _remove_dominated(rects: List[FreeRect]) -> List[FreeRect]:
    """Purge rectangles fully contained within a strictly larger rectangle.

    Runs in O(n²).  The domination filter bounds the list size in practice
    so n stays small even after many insertions.
    """
    n = len(rects)
    if n <= 1:
        return rects
    keep = bytearray(b'\x01' * n)
    for i in range(n):
        if not keep[i]:
            continue
        ai = rects[i]
        for j in range(n):
            if i == j or not keep[j]:
                continue
            bj = rects[j]
            if bj[0] <= ai[0] and bj[1] <= ai[1] and bj[2] >= ai[2] and bj[3] >= ai[3]:
                if bj != ai or j < i:
                    keep[i] = 0
                    break
    return [r for r, k in zip(rects, keep) if k]


# ═══════════════════════════════════════════════════════════════════════════════
# MaxRects  (strategy: FreeRectangleManager)
# ═══════════════════════════════════════════════════════════════════════════════

class MaxRects:
    """Incremental maximal empty rectangle tracker per bay.

    Insertion: standard Guillotine/MaxRects split (O(n) per insertion).
    Removal:   four-directional extension from the freed footprint using
               the remaining placements to bound each extension.  This
               generates up to 6 new maximal candidate rectangles without
               any O(n) rebuild.

    Rebuild (emergency): triggered automatically when the split counter
    exceeds ``_REBUILD_THRESHOLD``.  ``needs_rebuild()`` must be checked
    after *both* ``insert_footprint`` and ``remove_footprint`` — both
    operations can grow ``_rects`` (splitting on insert, four-directional
    extension candidates on remove) — and SolutionState checks it after
    both. After a rebuild, the counter resets.

    Invariants:
        • No free rectangle overlaps any placed footprint.
        • Every point not covered by a placed footprint is contained in at
          least one free rectangle (completeness, maintained approximately;
          exact MER guarantee only after a rebuild).
        • No free rectangle is strictly dominated by another.
    """

    _REBUILD_THRESHOLD: int = 256

    __slots__ = ('_rects', '_bay_w', '_bay_h', '_splits')

    def __init__(self, bay_w: int, bay_h: int) -> None:
        self._bay_w: int = bay_w
        self._bay_h: int = bay_h
        self._rects: List[FreeRect] = [(0, 0, bay_w, bay_h)]
        self._splits: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def insert_footprint(self, x0: int, y0: int, x1: int, y1: int) -> None:
        """Split free rectangles around the placed footprint."""
        placed = (x0, y0, x1, y1)
        new_rects: List[FreeRect] = []
        nsplit = 0
        for r in self._rects:
            if not _rects_overlap(r, placed):
                new_rects.append(r)
            else:
                new_rects.extend(_split_rect(r, placed))
                nsplit += 1
        if nsplit:
            self._splits += nsplit
            new_rects = _remove_dominated(new_rects)
        self._rects = new_rects

    def remove_footprint(
        self,
        x0: int, y0: int, x1: int, y1: int,
        remaining_fps: List[FreeRect],
    ) -> None:
        """Restore free space incrementally using four-directional extension.

        Generates up to six new maximal free rectangles that contain the
        freed footprint, bounded by the remaining placed footprints.

        Args:
            x0, y0, x1, y1: Freed footprint.
            remaining_fps:  List of (x0,y0,x1,y1) for all blocks still placed
                            in this bay (does NOT include the block just removed).

        Note:
            Like ``insert_footprint``, this can grow ``_rects`` (it appends
            up to six candidates before pruning dominated ones), so it also
            counts toward the rebuild-trigger budget: growing the free-rect
            list without ever re-checking ``needs_rebuild()`` would let
            ``_rects`` — and the O(n²) domination filter over it — grow
            unbounded across a long removal-heavy search run.

        Correctness note (fixed):
            The directional bounds (lx/rx/by/ty) are each computed by
            scanning only the footprints that overlap the freed rectangle's
            *row* (for lx/rx) or *column* (for by/ty). That is sufficient to
            bound each 1-D extension, but the *combined* diagonal candidate
            ``(lx, by, rx, ty)`` (and, in sparser cases, the plain
            horizontal/vertical extensions too) can still land on top of a
            footprint that shares neither the freed row nor the freed
            column — e.g. an unrelated block elsewhere in the bay that
            happens to fall inside the union rectangle. The previous
            implementation appended such candidates unconditionally, which
            could silently mark already-occupied space as free. Every
            candidate is therefore now checked against ``remaining_fps``
            before being added, so ``_rects`` can never contain a rectangle
            that overlaps a currently-placed footprint.
        """
        # Compute directional extension bounds
        lx = self._ext_left(x0, y0, y1, remaining_fps)
        rx = self._ext_right(x1, y0, y1, remaining_fps)
        by = self._ext_down(y0, x0, x1, remaining_fps)
        ty = self._ext_up(y1, x0, x1, remaining_fps)

        # Generate candidate maximal rectangles
        freed = (x0, y0, x1, y1)
        candidates: List[FreeRect] = [
            freed,
            (lx, y0, rx, y1),   # full horizontal extension
            (x0, by, x1, ty),   # full vertical extension
            (lx, by, rx, ty),   # unconstrained extension
            (lx, y0, x1, y1),   # extend left only
            (x0, y0, rx, y1),   # extend right only
        ]
        new_rects = list(self._rects)
        nsplit = 0
        for c in candidates:
            cx0, cy0, cx1, cy1 = c
            if cx1 <= cx0 or cy1 <= cy0:
                continue
            # Directional bounds alone don't guarantee the candidate avoids
            # every remaining footprint (see correctness note above); verify
            # directly before trusting it as free space.
            if any(_rects_overlap(c, fp) for fp in remaining_fps):
                continue
            new_rects.append(c)
            nsplit += 1
        self._rects = _remove_dominated(new_rects)
        # Removal grows the candidate list just like insertion splits do, so
        # it must count the same way toward the rebuild budget (previously
        # this decremented the counter, which could suppress rebuilds
        # indefinitely and let `_rects` grow without bound).
        if nsplit:
            self._splits += nsplit

    def rebuild(self, footprints: List[FreeRect]) -> None:
        """Full reconstruction from the current set of placed footprints."""
        self._rects = [(0, 0, self._bay_w, self._bay_h)]
        self._splits = 0
        for fp in footprints:
            self.insert_footprint(*fp)

    def needs_rebuild(self) -> bool:
        """True when accumulated splits exceed the emergency threshold."""
        return self._splits > self._REBUILD_THRESHOLD

    def free_rects(self) -> List[FreeRect]:
        """Return a defensive copy of the current free-rectangle list."""
        return list(self._rects)

    def fits(self, width: int, height: int) -> bool:
        """True if any free rectangle can accommodate (width × height)."""
        for x0, y0, x1, y1 in self._rects:
            if x1 - x0 >= width and y1 - y0 >= height:
                return True
        return False

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Verify local structural invariants only.

        Checks every free rectangle is non-degenerate and within bay
        bounds, and that the split counter is sane. Does NOT check
        non-overlap against placed footprints (that requires occupancy
        data this class doesn't own — see
        ``SolutionState.verify_free_rectangles`` for that cross-check).
        O(len(_rects)).
        """
        for r in self._rects:
            x0, y0, x1, y1 = r
            if x1 <= x0 or y1 <= y0:
                raise ValueError(f'MaxRects: degenerate free rect {r}')
            if x0 < 0 or y0 < 0 or x1 > self._bay_w or y1 > self._bay_h:
                raise ValueError(f'MaxRects: free rect {r} out of bay bounds '
                                 f'({self._bay_w}x{self._bay_h})')
        if self._splits < 0:
            raise ValueError(f'MaxRects: negative split counter {self._splits}')

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self) -> 'MaxRects':
        mr = MaxRects.__new__(MaxRects)
        mr._bay_w = self._bay_w
        mr._bay_h = self._bay_h
        mr._rects = list(self._rects)
        mr._splits = self._splits
        return mr

    # ------------------------------------------------------------------
    # Private: directional extension helpers
    # ------------------------------------------------------------------

    def _ext_left(self, qx: int, y0: int, y1: int,
                  fps: List[FreeRect]) -> int:
        """Rightmost x1 of any placed block strictly left of *qx* overlapping y."""
        best = 0
        for fx0, fy0, fx1, fy1 in fps:
            if fx1 <= qx and fy0 < y1 and fy1 > y0:
                if fx1 > best:
                    best = fx1
        return best

    def _ext_right(self, qx: int, y0: int, y1: int,
                   fps: List[FreeRect]) -> int:
        """Leftmost x0 of any placed block at or right of *qx* overlapping y."""
        best = self._bay_w
        for fx0, fy0, fx1, fy1 in fps:
            if fx0 >= qx and fy0 < y1 and fy1 > y0:
                if fx0 < best:
                    best = fx0
        return best

    def _ext_down(self, qy: int, x0: int, x1: int,
                  fps: List[FreeRect]) -> int:
        """Highest y1 of any placed block strictly below *qy* overlapping x."""
        best = 0
        for fx0, fy0, fx1, fy1 in fps:
            if fy1 <= qy and fx0 < x1 and fx1 > x0:
                if fy1 > best:
                    best = fy1
        return best

    def _ext_up(self, qy: int, x0: int, x1: int,
                fps: List[FreeRect]) -> int:
        """Lowest y0 of any placed block at or above *qy* overlapping x."""
        best = self._bay_h
        for fx0, fy0, fx1, fy1 in fps:
            if fy0 >= qy and fx0 < x1 and fx1 > x0:
                if fy0 < best:
                    best = fy0
        return best


# Expose under the stable alias used by SolutionState
FreeRectangles = MaxRects


# ═══════════════════════════════════════════════════════════════════════════════
# AdaptiveSpatialIndex  (strategy: SpatialIndex)
# ═══════════════════════════════════════════════════════════════════════════════

class AdaptiveSpatialIndex:
    """Grid-hash spatial index with adaptive cell sizing and exact overlap.

    Stores each block's footprint so that ``exact_overlaps()`` returns only
    blocks whose footprints genuinely intersect the query rectangle — no
    post-filtering required by the caller.

    Adaptive cell sizing:
        The initial cell size targets ~10 × 10 = 100 cells per bay.
        After every ``_REHASH_INTERVAL`` insertions, the running average
        block size is used to recompute an optimal cell size.  If the new
        optimum deviates by more than 50 % from the current one, the index
        is rehashed.

    Complexity:
        insert / remove:     O(k) where k = cells covered by the footprint.
        candidates():        O(k + m) where m = blocks in nearby cells.
        exact_overlaps():    O(k + m) with no external post-filtering.
    """

    _REHASH_INTERVAL: int = 64

    __slots__ = (
        '_bay_w', '_bay_h', '_cell', '_cols', '_rows',
        '_grid', '_fps',
        '_n', '_sum_w', '_sum_h', '_since_rehash',
    )

    def __init__(self, bay_w: int, bay_h: int, cell_size: int = 0) -> None:
        self._bay_w: int = bay_w
        self._bay_h: int = bay_h
        if cell_size <= 0:
            cell_size = max(1, min(bay_w, bay_h) // 10)
        self._cell: int = cell_size
        self._cols: int = math.ceil(bay_w / cell_size)
        self._rows: int = math.ceil(bay_h / cell_size)
        self._grid: Dict[Tuple[int, int], Set[int]] = {}
        self._fps: Dict[int, FreeRect] = {}     # block_id → footprint
        self._n: int = 0
        self._sum_w: float = 0.0
        self._sum_h: float = 0.0
        self._since_rehash: int = 0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def insert(self, block_id: int, x0: int, y0: int, x1: int, y1: int) -> None:
        """Register *block_id* with footprint ``[x0,x1)×[y0,y1)``."""
        self._fps[block_id] = (x0, y0, x1, y1)
        self._n += 1
        self._sum_w += x1 - x0
        self._sum_h += y1 - y0
        self._since_rehash += 1
        if self._since_rehash >= self._REHASH_INTERVAL:
            self._maybe_rehash()
        for cell in self._cells_for(x0, y0, x1, y1):
            bucket = self._grid.get(cell)
            if bucket is None:
                self._grid[cell] = {block_id}
            else:
                bucket.add(block_id)

    def remove(self, block_id: int, x0: int, y0: int, x1: int, y1: int) -> None:
        """Unregister *block_id* from all cells it occupies."""
        self._fps.pop(block_id, None)
        self._n = max(0, self._n - 1)
        self._sum_w = max(0.0, self._sum_w - (x1 - x0))
        self._sum_h = max(0.0, self._sum_h - (y1 - y0))
        for cell in self._cells_for(x0, y0, x1, y1):
            bucket = self._grid.get(cell)
            if bucket:
                bucket.discard(block_id)
                if not bucket:
                    del self._grid[cell]

    def candidates(self, x0: int, y0: int, x1: int, y1: int) -> Set[int]:
        """Return block_ids in cells touching the query rect (may include false positives)."""
        result: Set[int] = set()
        for cell in self._cells_for(x0, y0, x1, y1):
            bucket = self._grid.get(cell)
            if bucket:
                result.update(bucket)
        return result

    def exact_overlaps(self, x0: int, y0: int, x1: int, y1: int) -> Set[int]:
        """Return block_ids whose stored footprint genuinely overlaps the query rect."""
        q = (x0, y0, x1, y1)
        return {
            bid for bid in self.candidates(x0, y0, x1, y1)
            if _rects_overlap(self._fps[bid], q)
        }

    def neighbours(self, x0: int, y0: int, x1: int, y1: int,
                   gap: int = 1) -> Set[int]:
        """Return block_ids in the expanded neighbourhood (touching / adjacent)."""
        return self.candidates(x0 - gap, y0 - gap, x1 + gap, y1 + gap)

    def footprint(self, block_id: int) -> Optional[FreeRect]:
        """Return the stored footprint for *block_id*, or None."""
        return self._fps.get(block_id)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Verify grid ↔ footprint bidirectional consistency.

        Every stored footprint must appear in exactly the cells it covers,
        every bucket must be non-empty, and every bucket entry must
        reference a currently-stored footprint. O(n + cells).
        """
        for bid, fp in self._fps.items():
            for cell in self._cells_for(*fp):
                bucket = self._grid.get(cell)
                if not bucket or bid not in bucket:
                    raise ValueError(
                        f'AdaptiveSpatialIndex: block {bid} missing from cell {cell}'
                    )
        for cell, bucket in self._grid.items():
            if not bucket:
                raise ValueError(f'AdaptiveSpatialIndex: empty bucket retained at {cell}')
            for bid in bucket:
                if bid not in self._fps:
                    raise ValueError(
                        f'AdaptiveSpatialIndex: cell {cell} references unknown block {bid}'
                    )

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self) -> 'AdaptiveSpatialIndex':
        si = AdaptiveSpatialIndex.__new__(AdaptiveSpatialIndex)
        si._bay_w = self._bay_w
        si._bay_h = self._bay_h
        si._cell = self._cell
        si._cols = self._cols
        si._rows = self._rows
        si._grid = {k: set(v) for k, v in self._grid.items()}
        si._fps = dict(self._fps)
        si._n = self._n
        si._sum_w = self._sum_w
        si._sum_h = self._sum_h
        si._since_rehash = self._since_rehash
        return si

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _cells_for(
        self, x0: int, y0: int, x1: int, y1: int
    ) -> Iterator[Tuple[int, int]]:
        x0, y0, x1, y1 = int(x0), int(y0), int(x1), int(y1)
        c0 = max(0, x0 // self._cell)
        c1 = min(self._cols - 1, max(c0, (x1 - 1) // self._cell))
        r0 = max(0, y0 // self._cell)
        r1 = min(self._rows - 1, max(r0, (y1 - 1) // self._cell))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                yield (r, c)

    def _maybe_rehash(self) -> None:
        """Rehash if the optimal cell size diverges > 50 % from current."""
        self._since_rehash = 0
        if self._n == 0:
            return
        avg_w = self._sum_w / self._n
        avg_h = self._sum_h / self._n
        optimal = max(1, int(min(avg_w, avg_h) * 0.75))
        if optimal == 0 or abs(optimal - self._cell) / self._cell < 0.5:
            return
        # Rebuild grid with new cell size
        old_fps = dict(self._fps)
        self._cell = optimal
        self._cols = math.ceil(self._bay_w / optimal)
        self._rows = math.ceil(self._bay_h / optimal)
        self._grid = {}
        for bid, (fx0, fy0, fx1, fy1) in old_fps.items():
            for cell in self._cells_for(fx0, fy0, fx1, fy1):
                bucket = self._grid.get(cell)
                if bucket is None:
                    self._grid[cell] = {bid}
                else:
                    bucket.add(bid)


# Expose under the stable alias
SpatialIndex = AdaptiveSpatialIndex


# ═══════════════════════════════════════════════════════════════════════════════
# AugmentedTemporalIndex  (strategy: TemporalIndex)
# ═══════════════════════════════════════════════════════════════════════════════

class AugmentedTemporalIndex:
    """Sorted-interval index with augmented max-exit for O(log n + k) overlap.

    Intervals are stored as ``(entry_time, exit_time, block_id)`` sorted by
    entry_time (then exit, then block_id) for binary-search access.

    Augmentation: ``_max_exit`` is the global maximum exit_time across all
    stored intervals, kept current via a parallel sorted multiset of exit
    times (``_exit_times``) rather than a full O(n) rescan on every removal
    (the previous implementation recomputed ``max(x for ... in self._ivs)``
    whenever the removed interval happened to hold the current max, which
    silently degraded every such removal to O(n) and broke the documented
    O(log n + k) removal complexity). With ``_exit_times`` maintained
    alongside ``_ivs``, the running max is always ``_exit_times[-1]`` — O(1)
    to read after any insert/remove.

    For ``overlapping(t_start, t_end)``:
        1. Binary-search the upper boundary (first entry ≥ t_end).
        2. Scan from 0 to that boundary, filtering exit > t_start.
        3. Early-exit as soon as the running max-exit falls below t_start.

    Complexity: O(log n + k) expected for typical search patterns where k
    (the overlap count) is small; O(log n + m) worst case where m ≤ n.

    Invariants:
        • _ivs is sorted by (entry_time, exit_time, block_id).
        • _exit_times is the sorted multiset of exit times over _ivs.
        • _max_exit == _exit_times[-1] (0 if empty) == max exit_time among
          all intervals.
        • Every placed block has exactly one interval.
    """

    __slots__ = ('_ivs', '_exit_times', '_max_exit')

    def __init__(self) -> None:
        self._ivs: List[Tuple[int, int, int]] = []   # (entry, exit, bid)
        self._exit_times: List[int] = []              # sorted multiset of exits
        self._max_exit: int = 0

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def insert(self, block_id: int, entry: int, exit_: int) -> None:
        """Register an interval for *block_id*."""
        bisect.insort(self._ivs, (entry, exit_, block_id))
        bisect.insort(self._exit_times, exit_)
        self._max_exit = self._exit_times[-1]

    def remove(self, block_id: int, entry: int, exit_: int) -> None:
        """Unregister the interval for *block_id*."""
        item = (entry, exit_, block_id)
        lo = bisect.bisect_left(self._ivs, item)
        while lo < len(self._ivs):
            if self._ivs[lo] == item:
                del self._ivs[lo]
                break
            if self._ivs[lo][0] > entry:
                break
            lo += 1
        # Remove exactly one occurrence of exit_ from the multiset.
        ei = bisect.bisect_left(self._exit_times, exit_)
        if ei < len(self._exit_times) and self._exit_times[ei] == exit_:
            del self._exit_times[ei]
        self._max_exit = self._exit_times[-1] if self._exit_times else 0

    # ------------------------------------------------------------------
    # Query API
    # ------------------------------------------------------------------

    def overlapping(
        self, t_start: int, t_end: int
    ) -> List[Tuple[int, int, int]]:
        """Return intervals overlapping ``[t_start, t_end)`` (entry < t_end,
        exit > t_start).

        Uses the augmented max_exit for early termination.
        """
        if not self._ivs or self._max_exit <= t_start:
            return []
        # Binary search: first index with entry >= t_end
        hi = bisect.bisect_left(self._ivs, (t_end, 0, 0))
        result: List[Tuple[int, int, int]] = []
        for i in range(hi):
            iv = self._ivs[i]
            if iv[1] > t_start:
                result.append(iv)
        return result

    def active_at(self, t: int) -> List[int]:
        """Return block_ids active at time *t* (entry ≤ t < exit)."""
        if not self._ivs or self._max_exit <= t:
            return []
        # All entries with entry_time <= t
        hi = bisect.bisect_right(self._ivs, (t, _INT_MAX, _INT_MAX))
        return [bid for (e, x, bid) in self._ivs[:hi] if x > t]

    def next_event_after(self, t: int) -> Optional[int]:
        """Return the earliest entry or exit time strictly after *t*."""
        best: Optional[int] = None
        for e, x, _ in self._ivs:
            for ev_t in (e, x):
                if ev_t > t:
                    if best is None or ev_t < best:
                        best = ev_t
        return best

    def windows(self, min_width: int) -> List[Tuple[int, int]]:
        """Return gaps of length ≥ *min_width* where no block is active."""
        if not self._ivs:
            return []
        times = sorted({e for e, _, _ in self._ivs} |
                       {x for _, x, _ in self._ivs})
        result: List[Tuple[int, int]] = []
        for i in range(len(times) - 1):
            t0, t1 = times[i], times[i + 1]
            if t1 - t0 >= min_width and not self.active_at(t0):
                result.append((t0, t1))
        return result

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Verify sortedness, exit-time cache correctness, and block uniqueness.

        O(n). Does not touch the rest of SolutionState.
        """
        for i in range(len(self._ivs) - 1):
            if self._ivs[i] > self._ivs[i + 1]:
                raise ValueError('AugmentedTemporalIndex: _ivs is not sorted')
        seen: Set[int] = set()
        for _, _, bid in self._ivs:
            if bid in seen:
                raise ValueError(f'AugmentedTemporalIndex: duplicate block_id {bid}')
            seen.add(bid)
        if len(self._exit_times) != len(self._ivs):
            raise ValueError(
                f'AugmentedTemporalIndex: _exit_times length '
                f'{len(self._exit_times)} != _ivs length {len(self._ivs)}'
            )
        if self._exit_times != sorted(self._exit_times):
            raise ValueError('AugmentedTemporalIndex: _exit_times is not sorted')
        expected_max = self._exit_times[-1] if self._exit_times else 0
        if self._max_exit != expected_max:
            raise ValueError(
                f'AugmentedTemporalIndex: _max_exit={self._max_exit} != '
                f'expected {expected_max}'
            )

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self) -> 'AugmentedTemporalIndex':
        ti = AugmentedTemporalIndex.__new__(AugmentedTemporalIndex)
        ti._ivs = list(self._ivs)
        ti._exit_times = list(self._exit_times)
        ti._max_exit = self._max_exit
        return ti


_INT_MAX = (1 << 62)

# Expose under stable alias
TemporalIndex = AugmentedTemporalIndex


# ═══════════════════════════════════════════════════════════════════════════════
# PlacementIndex  (enhanced with by_block, empty-container cleanup)
# ═══════════════════════════════════════════════════════════════════════════════

class PlacementIndex:
    """Multi-keyed lookup table for placed blocks.

    Maintains:
        by_bay[bay_id]              → set of block_ids
        by_block[block_id]          → Placement (same as assignments dict,
                                       but avoids external dependency)
        by_schedule[(entry, exit)]  → set of block_ids
        by_orientation[orient_idx]  → set of block_ids

    Empty sets are removed eagerly after every deletion to prevent unbounded
    memory growth during long ALNS runs.

    Invariants:
        • Every key present in any table maps to a non-empty set.
        • by_block maps each placed block_id to its current Placement.
    """

    __slots__ = ('by_bay', 'by_block', 'by_schedule', 'by_orientation')

    def __init__(self) -> None:
        self.by_bay: Dict[int, Set[int]] = {}
        self.by_block: Dict[int, Placement] = {}
        self.by_schedule: Dict[Tuple[int, int], Set[int]] = {}
        self.by_orientation: Dict[int, Set[int]] = {}

    def add(self, p: Placement) -> None:
        """Register *p* in all indices."""
        self.by_block[p.block_id] = p
        self.by_bay.setdefault(p.bay_id, set()).add(p.block_id)
        self.by_schedule.setdefault(
            (p.entry_time, p.exit_time), set()
        ).add(p.block_id)
        self.by_orientation.setdefault(p.orient_idx, set()).add(p.block_id)

    def discard(self, p: Placement) -> None:
        """Unregister *p* from all indices; prune empty containers."""
        self.by_block.pop(p.block_id, None)
        self._discard_from(self.by_bay, p.bay_id, p.block_id)
        self._discard_from(
            self.by_schedule, (p.entry_time, p.exit_time), p.block_id
        )
        self._discard_from(self.by_orientation, p.orient_idx, p.block_id)

    def blocks_in_bay(self, bay_id: int) -> Set[int]:
        """Return the set of block_ids placed in *bay_id* (may be empty)."""
        return self.by_bay.get(bay_id, _EMPTY_SET)

    def blocks_with_schedule(self, entry: int, exit_: int) -> Set[int]:
        return self.by_schedule.get((entry, exit_), _EMPTY_SET)

    def blocks_with_orientation(self, orient_idx: int) -> Set[int]:
        return self.by_orientation.get(orient_idx, _EMPTY_SET)

    def get_placement(self, block_id: int) -> Optional[Placement]:
        return self.by_block.get(block_id)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Verify by_block is exactly cross-referenced by every secondary index.

        Checks no empty container is retained and that by_bay/by_schedule/
        by_orientation agree with by_block for every placed block.
        O(number of placed blocks).
        """
        for bay_id, ids in self.by_bay.items():
            if not ids:
                raise ValueError(f'PlacementIndex: empty by_bay bucket for bay {bay_id}')
        for key, ids in self.by_schedule.items():
            if not ids:
                raise ValueError(f'PlacementIndex: empty by_schedule bucket for {key}')
        for key, ids in self.by_orientation.items():
            if not ids:
                raise ValueError(f'PlacementIndex: empty by_orientation bucket for {key}')
        for bid, p in self.by_block.items():
            if bid != p.block_id:
                raise ValueError(
                    f'PlacementIndex: by_block key {bid} != placement.block_id {p.block_id}'
                )
            if bid not in self.by_bay.get(p.bay_id, _EMPTY_SET):
                raise ValueError(f'PlacementIndex: block {bid} missing from by_bay[{p.bay_id}]')
            if bid not in self.by_schedule.get((p.entry_time, p.exit_time), _EMPTY_SET):
                raise ValueError(f'PlacementIndex: block {bid} missing from by_schedule')
            if bid not in self.by_orientation.get(p.orient_idx, _EMPTY_SET):
                raise ValueError(f'PlacementIndex: block {bid} missing from by_orientation')

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self) -> 'PlacementIndex':
        pi = PlacementIndex.__new__(PlacementIndex)
        pi.by_bay = {k: set(v) for k, v in self.by_bay.items()}
        pi.by_block = dict(self.by_block)
        pi.by_schedule = {k: set(v) for k, v in self.by_schedule.items()}
        pi.by_orientation = {k: set(v) for k, v in self.by_orientation.items()}
        return pi

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    @staticmethod
    def _discard_from(d: dict, key: Any, value: int) -> None:
        s = d.get(key)
        if s is not None:
            s.discard(value)
            if not s:
                del d[key]


_EMPTY_SET: Set[int] = frozenset()  # type: ignore[assignment]


# ═══════════════════════════════════════════════════════════════════════════════
# EventLog  (incremental per-timestamp serialisation)
# ═══════════════════════════════════════════════════════════════════════════════

class EventLog:
    """Incremental ENTRY / EXIT event log with per-timestamp dirty tracking.

    Internal structure:
        ``_events[t]`` – list of event dicts at time *t*, EXIT before ENTRY.
        ``_dirty_ts``  – set of time-steps modified since last serialisation.
        ``_cached``    – fully serialised ``{'operations': {str(t): [...]}}``
                         rebuilt only for dirty time-steps.

    Invariants:
        • For every placed block exactly one ENTRY and one EXIT event exist.
        • EXIT events are prepended so they precede ENTRY events at the same t.
        • ``_dirty_ts`` is empty iff ``_cached`` is fully up-to-date.
        • The returned cached dict is never mutated by callers (defensive copy
          returned where appropriate).
    """

    __slots__ = ('_events', '_cached_ops', '_dirty_ts')

    def __init__(self) -> None:
        self._events: Dict[int, List[Dict[str, Any]]] = {}
        # Incrementally maintained serialised operations dict (str keys)
        self._cached_ops: Dict[str, List[Dict[str, Any]]] = {}
        self._dirty_ts: Set[int] = set()

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def add_entry(self, p: Placement) -> None:
        """Append an ENTRY event for *p* at its entry_time."""
        ev: Dict[str, Any] = {
            'type': 'ENTRY',
            'block_id': p.block_id,
            'bay_id': p.bay_id,
            'x': p.x,
            'y': p.y,
            'orient_idx': p.orient_idx,
        }
        self._events.setdefault(p.entry_time, []).append(ev)
        self._dirty_ts.add(p.entry_time)

    def add_exit(self, p: Placement) -> None:
        """Prepend an EXIT event for *p* at its exit_time."""
        ev: Dict[str, Any] = {
            'type': 'EXIT',
            'block_id': p.block_id,
            'bay_id': p.bay_id,
        }
        self._events.setdefault(p.exit_time, []).insert(0, ev)
        self._dirty_ts.add(p.exit_time)

    def remove_entry(self, p: Placement) -> None:
        """Remove the ENTRY event for *p.block_id* at *p.entry_time*."""
        self._remove_event(p.entry_time, 'ENTRY', p.block_id)

    def remove_exit(self, p: Placement) -> None:
        """Remove the EXIT event for *p.block_id* at *p.exit_time*."""
        self._remove_event(p.exit_time, 'EXIT', p.block_id)

    def invalidate(self) -> None:
        """Mark all timestamps as dirty (full rebuild on next serialize)."""
        self._dirty_ts.update(self._events.keys())

    # ------------------------------------------------------------------
    # Serialisation
    # ------------------------------------------------------------------

    def serialize(self) -> Dict[str, Any]:
        """Return the serialised operations dict.

        Only dirty time-steps are re-serialised.  Clean time-steps return
        their already-cached list directly.  The returned dict structure is
        always sorted by time-step key.

        Complexity: O(d log d + n_d) amortised where d = dirty timestamps
        modified since the last call and n_d = events at those timestamps.
        """
        for t in self._dirty_ts:
            key = str(int(round(t)))
            bucket = self._events.get(t)
            if bucket:
                # Defensive copy so callers cannot mutate the cache
                self._cached_ops[key] = list(bucket)
            else:
                self._cached_ops.pop(key, None)
        self._dirty_ts.clear()
        # Return sorted by integer time; the keys are strings so sort by int
        ops = dict(
            sorted(self._cached_ops.items(), key=lambda kv: int(kv[0]))
        )
        return {'operations': ops}

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Verify no empty buckets are retained and ENTRY/EXIT sets match.

        O(number of events). Does not compare against bay_occupancy — that
        cross-check lives in ``SolutionState.verify_event_log``.
        """
        for t, bucket in self._events.items():
            if not bucket:
                raise ValueError(f'EventLog: empty event bucket retained at t={t}')
        entry_ids: Set[int] = set()
        exit_ids: Set[int] = set()
        for bucket in self._events.values():
            for ev in bucket:
                bid = ev['block_id']
                if ev['type'] == 'ENTRY':
                    if bid in entry_ids:
                        raise ValueError(f'EventLog: duplicate ENTRY for block {bid}')
                    entry_ids.add(bid)
                elif ev['type'] == 'EXIT':
                    if bid in exit_ids:
                        raise ValueError(f'EventLog: duplicate EXIT for block {bid}')
                    exit_ids.add(bid)
        if entry_ids != exit_ids:
            raise ValueError(
                f'EventLog: ENTRY/EXIT block sets diverge '
                f'(entry-only={entry_ids - exit_ids}, exit-only={exit_ids - entry_ids})'
            )

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self) -> 'EventLog':
        """Return an independent copy (cached ops retained to avoid rebuild)."""
        el = EventLog.__new__(EventLog)
        el._events = {k: list(v) for k, v in self._events.items()}
        el._cached_ops = {k: list(v) for k, v in self._cached_ops.items()}
        el._dirty_ts = set(self._dirty_ts)
        return el

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _remove_event(self, t: int, ev_type: str, block_id: int) -> None:
        bucket = self._events.get(t)
        if not bucket:
            return
        for i, ev in enumerate(bucket):
            if ev['type'] == ev_type and ev['block_id'] == block_id:
                bucket.pop(i)
                self._dirty_ts.add(t)
                break
        if not bucket:
            del self._events[t]


# ═══════════════════════════════════════════════════════════════════════════════
# DirtyTracker  (per-bay, per-component dirty state)
# ═══════════════════════════════════════════════════════════════════════════════

class DirtyTracker:
    """Fine-grained dirty tracking at bay level and objective-component level.

    Design:
        Rather than a single global flag that invalidates everything on any
        change, this tracker records exactly which bays and which objective
        components were affected.  Objective updaters can then recompute only
        what changed.

    Bay-level components:
        ``WORKLOAD``, ``CONGESTION``, ``UTILIZATION``, ``SKYLINE``, ``RECTS``

    Global components:
        ``BALANCE``, ``SUPPORT``, ``CONTACT``, ``FRAGMENTATION``,
        ``DEAD_SPACE``, ``PENALTIES``, ``TOTAL``
    """

    # Bay-level component names
    WORKLOAD = 'workload'
    CONGESTION = 'congestion'
    UTILIZATION = 'utilization'

    # Global component names
    BALANCE = 'balance'
    SUPPORT = 'support'
    CONTACT = 'contact'
    FRAGMENTATION = 'fragmentation'
    DEAD_SPACE = 'dead_space'
    PENALTIES = 'penalties'
    TOTAL = 'total'

    __slots__ = ('dirty_bays', 'dirty_global')

    def __init__(self) -> None:
        self.dirty_bays: Set[int] = set()
        self.dirty_global: Set[str] = {self.TOTAL}

    def mark_bay(self, bay_id: int) -> None:
        """Mark *bay_id* as having stale local components."""
        self.dirty_bays.add(bay_id)
        self.dirty_global.add(self.TOTAL)
        self.dirty_global.add(self.BALANCE)

    def mark_global(self, component: str) -> None:
        """Mark a global component as stale."""
        self.dirty_global.add(component)
        self.dirty_global.add(self.TOTAL)

    def mark_all(self) -> None:
        """Mark everything as stale (used after full validation clears state)."""
        self.dirty_global.update({
            self.BALANCE, self.SUPPORT, self.CONTACT,
            self.FRAGMENTATION, self.DEAD_SPACE, self.PENALTIES, self.TOTAL,
        })

    def clear(self) -> None:
        """Clear all dirty flags (called after a full validation)."""
        self.dirty_bays.clear()
        self.dirty_global.clear()

    def is_bay_dirty(self, bay_id: int) -> bool:
        return bay_id in self.dirty_bays

    def is_global_dirty(self, component: str) -> bool:
        return component in self.dirty_global

    def any_dirty(self) -> bool:
        return bool(self.dirty_bays or self.dirty_global)

    def copy(self) -> 'DirtyTracker':
        dt = DirtyTracker.__new__(DirtyTracker)
        dt.dirty_bays = set(self.dirty_bays)
        dt.dirty_global = set(self.dirty_global)
        return dt


# ═══════════════════════════════════════════════════════════════════════════════
# ObjectiveComponents  (strategy: ObjectiveUpdater)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class ObjectiveComponents:
    """Decomposed, per-bay objective cache with fine-grained dirty tracking.

    Per-bay arrays:
        ``bay_workload[j]``    – sum of workloads in bay j
        ``bay_util[j]``        – placed area / bay area
        ``bay_congestion[j]``  – workload / bay area

    Global scalars:
        ``workload_balance``, ``congestion_score``, ``bay_utilization``
        (aggregated from per-bay values), plus ``support_score``,
        ``contact_score``, ``fragmentation``, ``dead_space``, ``penalties``.

    Backward-compatible keys (obj1, obj2, obj3, objective) are always
    accessible via ``as_dict()``.

    Dirty tracking is delegated to an embedded DirtyTracker; only the
    components for bays that actually changed are marked stale.
    """

    total: float = math.inf
    obj1: Optional[float] = None
    obj2: Optional[float] = None
    obj3: Optional[float] = None

    # Per-bay arrays (populated by SolutionState.__post_init__)
    bay_workload: List[float] = field(default_factory=list)
    bay_util: List[float] = field(default_factory=list)
    bay_congestion: List[float] = field(default_factory=list)

    # Aggregated global scalars
    workload_balance: float = 0.0
    congestion_score: float = 0.0
    bay_utilization: float = 0.0
    support_score: float = 0.0
    contact_score: float = 0.0
    fragmentation: float = 0.0
    dead_space: float = 0.0
    penalties: float = 0.0

    # Fine-grained dirty tracker
    tracker: DirtyTracker = field(default_factory=DirtyTracker)

    # ------------------------------------------------------------------
    # Mutation
    # ------------------------------------------------------------------

    def invalidate_bay(self, bay_id: int) -> None:
        """Mark only *bay_id* as having stale components."""
        self.tracker.mark_bay(bay_id)

    def invalidate(self, component: str = 'all') -> None:
        """Coarse-grain invalidation (backward-compat shim)."""
        if component == 'all':
            self.total = math.inf
            self.tracker.mark_all()
        else:
            self.tracker.mark_global(component)

    def update_from_validator(self, result: Dict[str, Any]) -> None:
        """Populate all components from a check_feasibility result dict."""
        self.total = float(result.get('objective') or math.inf)
        self.obj1 = result.get('obj1')
        self.obj2 = result.get('obj2')
        self.obj3 = result.get('obj3')
        self.tracker.clear()

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def as_dict(self) -> Dict[str, Optional[float]]:
        """Return ``{objective, obj1, obj2, obj3}`` for backward compatibility."""
        return {
            'objective': self.total,
            'obj1': self.obj1,
            'obj2': self.obj2,
            'obj3': self.obj3,
        }

    def is_dirty(self) -> bool:
        return self.tracker.any_dirty()

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self) -> None:
        """Verify per-bay array lengths agree and total is a sane value.

        O(1) (array-length checks only — does not recompute any objective
        component).
        """
        n = len(self.bay_workload)
        if len(self.bay_util) != n or len(self.bay_congestion) != n:
            raise ValueError(
                f'ObjectiveComponents: per-bay array length mismatch '
                f'(workload={n}, util={len(self.bay_util)}, '
                f'congestion={len(self.bay_congestion)})'
            )
        if not (math.isinf(self.total) or math.isnan(self.total)) and self.total < 0:
            raise ValueError(f'ObjectiveComponents: negative total objective {self.total}')

    # ------------------------------------------------------------------
    # Copy
    # ------------------------------------------------------------------

    def copy(self) -> 'ObjectiveComponents':
        return ObjectiveComponents(
            total=self.total,
            obj1=self.obj1,
            obj2=self.obj2,
            obj3=self.obj3,
            bay_workload=list(self.bay_workload),
            bay_util=list(self.bay_util),
            bay_congestion=list(self.bay_congestion),
            workload_balance=self.workload_balance,
            congestion_score=self.congestion_score,
            bay_utilization=self.bay_utilization,
            support_score=self.support_score,
            contact_score=self.contact_score,
            fragmentation=self.fragmentation,
            dead_space=self.dead_space,
            penalties=self.penalties,
            tracker=self.tracker.copy(),
        )


# ═══════════════════════════════════════════════════════════════════════════════
# BaySnapshot  (lightweight transactional rollback support)
# ═══════════════════════════════════════════════════════════════════════════════

class BaySnapshot:
    """Cheap per-bay snapshot for transactional rollback in move / swap.

    Only captures the mutable per-bay state that a mutation can change:
    occupancy, workload, congestion, skyline, free_rects, spatial_idx.
    Global structures (temporal_idx, placement_idx, event_log, objective)
    are captured separately via their own copy() methods.

    Typical usage::

        snap = BaySnapshot.take(state, {bay_id_a, bay_id_b})
        try:
            state.remove_block(pa)
            state.insert_block(new_pa)
        except Exception:
            snap.restore(state)
            raise
    """

    __slots__ = (
        '_bays',
        '_workload', '_congestion',
        '_occ', '_active',
        '_skyline', '_free_rects', '_spatial_idx',
        '_temporal', '_pidx', '_elog', '_obj',
    )

    def __init__(self) -> None:
        self._bays: Set[int] = set()
        self._workload: Dict[int, float] = {}
        self._congestion: Dict[int, float] = {}
        self._occ: Dict[int, List[Placement]] = {}
        self._active: Dict[int, Set[int]] = {}
        self._skyline: Dict[int, OwnershipSkyline] = {}
        self._free_rects: Dict[int, MaxRects] = {}
        self._spatial_idx: Dict[int, AdaptiveSpatialIndex] = {}
        self._temporal: Optional[AugmentedTemporalIndex] = None
        self._pidx: Optional[PlacementIndex] = None
        self._elog: Optional[EventLog] = None
        self._obj: Optional[ObjectiveComponents] = None

    @classmethod
    def take(cls, state: 'SolutionState', bays: Set[int]) -> 'BaySnapshot':
        """Capture a snapshot of *bays* from *state*."""
        snap = cls()
        snap._bays = set(bays)
        for j in bays:
            snap._workload[j] = state.workload[j]
            snap._congestion[j] = state.congestion[j]
            snap._occ[j] = list(state.bay_occupancy.get(j, []))
            snap._active[j] = set(state.active_blocks.get(j, set()))
            sky = state.skyline.get(j)
            if sky is not None:
                snap._skyline[j] = sky.copy()
            fr = state.free_rects.get(j)
            if fr is not None:
                snap._free_rects[j] = fr.copy()
            si = state.spatial_idx.get(j)
            if si is not None:
                snap._spatial_idx[j] = si.copy()
        snap._temporal = state.temporal_idx.copy()
        snap._pidx = state.placement_idx.copy()
        snap._elog = state.event_log.copy()
        snap._obj = state.objective.copy()
        return snap

    def restore(self, state: 'SolutionState') -> None:
        """Restore *state* to the snapshotted values."""
        for j in self._bays:
            state.workload[j] = self._workload[j]
            state.congestion[j] = self._congestion[j]
            state.bay_occupancy[j] = list(self._occ[j])
            state.active_blocks[j] = set(self._active[j])
            if j in self._skyline:
                state.skyline[j] = self._skyline[j].copy()
            if j in self._free_rects:
                state.free_rects[j] = self._free_rects[j].copy()
            if j in self._spatial_idx:
                state.spatial_idx[j] = self._spatial_idx[j].copy()
        if self._temporal is not None:
            state.temporal_idx = self._temporal.copy()
        if self._pidx is not None:
            state.placement_idx = self._pidx.copy()
        if self._elog is not None:
            state.event_log = self._elog.copy()
        if self._obj is not None:
            state.objective = self._obj.copy()


# ═══════════════════════════════════════════════════════════════════════════════
# SolutionState  (public, incrementally maintained)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class SolutionState:
    """Incrementally maintained auxiliary state for a Solution.

    This is *runtime search state*, not preprocessing: everything here is
    derived from the current set of Placements and is recomputed
    incrementally as that set changes. It never re-derives anything that the
    frozen preprocessing layer (``PreprocessedInstance`` / ``GeometryEngine``)
    already owns — geometry lookups are delegated through ``GeometryCache``,
    which is a thin adapter (see its docstring), not a second source of
    truth for footprints.

    All derived data structures — skylines, free rectangles, spatial indices,
    temporal index, placement index, event log, and objective components — are
    updated by ``insert_block()`` and ``remove_block()`` without ever performing
    a full reconstruction of any structure.

    Backward-compatible shims:
        • ``objective_cache``  (property) → ``objective.as_dict()``
        • ``update_workload()`` / ``update_state()`` → deprecated stubs
        • ``insert_block()`` / ``remove_block()`` are the primary entry points

    Parallel-readiness:
        Immutable data (instance, geometry cache, bay-area and block-workload
        arrays) is separated from mutable search state and can safely be shared
        between any number of read-only evaluators without locking.

    Complexity of the hot operations (all incremental, no full rebuild):
        insert_block(p): O(k log n) — dominated by OwnershipSkyline.raise_segment
                          and MaxRects.insert_footprint (O(current free rects)).
        remove_block(p):  O(k log n) — dominated by OwnershipSkyline.lower_segment
                          and MaxRects.remove_footprint; occasional emergency
                          rebuild is O(occupancy) and is itself bounded by the
                          rebuild threshold, so it is amortized O(1) per call.
        Solution.move():  O(insert + remove) for the two affected bays only,
                          plus O(bays touched) for the BaySnapshot.
        Solution.swap():  O(2 x (insert + remove)) for the (at most two)
                          affected bays.

    Invariants:
        See module docstring for the complete list.
    """

    instance: object

    # Primary occupancy
    bay_occupancy: Dict[int, List[Placement]] = field(default_factory=dict)
    workload: List[float] = field(default_factory=list)
    active_blocks: Dict[int, Set[int]] = field(default_factory=dict)
    congestion: List[float] = field(default_factory=list)

    # Per-bay structures (strategy objects — replaceable)
    skyline: Dict[int, OwnershipSkyline] = field(default_factory=dict)
    free_rects: Dict[int, MaxRects] = field(default_factory=dict)
    spatial_idx: Dict[int, AdaptiveSpatialIndex] = field(default_factory=dict)

    # Global structures
    temporal_idx: AugmentedTemporalIndex = field(
        default_factory=AugmentedTemporalIndex
    )
    placement_idx: PlacementIndex = field(default_factory=PlacementIndex)
    event_log: EventLog = field(default_factory=EventLog)
    objective: ObjectiveComponents = field(default_factory=ObjectiveComponents)

    # Immutable shared data (repr=False for cleaner __repr__)
    _bay_areas: List[float] = field(default_factory=list, repr=False)
    _block_workloads: List[float] = field(default_factory=list, repr=False)
    _geom: Optional[GeometryCache] = field(default=None, repr=False)

    # ------------------------------------------------------------------
    # Backward-compatible property
    # ------------------------------------------------------------------

    @property
    def objective_cache(self) -> Dict[str, Optional[float]]:
        """Backward-compatible view of the objective component dict."""
        return self.objective.as_dict()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        data = raw(self.instance)
        n_bays = len(data['bays'])
        n_blocks = len(data['blocks'])

        if self._geom is None:
            # Adopt a frozen preprocessing GeometryEngine when the instance
            # (or its raw dict) carries one, so GeometryCache never
            # re-derives geometry the preprocessing layer already computed.
            engine = getattr(self.instance, 'geometry_engine', None) or \
                getattr(data, 'geometry_engine', None)
            self._geom = GeometryCache(data, engine=engine)

        if not self.workload:
            self.workload = [0.0] * n_bays
        if not self.congestion:
            self.congestion = [0.0] * n_bays
        if not self._bay_areas:
            self._bay_areas = [
                float(b['width']) * float(b['height']) for b in data['bays']
            ]
        if not self._block_workloads:
            self._block_workloads = [
                float(data['blocks'][i].get('workload', 0.0))
                for i in range(n_blocks)
            ]
        # Initialise per-bay objective arrays
        obj = self.objective
        if not obj.bay_workload:
            obj.bay_workload = [0.0] * n_bays
        if not obj.bay_util:
            obj.bay_util = [0.0] * n_bays
        if not obj.bay_congestion:
            obj.bay_congestion = [0.0] * n_bays

        for j, b in enumerate(data['bays']):
            bw = int(b['width'])
            bh = int(b['height'])
            self.bay_occupancy.setdefault(j, [])
            self.active_blocks.setdefault(j, set())
            if j not in self.skyline:
                self.skyline[j] = OwnershipSkyline(bw)
            if j not in self.free_rects:
                self.free_rects[j] = MaxRects(bw, bh)
            if j not in self.spatial_idx:
                self.spatial_idx[j] = AdaptiveSpatialIndex(bw, bh)

    # ------------------------------------------------------------------
    # Primary mutation entry points
    # ------------------------------------------------------------------

    def insert_block(self, p: Placement) -> None:
        """Register *p* in every incremental structure.

        Called by Solution.insert() inside a transaction.

        Complexity: O(k log n) — see class docstring.
        """
        fi = self._geom.get(p.block_id, p.orient_idx)
        x0, y0 = p.x, p.y
        x1, y1 = x0 + fi.width, y0 + fi.height
        j = p.bay_id

        # Primary occupancy
        self.bay_occupancy[j].append(p)
        self.active_blocks[j].add(p.block_id)

        # Workload / congestion
        self._apply_workload(j, p.block_id, +1)

        # Skyline — O(k log n)
        self.skyline[j].raise_segment(x0, x1, y1, p.block_id)

        # Free rectangles — split on insert
        fr = self.free_rects[j]
        fr.insert_footprint(x0, y0, x1, y1)
        if fr.needs_rebuild():
            fps = [self._geom.bbox(q) for q in self.bay_occupancy[j]]
            fr.rebuild(fps)

        # Spatial index
        self.spatial_idx[j].insert(p.block_id, x0, y0, x1, y1)

        # Temporal index
        self.temporal_idx.insert(p.block_id, p.entry_time, p.exit_time)

        # Placement index
        self.placement_idx.add(p)

        # Event log
        self.event_log.add_entry(p)
        self.event_log.add_exit(p)

        # Objective — per-bay dirty only
        self.objective.invalidate_bay(j)

    def remove_block(self, p: Placement) -> None:
        """Unregister *p* from every incremental structure.

        Called by Solution.remove() inside a transaction.

        Complexity: O(k log n) — see class docstring.
        """
        fi = self._geom.get(p.block_id, p.orient_idx)
        x0, y0 = p.x, p.y
        x1, y1 = x0 + fi.width, y0 + fi.height
        j = p.bay_id

        # Primary occupancy
        try:
            self.bay_occupancy[j].remove(p)
        except ValueError:
            pass
        self.active_blocks[j].discard(p.block_id)

        # Workload / congestion
        self._apply_workload(j, p.block_id, -1)

        # Skyline — truly incremental removal O(k log n)
        self.skyline[j].lower_segment(x0, x1, y1, p.block_id)

        # Free rectangles — proper MER restoration using remaining footprints.
        # remove_footprint() can grow the free-rect list just as
        # insert_footprint() does, so it must be followed by the same
        # needs_rebuild() check (previously this check only ran after
        # insert, letting `_rects` grow unbounded on removal-heavy runs).
        remaining_fps = [self._geom.bbox(q) for q in self.bay_occupancy[j]]
        fr = self.free_rects[j]
        fr.remove_footprint(x0, y0, x1, y1, remaining_fps)
        if fr.needs_rebuild():
            fr.rebuild(remaining_fps)

        # Spatial index
        self.spatial_idx[j].remove(p.block_id, x0, y0, x1, y1)

        # Temporal index
        self.temporal_idx.remove(p.block_id, p.entry_time, p.exit_time)

        # Placement index
        self.placement_idx.discard(p)

        # Event log
        self.event_log.remove_entry(p)
        self.event_log.remove_exit(p)

        # Objective — per-bay dirty only
        self.objective.invalidate_bay(j)

    # ------------------------------------------------------------------
    # Atomic swap helper  (prepare / commit)
    # ------------------------------------------------------------------

    def swap_blocks(
        self,
        pa: Placement, new_pa: Placement,
        pb: Placement, new_pb: Placement,
    ) -> None:
        """Atomically replace *pa*→*new_pa* and *pb*→*new_pb*.

        Removes both placements, then inserts both replacements.
        A BaySnapshot taken by the caller guards the external transaction.

        Complexity: O(2 x (insert + remove)) — see class docstring.
        """
        self.remove_block(pa)
        self.remove_block(pb)
        self.insert_block(new_pa)
        self.insert_block(new_pb)

    # ------------------------------------------------------------------
    # Objective update  (backward-compat shim)
    # ------------------------------------------------------------------

    def update_objective(self, values: Dict[str, Any]) -> None:
        """Populate objective cache from an external dict (backward compat)."""
        for k, v in values.items():
            if k == 'objective':
                self.objective.total = float(v) if v is not None else math.inf
            elif k == 'obj1':
                self.objective.obj1 = v
            elif k == 'obj2':
                self.objective.obj2 = v
            elif k == 'obj3':
                self.objective.obj3 = v
        self.objective.tracker.clear()

    # ------------------------------------------------------------------
    # Backward-compatible stubs
    # ------------------------------------------------------------------

    def update_workload(self, bay_id: int, delta: float) -> None:
        """Deprecated shim; kept for backward compatibility."""
        self.workload[bay_id] += delta
        self.workload[bay_id] = max(0.0, self.workload[bay_id])
        area = self._bay_areas[bay_id] if bay_id < len(self._bay_areas) else 1.0
        self.congestion[bay_id] = self.workload[bay_id] / max(area, 1.0)

    def update_state(self, bay_id: int) -> None:
        """Deprecated shim; kept for backward compatibility."""
        area = self._bay_areas[bay_id] if bay_id < len(self._bay_areas) else 1.0
        self.congestion[bay_id] = self.workload[bay_id] / max(area, 1.0)

    # ------------------------------------------------------------------
    # Lightweight validation (raises; complements verify_all() below)
    # ------------------------------------------------------------------

    def validate(self, level: int = 1) -> None:
        """Raise ``ValueError`` on the first detected local inconsistency.

        This is the raising counterpart to ``verify_all()``: instead of a
        pass/fail dict, it stops at the first problem with a precise
        message, which is what you want for an assertion inside a search
        loop (``if __debug__: state.validate()``).

        Level 1 (default): scalar bookkeeping only — workload sums,
            congestion, no duplicate block ids within a bay, objective
            array-length sanity. O(number of placed blocks).
        Level 2: also calls ``validate()`` on every per-bay/global auxiliary
            structure (skyline, free rects, spatial index, temporal index,
            placement index, event log, geometry cache) to check each
            structure's own local invariants. Still no full reconstruction —
            that is what ``verify_all(level=2)`` is for.
        """
        for j, occ in self.bay_occupancy.items():
            expected = sum(
                self._block_workloads[p.block_id]
                for p in occ
                if p.block_id < len(self._block_workloads)
            )
            if abs(self.workload[j] - expected) > 1e-9:
                raise ValueError(
                    f'SolutionState: workload[{j}]={self.workload[j]} != '
                    f'expected {expected}'
                )
            area = self._bay_areas[j] if j < len(self._bay_areas) else 1.0
            expected_cong = self.workload[j] / max(area, 1.0)
            if abs(self.congestion[j] - expected_cong) > 1e-9:
                raise ValueError(
                    f'SolutionState: congestion[{j}]={self.congestion[j]} != '
                    f'expected {expected_cong}'
                )
            ids = [p.block_id for p in occ]
            if len(ids) != len(set(ids)):
                raise ValueError(f'SolutionState: duplicate block ids in bay {j} occupancy')
        self.objective.validate()
        if level >= 2:
            for j, sky in self.skyline.items():
                sky.validate()
            for j, fr in self.free_rects.items():
                fr.validate()
            for j, si in self.spatial_idx.items():
                si.validate()
            self.temporal_idx.validate()
            self.placement_idx.validate()
            self.event_log.validate()
            self._geom.validate()

    # ------------------------------------------------------------------
    # Verification (configurable debug levels)
    # ------------------------------------------------------------------

    def verify_workload(self) -> bool:
        """Verify workload arrays exactly match bay_occupancy."""
        for j, occ in self.bay_occupancy.items():
            expected = sum(
                self._block_workloads[p.block_id]
                for p in occ
                if p.block_id < len(self._block_workloads)
            )
            if abs(self.workload[j] - expected) > 1e-9:
                return False
        return True

    def verify_skyline(self) -> bool:
        """Verify skylines match a brute-force reconstruction from placements."""
        data = raw(self.instance)
        for j, b in enumerate(data['bays']):
            bw = int(b['width'])
            ref = OwnershipSkyline(bw)
            for p in self.bay_occupancy.get(j, []):
                fi = self._geom.get(p.block_id, p.orient_idx)
                ref.raise_segment(p.x, p.x + fi.width, p.y + fi.height)
            if ref.segments() != self.skyline[j].segments():
                return False
        return True

    def verify_free_rectangles(self) -> bool:
        """Verify no free rectangle overlaps any placed footprint."""
        for j, occ in self.bay_occupancy.items():
            footprints = [self._geom.bbox(p) for p in occ]
            for fr in self.free_rects[j].free_rects():
                for fp in footprints:
                    if _rects_overlap(fr, fp):
                        return False
        return True

    def verify_spatial_index(self) -> bool:
        """Verify spatial index contains exactly the placed block_ids per bay."""
        data = raw(self.instance)
        for j, b in enumerate(data['bays']):
            bw, bh = int(b['width']), int(b['height'])
            expected = {p.block_id for p in self.bay_occupancy.get(j, [])}
            from_idx = self.spatial_idx[j].candidates(0, 0, bw, bh)
            if expected != from_idx:
                return False
        return True

    def verify_temporal_index(self) -> bool:
        """Verify temporal index contains exactly the intervals for placed blocks."""
        expected = sorted(
            (p.entry_time, p.exit_time, p.block_id)
            for occ in self.bay_occupancy.values()
            for p in occ
        )
        return self.temporal_idx._ivs == expected

    def verify_placement_index(self) -> bool:
        """Verify placement index by_bay matches bay_occupancy."""
        for j, occ in self.bay_occupancy.items():
            expected = {p.block_id for p in occ}
            actual = self.placement_idx.by_bay.get(j, set())
            if expected != actual:
                return False
        return True

    def verify_event_log(self) -> bool:
        """Verify event log contains exactly one ENTRY and one EXIT per block."""
        entry_counts: Dict[int, int] = {}
        exit_counts: Dict[int, int] = {}
        for evs in self.event_log._events.values():
            for ev in evs:
                bid = ev['block_id']
                if ev['type'] == 'ENTRY':
                    entry_counts[bid] = entry_counts.get(bid, 0) + 1
                elif ev['type'] == 'EXIT':
                    exit_counts[bid] = exit_counts.get(bid, 0) + 1
        placed = {p.block_id for occ in self.bay_occupancy.values() for p in occ}
        return (set(entry_counts) == placed and set(exit_counts) == placed and
                all(v == 1 for v in entry_counts.values()) and
                all(v == 1 for v in exit_counts.values()))

    def verify_objective(self) -> bool:
        """True when the objective cache is clean (not dirty)."""
        return not self.objective.is_dirty()

    def verify_congestion(self) -> bool:
        """Verify congestion = workload / bay_area for all bays."""
        for j, area in enumerate(self._bay_areas):
            expected = self.workload[j] / max(area, 1.0)
            if abs(self.congestion[j] - expected) > 1e-9:
                return False
        return True

    def verify_all(self, level: int = 1) -> Dict[str, bool]:
        """Run consistency checks at the given *level* (1=fast, 2=thorough).

        Level 1: workload, congestion, objective (cheap scalar checks).
        Level 2: all level-1 plus skyline, free_rects, spatial_index,
                 temporal_index, placement_index, event_log (structural).

        Args:
            level: Verification depth (1 or 2).

        Returns:
            Dict mapping check name to pass/fail bool.
        """
        results: Dict[str, bool] = {
            'workload': self.verify_workload(),
            'congestion': self.verify_congestion(),
            'objective': self.verify_objective(),
        }
        if level >= 2:
            results.update({
                'skyline': self.verify_skyline(),
                'free_rectangles': self.verify_free_rectangles(),
                'spatial_index': self.verify_spatial_index(),
                'temporal_index': self.verify_temporal_index(),
                'placement_index': self.verify_placement_index(),
                'event_log': self.verify_event_log(),
            })
        return results

    # ------------------------------------------------------------------
    # Custom copy  (fast: shares immutable data)
    # ------------------------------------------------------------------

    def copy(self) -> 'SolutionState':
        """Return a fast copy reusing all immutable shared data.

        Shared (not copied):
            instance reference, geometry cache, bay-area array,
            block-workload array.

        Copied (independent):
            All mutable arrays, dicts, and per-bay strategy objects.
        """
        s = SolutionState.__new__(SolutionState)
        # Immutable shared
        s.instance = self.instance
        s._geom = self._geom
        s._bay_areas = self._bay_areas
        s._block_workloads = self._block_workloads
        # Scalar arrays
        s.workload = list(self.workload)
        s.congestion = list(self.congestion)
        # Occupancy
        s.bay_occupancy = {k: list(v) for k, v in self.bay_occupancy.items()}
        s.active_blocks = {k: set(v) for k, v in self.active_blocks.items()}
        # Per-bay strategies
        s.skyline = {k: v.copy() for k, v in self.skyline.items()}
        s.free_rects = {k: v.copy() for k, v in self.free_rects.items()}
        s.spatial_idx = {k: v.copy() for k, v in self.spatial_idx.items()}
        # Global structures
        s.temporal_idx = self.temporal_idx.copy()
        s.placement_idx = self.placement_idx.copy()
        s.event_log = self.event_log.copy()
        s.objective = self.objective.copy()
        return s

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _apply_workload(self, bay_id: int, block_id: int, sign: int) -> None:
        w = (self._block_workloads[block_id]
             if block_id < len(self._block_workloads) else 0.0)
        self.workload[bay_id] += sign * w
        if self.workload[bay_id] < 0.0:
            self.workload[bay_id] = 0.0
        area = (self._bay_areas[bay_id]
                if bay_id < len(self._bay_areas) else 1.0)
        cong = self.workload[bay_id] / max(area, 1.0)
        self.congestion[bay_id] = cong
        # Update per-bay objective arrays
        obj = self.objective
        if bay_id < len(obj.bay_workload):
            obj.bay_workload[bay_id] = self.workload[bay_id]
            obj.bay_congestion[bay_id] = cong


# ═══════════════════════════════════════════════════════════════════════════════
# Solution  (public, mutable, transactional)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Solution:
    """Complete, mutable, transactional solution for the block-stacking problem.

    Core design principles:
        • Every operator (insert, remove, move, swap) guarantees strong
          exception safety: on any failure, all internal structures are
          atomically rolled back to the pre-call state via BaySnapshot.
        • The objective is maintained incrementally per bay; only the bays
          touched by a mutation are marked dirty.
        • copy() shares all immutable data and copies only mutable state,
          making it suitable for high-frequency ALNS clone operations.

    Two levels of validation are intentionally exposed, for two different
    situations:
        • ``validate()`` — expensive, authoritative, calls the external
          ``check_feasibility`` validator over the full serialized solution.
          Use at checkpoints or for a final answer, not in a hot loop.
        • ``check_light()`` — cheap, local, structural self-consistency only
          (delegates to ``SolutionState.verify_all()``). Safe to call after
          every mutation in a debug build of a search loop.

    ═══════════════════════════════════════════════════════════════════════════
    Invariants
    ═══════════════════════════════════════════════════════════════════════════
        assignments[block_id]  ↔  Placement for every placed block
        schedules[block_id]    ↔  (entry_time, exit_time)
        state                  ↔  SolutionState consistent with assignments
        objective_values       ↔  most recently evaluated objective dict
        feasible               ↔  result of last full validation

    ═══════════════════════════════════════════════════════════════════════════
    Extension points (no-op stubs; override in subclasses)
    ═══════════════════════════════════════════════════════════════════════════
        _on_insert(p)
        _on_remove(p)
        _on_move(old, new)
        _on_swap(new_pa, new_pb)

    ═══════════════════════════════════════════════════════════════════════════
    Future extension points (not implemented; designed for override)
    ═══════════════════════════════════════════════════════════════════════════
        delta_objective(p_remove, p_insert) → float   (lazy delta eval)
        undo() / redo()                                (undo-redo stack)
        path_relink(other)                             (path relinking)
    """

    instance: object
    assignments: Dict[int, Placement] = field(default_factory=dict)
    state: Optional[SolutionState] = None
    schedules: Dict[int, Tuple[int, int]] = field(default_factory=dict)
    objective_values: Dict[str, Optional[float]] = field(default_factory=dict)
    feasible: bool = False
    statistics: Dict[str, Any] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def __post_init__(self) -> None:
        if self.state is None:
            self.state = SolutionState(self.instance)
        _init_stats(self.statistics)

    # ------------------------------------------------------------------
    # Backward-compatible properties
    # ------------------------------------------------------------------

    @property
    def block_locations(self) -> Dict[int, Tuple[int, int, int]]:
        """Return ``{block_id: (bay_id, x, y)}`` for all placed blocks."""
        return {i: (p.bay_id, p.x, p.y) for i, p in self.assignments.items()}

    @property
    def orientations(self) -> Dict[int, int]:
        """Return ``{block_id: orient_idx}`` for all placed blocks."""
        return {i: p.orient_idx for i, p in self.assignments.items()}

    # ------------------------------------------------------------------
    # Core operators  (public API, backward-compatible, exception-safe)
    # ------------------------------------------------------------------

    def insert(self, p: Placement) -> None:
        """Insert a new Placement.

        Raises:
            ValueError: if *p.block_id* is already assigned.
        """
        if p.block_id in self.assignments:
            raise ValueError(
                f'Block {p.block_id} is already assigned; call remove() first.'
            )
        self.assignments[p.block_id] = p
        self.schedules[p.block_id] = (p.entry_time, p.exit_time)
        try:
            self.state.insert_block(p)
        except Exception:
            # Rollback the assignments dict on state failure
            self.assignments.pop(p.block_id, None)
            self.schedules.pop(p.block_id, None)
            self.statistics['rollbacks'] = self.statistics.get('rollbacks', 0) + 1
            raise
        self.statistics['inserts'] += 1
        self._on_insert(p)

    def remove(self, block_id: int) -> Placement:
        """Remove and return the Placement for *block_id*.

        Raises:
            KeyError: if *block_id* is not currently assigned.
        """
        p = self.assignments.pop(block_id)
        self.schedules.pop(block_id, None)
        try:
            self.state.remove_block(p)
        except Exception:
            # Rollback the assignments dict on state failure
            self.assignments[block_id] = p
            self.schedules[block_id] = (p.entry_time, p.exit_time)
            self.statistics['rollbacks'] = self.statistics.get('rollbacks', 0) + 1
            raise
        self.statistics['removes'] += 1
        self._on_remove(p)
        return p

    def move(self, block_id: int, placement: Placement) -> None:
        """Relocate *block_id* to *placement* with strong exception safety.

        On any failure during the remove or insert phase, the solution is
        automatically rolled back to its pre-call state via BaySnapshot.
        """
        old_p = self.assignments.get(block_id)
        if old_p is None:
            raise KeyError(block_id)

        affected_bays: Set[int] = {old_p.bay_id, placement.bay_id}
        snap = BaySnapshot.take(self.state, affected_bays)
        old_assign = dict(self.assignments)
        old_sched = dict(self.schedules)

        try:
            # Remove from assignments first (do not call self.remove to
            # avoid double-counting statistics)
            del self.assignments[block_id]
            self.schedules.pop(block_id, None)
            self.state.remove_block(old_p)

            self.assignments[block_id] = placement
            self.schedules[block_id] = (placement.entry_time, placement.exit_time)
            self.state.insert_block(placement)
        except Exception:
            # Atomic rollback
            snap.restore(self.state)
            self.assignments.clear()
            self.assignments.update(old_assign)
            self.schedules.clear()
            self.schedules.update(old_sched)
            self.statistics['rollbacks'] = self.statistics.get('rollbacks', 0) + 1
            raise

        self.statistics['moves'] += 1
        self._on_move(old_p, placement)

    def swap(self, a: int, b: int) -> None:
        """Atomically swap bay assignments of blocks *a* and *b*.

        Implements prepare / commit / rollback phases:
            prepare:  validate inputs, build new placements
            commit:   call state.swap_blocks inside a BaySnapshot guard
            rollback: restore snapshot on any exception

        Exchanges only the ``bay_id`` fields; positions, orientations, and
        schedules are preserved per block.
        """
        pa = self.assignments.get(a)
        pb = self.assignments.get(b)
        if pa is None:
            raise KeyError(a)
        if pb is None:
            raise KeyError(b)

        new_pa = Placement(
            block_id=a, bay_id=pb.bay_id,
            x=pa.x, y=pa.y, orient_idx=pa.orient_idx,
            entry_time=pa.entry_time, exit_time=pa.exit_time,
        )
        new_pb = Placement(
            block_id=b, bay_id=pa.bay_id,
            x=pb.x, y=pb.y, orient_idx=pb.orient_idx,
            entry_time=pb.entry_time, exit_time=pb.exit_time,
        )

        affected_bays: Set[int] = {pa.bay_id, pb.bay_id}
        snap = BaySnapshot.take(self.state, affected_bays)

        try:
            self.state.swap_blocks(pa, new_pa, pb, new_pb)
        except Exception:
            snap.restore(self.state)
            self.statistics['rollbacks'] = self.statistics.get('rollbacks', 0) + 1
            raise

        self.assignments[a] = new_pa
        self.assignments[b] = new_pb
        self.schedules[a] = (new_pa.entry_time, new_pa.exit_time)
        self.schedules[b] = (new_pb.entry_time, new_pb.exit_time)
        self.statistics['swaps'] += 1
        self._on_swap(new_pa, new_pb)

    # ------------------------------------------------------------------
    # Specialised incremental operators  (ALNS / VNS / local search)
    # ------------------------------------------------------------------

    def relocate(
        self,
        block_id: int,
        new_bay: int,
        new_x: int,
        new_y: int,
        new_orient: Optional[int] = None,
    ) -> None:
        """Relocate *block_id* to a new position, preserving schedule."""
        p = self.assignments[block_id]
        orient = new_orient if new_orient is not None else p.orient_idx
        self.move(block_id, Placement(block_id, new_bay, new_x, new_y, orient,
                                      p.entry_time, p.exit_time))

    def reschedule(self, block_id: int, new_entry: int, new_exit: int) -> None:
        """Change the schedule of a placed block without changing its position."""
        p = self.assignments[block_id]
        self.move(block_id, Placement(p.block_id, p.bay_id, p.x, p.y,
                                      p.orient_idx, new_entry, new_exit))

    def reorient(self, block_id: int, new_orient: int) -> None:
        """Change the orientation of a placed block in place."""
        p = self.assignments[block_id]
        self.move(block_id, Placement(p.block_id, p.bay_id, p.x, p.y,
                                      new_orient, p.entry_time, p.exit_time))

    def full_swap(self, a: int, b: int) -> None:
        """Fully exchange all placement attributes of blocks *a* and *b*.

        Unlike ``swap()`` (bay only), this swaps the complete Placement
        records.  Useful for diversification operators.
        """
        pa = self.assignments[a]
        pb = self.assignments[b]
        new_pa = Placement(a, pb.bay_id, pb.x, pb.y, pb.orient_idx,
                           pb.entry_time, pb.exit_time)
        new_pb = Placement(b, pa.bay_id, pa.x, pa.y, pa.orient_idx,
                           pa.entry_time, pa.exit_time)

        affected_bays: Set[int] = {pa.bay_id, pb.bay_id}
        snap = BaySnapshot.take(self.state, affected_bays)
        try:
            self.state.swap_blocks(pa, new_pa, pb, new_pb)
        except Exception:
            snap.restore(self.state)
            self.statistics['rollbacks'] = self.statistics.get('rollbacks', 0) + 1
            raise

        self.assignments[a] = new_pa
        self.assignments[b] = new_pb
        self.schedules[a] = (new_pa.entry_time, new_pa.exit_time)
        self.schedules[b] = (new_pb.entry_time, new_pb.exit_time)
        self.statistics['swaps'] += 1
        self._on_swap(new_pa, new_pb)

    # ------------------------------------------------------------------
    # Copy  (fast; shares immutable data)
    # ------------------------------------------------------------------

    def copy(self) -> 'Solution':
        """Return a fast copy reusing immutable data.

        The instance reference and geometry cache are shared.  Only mutable
        dicts, arrays, and per-bay strategy objects are copied.  Suitable for
        high-frequency ALNS clone operations.
        """
        s = Solution.__new__(Solution)
        s.instance = self.instance
        s.assignments = dict(self.assignments)   # Placement is frozen → no alloc
        s.schedules = dict(self.schedules)
        s.state = self.state.copy()
        s.objective_values = dict(self.objective_values)
        s.feasible = self.feasible
        s.statistics = dict(self.statistics)
        return s

    clone = copy   # backward-compatible alias

    # ------------------------------------------------------------------
    # Serialisation  (incremental, cached per timestamp)
    # ------------------------------------------------------------------

    def serialize(self) -> Dict[str, Any]:
        """Return the operations dict from the incremental event log.

        O(d log d + n_d) where d = dirty timestamps since last call and
        n_d = events at those timestamps.  O(1) for unmodified solutions.
        """
        return self.state.event_log.serialize()

    # ------------------------------------------------------------------
    # Validation and evaluation
    # ------------------------------------------------------------------

    def validate(self) -> Dict[str, Any]:
        """Run the full external feasibility checker.

        Expensive (calls check_feasibility).  Use ``objective()`` in hot
        search loops; call this only at checkpoints, for final evaluation,
        or when debugging. For a cheap, local, structural self-check
        instead, use ``check_light()``.

        Returns:
            Raw result dict from check_feasibility.
        """
        result = check_feasibility(raw(self.instance), self.serialize())
        print({
            "objective": result["objective"],
            "tardiness": result.get("obj1"),
            "imbalance": result.get("obj2"),
            "preference": result.get("obj3"),
            "feasible": result["feasible"],
        })
        print("Stage:", result.get("stage"))
        print("Violations:")
        for v in result.get("violations", []):
            print("  ", v)
        self.feasible = bool(result.get('feasible', False))
        self.statistics['validations'] += 1
        self.statistics['validation'] = result
        self.state.objective.update_from_validator(result)
        self.objective_values = self.state.objective.as_dict()
        return result

    def check_light(self, level: int = 1) -> bool:
        """Lightweight structural consistency check (no external validator).

        Args:
            level: 1 = scalar checks (default); 2 = structural checks.

        Returns:
            True if all checks at the given level pass.
        """
        results = self.state.verify_all(level=level)
        passed = all(results.values())
        if not passed:
            self.statistics['verification_failures'] = (
                self.statistics.get('verification_failures', 0) + 1
            )
        return passed

    def evaluate(self) -> Dict[str, Optional[float]]:
        """Run full validation and return the objective component dict."""
        result = self.validate()
        self.statistics['evaluations'] += 1
        self.statistics['objective_updates'] += 1
        return self.objective_values

    def objective(self) -> float:

        if self.state.objective.is_dirty():
            self.evaluate()
        cached = self.state.objective.total
        if not math.isinf(cached):
            self.statistics['cache_hits'] += 1
            return cached
        fallback = self.objective_values.get('objective')
        if fallback is not None:
            fval = float(fallback)
            if not math.isinf(fval):
                self.statistics['cache_hits'] += 1
                return fval
        self.statistics['cache_misses'] += 1
        return math.inf

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def export_statistics(self) -> Dict[str, Any]:
        """Return a shallow copy of the statistics dict for external logging."""
        return dict(self.statistics)

    def reset_statistics(self) -> None:
        """Reset all counters to zero (e.g., at the start of a new ALNS segment)."""
        _init_stats(self.statistics)

    # ------------------------------------------------------------------
    # Debug helpers
    # ------------------------------------------------------------------

    def verify_all(self, level: int = 1) -> Dict[str, bool]:
        """Run all internal consistency checks.

        Includes a check that schedules dict matches assignments.
        See ``SolutionState.verify_all()`` for per-structure checks.
        """
        checks = self.state.verify_all(level=level)
        checks['assignments_match_schedules'] = all(
            self.schedules.get(bid) == (p.entry_time, p.exit_time)
            for bid, p in self.assignments.items()
        )
        return checks

    # ------------------------------------------------------------------
    # Extension points  (no-op stubs; override in subclasses)
    # ------------------------------------------------------------------

    def _on_insert(self, p: Placement) -> None:
        """Called after a successful insert.  Override for custom hooks."""

    def _on_remove(self, p: Placement) -> None:
        """Called after a successful remove.  Override for custom hooks."""

    def _on_move(self, old: Placement, new: Placement) -> None:
        """Called after a successful move.  Receives old and new Placement."""

    def _on_swap(self, new_pa: Placement, new_pb: Placement) -> None:
        """Called after a successful swap.  Receives both post-swap Placements."""

    # ------------------------------------------------------------------
    # Repr
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return (
            f'Solution('
            f'blocks={len(self.assignments)}, '
            f'objective={self.objective():.3f}, '
            f'feasible={self.feasible})'
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Module-level helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _init_stats(stats: Dict[str, Any]) -> None:
    """Initialise missing statistics keys to zero.

    Preserved keys (never zeroed if already present):
        ``validation`` – dict from the last check_feasibility call.
    """
    defaults: Dict[str, int] = {
        'inserts': 0,
        'removes': 0,
        'moves': 0,
        'swaps': 0,
        'rollbacks': 0,
        'evaluations': 0,
        'validations': 0,
        'objective_updates': 0,
        'cache_hits': 0,
        'cache_misses': 0,
        'skyline_updates': 0,
        'free_rect_updates': 0,
        'rebuilds': 0,
        'verification_failures': 0,
    }
    for k, v in defaults.items():
        stats.setdefault(k, v)