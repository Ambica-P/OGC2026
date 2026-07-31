

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np  # noqa: F401  (kept available for numeric helpers / callers)
from shapely.affinity import translate
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
from shapely.prepared import PreparedGeometry, prep
from shapely.strtree import STRtree

from  utils import Block

__all__ = [
    "EPS",
    "LayerGeometry",
    "OrientationGeometry",
    "BlockGeometry",
    "PlacedBlock",
    "GeometryEngine",
    "build_geometry",
]

#: Numerical tolerance used to distinguish a genuine positive-area overlap
#: from touching edges, touching vertices, or floating point noise.
EPS: float = 1e-9



@lru_cache(maxsize=None)
def _bbox_overlap(
    bounds_a: Tuple[float, float, float, float],
    bounds_b: Tuple[float, float, float, float],
) -> bool:
    """
    Cheap, cached broad-phase bounding-box overlap test.

    This is used purely as an optional pre-filter before an exact Shapely
    predicate is evaluated. It is NEVER used as a substitute for an exact
    collision test. Results are memoised with ``functools.lru_cache`` since
    the same pairs of static bounds (e.g. untranslated layer bounds) tend to
    be re-queried many times during a search.
    """
    min_x_a, min_y_a, max_x_a, max_y_a = bounds_a
    min_x_b, min_y_b, max_x_b, max_y_b = bounds_b
    return not (
        max_x_a < min_x_b or max_x_b < min_x_a or max_y_a < min_y_b or max_y_b < min_y_a
    )


# ---------------------------------------------------------------------------
# LayerGeometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LayerGeometry:
    """
    Precomputed, immutable geometry of a single polygon layer belonging to
    a single orientation of a single block.

    A "layer" is one horizontal slice of a block at a given height index.
    All layers of an orientation share the same height (guaranteed by the
    competition instance format); polygons are not necessarily convex.

    Every attribute below is computed exactly once, at construction time,
    by :meth:`from_vertices`. Nothing here is ever recomputed later; the
    only per-placement operation is :meth:`translated`, which is a cheap
    coordinate shift of a copy, not a reconstruction.

    Attributes
    ----------
    vertices:
        Original (untranslated) polygon vertices exactly as supplied in the
        instance JSON, as a tuple of ``(x, y)`` pairs. The first vertex of
        the first layer of the first orientation is guaranteed by the
        instance format to be ``(0, 0)``.
    polygon:
        The Shapely ``Polygon`` built from ``vertices``.
    prepared:
        A ``shapely.prepared.PreparedGeometry`` wrapping ``polygon`` in its
        untranslated position. Reused by :class:`GeometryEngine` as the
        "static" side of every pairwise predicate via the relative-offset
        trick described in the module docstring.
    area:
        Polygon area.
    perimeter:
        Polygon boundary length.
    centroid:
        ``(x, y)`` centroid of the polygon.
    bounds:
        ``(minx, miny, maxx, maxy)`` bounding box. Usable only as an
        optional broad-phase filter, never as a substitute for an exact
        test.
    convex_hull:
        Convex hull of the polygon.
    min_rotated_rect:
        Minimum-area rotated bounding rectangle of the polygon.
    """

    vertices: Tuple[Tuple[float, float], ...]
    polygon: Polygon
    prepared: PreparedGeometry
    area: float
    perimeter: float
    centroid: Tuple[float, float]
    bounds: Tuple[float, float, float, float]
    convex_hull: BaseGeometry
    min_rotated_rect: BaseGeometry

    @staticmethod
    def from_vertices(vertices: Sequence[Sequence[float]]) -> "LayerGeometry":
        """
        Build a :class:`LayerGeometry` from a raw sequence of ``(x, y)``
        vertex pairs, performing every expensive geometric computation for
        this layer exactly once.

        If the supplied ring is not a valid simple polygon (e.g. it has a
        self-touching boundary), a zero-width ``buffer(0)`` repair is
        applied, which is the standard Shapely idiom for cleaning up
        near-valid polygons without changing their area.
        """
        verts: Tuple[Tuple[float, float], ...] = tuple(
            (float(v[0]), float(v[1])) for v in vertices
        )
        polygon = Polygon(verts)
        if not polygon.is_valid:
            polygon = polygon.buffer(0)
        centroid_point = polygon.centroid
        bounds = polygon.bounds
        return LayerGeometry(
            vertices=verts,
            polygon=polygon,
            prepared=prep(polygon),
            area=float(polygon.area),
            perimeter=float(polygon.length),
            centroid=(float(centroid_point.x), float(centroid_point.y)),
            bounds=(float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])),
            convex_hull=polygon.convex_hull,
            min_rotated_rect=polygon.minimum_rotated_rectangle,
        )

    def translated(self, x: float, y: float) -> Polygon:
        """
        Return this layer's polygon translated by ``(x, y)``.

        This applies a cheap affine coordinate shift to a fresh copy; it
        never mutates the stored, untranslated ``polygon``.
        """
        return translate(self.polygon, xoff=x, yoff=y)
    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

# ---------------------------------------------------------------------------
# OrientationGeometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class OrientationGeometry:


    orientation_id: int
    layers: Tuple[LayerGeometry, ...]
    num_layers: int
    footprint: BaseGeometry
    prepared_footprint: PreparedGeometry
    footprint_area: float
    footprint_perimeter: float
    bounds: Tuple[float, float, float, float]
    convex_hull: BaseGeometry
    min_rotated_rect: BaseGeometry
    upper_union: Tuple[BaseGeometry, ...]
    upper_union_prepared: Tuple[PreparedGeometry, ...]

    @staticmethod
    def from_layers(
        orientation_id: int, layers: Tuple[LayerGeometry, ...]
    ) -> "OrientationGeometry":
        """
        Build an :class:`OrientationGeometry` from an already-built tuple of
        :class:`LayerGeometry`, precomputing the footprint and every
        cumulative upper union exactly once.

        Cumulative unions are built with a single backward pass (one
        ``unary_union`` call per layer, combining the previous cumulative
        result with the next layer down) rather than the naive
        ``O(num_layers**2)`` approach of unioning a growing slice from
        scratch at every index.
        """
        num_layers = len(layers)
        if num_layers == 0:
            raise ValueError("An orientation must contain at least one layer.")

        polygons: List[Polygon] = [layer.polygon for layer in layers]

        footprint = unary_union(polygons) if num_layers > 1 else polygons[0]

        cumulative: List[Optional[BaseGeometry]] = [None] * num_layers
        cumulative[num_layers - 1] = polygons[num_layers - 1]
        for i in range(num_layers - 2, -1, -1):
            cumulative[i] = unary_union([polygons[i], cumulative[i + 1]])
        upper_union: Tuple[BaseGeometry, ...] = tuple(cumulative)  # type: ignore[arg-type]
        upper_union_prepared: Tuple[PreparedGeometry, ...] = tuple(
            prep(g) for g in upper_union
        )

        bounds = footprint.bounds
        return OrientationGeometry(
            orientation_id=orientation_id,
            layers=layers,
            num_layers=num_layers,
            footprint=footprint,
            prepared_footprint=prep(footprint),
            footprint_area=float(footprint.area),
            footprint_perimeter=float(footprint.length),
            bounds=(float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3])),
            convex_hull=footprint.convex_hull,
            min_rotated_rect=footprint.minimum_rotated_rectangle,
            upper_union=upper_union,
            upper_union_prepared=upper_union_prepared,
        )

    def translated_layers(self, x: float, y: float) -> Tuple[Polygon, ...]:
        """Return every layer polygon of this orientation translated by ``(x, y)``."""
        return tuple(layer.translated(x, y) for layer in self.layers)

    def translated_upper_unions(self, x: float, y: float) -> Tuple[BaseGeometry, ...]:
        """Return every cumulative upper-union polygon translated by ``(x, y)``."""
        return tuple(translate(u, xoff=x, yoff=y) for u in self.upper_union)

    def translated_footprint(self, x: float, y: float) -> BaseGeometry:
        """Return this orientation's footprint translated by ``(x, y)``."""
        return translate(self.footprint, xoff=x, yoff=y)
    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

# ---------------------------------------------------------------------------
# BlockGeometry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BlockGeometry:
    """
    Precomputed, immutable geometry of a block, independent of any
    placement decision (bay assignment, orientation choice, (x, y),
    ENTRY/EXIT time). Those decisions belong entirely to the optimisation
    layer; this class only exposes the geometry needed to evaluate them.

    Attributes
    ----------
    block_id:
        The block identifier as given in the instance JSON.
    orientations:
        Tuple of every precomputed :class:`OrientationGeometry` supplied for
        this block, indexed exactly as in the instance JSON.
    num_orientations:
        ``len(orientations)``.
    max_layers:
        The maximum ``num_layers`` across all orientations of this block.
    """

    block_id: Any
    orientations: Tuple[OrientationGeometry, ...]
    num_orientations: int
    max_layers: int

    def orientation(self, index: int) -> OrientationGeometry:
        """Return the precomputed :class:`OrientationGeometry` at ``index``."""
        return self.orientations[index]
    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self

# ---------------------------------------------------------------------------
# PlacedBlock
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PlacedBlock:
    """
    A lightweight, immutable description of one placed instance of a block:
    which :class:`BlockGeometry` it is, which orientation was chosen, and
    the ``(x, y)`` offset it was placed at.

    ``PlacedBlock`` never duplicates or caches translated polygons; every
    accessor below produces its translated geometry lazily, on demand, from
    the underlying :class:`OrientationGeometry`.
    """

    block: BlockGeometry
    orientation_index: int
    x: float
    y: float

    @property
    def orientation(self) -> OrientationGeometry:
        """The :class:`OrientationGeometry` corresponding to this placement's chosen orientation."""
        return self.block.orientation(self.orientation_index)

    def layers(self) -> Tuple[Polygon, ...]:
        """Every layer polygon of this placement, translated into bay coordinates."""
        return self.orientation.translated_layers(self.x, self.y)

    def footprint(self) -> BaseGeometry:
        """This placement's footprint, translated into bay coordinates."""
        return self.orientation.translated_footprint(self.x, self.y)

    def upper_unions(self) -> Tuple[BaseGeometry, ...]:
        """Every cumulative upper-union polygon of this placement, translated into bay coordinates."""
        return self.orientation.translated_upper_unions(self.x, self.y)


# ---------------------------------------------------------------------------
# GeometryEngine
# ---------------------------------------------------------------------------


class GeometryEngine:
    """
    Stateless collection of geometric predicates over :class:`PlacedBlock`
    instances. Holds no data of its own; every method is a ``staticmethod``
    operating purely on the precomputed geometry of the blocks it is given.

    Performance note on the "relative offset" trick
    -------------------------------------------------
    To test whether ``translate(A, xA, yA)`` intersects ``translate(B, xB,
    yB)``, this is geometrically identical to testing whether
    ``translate(A, xA - xB, yA - yB)`` intersects ``B`` in its original,
    untranslated position. Every pairwise predicate below exploits this: it
    performs exactly one cheap ``translate`` call (on one side only) and
    tests the result against the other side's original, already-prepared
    geometry. This means the ``PreparedGeometry`` objects built once inside
    :class:`LayerGeometry` / :class:`OrientationGeometry` remain useful for
    every later query, no matter where either block ends up placed, and no
    polygon is ever reconstructed from scratch after instance loading.
    """

    # -- exact collision predicates ---------------------------------------

    @staticmethod
    def layer_overlap(block_a: PlacedBlock, block_b: PlacedBlock) -> bool:
        """
        Return ``True`` only if some pair of same-height layers of
        ``block_a`` and ``block_b`` overlap with strictly positive area.
        Shared edges and touching vertices do NOT count as a collision.

        Layers are compared by matching index (height level from the base
        of each block): layer ``i`` of ``block_a`` is only ever compared
        against layer ``i`` of ``block_b``, for ``i`` in
        ``range(min(num_layers_a, num_layers_b))``.
        """
        return GeometryEngine.first_collision(block_a, block_b) is not None

    @staticmethod
    def footprint_overlap(block_a: PlacedBlock, block_b: PlacedBlock) -> bool:
        """
        Return ``True`` only if the 2D footprints (top-down silhouettes) of
        ``block_a`` and ``block_b`` overlap with strictly positive area.
        Shared edges and touching vertices do NOT count as a collision.
        """
        dx = block_a.x - block_b.x
        dy = block_a.y - block_b.y
        ori_a = block_a.orientation
        ori_b = block_b.orientation

        if not _bbox_overlap(
            _shift_bounds(ori_a.bounds, dx, dy),
            ori_b.bounds,
        ):
            return False

        shifted = translate(ori_a.footprint, xoff=dx, yoff=dy)
        if not ori_b.prepared_footprint.intersects(shifted):
            return False
        return ori_b.footprint.intersection(shifted).area > EPS

    @staticmethod
    def bay_contains(
        placed_block: PlacedBlock,
        bay_polygon: Polygon,
        prepared_bay: Optional[PreparedGeometry] = None,
    ) -> bool:
        """
        Return ``True`` only if ``bay_polygon`` fully covers the footprint
        of ``placed_block`` (using Shapely's ``covers`` predicate, i.e. the
        footprint may touch the bay boundary but must not extend outside
        it).

        If the caller already has a prepared version of the (typically
        static, reused-many-times) bay polygon, it can be passed via
        ``prepared_bay`` to avoid re-preparing it on every call; otherwise
        one is built on the fly.
        """
        prepared = prepared_bay if prepared_bay is not None else prep(bay_polygon)
        return bool(prepared.covers(placed_block.footprint()))

    # -- crane feasibility --------------------------------------------------

    @staticmethod
    def can_enter(incoming: PlacedBlock, existing: PlacedBlock) -> bool:
        """
        Return ``True`` if ``incoming`` may be lowered into place without
        colliding with the already-placed ``existing`` block.

        Rule (exactly as specified): for every layer ``l`` of ``incoming``,
        the translated layer-``l`` polygon must not intersect
        ``existing``'s translated ``upper_union[l]`` -- the union of every
        one of ``existing``'s layers from height ``l`` upward. Layer
        indices of ``incoming`` beyond ``existing``'s layer count have
        nothing to collide with and are skipped.
        """
        return GeometryEngine._crane_clear(incoming, existing)

    @staticmethod
    def can_exit(outgoing: PlacedBlock, existing: PlacedBlock) -> bool:
        """
        Return ``True`` if ``outgoing`` may be lifted straight out without
        colliding with the still-placed ``existing`` block.

        Uses exactly the same rule as :meth:`can_enter`: for every layer
        ``l`` of ``outgoing``, its translated polygon must not intersect
        ``existing``'s translated ``upper_union[l]``.
        """
        return GeometryEngine._crane_clear(outgoing, existing)

    @staticmethod
    def _crane_clear(moving: PlacedBlock, existing: PlacedBlock) -> bool:
        """Shared implementation of the :meth:`can_enter` / :meth:`can_exit` rule."""
        dx = moving.x - existing.x
        dy = moving.y - existing.y
        moving_ori = moving.orientation
        existing_ori = existing.orientation
        n = min(moving_ori.num_layers, existing_ori.num_layers)

        for l in range(n):
            layer = moving_ori.layers[l]
            target_bounds = existing_ori.upper_union[l].bounds
            if not _bbox_overlap(_shift_bounds(layer.bounds, dx, dy), target_bounds):
                continue

            shifted = translate(layer.polygon, xoff=dx, yoff=dy)
            target_prepared = existing_ori.upper_union_prepared[l]
            if not target_prepared.intersects(shifted):
                continue
            if existing_ori.upper_union[l].intersection(shifted).area > EPS:
                return False
        return True

    # -- per-layer collision enumeration ------------------------------------

    @staticmethod
    def all_layer_collisions(
        block_a: PlacedBlock, block_b: PlacedBlock
    ) -> List[Tuple[int, int]]:
        """
        Return every colliding pair of layer indices ``(layer_a, layer_b)``
        between ``block_a`` and ``block_b``.

        Layers are compared height-index to height-index (layer ``i`` of
        ``block_a`` only against layer ``i`` of ``block_b``), so every
        returned tuple has ``layer_a == layer_b``; the pair form is kept to
        match the required return shape and to stay unambiguous if this is
        later generalised to cross-index comparisons.
        """
        dx = block_a.x - block_b.x
        dy = block_a.y - block_b.y
        ori_a = block_a.orientation
        ori_b = block_b.orientation
        n = min(ori_a.num_layers, ori_b.num_layers)

        collisions: List[Tuple[int, int]] = []
        for i in range(n):
            layer_a = ori_a.layers[i]
            layer_b = ori_b.layers[i]
            if not _bbox_overlap(_shift_bounds(layer_a.bounds, dx, dy), layer_b.bounds):
                continue

            shifted = translate(layer_a.polygon, xoff=dx, yoff=dy)
            if not layer_b.prepared.intersects(shifted):
                continue
            if layer_b.polygon.intersection(shifted).area > EPS:
                collisions.append((i, i))
        return collisions

    @staticmethod
    def first_collision(
        block_a: PlacedBlock, block_b: PlacedBlock
    ) -> Optional[Tuple[int, int]]:
        """
        Return the first colliding ``(layer_a, layer_b)`` pair found between
        ``block_a`` and ``block_b``, scanning from the bottom layer upward,
        or ``None`` if no layer pair collides. Short-circuits on the first
        hit, unlike :meth:`all_layer_collisions`.
        """
        dx = block_a.x - block_b.x
        dy = block_a.y - block_b.y
        ori_a = block_a.orientation
        ori_b = block_b.orientation
        n = min(ori_a.num_layers, ori_b.num_layers)

        for i in range(n):
            layer_a = ori_a.layers[i]
            layer_b = ori_b.layers[i]
            if not _bbox_overlap(_shift_bounds(layer_a.bounds, dx, dy), layer_b.bounds):
                continue

            shifted = translate(layer_a.polygon, xoff=dx, yoff=dy)
            if not layer_b.prepared.intersects(shifted):
                continue
            if layer_b.polygon.intersection(shifted).area > EPS:
                return (i, i)
        return None

    # -- batch / spatial-index operations ------------------------------------

    @staticmethod
    def build_spatial_index(placed_blocks: Sequence[PlacedBlock]) -> STRtree:
        """
        Build a Shapely ``STRtree`` over the translated footprints of every
        block in ``placed_blocks``, indexed in the same order as the input
        sequence. Intended for the optimisation layer to broad-phase query
        "which currently placed blocks are near this candidate placement"
        before running any exact predicate.
        """
        footprints = [pb.footprint() for pb in placed_blocks]
        return STRtree(footprints)

    @staticmethod
    def collision_matrix(
        placed_blocks: Sequence[PlacedBlock],
    ) -> Dict[Tuple[int, int], List[Tuple[int, int]]]:
        """
        Compute every pairwise layer collision among ``placed_blocks``.

        Uses an ``STRtree`` broad-phase filter over footprints (via
        :meth:`build_spatial_index`) so that only pairs whose footprints
        can possibly overlap are ever passed to the exact
        :meth:`all_layer_collisions` test.

        Returns
        -------
        A dict mapping ``(i, j)`` with ``i < j`` (indices into
        ``placed_blocks``) to the non-empty list of colliding
        ``(layer_a, layer_b)`` pairs between ``placed_blocks[i]`` and
        ``placed_blocks[j]``. Pairs with no collision are omitted entirely.
        """
        placed_list = list(placed_blocks)
        footprints = [pb.footprint() for pb in placed_list]
        tree = STRtree(footprints)

        result: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        seen: set = set()
        for i, fp in enumerate(footprints):
            candidate_indices = tree.query(fp)
            for raw_j in candidate_indices:
                j = int(raw_j)
                if j <= i:
                    continue
                pair = (i, j)
                if pair in seen:
                    continue
                seen.add(pair)
                collisions = GeometryEngine.all_layer_collisions(
                    placed_list[i], placed_list[j]
                )
                if collisions:
                    result[pair] = collisions
        return result

    # -- broad-phase utility --------------------------------------------------

    @staticmethod
    def bounding_boxes_overlap(
        bounds_a: Tuple[float, float, float, float],
        bounds_b: Tuple[float, float, float, float],
    ) -> bool:
        """
        Optional broad-phase bounding-box overlap check. Never a substitute
        for an exact Shapely test; exposed for callers (e.g. the
        optimisation search) that want to cheaply reject candidate
        placements before invoking any predicate in this class.
        """
        return _bbox_overlap(bounds_a, bounds_b)


def _shift_bounds(
    bounds: Tuple[float, float, float, float], dx: float, dy: float
) -> Tuple[float, float, float, float]:
    """Shift a ``(minx, miny, maxx, maxy)`` bounds tuple by ``(dx, dy)``."""
    minx, miny, maxx, maxy = bounds
    return (minx + dx, miny + dy, maxx + dx, maxy + dy)


# ---------------------------------------------------------------------------
# JSON loader
# ---------------------------------------------------------------------------


def _parse_layer_vertices(layer_data: Any) -> List[Tuple[float, float]]:
    """
    Resolve one layer's raw JSON representation into a list of ``(x, y)``
    vertex pairs.

    Accepts either a bare list of coordinate pairs
    (``[[x0, y0], [x1, y1], ...]``) or a dict wrapping the vertex list under
    one of the common ICAPS-style keys (``"vertices"``, ``"points"``,
    ``"polygon"``, ``"coordinates"``), to be resilient to minor formatting
    differences across instance files.
    """
    if isinstance(layer_data, dict):
        raw = (
            layer_data.get("vertices")
            or layer_data.get("points")
            or layer_data.get("polygon")
            or layer_data.get("coordinates")
        )
        if raw is None:
            raise ValueError(
                f"Layer object has no recognizable vertex field: keys={list(layer_data.keys())}"
            )
    else:
        raw = layer_data
    return [(float(p[0]), float(p[1])) for p in raw]


def build_geometry(blocks: Sequence[Block]) -> Dict[Any, BlockGeometry]:
    """
    Construct one precomputed BlockGeometry for each Block object.
    """

    result: Dict[Any, BlockGeometry] = {}

    for block in blocks:
        block_id = block.block_id
        orientations: List[OrientationGeometry] = []
        max_layers = 0

        # block.orientations is a property defined in utils.py
        for orientation_data in block.orientations:

            orientation_id = orientation_data["orientation"]

            layers_data = orientation_data["layers"]
            if not layers_data:
                raise ValueError(
                    f"Block {block_id!r} orientation {orientation_id!r} has no layers."
                )

            layer_geoms = tuple(
                LayerGeometry.from_vertices(
                    _parse_layer_vertices(layer_data)
                )
                for layer_data in layers_data
            )

            orientation_geom = OrientationGeometry.from_layers(
                orientation_id,
                layer_geoms,
            )

            orientations.append(orientation_geom)
            max_layers = max(max_layers, orientation_geom.num_layers)

        result[block_id] = BlockGeometry(
            block_id=block_id,
            orientations=tuple(orientations),
            num_orientations=len(orientations),
            max_layers=max_layers,
        )
    def __deepcopy__(self, memo):
        memo[id(self)] = self
        return self
    return result