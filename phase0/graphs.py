"""
graphs.py

Domain-specific, immutable, fully precomputed graph structures for
high-performance metaheuristic search (ALNS, VNS, Local Search, Tabu
Search, LNS, Destroy/Repair, ...) over a block-placement instance.

This module replaces the old generic ``CompatibilityGraph`` with seven
domain-specific graphs -- each capturing exactly one kind of relationship
between blocks -- plus three combination graphs that let a metaheuristic
walk a single, purpose-built structure instead of repeatedly filtering a
mixed edge set:

    TemporalConflictGraph      -- time-window conflicts
    LayerOverlapGraph          -- geometric layer/footprint overlap
    CraneDependencyGraph       -- crane entry/exit ordering constraints
    BayCompetitionGraph        -- competition for shared feasible bays
    OrientationSimilarityGraph -- orientation/shape similarity
        │
        ├── SpatialInteractionGraph   = combine(layer, crane, bay)
        └── ObjectiveInteractionGraph = combine(workload, proc-time,
                                                 preferred-bay, orientation,
                                                 geometric similarity)
                │
                └── InteractionGraph = combine(temporal, spatial, objective)

Every graph is built exactly once. All adjacency is stored as pre-sorted,
immutable tuples so that ``neighbors_of``, ``weight``, and ``degree`` are
O(1) / O(1)-amortised, and "most relevant neighbor first" queries never
sort anything at search time. No graph hardcodes a scoring weight: every
combination graph takes its aggregation function as an explicit callback
supplied by the caller.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    DefaultDict,
    Dict,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
)

import numpy as np

try:
    from .descriptors import BlockDescriptor
    from .geometry_engine import BlockGeometry, GeometryEngine, PlacedBlock
except ImportError:
    from  phase0.descriptors import BlockDescriptor
    from  phase0.geometry_engine import BlockGeometry, GeometryEngine, PlacedBlock

__all__ = [
    "TemporalConflictGraph",
    "LayerOverlapGraph",
    "CraneDependencyGraph",
    "BayCompetitionGraph",
    "OrientationSimilarityGraph",
    "SpatialInteractionGraph",
    "ObjectiveInteractionGraph",
    "InteractionGraph",
    "default_orientation_similarity",
    "default_spatial_combine",
    "default_objective_combine",
    "default_interaction_combine",
]

EdgeKey = Tuple[int, int]


def _canon(i: int, j: int) -> EdgeKey:
    """Canonicalise an undirected edge key so ``(i, j)`` and ``(j, i)`` map identically."""
    return (i, j) if i < j else (j, i)


def _sorted_weighted(
    adjacency: Mapping[int, List[Tuple[int, float]]], n: int
) -> Tuple[Tuple[Tuple[int, float], ...], ...]:
    """Turn a raw ``{node: [(neighbor, weight), ...]}`` map into pre-sorted (descending weight) tuples."""
    return tuple(
        tuple(sorted(adjacency.get(i, ()), key=lambda t: (-t[1], t[0]))) for i in range(n)
    )


def _sorted_plain(adjacency: Mapping[int, List[int]], n: int) -> Tuple[Tuple[int, ...], ...]:
    """Turn a raw ``{node: [neighbor, ...]}`` map into pre-sorted (ascending index) tuples."""
    return tuple(tuple(sorted(adjacency.get(i, ()))) for i in range(n))


# ---------------------------------------------------------------------------
# TemporalConflictGraph  (retained: no changes to its semantics)
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class TemporalConflictGraph:
    """
    Immutable, fully precomputed weighted graph of temporal conflicts
    between blocks: edge weight is the overlap length between two blocks'
    ``[release_time, due_date]`` windows.

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    edge_weights:
        Canonical (``i < j``) edge -> weight mapping (equal to the overlap
        length).
    overlap_windows:
        Canonical edge -> overlap-length mapping (identical to
        ``edge_weights`` here; kept as a distinct field for API parity with
        the rest of the pipeline and to allow the two to diverge if a
        caller later supplies a different weighting).
    neighbors:
        Pre-sorted (ascending) adjacency tuples.
    weighted_neighbors:
        Pre-sorted (descending weight) ``(neighbor, weight)`` tuples.
    conflict_degree, weighted_degree:
        Precomputed degree / weighted degree per node.
    total_edge_weight, max_edge_weight:
        Global aggregates.
    """

    n_blocks: int
    edge_weights: Dict[EdgeKey, float]
    overlap_windows: Dict[EdgeKey, float]
    neighbors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]
    conflict_degree: Tuple[int, ...]
    weighted_degree: Tuple[float, ...]
    total_edge_weight: float
    max_edge_weight: float

    @staticmethod
    def build_from_descriptors(
        block_descriptors: Sequence[BlockDescriptor],
    ) -> "TemporalConflictGraph":
        """
        Construct a :class:`TemporalConflictGraph` directly from
        ``[release_time, due_date]`` windows -- no manually prepared edge
        dictionaries required. An edge exists between ``i`` and ``j`` iff
        their windows overlap with strictly positive length; the edge
        weight is that overlap length.

        Uses vectorised numpy interval-overlap arithmetic rather than an
        ``O(n^2)`` pure-Python double loop.
        """
        n = len(block_descriptors)
        release = np.fromiter((b.release_time for b in block_descriptors), dtype=np.float64)
        due = np.fromiter((b.due_date for b in block_descriptors), dtype=np.float64)

        overlap_start = np.maximum.outer(release, release)
        overlap_end = np.minimum.outer(due, due)
        overlap_len = overlap_end - overlap_start

        edge_weights: Dict[EdgeKey, float] = {}
        overlap_windows: Dict[EdgeKey, float] = {}
        for i in range(n):
            for j in range(i + 1, n):
                ov = float(overlap_len[i, j])
                if ov > 0.0:
                    edge_weights[(i, j)] = ov
                    overlap_windows[(i, j)] = ov

        return TemporalConflictGraph._from_canonical(n, edge_weights, overlap_windows)

    @staticmethod
    def _from_canonical(
        n_blocks: int,
        edge_weights: Dict[EdgeKey, float],
        overlap_windows: Dict[EdgeKey, float],
    ) -> "TemporalConflictGraph":
        adjacency: DefaultDict[int, List[int]] = defaultdict(list)
        weighted_adjacency: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)
        weighted_degree_arr = np.zeros(n_blocks, dtype=np.float64)

        for (a, b), w in edge_weights.items():
            adjacency[a].append(b)
            adjacency[b].append(a)
            weighted_adjacency[a].append((b, w))
            weighted_adjacency[b].append((a, w))
            weighted_degree_arr[a] += w
            weighted_degree_arr[b] += w

        neighbors = _sorted_plain(adjacency, n_blocks)
        weighted_neighbors = _sorted_weighted(weighted_adjacency, n_blocks)
        conflict_degree = tuple(len(neighbors[i]) for i in range(n_blocks))
        weighted_degree = tuple(float(x) for x in weighted_degree_arr)
        total_edge_weight = float(sum(edge_weights.values())) if edge_weights else 0.0
        max_edge_weight = float(max(edge_weights.values())) if edge_weights else 0.0

        return TemporalConflictGraph(
            n_blocks=n_blocks,
            edge_weights=dict(edge_weights),
            overlap_windows=dict(overlap_windows),
            neighbors=neighbors,
            weighted_neighbors=weighted_neighbors,
            conflict_degree=conflict_degree,
            weighted_degree=weighted_degree,
            total_edge_weight=total_edge_weight,
            max_edge_weight=max_edge_weight,
        )

    def neighbors_of(self, i: int) -> Tuple[int, ...]:
        """Return the precomputed tuple of blocks temporally adjacent to block ``i``."""
        return self.neighbors[i]

    def weight(self, i: int, j: int) -> float:
        """Return the temporal-conflict edge weight between ``i`` and ``j``, or ``0.0``."""
        return self.edge_weights.get(_canon(i, j), 0.0)

    def overlap(self, i: int, j: int) -> float:
        """Return the overlap-window length between ``i`` and ``j``, or ``0.0``."""
        return self.overlap_windows.get(_canon(i, j), 0.0)

    def degree(self, i: int) -> int:
        """Return the number of blocks temporally adjacent to block ``i``."""
        return self.conflict_degree[i]


# ---------------------------------------------------------------------------
# Shared geometric helpers for LayerOverlapGraph / CraneDependencyGraph
# ---------------------------------------------------------------------------
#
# Both graphs characterise a *static* geometric relationship between two
# blocks' canonical orientations, independent of any placement decision.
# The comparison is made by placing both blocks' canonical orientation at a
# shared reference origin (0, 0) -- i.e. testing what would happen if the
# two blocks occupied the exact same footprint slot -- which is exactly the
# geometric question a bay/stacking heuristic needs answered once, up
# front, for every block pair.


def _canonical_placement(geometry: BlockGeometry, orientation_index: int) -> PlacedBlock:
    """Place ``geometry`` at the shared reference origin using ``orientation_index``."""
    return PlacedBlock(block=geometry, orientation_index=orientation_index, x=0.0, y=0.0)


def _layer_overlap_area(block_a: PlacedBlock, block_b: PlacedBlock) -> float:
    """Total positive-area overlap across every matching (same-height) layer pair."""
    ori_a = block_a.orientation
    ori_b = block_b.orientation
    n = min(ori_a.num_layers, ori_b.num_layers)
    total = 0.0
    for i in range(n):
        poly_a = ori_a.layers[i].polygon
        poly_b = ori_b.layers[i].polygon
        if not GeometryEngine.bounding_boxes_overlap(poly_a.bounds, poly_b.bounds):
            continue
        inter = poly_a.intersection(poly_b).area
        if inter > 1e-9:
            total += inter
    return total


def _crane_collision_score(moving: PlacedBlock, existing: PlacedBlock) -> float:
    """
    Total positive-area overlap between ``moving``'s layers and
    ``existing``'s cumulative upper unions, at matching height indices --
    i.e. how badly ``moving`` would collide with ``existing``'s material if
    lowered into (or lifted out of) the exact same footprint slot.
    """
    moving_ori = moving.orientation
    existing_ori = existing.orientation
    n = min(moving_ori.num_layers, existing_ori.num_layers)
    total = 0.0
    for l in range(n):
        layer_poly = moving_ori.layers[l].polygon
        target = existing_ori.upper_union[l]
        if not GeometryEngine.bounding_boxes_overlap(layer_poly.bounds, target.bounds):
            continue
        inter = layer_poly.intersection(target).area
        if inter > 1e-9:
            total += inter
    return total


# ---------------------------------------------------------------------------
# LayerOverlapGraph
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class LayerOverlapGraph:
    """
    Immutable, fully precomputed weighted graph of geometric layer overlap
    between blocks' canonical orientations, evaluated at a shared reference
    origin via :class:`~geometry_engine.GeometryEngine`.

    An edge exists between ``i`` and ``j`` iff
    ``GeometryEngine.layer_overlap`` is true for their canonical
    placements. Edge weight reflects the actual overlap area (never an
    arbitrary constant).

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    overlap_area:
        Canonical edge -> total overlap area across matching layers.
    overlap_ratio:
        Canonical edge -> ``overlap_area / min(footprint_area_i,
        footprint_area_j)``, i.e. what fraction of the smaller block's
        footprint is covered.
    overlap_count:
        Precomputed per-node degree (number of overlapping neighbors).
    neighbors, weighted_neighbors, node_degree:
        Precomputed adjacency (weight = ``overlap_area``).
    """

    n_blocks: int
    overlap_area: Dict[EdgeKey, float]
    overlap_ratio: Dict[EdgeKey, float]
    overlap_count: Tuple[int, ...]
    neighbors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]
    node_degree: Tuple[int, ...]

    @staticmethod
    def build(
        block_ids: Sequence[Any],
        geometries: Mapping[Any, BlockGeometry],
        block_descriptors: Mapping[Any, BlockDescriptor],
        canonical_orientation_index: int = 0,
    ) -> "LayerOverlapGraph":
        """
        Construct a :class:`LayerOverlapGraph` over ``block_ids`` (index
        ``i`` in every output structure corresponds to ``block_ids[i]``),
        using each block's canonical orientation.
        """
        n = len(block_ids)
        placed = [
            _canonical_placement(geometries[bid], canonical_orientation_index)
            for bid in block_ids
        ]
        areas = [block_descriptors[bid].footprint_area for bid in block_ids]

        overlap_area: Dict[EdgeKey, float] = {}
        overlap_ratio: Dict[EdgeKey, float] = {}
        adjacency: DefaultDict[int, List[int]] = defaultdict(list)
        weighted_adjacency: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)

        for i in range(n):
            for j in range(i + 1, n):
                if not GeometryEngine.bounding_boxes_overlap(
                    placed[i].orientation.bounds, placed[j].orientation.bounds
                ):
                    continue
                area = _layer_overlap_area(placed[i], placed[j])
                if area <= 1e-9:
                    continue
                overlap_area[(i, j)] = area
                denom = min(areas[i], areas[j])
                overlap_ratio[(i, j)] = (area / denom) if denom > 0.0 else 0.0
                adjacency[i].append(j)
                adjacency[j].append(i)
                weighted_adjacency[i].append((j, area))
                weighted_adjacency[j].append((i, area))

        neighbors = _sorted_plain(adjacency, n)
        weighted_neighbors = _sorted_weighted(weighted_adjacency, n)
        overlap_count = tuple(len(neighbors[i]) for i in range(n))

        return LayerOverlapGraph(
            n_blocks=n,
            overlap_area=overlap_area,
            overlap_ratio=overlap_ratio,
            overlap_count=overlap_count,
            neighbors=neighbors,
            weighted_neighbors=weighted_neighbors,
            node_degree=overlap_count,
        )

    def neighbors_of(self, i: int) -> Tuple[int, ...]:
        """Return the precomputed tuple of blocks that geometrically overlap block ``i``."""
        return self.neighbors[i]

    def weight(self, i: int, j: int) -> float:
        """Return the overlap area between ``i`` and ``j``, or ``0.0`` if not adjacent."""
        return self.overlap_area.get(_canon(i, j), 0.0)

    def ratio(self, i: int, j: int) -> float:
        """Return the overlap ratio between ``i`` and ``j``, or ``0.0`` if not adjacent."""
        return self.overlap_ratio.get(_canon(i, j), 0.0)

    def degree(self, i: int) -> int:
        """Return the number of blocks that geometrically overlap block ``i``."""
        return self.node_degree[i]


# ---------------------------------------------------------------------------
# CraneDependencyGraph
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class CraneDependencyGraph:
    """
    Immutable, fully precomputed directed-weighted graph of crane ordering
    dependencies, built from :meth:`~geometry_engine.GeometryEngine.can_enter`
    / :meth:`~geometry_engine.GeometryEngine.can_exit` evaluated at a shared
    reference origin.

    For a block pair ``(a, b)``: if placing ``a`` at the same slot as ``b``
    is blocked by ``b``'s presence but not vice versa, ``a`` *depends on*
    ``b`` (``b`` must be handled -- e.g. removed -- before ``a`` can enter):
    ``b`` becomes a predecessor of ``a``, and ``a`` a successor of ``b``.
    If both directions are blocked, the pair is recorded as a mutual
    (bidirectional) dependency with ``direction`` ``0``.

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    dependency_strength:
        Canonical edge -> combined collision-area strength (sum over both
        directions probed).
    dependency_direction:
        Canonical edge -> ``+1`` if the lower-indexed block depends on the
        higher-indexed one, ``-1`` for the reverse, ``0`` if mutual.
    predecessors, successors:
        Per-node precomputed tuples supporting O(1)
        ``predecessors(block)`` / ``successors(block)``.
    weighted_neighbors:
        Precomputed ``(neighbor, strength)`` tuples, descending strength,
        over the union of predecessors and successors.
    dependency_degree:
        ``len(predecessors[i]) + len(successors[i])``.
    """

    n_blocks: int
    dependency_strength: Dict[EdgeKey, float]
    dependency_direction: Dict[EdgeKey, int]
    predecessors: Tuple[Tuple[int, ...], ...]
    successors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]
    dependency_degree: Tuple[int, ...]

    @staticmethod
    def build(
        block_ids: Sequence[Any],
        geometries: Mapping[Any, BlockGeometry],
        canonical_orientation_index: int = 0,
    ) -> "CraneDependencyGraph":
        """Construct a :class:`CraneDependencyGraph` over ``block_ids``."""
        n = len(block_ids)
        placed = [
            _canonical_placement(geometries[bid], canonical_orientation_index)
            for bid in block_ids
        ]

        dependency_strength: Dict[EdgeKey, float] = {}
        dependency_direction: Dict[EdgeKey, int] = {}
        predecessors_map: DefaultDict[int, List[int]] = defaultdict(list)
        successors_map: DefaultDict[int, List[int]] = defaultdict(list)
        weighted_adjacency: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)

        for i in range(n):
            for j in range(i + 1, n):
                score_i_blocked_by_j = _crane_collision_score(placed[i], placed[j])
                score_j_blocked_by_i = _crane_collision_score(placed[j], placed[i])
                i_blocked = score_i_blocked_by_j > 1e-9
                j_blocked = score_j_blocked_by_i > 1e-9
                if not i_blocked and not j_blocked:
                    continue

                strength = score_i_blocked_by_j + score_j_blocked_by_i
                dependency_strength[(i, j)] = strength

                if i_blocked and not j_blocked:
                    # i depends on j: j is predecessor of i, i is successor of j.
                    dependency_direction[(i, j)] = -1
                    predecessors_map[i].append(j)
                    successors_map[j].append(i)
                elif j_blocked and not i_blocked:
                    # j depends on i: i is predecessor of j, j is successor of i.
                    dependency_direction[(i, j)] = 1
                    predecessors_map[j].append(i)
                    successors_map[i].append(j)
                else:
                    dependency_direction[(i, j)] = 0
                    predecessors_map[i].append(j)
                    predecessors_map[j].append(i)
                    successors_map[i].append(j)
                    successors_map[j].append(i)

                weighted_adjacency[i].append((j, strength))
                weighted_adjacency[j].append((i, strength))

        predecessors = _sorted_plain(predecessors_map, n)
        successors = _sorted_plain(successors_map, n)
        weighted_neighbors = _sorted_weighted(weighted_adjacency, n)
        dependency_degree = tuple(
            len(predecessors[i]) + len(successors[i]) for i in range(n)
        )

        return CraneDependencyGraph(
            n_blocks=n,
            dependency_strength=dependency_strength,
            dependency_direction=dependency_direction,
            predecessors=predecessors,
            successors=successors,
            weighted_neighbors=weighted_neighbors,
            dependency_degree=dependency_degree,
        )

    def predecessors_of(self, i: int) -> Tuple[int, ...]:
        """O(1): return every block that must be handled before block ``i``."""
        return self.predecessors[i]

    def successors_of(self, i: int) -> Tuple[int, ...]:
        """O(1): return every block that depends on block ``i`` being handled first."""
        return self.successors[i]

    def strength(self, i: int, j: int) -> float:
        """Return the dependency strength between ``i`` and ``j``, or ``0.0`` if unrelated."""
        return self.dependency_strength.get(_canon(i, j), 0.0)

    def direction(self, i: int, j: int) -> int:
        """Return ``+1``/``-1``/``0`` (mutual) dependency direction, canonicalised on ``(min, max)``."""
        return self.dependency_direction.get(_canon(i, j), 0)

    def degree(self, i: int) -> int:
        """Return the total number of predecessors plus successors of block ``i``."""
        return self.dependency_degree[i]


# ---------------------------------------------------------------------------
# BayCompetitionGraph
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BayCompetitionGraph:
    """
    Immutable, fully precomputed weighted graph of bay competition: an edge
    exists between two blocks iff they share at least one feasible
    (compatible) bay.

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    shared_bay_count:
        Canonical edge -> ``|compatible_i ∩ compatible_j|``.
    jaccard_similarity:
        Canonical edge -> ``|intersection| / |union|`` of compatible-bay
        sets.
    competition_weight:
        Canonical edge -> edge weight used for adjacency (equal to
        ``jaccard_similarity``).
    preferred_bay_conflicts:
        Canonical edge -> ``|preferred_i ∩ preferred_j|``.
    neighbors, weighted_neighbors:
        Precomputed adjacency (weight = ``competition_weight``).
    """

    n_blocks: int
    shared_bay_count: Dict[EdgeKey, int]
    jaccard_similarity: Dict[EdgeKey, float]
    competition_weight: Dict[EdgeKey, float]
    preferred_bay_conflicts: Dict[EdgeKey, int]
    neighbors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]

    @staticmethod
    def build(
        block_ids: Sequence[Any],
        block_descriptors: Mapping[Any, BlockDescriptor],
    ) -> "BayCompetitionGraph":
        """Construct a :class:`BayCompetitionGraph` over ``block_ids``."""
        n = len(block_ids)
        compatible: List[Set[Any]] = [
            set(block_descriptors[bid].compatible_bays) for bid in block_ids
        ]
        preferred: List[Set[Any]] = [
            set(block_descriptors[bid].preferred_bays) for bid in block_ids
        ]

        shared_bay_count: Dict[EdgeKey, int] = {}
        jaccard_similarity: Dict[EdgeKey, float] = {}
        competition_weight: Dict[EdgeKey, float] = {}
        preferred_bay_conflicts: Dict[EdgeKey, int] = {}
        adjacency: DefaultDict[int, List[int]] = defaultdict(list)
        weighted_adjacency: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)

        for i in range(n):
            for j in range(i + 1, n):
                inter = compatible[i] & compatible[j]
                if not inter:
                    continue
                union = compatible[i] | compatible[j]
                jac = len(inter) / len(union) if union else 0.0

                shared_bay_count[(i, j)] = len(inter)
                jaccard_similarity[(i, j)] = jac
                competition_weight[(i, j)] = jac
                preferred_bay_conflicts[(i, j)] = len(preferred[i] & preferred[j])

                adjacency[i].append(j)
                adjacency[j].append(i)
                weighted_adjacency[i].append((j, jac))
                weighted_adjacency[j].append((i, jac))

        neighbors = _sorted_plain(adjacency, n)
        weighted_neighbors = _sorted_weighted(weighted_adjacency, n)

        return BayCompetitionGraph(
            n_blocks=n,
            shared_bay_count=shared_bay_count,
            jaccard_similarity=jaccard_similarity,
            competition_weight=competition_weight,
            preferred_bay_conflicts=preferred_bay_conflicts,
            neighbors=neighbors,
            weighted_neighbors=weighted_neighbors,
        )

    def neighbors_of(self, i: int) -> Tuple[int, ...]:
        """Return the precomputed tuple of blocks competing with block ``i`` for a bay."""
        return self.neighbors[i]

    def weight(self, i: int, j: int) -> float:
        """Return the competition weight (Jaccard similarity of compatible bays) between ``i``/``j``."""
        return self.competition_weight.get(_canon(i, j), 0.0)

    def shared_bays(self, i: int, j: int) -> int:
        """Return the number of feasible bays shared between ``i`` and ``j``."""
        return self.shared_bay_count.get(_canon(i, j), 0)

    def preferred_conflicts(self, i: int, j: int) -> int:
        """Return the number of preferred bays shared between ``i`` and ``j``."""
        return self.preferred_bay_conflicts.get(_canon(i, j), 0)


# ---------------------------------------------------------------------------
# OrientationSimilarityGraph
# ---------------------------------------------------------------------------

#: Signature for a custom orientation-similarity scoring function:
#: ``(common_feasible_orientations, footprint_similarity, area_similarity,
#: shape_similarity) -> float``.
OrientationSimilarityFn = Callable[[int, float, float, float], float]


def default_orientation_similarity(
    common_feasible_orientations: int,
    footprint_similarity: float,
    area_similarity: float,
    shape_similarity: float,
) -> float:
    """
    Simple, easily-overridden default combining the four orientation
    similarity signals into one score: the mean of the three normalised
    ``[0, 1]`` similarity signals, boosted multiplicatively by having at
    least one common feasible orientation.

    Never used implicitly -- :meth:`OrientationSimilarityGraph.build`
    always takes its scoring function as an explicit argument, defaulting
    to this only when the caller supplies none.
    """
    base = (footprint_similarity + area_similarity + shape_similarity) / 3.0
    return base * (1.0 if common_feasible_orientations > 0 else 0.5)


@dataclass(frozen=True, eq=False)
class OrientationSimilarityGraph:
    """
    Immutable, fully precomputed weighted graph of orientation/shape
    similarity between blocks, intended to seed swap and repair
    heuristics.

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    common_feasible_orientations:
        Canonical edge -> ``|feasible_i ∩ feasible_j|``.
    footprint_similarity, area_similarity, shape_similarity:
        Canonical edge -> individual ``[0, 1]``-ish similarity signals (see
        :meth:`build`).
    similarity_score:
        Canonical edge -> the caller-supplied (or default) combination of
        the above four signals; only edges with a strictly positive score
        are kept.
    neighbors, weighted_neighbors:
        Precomputed adjacency (weight = ``similarity_score``).
    nearest_neighbors:
        ``nearest_neighbors[i]`` is the tuple of neighbor ids of block
        ``i``, ordered from most to least similar (identical order to
        ``weighted_neighbors[i]`` but without the weights, for callers that
        only want "the k nearest shape-neighbors of i").
    """

    n_blocks: int
    common_feasible_orientations: Dict[EdgeKey, int]
    footprint_similarity: Dict[EdgeKey, float]
    area_similarity: Dict[EdgeKey, float]
    shape_similarity: Dict[EdgeKey, float]
    similarity_score: Dict[EdgeKey, float]
    neighbors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]
    nearest_neighbors: Tuple[Tuple[int, ...], ...]

    @staticmethod
    def build(
        block_ids: Sequence[Any],
        block_descriptors: Mapping[Any, BlockDescriptor],
        score_fn: Optional[OrientationSimilarityFn] = None,
    ) -> "OrientationSimilarityGraph":
        """
        Construct an :class:`OrientationSimilarityGraph` over ``block_ids``.

        Per-pair signals, each derived from static :class:`BlockDescriptor`
        fields (no geometry re-derivation):

        * ``footprint_similarity`` -- ``1 - |aspect_i - aspect_j| /
          max(aspect_i, aspect_j)``, comparing footprint elongation.
        * ``area_similarity`` -- ``1 - |area_i - area_j| / max(area_i,
          area_j)``.
        * ``shape_similarity`` -- ``1 - |compactness_i - compactness_j|``.

        ``score_fn`` (signature: :data:`OrientationSimilarityFn`) combines
        the four raw signals into the final ``similarity_score``; defaults
        to :func:`default_orientation_similarity`.
        """
        fn = score_fn if score_fn is not None else default_orientation_similarity
        n = len(block_ids)
        descs = [block_descriptors[bid] for bid in block_ids]
        feasible = [set(d.feasible_orientations) for d in descs]

        common_feasible: Dict[EdgeKey, int] = {}
        footprint_sim: Dict[EdgeKey, float] = {}
        area_sim: Dict[EdgeKey, float] = {}
        shape_sim: Dict[EdgeKey, float] = {}
        similarity_score: Dict[EdgeKey, float] = {}
        adjacency: DefaultDict[int, List[int]] = defaultdict(list)
        weighted_adjacency: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)

        for i in range(n):
            for j in range(i + 1, n):
                common = len(feasible[i] & feasible[j])

                aspect_i, aspect_j = descs[i].aspect_ratio, descs[j].aspect_ratio
                max_aspect = max(aspect_i, aspect_j)
                f_sim = (
                    1.0 - abs(aspect_i - aspect_j) / max_aspect if max_aspect > 0.0 else 1.0
                )

                area_i, area_j = descs[i].footprint_area, descs[j].footprint_area
                max_area = max(area_i, area_j)
                a_sim = 1.0 - abs(area_i - area_j) / max_area if max_area > 0.0 else 1.0

                s_sim = 1.0 - abs(descs[i].compactness - descs[j].compactness)

                score = float(fn(common, f_sim, a_sim, s_sim))
                if score <= 0.0:
                    continue

                common_feasible[(i, j)] = common
                footprint_sim[(i, j)] = f_sim
                area_sim[(i, j)] = a_sim
                shape_sim[(i, j)] = s_sim
                similarity_score[(i, j)] = score

                adjacency[i].append(j)
                adjacency[j].append(i)
                weighted_adjacency[i].append((j, score))
                weighted_adjacency[j].append((i, score))

        neighbors = _sorted_plain(adjacency, n)
        weighted_neighbors = _sorted_weighted(weighted_adjacency, n)
        nearest_neighbors = tuple(
            tuple(neighbor for neighbor, _ in weighted_neighbors[i]) for i in range(n)
        )

        return OrientationSimilarityGraph(
            n_blocks=n,
            common_feasible_orientations=common_feasible,
            footprint_similarity=footprint_sim,
            area_similarity=area_sim,
            shape_similarity=shape_sim,
            similarity_score=similarity_score,
            neighbors=neighbors,
            weighted_neighbors=weighted_neighbors,
            nearest_neighbors=nearest_neighbors,
        )

    def neighbors_of(self, i: int) -> Tuple[int, ...]:
        """Return the precomputed tuple of blocks similar to block ``i``."""
        return self.neighbors[i]

    def weight(self, i: int, j: int) -> float:
        """Return the similarity score between ``i`` and ``j``, or ``0.0`` if not adjacent."""
        return self.similarity_score.get(_canon(i, j), 0.0)

    def nearest(self, i: int) -> Tuple[int, ...]:
        """Return block ``i``'s neighbors ordered from most to least similar."""
        return self.nearest_neighbors[i]


# ---------------------------------------------------------------------------
# Generic edge-union combiner used by the three combination graphs below
# ---------------------------------------------------------------------------


def _combine_edges(
    n_blocks: int,
    edge_sources: Sequence[Mapping[EdgeKey, float]],
    combine: Callable[..., float],
) -> Tuple[
    Dict[EdgeKey, float],
    Tuple[Tuple[int, ...], ...],
    Tuple[Tuple[Tuple[int, float], ...], ...],
    Tuple[float, ...],
]:
    """
    Shared machinery for :class:`SpatialInteractionGraph`,
    :class:`ObjectiveInteractionGraph`, and :class:`InteractionGraph`:
    take the union of edges appearing in any of ``edge_sources``, apply
    ``combine`` to the per-source weights (``0.0`` where a source has no
    edge), and drop any edge whose combined weight is exactly ``0.0``.

    Returns ``(combined_weight, neighbors, weighted_neighbors, node_score)``.
    """
    candidate_edges: Set[EdgeKey] = set()
    for source in edge_sources:
        candidate_edges.update(source.keys())

    combined_weight: Dict[EdgeKey, float] = {}
    for edge in candidate_edges:
        values = [source.get(edge, 0.0) for source in edge_sources]
        w = float(combine(*values))
        if w != 0.0:
            combined_weight[edge] = w

    adjacency: DefaultDict[int, List[int]] = defaultdict(list)
    weighted_adjacency: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)
    node_score_arr = np.zeros(n_blocks, dtype=np.float64)

    for (a, b), w in combined_weight.items():
        adjacency[a].append(b)
        adjacency[b].append(a)
        weighted_adjacency[a].append((b, w))
        weighted_adjacency[b].append((a, w))
        node_score_arr[a] += w
        node_score_arr[b] += w

    neighbors = _sorted_plain(adjacency, n_blocks)
    weighted_neighbors = _sorted_weighted(weighted_adjacency, n_blocks)
    node_score = tuple(float(x) for x in node_score_arr)
    return combined_weight, neighbors, weighted_neighbors, node_score


# ---------------------------------------------------------------------------
# SpatialInteractionGraph
# ---------------------------------------------------------------------------

#: Signature for the spatial combine callback:
#: ``(layer_overlap_weight, crane_dependency_strength,
#: bay_competition_weight) -> float``.
SpatialCombineFn = Callable[[float, float, float], float]


def default_spatial_combine(layer_w: float, crane_w: float, bay_w: float) -> float:
    """Simple, easily-overridden default: unweighted sum of the three spatial signals."""
    return layer_w + crane_w + bay_w


@dataclass(frozen=True, eq=False)
class SpatialInteractionGraph:
    """
    Immutable graph combining :class:`LayerOverlapGraph`,
    :class:`CraneDependencyGraph`, and :class:`BayCompetitionGraph` into a
    single spatial-interaction graph. Contains no objective information.
    Weights are entirely determined by the caller-supplied ``combine``
    function -- nothing here is hardcoded.

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    combined_weight:
        Canonical edge -> combined spatial weight.
    neighbors, weighted_neighbors:
        Precomputed adjacency.
    node_score:
        Sum of incident combined weights per node.
    """

    n_blocks: int
    combined_weight: Dict[EdgeKey, float]
    neighbors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]
    node_score: Tuple[float, ...]

    @staticmethod
    def build(
        layer_graph: LayerOverlapGraph,
        crane_graph: CraneDependencyGraph,
        bay_graph: BayCompetitionGraph,
        combine: Optional[SpatialCombineFn] = None,
    ) -> "SpatialInteractionGraph":
        """
        Combine ``layer_graph``, ``crane_graph``, and ``bay_graph`` via
        ``combine`` (defaults to :func:`default_spatial_combine`).
        """
        fn = combine if combine is not None else default_spatial_combine
        n = layer_graph.n_blocks
        if crane_graph.n_blocks != n or bay_graph.n_blocks != n:
            raise ValueError("All three input graphs must share the same n_blocks.")

        combined_weight, neighbors, weighted_neighbors, node_score = _combine_edges(
            n,
            [layer_graph.overlap_area, crane_graph.dependency_strength, bay_graph.competition_weight],
            fn,
        )

        return SpatialInteractionGraph(
            n_blocks=n,
            combined_weight=combined_weight,
            neighbors=neighbors,
            weighted_neighbors=weighted_neighbors,
            node_score=node_score,
        )

    def neighbors_of(self, i: int) -> Tuple[int, ...]:
        """Return the precomputed tuple of blocks spatially adjacent to block ``i``."""
        return self.neighbors[i]

    def weight(self, i: int, j: int) -> float:
        """Return the combined spatial weight between ``i`` and ``j``, or ``0.0``."""
        return self.combined_weight.get(_canon(i, j), 0.0)


# ---------------------------------------------------------------------------
# ObjectiveInteractionGraph
# ---------------------------------------------------------------------------

#: Signature for the objective combine callback:
#: ``(workload_similarity, processing_time_similarity,
#: preferred_bay_similarity, orientation_similarity,
#: geometric_similarity) -> float``.
ObjectiveCombineFn = Callable[[float, float, float, float, float], float]


def default_objective_combine(
    workload_sim: float,
    proc_time_sim: float,
    preferred_bay_sim: float,
    orientation_sim: float,
    geometric_sim: float,
) -> float:
    """Simple, easily-overridden default: unweighted mean of the five objective-similarity signals."""
    return (workload_sim + proc_time_sim + preferred_bay_sim + orientation_sim + geometric_sim) / 5.0


@dataclass(frozen=True, eq=False)
class ObjectiveInteractionGraph:
    """
    Immutable graph representing optimisation-objective similarity between
    blocks (workload, processing time, preferred bays, orientation, and
    geometric similarity), built over the same edge set as
    :class:`OrientationSimilarityGraph` and :class:`BayCompetitionGraph`
    (blocks unrelated in both source graphs are assumed to have no
    actionable objective relationship). Weights are entirely determined by
    the caller-supplied ``combine`` function.

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    combined_weight:
        Canonical edge -> combined objective-similarity weight.
    neighbors, weighted_neighbors:
        Precomputed adjacency.
    node_score:
        Sum of incident combined weights per node.
    """

    n_blocks: int
    combined_weight: Dict[EdgeKey, float]
    neighbors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]
    node_score: Tuple[float, ...]

    @staticmethod
    def build(
        block_ids: Sequence[Any],
        block_descriptors: Mapping[Any, BlockDescriptor],
        orientation_graph: OrientationSimilarityGraph,
        bay_graph: BayCompetitionGraph,
        combine: Optional[ObjectiveCombineFn] = None,
    ) -> "ObjectiveInteractionGraph":
        """
        Construct an :class:`ObjectiveInteractionGraph` over the edge union
        of ``orientation_graph`` and ``bay_graph``, deriving workload /
        processing-time / preferred-bay similarity from
        ``block_descriptors`` and reusing ``orientation_graph``'s
        similarity signals for the orientation / geometric components.
        """
        fn = combine if combine is not None else default_objective_combine
        n = len(block_ids)
        if orientation_graph.n_blocks != n or bay_graph.n_blocks != n:
            raise ValueError("Input graphs must share n_blocks with block_ids.")

        descs = [block_descriptors[bid] for bid in block_ids]

        candidate_edges: Set[EdgeKey] = set(orientation_graph.similarity_score.keys()) | set(
            bay_graph.competition_weight.keys()
        )

        workload_sim: Dict[EdgeKey, float] = {}
        proc_sim: Dict[EdgeKey, float] = {}
        pref_sim: Dict[EdgeKey, float] = {}
        combined_weight: Dict[EdgeKey, float] = {}

        for (i, j) in candidate_edges:
            w_i, w_j = descs[i].workload, descs[j].workload
            max_w = max(w_i, w_j)
            w_sim = 1.0 - abs(w_i - w_j) / max_w if max_w > 0.0 else 1.0

            p_i, p_j = descs[i].processing_time, descs[j].processing_time
            max_p = max(p_i, p_j)
            p_sim = 1.0 - abs(p_i - p_j) / max_p if max_p > 0.0 else 1.0

            shared_pref = bay_graph.preferred_conflicts(i, j)
            total_pref = len(set(descs[i].preferred_bays) | set(descs[j].preferred_bays))
            pb_sim = (shared_pref / total_pref) if total_pref > 0 else 0.0

            orient_sim = orientation_graph.weight(i, j)
            geometric_sim = orientation_graph.footprint_similarity.get((i, j), 0.0)

            score = float(fn(w_sim, p_sim, pb_sim, orient_sim, geometric_sim))
            if score == 0.0:
                continue

            workload_sim[(i, j)] = w_sim
            proc_sim[(i, j)] = p_sim
            pref_sim[(i, j)] = pb_sim
            combined_weight[(i, j)] = score

        adjacency: DefaultDict[int, List[int]] = defaultdict(list)
        weighted_adjacency: DefaultDict[int, List[Tuple[int, float]]] = defaultdict(list)
        node_score_arr = np.zeros(n, dtype=np.float64)
        for (a, b), w in combined_weight.items():
            adjacency[a].append(b)
            adjacency[b].append(a)
            weighted_adjacency[a].append((b, w))
            weighted_adjacency[b].append((a, w))
            node_score_arr[a] += w
            node_score_arr[b] += w

        neighbors = _sorted_plain(adjacency, n)
        weighted_neighbors = _sorted_weighted(weighted_adjacency, n)
        node_score = tuple(float(x) for x in node_score_arr)

        return ObjectiveInteractionGraph(
            n_blocks=n,
            combined_weight=combined_weight,
            neighbors=neighbors,
            weighted_neighbors=weighted_neighbors,
            node_score=node_score,
        )

    def neighbors_of(self, i: int) -> Tuple[int, ...]:
        """Return the precomputed tuple of blocks objective-similar to block ``i``."""
        return self.neighbors[i]

    def weight(self, i: int, j: int) -> float:
        """Return the combined objective-similarity weight between ``i`` and ``j``, or ``0.0``."""
        return self.combined_weight.get(_canon(i, j), 0.0)


# ---------------------------------------------------------------------------
# Final InteractionGraph
# ---------------------------------------------------------------------------

#: Signature for the final combine callback:
#: ``(temporal_weight, spatial_weight, objective_weight) -> float``.
InteractionCombineFn = Callable[[float, float, float], float]


def default_interaction_combine(temporal_w: float, spatial_w: float, objective_w: float) -> float:
    """Simple, easily-overridden default: unweighted sum of the three top-level signals."""
    return temporal_w + spatial_w + objective_w


@dataclass(frozen=True, eq=False)
class InteractionGraph:
    """
    Immutable, fully precomputed final graph used directly by the
    optimiser, combining :class:`TemporalConflictGraph`,
    :class:`SpatialInteractionGraph`, and
    :class:`ObjectiveInteractionGraph` via a caller-supplied aggregation
    function. No weighting is hardcoded here.

    Attributes
    ----------
    n_blocks:
        Number of blocks (nodes).
    combined_weight:
        Canonical edge -> combined weight.
    neighbors, weighted_neighbors:
        Precomputed adjacency.
    node_score:
        Sum of incident combined weights per node.
    weighted_degree:
        Alias of ``node_score`` (kept as a distinct field for naming
        symmetry with the rest of the pipeline).
    total_graph_weight:
        Sum of every edge weight in the graph.
    strongest_interaction:
        ``(i, j, weight)`` of the single strongest edge, or ``None`` if the
        graph has no edges.
    normalized_interaction_scores:
        Canonical edge -> weight divided by the strongest edge's weight
        (empty if the graph has no edges).
    """

    n_blocks: int
    combined_weight: Dict[EdgeKey, float]
    neighbors: Tuple[Tuple[int, ...], ...]
    weighted_neighbors: Tuple[Tuple[Tuple[int, float], ...], ...]
    node_score: Tuple[float, ...]
    weighted_degree: Tuple[float, ...]
    total_graph_weight: float
    strongest_interaction: Optional[Tuple[int, int, float]]
    normalized_interaction_scores: Dict[EdgeKey, float]

    @staticmethod
    def build(
        temporal: TemporalConflictGraph,
        spatial: SpatialInteractionGraph,
        objective: ObjectiveInteractionGraph,
        combine: Optional[InteractionCombineFn] = None,
    ) -> "InteractionGraph":
        """
        Combine ``temporal``, ``spatial``, and ``objective`` via ``combine``
        (defaults to :func:`default_interaction_combine`).
        """
        fn = combine if combine is not None else default_interaction_combine
        n = temporal.n_blocks
        if spatial.n_blocks != n or objective.n_blocks != n:
            raise ValueError("All three input graphs must share the same n_blocks.")

        combined_weight, neighbors, weighted_neighbors, node_score = _combine_edges(
            n,
            [temporal.edge_weights, spatial.combined_weight, objective.combined_weight],
            fn,
        )

        total_graph_weight = float(sum(combined_weight.values())) if combined_weight else 0.0
        if combined_weight:
            best_edge, best_weight = max(combined_weight.items(), key=lambda kv: kv[1])
            strongest_interaction: Optional[Tuple[int, int, float]] = (
                best_edge[0],
                best_edge[1],
                best_weight,
            )
            normalized = (
                {edge: w / best_weight for edge, w in combined_weight.items()}
                if best_weight != 0.0
                else {edge: 0.0 for edge in combined_weight}
            )
        else:
            strongest_interaction = None
            normalized = {}

        return InteractionGraph(
            n_blocks=n,
            combined_weight=combined_weight,
            neighbors=neighbors,
            weighted_neighbors=weighted_neighbors,
            node_score=node_score,
            weighted_degree=node_score,
            total_graph_weight=total_graph_weight,
            strongest_interaction=strongest_interaction,
            normalized_interaction_scores=normalized,
        )

    def neighbors_of(self, i: int) -> Tuple[int, ...]:
        """Return the precomputed tuple of blocks interacting with block ``i``."""
        return self.neighbors[i]

    def weight(self, i: int, j: int) -> float:
        """Return the combined interaction weight between ``i`` and ``j``, or ``0.0``."""
        return self.combined_weight.get(_canon(i, j), 0.0)

    def score(self, i: int) -> float:
        """Return block ``i``'s total incident interaction weight (``node_score[i]``)."""
        return self.node_score[i]
