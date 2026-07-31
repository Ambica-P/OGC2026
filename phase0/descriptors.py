from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Sequence, Tuple

import numpy as np

try:
    from .geometry_engine import BlockGeometry, OrientationGeometry
except ImportError:
    from  phase0.geometry_engine import BlockGeometry, OrientationGeometry

__all__ = [
    "OrientationFeatures",
    "BlockDescriptor",
    "BayDescriptor",
    "InstanceStatistics",
]


# ---------------------------------------------------------------------------
# OrientationFeatures
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class OrientationFeatures:


    orientation_id: int
    footprint_area: float
    perimeter: float
    width: float
    height: float
    aspect_ratio: float
    compactness: float
    centroid: Tuple[float, float]
    bounding_radius: float
    layer_count: int

    @staticmethod
    def build(orientation: OrientationGeometry) -> "OrientationFeatures":
        """
        Derive an :class:`OrientationFeatures` directly from an existing
        :class:`~geometry_engine.OrientationGeometry`, computing every
        scalar exactly once and storing no geometric object.
        """
        footprint_area = orientation.footprint_area
        perimeter = orientation.footprint_perimeter

        minx, miny, maxx, maxy = orientation.bounds
        width = float(maxx - minx)
        height = float(maxy - miny)

        compactness = (
            float(4.0 * math.pi * footprint_area / (perimeter ** 2))
            if perimeter > 0.0
            else 0.0
        )

        rect_coords = list(orientation.min_rotated_rect.exterior.coords)
        side_a = math.dist(rect_coords[0], rect_coords[1])
        side_b = math.dist(rect_coords[1], rect_coords[2])
        long_side, short_side = max(side_a, side_b), min(side_a, side_b)
        aspect_ratio = float(long_side / short_side) if short_side > 0.0 else float("inf")

        centroid_point = orientation.footprint.centroid
        centroid = (float(centroid_point.x), float(centroid_point.y))

        hull_coords = (
            list(orientation.convex_hull.exterior.coords)
            if hasattr(orientation.convex_hull, "exterior")
            else []
        )
        bounding_radius = (
            max(math.dist(centroid, pt) for pt in hull_coords) if hull_coords else 0.0
        )

        return OrientationFeatures(
            orientation_id=orientation.orientation_id,
            footprint_area=footprint_area,
            perimeter=perimeter,
            width=width,
            height=height,
            aspect_ratio=aspect_ratio,
            compactness=compactness,
            centroid=centroid,
            bounding_radius=float(bounding_radius),
            layer_count=orientation.num_layers,
        )


# ---------------------------------------------------------------------------
# BlockDescriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BlockDescriptor:


    block_id: Any
    workload: float
    processing_time: float
    release_time: float
    due_date: float
    layer_count: int
    orientation_count: int
    footprint_area: float
    total_area: float
    critical_ratio: float
    convex_hull_area: float
    compactness: float
    aspect_ratio: float
    centroid: Tuple[float, float]
    bounding_radius: float
    compatible_bays: Tuple[Any, ...]
    preferred_bays: Tuple[Any, ...]
    feasible_orientations: Tuple[int, ...]
    orientation_features: Tuple[OrientationFeatures, ...]
    orientations_by_area: Tuple[int, ...]
    orientations_by_compactness: Tuple[int, ...]
    orientations_by_aspect_ratio: Tuple[int, ...]

    @staticmethod
    def build(
        block_id: Any,
        geometry: BlockGeometry,
        workload: float,
        processing_time: float,
        release_time: float,
        due_date: float,
        compatible_bays: Sequence[Any],
        preferred_bays: Sequence[Any],
        feasible_orientations: Sequence[int] = (),
        canonical_orientation_index: int = 0,
    ) -> "BlockDescriptor":
        """
        Construct a :class:`BlockDescriptor`, deriving every shape statistic
        and every orientation's :class:`OrientationFeatures` from
        ``geometry`` exactly once.

        Parameters
        ----------
        feasible_orientations:
            Orientation indices the search may use. If empty, defaults to
            every orientation index available on ``geometry`` (i.e. all
            orientations are assumed feasible).
        canonical_orientation_index:
            Which orientation is used to derive the block's representative
            top-level shape statistics. Defaults to ``0``.
        """
        orientation_features = tuple(
            OrientationFeatures.build(geometry.orientation(idx))
            for idx in range(geometry.num_orientations)
        )

        canonical_features = orientation_features[canonical_orientation_index]
        ori = geometry.orientation(canonical_orientation_index)

        total_area = float(sum(layer.area for layer in ori.layers))
        convex_hull_area = float(ori.convex_hull.area)

        resolved_feasible = (
            tuple(sorted(feasible_orientations))
            if feasible_orientations
            else tuple(range(geometry.num_orientations))
        )

        orientations_by_area = tuple(
            sorted(range(len(orientation_features)), key=lambda i: (orientation_features[i].footprint_area, i))
        )
        orientations_by_compactness = tuple(
            sorted(range(len(orientation_features)), key=lambda i: (orientation_features[i].compactness, i))
        )
        orientations_by_aspect_ratio = tuple(
            sorted(range(len(orientation_features)), key=lambda i: (orientation_features[i].aspect_ratio, i))
        )
        slack = (due_date - release_time) - processing_time
        critical_ratio = slack / processing_time if processing_time > 1e-9 else 0.0

        return BlockDescriptor(
            block_id=block_id,
            workload=float(workload),
            processing_time=float(processing_time),
            release_time=float(release_time),
            due_date=float(due_date),
            layer_count=canonical_features.layer_count,
            orientation_count=geometry.num_orientations,
            footprint_area=canonical_features.footprint_area,
            total_area=total_area,
            convex_hull_area=convex_hull_area,
            compactness=canonical_features.compactness,
            aspect_ratio=canonical_features.aspect_ratio,
            critical_ratio=critical_ratio,
            centroid=canonical_features.centroid,
            bounding_radius=canonical_features.bounding_radius,
            compatible_bays=tuple(sorted(compatible_bays, key=repr)),
            preferred_bays=tuple(sorted(preferred_bays, key=repr)),
            feasible_orientations=resolved_feasible,
            orientation_features=orientation_features,
            orientations_by_area=orientations_by_area,
            orientations_by_compactness=orientations_by_compactness,
            orientations_by_aspect_ratio=orientations_by_aspect_ratio,
        )


# ---------------------------------------------------------------------------
# BayDescriptor
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class BayDescriptor:
    """
    Immutable, fully precomputed repository of static bay information.
    Only static geometry belongs here; runtime bay occupancy/utilization is
    solver state and is never stored on this object.

    Attributes
    ----------
    bay_id:
        The bay identifier, exactly as given in the instance.
    dimensions:
        ``(width, height)`` of the bay's axis-aligned bounding box.
    area:
        Bay polygon area.
    centroid:
        ``(x, y)`` centroid of the bay polygon.
    bounding_box:
        ``(minx, miny, maxx, maxy)`` of the bay polygon.
    normalization_constants:
        Precomputed reciprocals (``1 / value``, or ``0.0`` if ``value`` is
        zero) for ``area``, ``width``, and ``height``, so that
        normalisation during search is a single multiplication rather than
        a division.
    """

    bay_id: Any
    dimensions: Tuple[float, float]
    area: float
    centroid: Tuple[float, float]
    bounding_box: Tuple[float, float, float, float]
    normalization_constants: Dict[str, float]

    @staticmethod
    def build(bay_id: Any, polygon: Any) -> "BayDescriptor":
        """Construct a :class:`BayDescriptor` from a bay id and its Shapely polygon."""
        minx, miny, maxx, maxy = polygon.bounds
        width = float(maxx - minx)
        height = float(maxy - miny)
        area = float(polygon.area)
        centroid_point = polygon.centroid

        norm: Dict[str, float] = {
            "area": (1.0 / area) if area > 0.0 else 0.0,
            "width": (1.0 / width) if width > 0.0 else 0.0,
            "height": (1.0 / height) if height > 0.0 else 0.0,
        }

        return BayDescriptor(
            bay_id=bay_id,
            dimensions=(width, height),
            area=area,
            centroid=(float(centroid_point.x), float(centroid_point.y)),
            bounding_box=(float(minx), float(miny), float(maxx), float(maxy)),
            normalization_constants=norm,
        )


# ---------------------------------------------------------------------------
# InstanceStatistics
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class InstanceStatistics:
    """
    Immutable, instance-wide aggregate statistics, computed once from every
    :class:`BlockDescriptor`. Consumed by adaptive-penalty schemes, ALNS
    destroy operators, normalisation, and scoring functions in the
    optimisation layer -- never recomputed once built. These are primitive
    normalization helpers only; no heuristic difficulty metric is computed
    or stored here.

    Attributes
    ----------
    average_area, average_workload, average_processing_time,
    average_layer_count, average_orientation_count:
        Arithmetic means across every block.
    maximum_area, maximum_workload, maximum_processing_time:
        Maxima across every block.
    area_variance, workload_variance:
        Population variance (``ddof=0``) across every block.
    inverse_max_area, inverse_max_workload, inverse_max_processing_time:
        Precomputed reciprocals of the maxima (``0.0`` if the maximum is
        zero), so normalising by the instance maximum during search is a
        single multiplication.
    inverse_average_area, inverse_average_workload,
    inverse_average_processing_time:
        Precomputed reciprocals of the averages (``0.0`` if the average is
        zero).
    """

    average_area: float
    average_workload: float
    average_processing_time: float
    average_layer_count: float
    average_orientation_count: float
    maximum_area: float
    maximum_workload: float
    maximum_processing_time: float
    area_variance: float
    workload_variance: float
    inverse_max_area: float
    inverse_max_workload: float
    inverse_max_processing_time: float
    inverse_average_area: float
    inverse_average_workload: float
    inverse_average_processing_time: float

    @staticmethod
    def _inv(value: float) -> float:
        """Reciprocal of ``value``, or ``0.0`` if ``value`` is zero (never raises)."""
        return (1.0 / value) if value > 0.0 else 0.0

    @staticmethod
    def build(block_descriptors: Sequence[BlockDescriptor]) -> "InstanceStatistics":
        """Compute every instance-wide statistic and normalization primitive in one pass."""
        if not block_descriptors:
            return InstanceStatistics(
                average_area=0.0,
                average_workload=0.0,
                average_processing_time=0.0,
                average_layer_count=0.0,
                average_orientation_count=0.0,
                maximum_area=0.0,
                maximum_workload=0.0,
                maximum_processing_time=0.0,
                area_variance=0.0,
                workload_variance=0.0,
                inverse_max_area=0.0,
                inverse_max_workload=0.0,
                inverse_max_processing_time=0.0,
                inverse_average_area=0.0,
                inverse_average_workload=0.0,
                inverse_average_processing_time=0.0,
            )

        areas = np.fromiter((b.footprint_area for b in block_descriptors), dtype=np.float64)
        workloads = np.fromiter((b.workload for b in block_descriptors), dtype=np.float64)
        proc_times = np.fromiter(
            (b.processing_time for b in block_descriptors), dtype=np.float64
        )
        layer_counts = np.fromiter(
            (b.layer_count for b in block_descriptors), dtype=np.float64
        )
        orientation_counts = np.fromiter(
            (b.orientation_count for b in block_descriptors), dtype=np.float64
        )

        average_area = float(areas.mean())
        average_workload = float(workloads.mean())
        average_processing_time = float(proc_times.mean())
        maximum_area = float(areas.max())
        maximum_workload = float(workloads.max())
        maximum_processing_time = float(proc_times.max())

        inv = InstanceStatistics._inv
        return InstanceStatistics(
            average_area=average_area,
            average_workload=average_workload,
            average_processing_time=average_processing_time,
            average_layer_count=float(layer_counts.mean()),
            average_orientation_count=float(orientation_counts.mean()),
            maximum_area=maximum_area,
            maximum_workload=maximum_workload,
            maximum_processing_time=maximum_processing_time,
            area_variance=float(areas.var()),
            workload_variance=float(workloads.var()),
            inverse_max_area=inv(maximum_area),
            inverse_max_workload=inv(maximum_workload),
            inverse_max_processing_time=inv(maximum_processing_time),
            inverse_average_area=inv(average_area),
            inverse_average_workload=inv(average_workload),
            inverse_average_processing_time=inv(average_processing_time),
        )