from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from shapely.geometry import Polygon

from  utils import Bay, Block

try:
    from .descriptors import BayDescriptor, BlockDescriptor, InstanceStatistics
    from .geometry_engine import BlockGeometry, build_geometry
    from .graphs import (
        BayCompetitionGraph,
        CraneDependencyGraph,
        InteractionCombineFn,
        InteractionGraph,
        LayerOverlapGraph,
        ObjectiveCombineFn,
        ObjectiveInteractionGraph,
        OrientationSimilarityFn,
        OrientationSimilarityGraph,
        SpatialCombineFn,
        SpatialInteractionGraph,
        TemporalConflictGraph,
    )
except ImportError:
    from  phase0.descriptors import BayDescriptor, BlockDescriptor, InstanceStatistics
    from  phase0.geometry_engine import BlockGeometry, build_geometry
    from  phase0.graphs import (
    BayCompetitionGraph,
    CraneDependencyGraph,
    InteractionCombineFn,
    InteractionGraph,
    LayerOverlapGraph,
    ObjectiveCombineFn,
    ObjectiveInteractionGraph,
    OrientationSimilarityFn,
    OrientationSimilarityGraph,
    SpatialCombineFn,
    SpatialInteractionGraph,
        TemporalConflictGraph,
    )

__all__ = ["PreprocessedInstance", "GraphBuilder"]


# ---------------------------------------------------------------------------
# PreprocessedInstance
# ---------------------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class PreprocessedInstance:

    block_ids: tuple[Any, ...]
    bay_ids: tuple[Any, ...]

    blocks: tuple[Block, ...]
    bays: tuple[Bay, ...]

    geometry: Dict[Any, BlockGeometry]

    block_descriptors: Dict[Any, BlockDescriptor]
    bay_descriptors: Dict[Any, BayDescriptor]

    instance_statistics: InstanceStatistics

    temporal_graph: TemporalConflictGraph
    layer_graph: LayerOverlapGraph
    crane_graph: CraneDependencyGraph
    bay_graph: BayCompetitionGraph
    orientation_graph: OrientationSimilarityGraph
    spatial_graph: SpatialInteractionGraph
    objective_graph: ObjectiveInteractionGraph
    interaction_graph: InteractionGraph



    def bay(self, bay_index: int) -> Bay:
        return self.bays[bay_index]
    def block(self, block_index: int) -> Block:
        return self.blocks[block_index]

    def local_block_rect(self, block_index: int, orientation_index: int) -> tuple:
        orientation = self.geometry[self.block_ids[block_index]].orientation(orientation_index)
        min_x, min_y, max_x, max_y = orientation.bounds
        return (min_x, min_y, max_x, max_y)

    def index_of(self, block_id: Any) -> int:
        """Return the graph-node index corresponding to ``block_id``."""
        return self.block_ids.index(block_id)
    def __deepcopy__(self, memo):
        # Immutable, derived once in preprocessing, and shared by every
        # Solution / ALNS neighbour. It must never be duplicated — besides
        # being wasteful, it holds shapely PreparedGeometry objects that
        # cannot go through the pickle protocol copy.deepcopy() falls back
        # to for objects with no __deepcopy__ of their own.
        memo[id(self)] = self
        return self

# ---------------------------------------------------------------------------
# GraphBuilder
# ---------------------------------------------------------------------------


class GraphBuilder:


    @staticmethod
    def build(
        blocks: Sequence[Block],
        bays: Sequence[Bay],
        canonical_orientation_index: int = 0,
        orientation_similarity_fn: Optional[OrientationSimilarityFn] = None,
        spatial_combine: Optional[SpatialCombineFn] = None,
        objective_combine: Optional[ObjectiveCombineFn] = None,
        interaction_combine: Optional[InteractionCombineFn] = None,
    ) -> PreprocessedInstance:

        # -- Stage 1: geometry -------------------------------------------------
        geometry = build_geometry(blocks)
        block_ids = tuple(block.block_id for block in blocks)

        # -- Stage 2: static descriptors ---------------------------------------
        block_descriptors: Dict[Any, BlockDescriptor] = {}

        for block in blocks:
            block_id = block.block_id
            data = block.block_data

            block_descriptors[block_id] = BlockDescriptor.build(
                block_id=block_id,
                geometry=geometry[block_id],
                workload=data.get("workload", 0.0),
                processing_time=data.get("processing_time", 0.0),
                release_time=data.get("release_time", 0.0),
                due_date=data.get("due_date", 0.0),
                compatible_bays=data.get("compatible_bays", ()),
                preferred_bays=data.get("preferred_bays", ()),
                feasible_orientations=data.get("feasible_orientations", ()),
                canonical_orientation_index=canonical_orientation_index,
            )

        bay_ids = tuple(bay.id for bay in bays)

        bay_descriptors: Dict[Any, BayDescriptor] = {}

        for bay in bays:
            polygon = Polygon(
                [
                    (0.0, 0.0),
                    (float(bay.width), 0.0),
                    (float(bay.width), float(bay.height)),
                    (0.0, float(bay.height)),
                ]
            )

            bay_descriptors[bay.id] = BayDescriptor.build(
                bay.id,
                polygon,
            )
            
        instance_statistics = InstanceStatistics.build(
            tuple(block_descriptors[bid] for bid in block_ids)
        )

        # -- Stage 3: domain-specific graphs -------------------------------------
        temporal_graph = TemporalConflictGraph.build_from_descriptors(
            tuple(block_descriptors[bid] for bid in block_ids)
        )
        layer_graph = LayerOverlapGraph.build(
            block_ids, geometry, block_descriptors, canonical_orientation_index
        )
        crane_graph = CraneDependencyGraph.build(
            block_ids, geometry, canonical_orientation_index
        )
        bay_graph = BayCompetitionGraph.build(block_ids, block_descriptors)
        orientation_graph = OrientationSimilarityGraph.build(
            block_ids, block_descriptors, orientation_similarity_fn
        )

        # -- Stage 4: combination graphs ------------------------------------------
        spatial_graph = SpatialInteractionGraph.build(
            layer_graph, crane_graph, bay_graph, spatial_combine
        )
        objective_graph = ObjectiveInteractionGraph.build(
            block_ids, block_descriptors, orientation_graph, bay_graph, objective_combine
        )
        interaction_graph = InteractionGraph.build(
            temporal_graph, spatial_graph, objective_graph, interaction_combine
        )

        return PreprocessedInstance(
    block_ids=block_ids,
    bay_ids=bay_ids,

    blocks=tuple(blocks),
    bays=tuple(bays),

    geometry=geometry,

    block_descriptors=block_descriptors,
    bay_descriptors=bay_descriptors,

    instance_statistics=instance_statistics,

    temporal_graph=temporal_graph,
    layer_graph=layer_graph,
    crane_graph=crane_graph,
    bay_graph=bay_graph,
    orientation_graph=orientation_graph,
    spatial_graph=spatial_graph,
    objective_graph=objective_graph,
    interaction_graph=interaction_graph,
)
