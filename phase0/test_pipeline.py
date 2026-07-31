from pathlib import Path
import json
import dataclasses

try:
    from .graph_builder import GraphBuilder
    from ..utils import Block, Bay
except ImportError:
    from .graph_builder import GraphBuilder
    from  utils import Block, Bay


INSTANCE_FILE = (
    Path(__file__).resolve().parent.parent.parent
    / "train"
    / "prob_1.json"
)


def load_instance(path: Path):
    with open(path, "r") as f:
        return json.load(f)


def main():

    instance = load_instance(INSTANCE_FILE)

    blocks = tuple(
        Block.from_instance(i, instance)
        for i in range(len(instance["blocks"]))
    )

    bays = tuple(
        Bay.from_dict(b, i)
        for i, b in enumerate(instance["bays"])
    )

    pre = GraphBuilder.build(blocks, bays)

    #
    # ------------------------------------------------------------
    # Basic sizes
    # ------------------------------------------------------------
    #

    assert len(pre.block_ids) == len(blocks)
    assert len(pre.bay_ids) == len(bays)

    assert len(pre.geometry) == len(blocks)
    assert len(pre.block_descriptors) == len(blocks)
    assert len(pre.bay_descriptors) == len(bays)

    #
    # ------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------
    #

    for block_id in pre.block_ids:

        geom = pre.geometry[block_id]

        assert geom is not None
        assert geom.num_orientations > 0

        for k in range(geom.num_orientations):

            ori = geom.orientation(k)

            assert ori.footprint_area > 0
            assert len(ori.bounds) == 4

    #
    # ------------------------------------------------------------
    # Block descriptors
    # ------------------------------------------------------------
    #

    for block_id in pre.block_ids:

        desc = pre.block_descriptors[block_id]

        assert desc.layer_count >= 1
        assert desc.orientation_count >= 1

        assert desc.footprint_area > 0
        assert desc.total_area > 0

        assert desc.workload >= 0
        assert desc.processing_time >= 0

        assert len(desc.orientation_features) == desc.orientation_count
        assert len(desc.feasible_orientations) > 0

    #
    # ------------------------------------------------------------
    # Bay descriptors
    # ------------------------------------------------------------
    #

    for bay_id in pre.bay_ids:

        desc = pre.bay_descriptors[bay_id]

        width, height = desc.dimensions

        assert width > 0
        assert height > 0

        assert desc.area > 0
        assert len(desc.bounding_box) == 4
        assert len(desc.centroid) == 2

    #
    # ------------------------------------------------------------
    # Instance statistics
    # ------------------------------------------------------------
    #

    stats = pre.instance_statistics

    assert stats.average_workload >= 0
    assert stats.average_processing_time >= 0
    assert stats.average_area >= 0

    assert stats.maximum_workload >= 0
    assert stats.maximum_processing_time >= 0
    assert stats.maximum_area >= 0

    #
    # ------------------------------------------------------------
    # Convenience methods
    # ------------------------------------------------------------
    #

    for i, bay in enumerate(bays):

        assert pre.bay(i) == bay

    for i in range(len(blocks)):

        rect = pre.local_block_rect(i, 0)

        assert len(rect) == 4

        xmin, ymin, xmax, ymax = rect

        assert xmax >= xmin
        assert ymax >= ymin

    #
    # ------------------------------------------------------------
    # Index lookup
    # ------------------------------------------------------------
    #

    for block_id in pre.block_ids:

        idx = pre.index_of(block_id)

        assert pre.block_ids[idx] == block_id

    #
    # ------------------------------------------------------------
    # Frozen dataclasses
    # ------------------------------------------------------------
    #

    frozen_objects = [
        pre,
        stats,
        pre.temporal_graph,
        pre.layer_graph,
        pre.crane_graph,
        pre.bay_graph,
        pre.orientation_graph,
        pre.spatial_graph,
        pre.objective_graph,
        pre.interaction_graph,
    ]

    frozen_objects.extend(pre.block_descriptors.values())
    frozen_objects.extend(pre.bay_descriptors.values())

    for obj in frozen_objects:

        assert dataclasses.is_dataclass(obj)
        assert obj.__dataclass_params__.frozen

    print()
    print("=" * 60)
    print("Phase-0 preprocessing self-test PASSED")
    print("=" * 60)
    print(f"Blocks             : {len(pre.block_ids)}")
    print(f"Bays               : {len(pre.bay_ids)}")
    print(f"Average workload   : {stats.average_workload:.3f}")
    print(f"Maximum workload   : {stats.maximum_workload:.3f}")
    print("=" * 60)


if __name__ == "__main__":
    main()