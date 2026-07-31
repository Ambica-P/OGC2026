
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, Optional

from  utils import Block, Bay

from  phase0.graph_builder import GraphBuilder
from   phase1.candidate_generator import CandidateGenerator
from   phase1.construction import ConstructionManager
from   phase1.constructors import (
    AreaPriority,
    CriticalRatioPriority,
    EDDPriority,
    FlexibilityPriority,
    HybridPriority,
    PriorityConstructor,
    RandomPriority,
    WorkloadPriority,
)
# from  .phase2.alns import ALNSConfiguration, ALNSSolver


class SolverOptions:
    """
    Lightweight configuration container.
    """

    def __init__(
        self,
        population_size: int = 8,
        elite_size: int = 4,
        maximum_iterations: int = 250,
        maximum_runtime: Optional[float] = 30,
        seed: Optional[int] = 0,
        intensifier: Optional[Callable[[Any], Any]] = None,
    ) -> None:
        self.population_size = population_size
        self.elite_size = elite_size
        self.maximum_iterations = maximum_iterations
        self.maximum_runtime = maximum_runtime
        self.seed = seed
        self.intensifier = intensifier


def _constructors(seed: Optional[int]):
    priorities = (
        EDDPriority(seed=seed),
        CriticalRatioPriority(seed=seed),
        AreaPriority(seed=seed),
        WorkloadPriority(seed=seed),
        FlexibilityPriority(seed=seed),
        HybridPriority(seed=seed),
        RandomPriority(seed=seed),
    )

    constructors = []

    for index, priority in enumerate(priorities):
        constructors.append(
            PriorityConstructor(
                priority=priority,
                generator=CandidateGenerator(
                    seed=None if seed is None else seed + index
                ),
                randomized=index > 0,
                seed=None if seed is None else seed + index,
            )
        )

    return constructors


def _solve(
    instance: Dict[str, Any],
    options: SolverOptions,
    logger: Optional[logging.Logger] = None,
):
    #
    # Convert the competition JSON into organizer objects.
    #
    blocks = [
        Block.from_instance(i, instance)
        for i in range(len(instance["blocks"]))
    ]

    bays = [
        Bay.from_dict(bay_dict, i)
        for i, bay_dict in enumerate(instance["bays"])
    ]

    #
    # Phase 0 preprocessing
    #
    preprocessed = GraphBuilder.build(
        blocks,
        bays,
    )
    object.__setattr__(preprocessed, "raw_instance", instance)

    #
    # Phase 1 construction
    #
    manager = ConstructionManager(
        constructors=_constructors(options.seed),
        elite_size=options.elite_size,
        seed=options.seed,
    )

    elite_pool = manager.generate_initial_population(
        preprocessed,
        population_size=options.population_size,
        elite_size=options.elite_size,
        total_runtime_budget=options.maximum_runtime,
    )

    if not elite_pool:
        raise RuntimeError(
            "Initial construction produced no feasible solution."
        )

    # Print best objective after Phase 1
    phase1_best = elite_pool.best()
    if phase1_best is None:
        phase1_best = min(elite_pool, key=lambda s: s.objective())
    if logger is not None:
        logger.info("Phase 1 objective: %s", phase1_best.objective())
    else:
        print(f"Phase 1 objective: {phase1_best.objective()}")
    # #
    # # Phase 2 ALNS
    # #
    # configuration = ALNSConfiguration(
    #     maximum_iterations=options.maximum_iterations,
    #     maximum_runtime=options.maximum_runtime,
    # )

    # solver = ALNSSolver(
    #     configuration=configuration,
    #     logger=logger,
    # )

    # solver.optimize(elite_pool)

    # best = elite_pool.best()

    # if best is None:
    #     best = min(elite_pool, key=lambda s: s.objective())

    # # Print best objective after Phase 2
    # if logger is not None:
    #     logger.info("Phase 2 objective: %s", best.objective())
    # else:
    #     print(f"Phase 2 objective: {best.objective()}")

    # if options.intensifier is not None:
    #     improved = options.intensifier(best)
    #     if (
    #         improved is not None
    #         and improved.objective() <= best.objective()
    #     ):
    #         best = improved

    # # Print final objective after intensification
    # print(f"Final objective: {best.objective()}")

    return phase1_best

def solve(
    prob_info: Dict[str, Any],
    timelimit: float = 60,
) -> Dict[str, Any]:
    """
    Entry point used by myalgorithm.py.
    """

    options = SolverOptions(
        maximum_runtime=timelimit,
    )

    solution = _solve(
        prob_info,
        options,
    )

    return solution.serialize()