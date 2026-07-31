from __future__ import annotations

import logging
import math
import random
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .adaptive_weights import (
    AdaptiveWeightManager,
    AdaptiveLearningConfig,
    SearchContext,
    RewardComponent,          
    DEFAULT_REWARD_WEIGHTS,
)
from .operator_selection import OperatorSelector
from .acceptance import HillClimbing
from .search_statistics import SearchStatistics
from .restart import (
    RestartManager,
    RestartStrategy,
    RestartScheduler,
    build_restart_strategy,
    build_restart_scheduler,
)
from .destroy_operators import (
    RandomRemoval,
    WorstRemoval,
    ShawRemoval,
    CongestionRemoval,
)
from .repair_operators import GreedyRepair, Regret2Repair, Regret3Repair

__all__ = [
    "NeighborhoodSize",
    "ALNSConfiguration",
    "SearchState",
    "ALNSSolver",
    "SearchPhase",
    "StoppingCriterion",
    "NeighborhoodStrategy",
    "SearchPhaseStrategy",
    "OperatorExecutor",
    "OperatorFailureAction",
    "OperatorSelectionPolicy",
    "ElitePoolPolicy",
    "AdaptiveController",
    "SearchController",
    "IterationController",
]


# --------------------------------------------------------------------------
# Neighborhood size
# --------------------------------------------------------------------------
from dataclasses import dataclass
import time


@dataclass
class ALNSProfiler:
    """Wall-clock instrumentation for one ALNS run.

    ``constructor_time`` is supplied by the caller (see
    :meth:`ALNSSolver.run`) rather than measured here: Phase 1 construction
    happens entirely outside this module, before ``run()`` is ever called.
    It is tracked purely for reporting -- so the printed profile makes it
    obvious how much of total wall-clock time was construction versus
    actual ALNS search -- and is never included in ``search_total`` /
    ``average_iteration_time``, which cover ALNS search time only (see
    Change 1: the ALNS timer itself, ``SearchState.started``, is stamped
    fresh in :meth:`ALNSSolver.initialize_search`, strictly after
    construction, independent of whether this field is ever populated).
    """

    constructor_time: float = 0.0
    destroy: float = 0.0
    repair: float = 0.0
    candidate_generation: float = 0.0
    objective_evaluation: float = 0.0
    acceptance: float = 0.0
    restart: float = 0.0
    total_iterations: int = 0
    total_search_time: float = 0.0

    @property
    def search_total(self) -> float:
        """Sum of the per-phase ALNS timings (excludes constructor_time)."""
        return (
            self.destroy
            + self.repair
            + self.candidate_generation
            + self.objective_evaluation
            + self.acceptance
            + self.restart
        )

    @property
    def average_iteration_time(self) -> float:
        return self.total_search_time / self.total_iterations if self.total_iterations else 0.0

    def report(self):
        search_total = self.search_total
        grand_total = self.constructor_time + self.total_search_time

        print("\n========== ALNS PROFILE ==========")
        ctor_pct = 100.0 * self.constructor_time / grand_total if grand_total else 0.0
        print(f"{'Constructor (Phase 1)':24s}: {self.constructor_time:8.3f}s ({ctor_pct:5.1f}% of total)")
        for name, value in [
            ("Destroy", self.destroy),
            ("Repair", self.repair),
            ("Candidate generation", self.candidate_generation),
            ("Objective evaluation", self.objective_evaluation),
            ("Acceptance", self.acceptance),
            ("Restart", self.restart),
        ]:
            pct = 100.0 * value / search_total if search_total else 0.0
            print(f"{name:24s}: {value:8.3f}s ({pct:5.1f}% of search time)")
        print(f"{'ALNS search time':24s}: {self.total_search_time:8.3f}s")
        print(f"{'Total ALNS iterations':24s}: {self.total_iterations:8d}")
        print(f"{'Average iteration time':24s}: {self.average_iteration_time * 1000.0:8.3f}ms")
        print("==================================")

class NeighborhoodSize(str, Enum):
    """Controls how large a destroy operation's neighborhood should be.

    ``ADAPTIVE`` delegates the actual fraction to a
    :class:`NeighborhoodStrategy`, which reacts to stagnation, search
    progress, phase, operator effectiveness and remaining budget.
    """

    SMALL = "small"
    MEDIUM = "medium"
    LARGE = "large"
    ADAPTIVE = "adaptive"

    def base_fraction(self) -> float:
        """Return the nominal destroy fraction associated with this size.

        ``ADAPTIVE`` has no fixed fraction; callers should consult a
        :class:`NeighborhoodStrategy` instead. The medium fraction is
        returned here only as a conservative fallback.
        """
        return {
            NeighborhoodSize.SMALL: 0.1,
            NeighborhoodSize.MEDIUM: 0.25,
            NeighborhoodSize.LARGE: 0.50,
            NeighborhoodSize.ADAPTIVE: 0.30,
        }[self]


# --------------------------------------------------------------------------
# Search phases
# --------------------------------------------------------------------------


class SearchPhase(str, Enum):
    """Explicit search phases the solver may operate in."""

    INTENSIFICATION = "intensification"
    DIVERSIFICATION = "diversification"
    RECOVERY = "recovery"


# --------------------------------------------------------------------------
# Acceptance criteria
# --------------------------------------------------------------------------


class SimulatedAnnealingAcceptance:
    """Simulated-annealing acceptance: the new default in place of
    ``HillClimbing`` (Change 3).

    ``HillClimbing`` only ever walks to a candidate that is no worse than
    the current solution -- purely greedy, so once the search reaches a
    local optimum it can never step sideways or downhill to escape it.
    This criterion:

      * always accepts an improving candidate (lower objective) -- exactly
        like hill climbing, no regression there;
      * sometimes accepts a worse candidate, with probability
        ``exp(-delta / temperature)`` (``delta`` = candidate_obj -
        current_obj > 0), so the walk can still escape local optima;
      * cools ``temperature`` geometrically over the course of the run,
        from ``initial_temperature_ratio`` down to
        ``final_temperature_ratio`` (both expressed as a *fraction of the
        current objective*, so the schedule is scale-free across problem
        instances rather than tuned to one instance's absolute objective
        magnitude) -- worse moves are accepted fairly often early on and
        almost never by the end, matching the usual explore-then-exploit
        SA shape.

    Implemented locally here (not in ``acceptance.py``, which this task
    leaves untouched) purely as a drop-in default; both the historical
    four-argument ``accept(...)`` signature and the progress-aware
    ``accept_with_context(...)`` signature that
    ``ALNSSolver.apply_acceptance`` already knows how to call are
    supported.
    """

    def __init__(
        self,
        initial_temperature_ratio: float = 0.02,
        final_temperature_ratio: float = 0.0002,
        rng: Optional[random.Random] = None,
    ) -> None:
        self._t0_ratio = initial_temperature_ratio
        self._tf_ratio = final_temperature_ratio
        self._rng = rng or random

    def _temperature(self, progress: float, scale: float) -> float:
        progress = min(1.0, max(0.0, progress))
        ratio = self._t0_ratio * (self._tf_ratio / self._t0_ratio) ** progress
        return max(scale * ratio, 1e-12)

    def _decide(self, current_obj: float, candidate_obj: float, progress: float) -> bool:
        delta = candidate_obj - current_obj
        if delta <= 0:
            return True
        scale = max(abs(current_obj), 1.0)
        temperature = self._temperature(progress, scale)
        return self._rng.random() < math.exp(-delta / temperature)

    def accept(self, current: Any, candidate: Any, best: Any, iteration: int) -> bool:
        """Legacy path with no progress signal -- see ``accept_with_context``,
        which ``apply_acceptance`` prefers whenever available (the default,
        since ``ALNSConfiguration.acceptance_uses_progress`` defaults to
        ``True``). Assumes a mid-run (progress=0.5) temperature here as a
        conservative middle ground when only this path is reachable."""
        return self._decide(current.objective(), candidate.objective(), progress=0.5)

    def accept_with_context(
        self,
        current: Any,
        candidate: Any,
        best: Any,
        iteration: int,
        *,
        progress: float = 0.0,
        phase: Any = None,
        stagnation: int = 0,
        restart_count: int = 0,
        neighborhood_size: Optional[float] = None,
    ) -> bool:
        return self._decide(current.objective(), candidate.objective(), progress=progress)


# --------------------------------------------------------------------------
# Operator performance tracking (Change 4)
# --------------------------------------------------------------------------


@dataclass
class OperatorPerformance:
    """Per-operator performance record: calls, accepted, improved_incumbent,
    average_improvement (Change 4).

    Kept as an explicit, self-contained structure in the controller itself
    -- distinct from (and additive to) whatever ``AdaptiveWeightManager``
    already tracks internally -- so these four specific statistics are
    directly inspectable and drive :class:`PerformanceBiasedSelection`
    (Change 6) without depending on that module's internals.
    """

    calls: int = 0
    accepted: int = 0
    improved_incumbent: int = 0
    total_improvement: float = 0.0

    @property
    def average_improvement(self) -> float:
        return self.total_improvement / self.calls if self.calls else 0.0

    @property
    def success_rate(self) -> float:
        return self.accepted / self.calls if self.calls else 0.0

    @property
    def improvement_rate(self) -> float:
        return self.improved_incumbent / self.calls if self.calls else 0.0

    def record(self, accepted: bool, improved_incumbent: bool, improvement: float) -> None:
        self.calls += 1
        if accepted:
            self.accepted += 1
        if improved_incumbent:
            self.improved_incumbent += 1
        self.total_improvement += improvement


# --------------------------------------------------------------------------
# Operator failure handling
# --------------------------------------------------------------------------


class OperatorFailureAction(str, Enum):
    """Configurable responses to an operator raising an exception."""

    RETRY = "retry"
    RETRY_SAME = "retry_same"
    SKIP_OPERATOR = "skip_operator"
    SELECT_DIFFERENT_DESTROY = "select_different_destroy"
    SELECT_DIFFERENT_REPAIR = "select_different_repair"
    FALLBACK_REPAIR = "fallback_repair"
    FALLBACK_DESTROY = "fallback_destroy"
    ROLLBACK_ITERATION = "rollback_iteration"
    TERMINATE = "terminate"


class OperatorExecutionError(RuntimeError):
    """Raised when an operator fails and the configured policy is TERMINATE."""


@dataclass
class OperatorOutcome:
    """Result of executing a single destroy or repair operator."""

    name: str
    runtime: float
    succeeded: bool
    feasible: bool
    improved: bool
    result: Any
    rollback: bool = False


class OperatorExecutor:
    """Executes destroy/repair operators with timing and failure recovery.

    Failure recovery avoids repeatedly retrying an operator that keeps
    failing: each operator accrues a short-lived failure count and is
    temporarily excluded from ``alternatives`` once it exceeds
    ``operator_failure_blacklist_duration`` consecutive failures within a
    single invocation.
    """

    def __init__(self, config: "ALNSConfiguration", logger: logging.Logger):
        self._config = config
        self._logger = logger
        self._recent_failures: Dict[str, int] = {}
    
    def execute_destroy(
        self, operator: Any, solution: Any, fraction: float, alternatives: Sequence[Any] = ()
    ) -> OperatorOutcome:
        return self._execute(
            stage="destroy",
            operator=operator,
            call_args=(solution, fraction),
            alternatives=alternatives,
            fallback_result=(solution, []),
            select_different_action=OperatorFailureAction.SELECT_DIFFERENT_DESTROY,
            fallback_action=OperatorFailureAction.FALLBACK_DESTROY,
        )

    def execute_repair(
        self, operator: Any, partial: Any, removed: Any, alternatives: Sequence[Any] = ()
    ) -> OperatorOutcome:
        return self._execute(
            stage="repair",
            operator=operator,
            call_args=(partial, removed),
            alternatives=alternatives,
            fallback_result=partial,
            select_different_action=OperatorFailureAction.SELECT_DIFFERENT_REPAIR,
            fallback_action=OperatorFailureAction.FALLBACK_REPAIR,
        )

    def _invoke(self, stage: str, operator: Any, call_args: Tuple[Any, ...]) -> Any:
        """Call the operator directly for ``stage`` -- no per-iteration closure."""
        if stage == "destroy":
            solution, fraction = call_args
            return self._call_destroy(operator, solution, fraction)
        partial, removed = call_args
        return operator.repair(partial, removed)

    def _execute(
        self,
        stage: str,
        operator: Any,
        call_args: Tuple[Any, ...],
        alternatives: Sequence[Any],
        fallback_result: Any,
        select_different_action: OperatorFailureAction,
        fallback_action: OperatorFailureAction,
    ) -> OperatorOutcome:
        start = time.monotonic()
        action = self._config.operator_failure_action
        current_operator = operator
        max_attempts = self._config.operator_failure_max_retries + 1

        for attempt in range(max_attempts):
            name = _operator_name(current_operator)
            try:
                raw_result = self._invoke(stage, current_operator, call_args)
                self._recent_failures.pop(name, None)
                if stage == "destroy":
                    partial, removed = raw_result
                    return OperatorOutcome(
                        name=name,
                        runtime=time.monotonic() - start,
                        succeeded=True,
                        feasible=True,
                        improved=False,
                        result=(partial, removed),
                    )
                feasible = bool(getattr(raw_result, "feasible", True))
                return OperatorOutcome(
                    name=name,
                    runtime=time.monotonic() - start,
                    succeeded=True,
                    feasible=feasible,
                    improved=False,
                    result=raw_result,
                )
            except Exception as exc:  # noqa: BLE001 - operator failures are data, not bugs
                self._recent_failures[name] = self._recent_failures.get(name, 0) + 1
                self._logger.warning(
                    "%s operator %s failed on attempt %d/%d: %s",
                    stage,
                    name,
                    attempt + 1,
                    max_attempts,
                    exc,
                )
                if action == OperatorFailureAction.TERMINATE:
                    raise OperatorExecutionError(f"{stage} operator failed: {exc}") from exc

                if action in (OperatorFailureAction.RETRY, OperatorFailureAction.RETRY_SAME):
                    if (
                        self._recent_failures[name]
                        <= self._config.operator_failure_blacklist_duration
                        and attempt < max_attempts - 1
                    ):
                        continue
                    break

                if action in (select_different_action,) and alternatives:
                    remaining = [op for op in alternatives if _operator_name(op) != name]
                    if remaining:
                        current_operator = random.choice(remaining)
                        continue
                    break

                if action == fallback_action and alternatives:
                    current_operator = alternatives[0]
                    continue

                if action == OperatorFailureAction.ROLLBACK_ITERATION:
                    return OperatorOutcome(
                        name=name,
                        runtime=time.monotonic() - start,
                        succeeded=False,
                        feasible=False,
                        improved=False,
                        result=fallback_result,
                        rollback=True,
                    )

                break  # SKIP_OPERATOR or unrecognised: give up quietly

        return OperatorOutcome(
            name=_operator_name(current_operator),
            runtime=time.monotonic() - start,
            succeeded=False,
            feasible=False,
            improved=False,
            result=fallback_result,
        )

    @staticmethod
    def _call_destroy(operator: Any, solution: Any, fraction: float) -> Tuple[Any, Any]:
        if hasattr(operator, "destroy_fraction"):
            operator.destroy_fraction = fraction
        return operator.destroy(solution)


def _operator_name(operator: Any) -> str:
    return getattr(operator, "name", type(operator).__name__)


# --------------------------------------------------------------------------
# Operator selection policies
# --------------------------------------------------------------------------


class OperatorSelectionPolicy(ABC):
    """Extension point choosing an operator from a candidate list.

    The default policy simply delegates to the injected
    ``OperatorSelector``, exactly reproducing historical behaviour.
    Alternative policies score candidates using the
    :class:`AdaptiveWeightManager` without requiring any change to
    ``OperatorSelector`` itself.
    """

    @abstractmethod
    def select(
        self,
        operators: Sequence[Any],
        selector: OperatorSelector,
        weights: AdaptiveWeightManager,
        is_destroy: bool,
        config: "ALNSConfiguration",
    ) -> Any:
        """Return the chosen operator instance."""


class DelegateToSelector(OperatorSelectionPolicy):
    def select(self, operators, selector, weights, is_destroy, config):
        return selector.select(operators)


class RouletteSelection(OperatorSelectionPolicy):
    """Selects proportionally to each operator's non-negative smoothed score."""

    def select(self, operators, selector, weights, is_destroy, config):
        scores = [
            max(1e-6, weights.scores.get(_operator_name(o)).ema_reward + 1.0)
            if _operator_name(o) in weights.scores
            else 1.0
            for o in operators
        ]
        total = sum(scores)
        pick = random.uniform(0, total)
        cumulative = 0.0
        for operator, score in zip(operators, scores):
            cumulative += score
            if pick <= cumulative:
                return operator
        return operators[-1]


class ProbabilityMatchingSelection(OperatorSelectionPolicy):
    """Selection probability tracks each operator's relative success rate."""

    def select(self, operators, selector, weights, is_destroy, config):
        floor = config.minimum_exploration_probability
        scores = []
        for operator in operators:
            rec = weights.scores.get(_operator_name(operator))
            scores.append(floor + (rec.success_rate if rec else 0.0))
        total = sum(scores)
        pick = random.uniform(0, total)
        cumulative = 0.0
        for operator, score in zip(operators, scores):
            cumulative += score
            if pick <= cumulative:
                return operator
        return operators[-1]


class AdaptivePursuitSelection(OperatorSelectionPolicy):
    """Pursues the current best-scoring operator with a learning rate.

    Maintains its own probability vector (keyed by operator name) that is
    nudged toward the greedy choice each call, per the adaptive pursuit
    method, while keeping a configurable exploration floor.
    """

    def __init__(self) -> None:
        self._probabilities: Dict[str, float] = {}

    def select(self, operators, selector, weights, is_destroy, config):
        names = [_operator_name(o) for o in operators]
        n = len(names)
        floor = config.minimum_exploration_probability
        for name in names:
            self._probabilities.setdefault(name, 1.0 / n)

        best_name = max(
            names,
            key=lambda nm: weights.scores[nm].ema_reward if nm in weights.scores else 0.0,
        )
        rate = config.adaptive_pursuit_learning_rate
        for name in names:
            target = (1.0 - floor * (n - 1)) if name == best_name else floor
            self._probabilities[name] += rate * (target - self._probabilities[name])

        total = sum(self._probabilities[name] for name in names)
        pick = random.uniform(0, total)
        cumulative = 0.0
        for operator, name in zip(operators, names):
            cumulative += self._probabilities[name]
            if pick <= cumulative:
                return operator
        return operators[-1]


class EpsilonGreedySelection(OperatorSelectionPolicy):
    """Exploits the best-scoring operator except with probability epsilon."""

    def select(self, operators, selector, weights, is_destroy, config):
        if random.random() < config.epsilon_greedy_epsilon:
            return random.choice(operators)
        return max(
            operators,
            key=lambda o: weights.scores[_operator_name(o)].ema_reward
            if _operator_name(o) in weights.scores
            else 0.0,
        )


class UCBSelection(OperatorSelectionPolicy):
    """Upper-confidence-bound selection over smoothed operator rewards."""

    def select(self, operators, selector, weights, is_destroy, config):
        total_calls = sum(rec.attempts for rec in weights.scores.values()) or 1

        def ucb(operator: Any) -> float:
            name = _operator_name(operator)
            rec = weights.scores.get(name)
            if rec is None:
                return 0.0
            mean = rec.ema_reward
            bonus = config.ucb_exploration_constant * math.sqrt(
                math.log(total_calls + 1) / (rec.attempts + 1)
            )
            return mean + bonus

        return max(operators, key=ucb)


class PerformanceBiasedSelection(OperatorSelectionPolicy):
    """Bias operator choice using this run's own :class:`OperatorPerformance`
    stats -- calls / accepted / improved_incumbent / average_improvement
    (Change 4 & Change 6): "prefer destroy operators that recently produced
    improvements; reduce selection probability for operators that
    repeatedly fail."

    Roulette selection over a per-operator score that combines success rate
    (fraction of calls accepted), improvement rate (fraction that improved
    the incumbent), and a log-damped average improvement magnitude, plus
    ``config.minimum_exploration_probability`` as a floor so a repeatedly
    failing operator's odds shrink toward that floor but never hit exactly
    zero -- it can still recover if the neighborhood changes, rather than
    being permanently locked out. An operator with no calls yet gets a
    neutral baseline score of 1.0 so it is tried at least a few times
    before performance data can bias it at all.

    Takes a live reference to the solver's ``performance`` dict (mutated
    every iteration by ``ALNSSolver._record_operator_performance``) rather
    than reading it through the ``weights``/``selector`` parameters that
    ``OperatorSelectionPolicy.select`` receives, since neither of those
    carries this controller-local structure.
    """

    def __init__(self, performance: Dict[str, "OperatorPerformance"]) -> None:
        self._performance = performance

    def select(self, operators, selector, weights, is_destroy, config):
        floor = config.minimum_exploration_probability
        scores = []
        for operator in operators:
            perf = self._performance.get(_operator_name(operator))
            if perf is None or perf.calls == 0:
                scores.append(1.0)
                continue
            score = (
                floor
                + perf.success_rate
                + perf.improvement_rate
                + math.log1p(max(0.0, perf.average_improvement))
            )
            scores.append(max(floor, score))
        total = sum(scores)
        pick = random.uniform(0, total)
        cumulative = 0.0
        for operator, score in zip(operators, scores):
            cumulative += score
            if pick <= cumulative:
                return operator
        return operators[-1]


_SELECTION_POLICIES: Dict[str, Callable[[], OperatorSelectionPolicy]] = {
    "delegate": DelegateToSelector,
    "roulette": RouletteSelection,
    "probability_matching": ProbabilityMatchingSelection,
    "adaptive_pursuit": AdaptivePursuitSelection,
    "epsilon_greedy": EpsilonGreedySelection,
    "ucb": UCBSelection,
}


def build_selection_policy(config: "ALNSConfiguration") -> OperatorSelectionPolicy:
    factory = _SELECTION_POLICIES.get(config.operator_selection_policy)
    return factory() if factory else DelegateToSelector()


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class ALNSConfiguration:
    """Tunable parameters controlling every collaborator in the search.

    All fields have defaults, so ``ALNSConfiguration()`` reproduces the
    historical default behaviour.  Fields related to adaptive learning,
    reward normalisation, etc. are forwarded to
    :class:`AdaptiveLearningConfig` when constructing the
    :class:`AdaptiveWeightManager`; they remain here for backward
    compatibility.
    """

    # -- original fields (unchanged names/defaults) --
    maximum_iterations: int = 1000
    maximum_runtime: Optional[float] = None
    # Prolonged-stagnation restart trigger (Change 5): once
    # state.stagnation_counter reaches this many consecutive
    # non-improving iterations, execute_iteration() forces a restart
    # regardless of what the injected RestartScheduler's own trigger
    # says -- see the `prolonged` check there. Previously declared but
    # unused; repurposed here rather than adding a new field. Distinct
    # from `maximum_stagnation` (a *stopping* criterion, which per
    # Change 7 stays out of the default stopping composition -- this
    # field only ever triggers a restart, never termination.
    maximum_non_improving: Optional[int] = 150
    target_objective: Optional[float] = None
    destroy_fraction: float = 0.15
    operator_update_interval: int = 50
    restart_interval: int = 250
    adaptive_learning_rate: float = 0.2

    # -- stopping criteria --
    maximum_stagnation: Optional[int] = None
    maximum_restarts: Optional[int] = None
    convergence_window: Optional[int] = None
    convergence_tolerance: float = 1e-9
    no_improvement_window: Optional[int] = None
    stopping_composition: str = "or"

    # -- neighborhood adaptation --
    neighborhood_size: NeighborhoodSize = NeighborhoodSize.ADAPTIVE
    min_destroy_fraction: float = 0.05
    max_destroy_fraction: float = 0.40
    neighborhood_growth_rate: float = 0.02
    neighborhood_smoothing_factor: float = 0.5

    # -- restart policy --
    restart_strategy: str = "weighted_elite"
    restart_perturbation_strength: float = 0.10
    restart_scheduler: str = "fixed_interval"
    restart_plateau_window: int = 50
    restart_low_acceptance_threshold: float = 0.03
    restart_effectiveness_window: int = 5
    restart_strategy_adaptive_selection: bool = False

    # -- search phase thresholds --
    intensification_stagnation_limit: int = 30
    diversification_stagnation_limit: int = 80
    recovery_acceptance_floor: float = 0.02
    phase_acceptance_window: int = 30
    phase_improvement_window: int = 30
    phase_entropy_threshold: float = 0.4
    phase_variance_threshold: float = 1e-6
    # Phase transitions are inherently coarse-grained (stagnation-driven),
    # so the windowed acceptance/entropy/variance recompute in
    # FiniteStatePhaseController does not need to run every iteration.
    # Checking every N iterations preserves phase-switching behaviour
    # (transitions still fire within N iterations of becoming true)
    # while cutting this cost by ~N x.
    phase_check_interval: int = 10

    # -- adaptive learning (forwarded to AdaptiveLearningConfig) --
    reaction_factor: float = 0.6
    reward_normalization: bool = True
    reward_normalization_window: int = 200
    minimum_exploration_probability: float = 0.02
    delayed_reward_horizon: int = 1
    reward_weights: Dict[RewardComponent, float] = field(
        default_factory=lambda: dict(DEFAULT_REWARD_WEIGHTS)
    )
    adaptive_update_strategy: str = "fixed_interval"
    credit_assignment_smoothing: float = 0.3

    # -- operator selection --
    # "performance_biased" (Change 6): see PerformanceBiasedSelection --
    # constructed specially in ALNSSolver.__init__ (it needs a live
    # reference to self.operator_performance, which build_selection_policy()
    # has no way to supply) rather than via the _SELECTION_POLICIES factory
    # table used for the other, no-argument policies below.
    operator_selection_policy: str = "performance_biased"
    epsilon_greedy_epsilon: float = 0.1
    ucb_exploration_constant: float = 1.4
    adaptive_pursuit_learning_rate: float = 0.1

    # -- acceptance behaviour --
    acceptance_uses_progress: bool = True

    # -- diversification --
    diversification_enabled: bool = True

    # -- elite interaction --
    elite_insertion_policy: str = "interval"
    # Interval-policy insertion attempts (with their pool.is_duplicate()
    # scan, when elite_diversity_aware is set) are wasted on the many
    # iterations that don't produce a materially different candidate.
    # `update_best()` gates elite insertion on genuine new-best
    # discoveries at its call site regardless of this interval (it passes
    # force=True to ElitePoolPolicy.maybe_insert, which bypasses
    # should_insert()'s timing/threshold gate but still runs duplicate
    # detection), so raising this value only reduces redundant
    # *interval-triggered* attempts, never new-best-triggered ones -- a
    # genuine improvement is never dropped just because it fell between
    # interval checkpoints.
    elite_insertion_interval: int = 25
    elite_duplicate_tolerance: float = 1e-9
    elite_diversity_aware: bool = True
    elite_improvement_threshold: float = 1e-6
    elite_diversity_threshold: float = 0.01

    # -- logging --
    log_interval: int = 50
    LOG_LEVEL: int = logging.INFO
    structured_logging: bool = True

    # -- history --
    history_max_length: int = 500
    history_trim_interval: int = 25

    # -- operator failure handling --
    operator_failure_action: OperatorFailureAction = OperatorFailureAction.SKIP_OPERATOR
    operator_failure_max_retries: int = 2
    operator_failure_blacklist_duration: int = 3

    def to_adaptive_config(self) -> AdaptiveLearningConfig:
        """Build an :class:`AdaptiveLearningConfig` from this solver configuration."""
        return AdaptiveLearningConfig(
            learning_rate=self.adaptive_learning_rate,
            reward_weights=self.reward_weights,
            normalization_method="min_max" if self.reward_normalization else "none",
            normalization_window=self.reward_normalization_window,
            reaction_factor=self.reaction_factor,
            minimum_exploration_probability=self.minimum_exploration_probability,
            ema_reward_alpha=self.credit_assignment_smoothing,
            update_schedule_method=self.adaptive_update_strategy,
            update_interval=self.operator_update_interval,
        )


# --------------------------------------------------------------------------
# Search state (runtime state only, no duplication of Solution internals)
# --------------------------------------------------------------------------


@dataclass
class SearchState:
    """Incrementally maintained state of a running (or resumed) search.

    Contains only runtime search metadata: solutions (as objects),
    iteration counters, restart information, statistics, and operator
    history.  It does **not** duplicate any information already stored
    inside ``Solution`` objects (e.g. objective values are cached here
    for performance but are always derivable from the solution itself).

    Three solution references are maintained independently and must not
    be conflated:

    * ``current_solution`` -- the solution the search is currently
      walking from (may be worse than the incumbent; acceptance
      criteria such as hill climbing with progress-aware relaxation can
      move here even on non-improving iterations).
    * ``incumbent_solution`` -- mirrors ``current_solution`` whenever a
      candidate is accepted; it is the "working" incumbent used to seed
      the next destroy step, not necessarily the best-ever solution.
    * ``best_solution`` -- the true global-best (incumbent-of-record)
      solution ever discovered, feasible and improving, regardless of
      whether it was accepted as the new current solution. This is the
      only field ``run()``/``solve()`` return, and it is written to
      exclusively by :meth:`ALNSSolver.update_best`, gated strictly by
      objective improvement -- it is never overwritten by a worse
      solution and is never touched by rejection or by restarts.
    """

    current_solution: Any
    best_solution: Any
    incumbent_solution: Any
    iteration: int = 0
    started: float = field(default_factory=time.monotonic)
    operator_history: list = field(default_factory=list)
    temperature: Optional[float] = None
    adaptive_scores: dict = field(default_factory=dict)

    # -- expanded, incrementally maintained state --
    elapsed_time: float = 0.0
    restart_count: int = 0
    stagnation_counter: int = 0
    accepted_moves: int = 0
    rejected_moves: int = 0
    improving_moves: int = 0
    worsening_moves: int = 0
    objective_history: list = field(default_factory=list)
    restart_history: list = field(default_factory=list)
    adaptive_statistics: dict = field(default_factory=dict)
    neighborhood_size: float = 0.15
    neighborhood_history: list = field(default_factory=list)
    phase: SearchPhase = SearchPhase.INTENSIFICATION
    phase_history: list = field(default_factory=list)
    phase_entered_at: int = 0
    acceptance_history: list = field(default_factory=list)
    weight_history: list = field(default_factory=list)

    # -- cached objective values (avoid repeated solution.objective()) --
    cached_current_objective: Optional[float] = None
    cached_best_objective: Optional[float] = None
    cached_candidate_objective: Optional[float] = None
    cached_incumbent_objective: Optional[float] = None

    def record_move(self, accepted: bool, improved: bool, worsened: bool) -> None:
        """Update move counters for a single iteration outcome."""
        if accepted:
            self.accepted_moves += 1
        else:
            self.rejected_moves += 1
        if improved:
            self.improving_moves += 1
        elif worsened:
            self.worsening_moves += 1

    def acceptance_ratio(self) -> float:
        """Fraction of evaluated candidates accepted so far."""
        total = self.accepted_moves + self.rejected_moves
        return self.accepted_moves / total if total else 0.0

    def improvement_ratio(self) -> float:
        """Fraction of evaluated candidates that improved the incumbent."""
        total = self.accepted_moves + self.rejected_moves
        return self.improving_moves / total if total else 0.0

    def recent_acceptance_ratio(self, window: int) -> float:
        """Acceptance ratio over the trailing ``window`` decisions."""
        if not self.acceptance_history:
            return 0.0
        recent = self.acceptance_history[-window:]
        return sum(1 for a in recent if a) / len(recent)

    def objective_variance(self, window: int) -> float:
        """Population variance of the objective over the trailing window."""
        if len(self.objective_history) < 2:
            return 0.0
        recent = self.objective_history[-window:]
        mean = sum(recent) / len(recent)
        return sum((v - mean) ** 2 for v in recent) / len(recent)

    def search_progress(self, maximum_iterations: int) -> float:
        """Fraction of the iteration budget consumed, clamped to [0, 1]."""
        if maximum_iterations <= 0:
            return 0.0
        return min(1.0, self.iteration / maximum_iterations)

    def trim_history(self, max_length: int) -> None:
        """Cap all history buffers to ``max_length`` entries (drop oldest)."""
        if max_length <= 0:
            return
        for attr in (
            "operator_history",
            "objective_history",
            "restart_history",
            "neighborhood_history",
            "phase_history",
            "acceptance_history",
            "weight_history",
        ):
            history = getattr(self, attr)
            if len(history) > max_length:
                del history[: len(history) - max_length]


# --------------------------------------------------------------------------
# Stopping criteria
# --------------------------------------------------------------------------


class StoppingCriterion(ABC):
    """Extension point for a single stopping condition."""

    @abstractmethod
    def should_stop(self, state: SearchState, config: ALNSConfiguration) -> bool:
        """Return ``True`` when this criterion alone requires stopping."""


class MaxIterationsCriterion(StoppingCriterion):
    def should_stop(self, state, config):
        return state.iteration >= config.maximum_iterations


class MaxRuntimeCriterion(StoppingCriterion):
    def should_stop(self, state, config):
        if config.maximum_runtime is None:
            return False
        return (time.monotonic() - state.started) >= config.maximum_runtime


class TargetObjectiveCriterion(StoppingCriterion):
    def should_stop(self, state, config):
        if config.target_objective is None:
            return False
        return state.cached_best_objective is not None and (
            state.cached_best_objective <= config.target_objective
        )


class MaxStagnationCriterion(StoppingCriterion):
    def should_stop(self, state, config):
        if config.maximum_stagnation is None:
            return False
        return state.stagnation_counter >= config.maximum_stagnation


class MaxRestartsCriterion(StoppingCriterion):
    def should_stop(self, state, config):
        if config.maximum_restarts is None:
            return False
        return state.restart_count >= config.maximum_restarts


class ConvergenceCriterion(StoppingCriterion):
    """Stops when the objective has stopped moving over a trailing window."""

    def should_stop(self, state, config):
        window = config.convergence_window
        if not window or len(state.objective_history) < window:
            return False
        recent = state.objective_history[-window:]
        return (max(recent) - min(recent)) <= config.convergence_tolerance


class NoImprovementWindowCriterion(StoppingCriterion):
    """Stops when no new global best has been found within a window."""

    def should_stop(self, state, config):
        window = config.no_improvement_window
        if not window:
            return False
        return state.stagnation_counter >= window


class AdaptiveTerminationCriterion(StoppingCriterion):
    """Stops when acceptance has collapsed and the objective has plateaued."""

    def should_stop(self, state, config):
        if len(state.acceptance_history) < config.phase_acceptance_window:
            return False
        low_acceptance = state.recent_acceptance_ratio(config.phase_acceptance_window) <= (
            config.restart_low_acceptance_threshold
        )
        plateaued = state.objective_variance(config.phase_improvement_window) <= (
            config.phase_variance_threshold
        )
        return low_acceptance and plateaued


class UserDefinedStoppingCriterion(StoppingCriterion):
    """Wraps an arbitrary ``callable(state, config) -> bool`` predicate."""

    def __init__(self, predicate: Callable[[SearchState, ALNSConfiguration], bool]):
        self._predicate = predicate

    def should_stop(self, state, config):
        return bool(self._predicate(state, config))


class CompositeStoppingCriterion(StoppingCriterion):
    """Combines several criteria using configurable AND/OR composition."""

    def __init__(self, criteria: Sequence[StoppingCriterion], mode: str = "or"):
        self._criteria = list(criteria)
        self._mode = mode

    def should_stop(self, state, config):
        mode = getattr(config, "stopping_composition", self._mode) or self._mode
        results = (c.should_stop(state, config) for c in self._criteria)
        return any(results) if mode == "or" else all(results)

    @classmethod
    def default(cls) -> "CompositeStoppingCriterion":
        """Change 7: terminate only when time expires or the iteration
        limit is reached -- never for temporary stagnation.

        The previous default OR-composed eight criteria together,
        including ``MaxStagnationCriterion``, ``NoImprovementWindowCriterion``
        and ``AdaptiveTerminationCriterion`` -- the last of which fires
        unconditionally off default config values (low recent acceptance +
        a plateaued objective) with no opt-in needed, so the search could
        stop early on nothing more than a temporary stall even with every
        stagnation-related config field left at its default of ``None``.
        That directly contradicts "do not terminate because of temporary
        stagnation," so this default keeps only the two time/iteration
        criteria the task asks for. ``TargetObjectiveCriterion`` is also
        dropped from the default for the same reason (an early exit that
        isn't "time expires" or "iteration limit reached"); a caller who
        wants it (or any of the stagnation-based criteria) back can still
        pass an explicit ``stopping_criteria=CompositeStoppingCriterion([...])``
        into ``ALNSSolver`` -- this only changes what happens with none
        supplied.
        """
        return cls(
            [
                MaxIterationsCriterion(),
                MaxRuntimeCriterion(),
            ],
            mode="or",
        )


# --------------------------------------------------------------------------
# Neighborhood size control
# --------------------------------------------------------------------------


class NeighborhoodStrategy(ABC):
    """Extension point computing the destroy fraction for the next iteration."""

    @abstractmethod
    def compute(self, state: SearchState, config: ALNSConfiguration) -> float:
        """Return the destroy fraction to use for the next iteration."""


class FixedNeighborhoodStrategy(NeighborhoodStrategy):
    def __init__(self, fraction: float):
        self._fraction = fraction

    def compute(self, state, config):
        return self._fraction


class AdaptiveNeighborhoodStrategy(NeighborhoodStrategy):
    """Smoothly adapts the destroy fraction from multiple search signals.

    Combines search phase, objective improvement trend, restart history,
    destroy/repair operator effectiveness, elapsed runtime and remaining
    iteration budget into a target fraction, then blends toward that
    target with an exponential moving average to avoid abrupt jumps.
    """

    def __init__(self, weights: Optional[AdaptiveWeightManager] = None):
        self._weights = weights

    def _target_fraction(self, state: SearchState, config: ALNSConfiguration) -> float:
        target = config.destroy_fraction

        if state.phase == SearchPhase.DIVERSIFICATION:
            target += config.neighborhood_growth_rate * 2
        elif state.phase == SearchPhase.RECOVERY:
            target += config.neighborhood_growth_rate * 3
        else:
            target -= config.neighborhood_growth_rate * 0.5

        if len(state.objective_history) >= 2:
            trend = state.objective_history[-1] - state.objective_history[-2]
            if trend >= 0:
                target += config.neighborhood_growth_rate * 0.5

        if state.restart_history:
            recent_restarts = sum(
                1 for it, _obj in state.restart_history if state.iteration - it < config.restart_plateau_window
            )
            target += config.neighborhood_growth_rate * min(2, recent_restarts)

        if self._weights is not None:
            destroy_scores = [rec.ema_reward for rec in self._weights.scores.values()]
            repair_scores = [
                rec.ema_reward for rec in self._weights.pair_scores.values()
            ]  # pair scores serve as repair proxy
            mean_effectiveness = (sum(destroy_scores) + sum(repair_scores)) / max(
                1, len(destroy_scores) + len(repair_scores)
            )
            if mean_effectiveness < 0.2:
                target += config.neighborhood_growth_rate

        if config.maximum_runtime:
            time_remaining = max(0.0, 1.0 - state.elapsed_time / config.maximum_runtime)
            target -= config.neighborhood_growth_rate * 0.25 * (1.0 - time_remaining)

        remaining_budget = 1.0 - state.search_progress(config.maximum_iterations)
        target -= config.neighborhood_growth_rate * 0.25 * (1.0 - remaining_budget)

        return min(config.max_destroy_fraction, max(config.min_destroy_fraction, target))

    def compute(self, state: SearchState, config: ALNSConfiguration) -> float:
        current = state.neighborhood_size or config.destroy_fraction
        target = self._target_fraction(state, config)
        alpha = min(1.0, max(0.0, config.neighborhood_smoothing_factor))
        return alpha * target + (1.0 - alpha) * current


def build_neighborhood_strategy(
    config: ALNSConfiguration, weights: Optional[AdaptiveWeightManager] = None
) -> NeighborhoodStrategy:
    """Factory translating :class:`NeighborhoodSize` into a concrete strategy."""
    if config.neighborhood_size == NeighborhoodSize.ADAPTIVE:
        return AdaptiveNeighborhoodStrategy(weights)
    return FixedNeighborhoodStrategy(config.neighborhood_size.base_fraction())


# --------------------------------------------------------------------------
# Search phase control
# --------------------------------------------------------------------------


class SearchPhaseStrategy(ABC):
    """Extension point implementing a search-phase finite-state controller."""

    @abstractmethod
    def next_phase(self, state: SearchState, config: ALNSConfiguration) -> SearchPhase:
        """Return the phase that should be active for the next iteration."""


def _operator_entropy(operator_history: Sequence[Tuple[str, str, bool]], window: int) -> float:
    """Shannon entropy of destroy-operator usage over a trailing window."""
    recent = operator_history[-window:]
    if not recent:
        return 0.0
    counts: Dict[str, int] = {}
    for destroy_name, _repair_name, _accepted in recent:
        counts[destroy_name] = counts.get(destroy_name, 0) + 1
    total = len(recent)
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values())
    max_entropy = math.log2(len(counts)) if len(counts) > 1 else 1.0
    return entropy / max_entropy if max_entropy else 0.0


class FiniteStatePhaseController(SearchPhaseStrategy):
    """A finite-state machine transitioning between the three search phases.

    Transition rules combine trailing acceptance history, improvement
    history, restart effectiveness, destroy-operator usage entropy and
    objective variance, rather than a single stagnation threshold.
    """

    def __init__(self, restart_manager: Optional[RestartManager] = None):
        self._restart_manager = restart_manager

    def _restart_effectiveness(self) -> float:
        if not self._restart_manager or not self._restart_manager.effectiveness:
            return 1.0
        rates = [r.success_rate for r in self._restart_manager.effectiveness.values()]
        return sum(rates) / len(rates) if rates else 1.0

    def next_phase(self, state: SearchState, config: ALNSConfiguration) -> SearchPhase:
        acceptance = state.recent_acceptance_ratio(config.phase_acceptance_window)
        improvement = state.improvement_ratio()
        entropy = _operator_entropy(state.operator_history, config.phase_acceptance_window)
        variance = state.objective_variance(config.phase_improvement_window)
        restart_effectiveness = self._restart_effectiveness()

        stuck = (
            acceptance <= config.recovery_acceptance_floor
            and variance <= config.phase_variance_threshold
            and restart_effectiveness < 0.2
            and state.stagnation_counter >= config.diversification_stagnation_limit
        )
        if stuck:
            return SearchPhase.RECOVERY

        needs_diversity = (
            state.stagnation_counter >= config.intensification_stagnation_limit
            or entropy < config.phase_entropy_threshold
            or acceptance < config.restart_low_acceptance_threshold
        )
        if needs_diversity:
            return SearchPhase.DIVERSIFICATION

        if improvement > 0 or acceptance > config.recovery_acceptance_floor:
            return SearchPhase.INTENSIFICATION

        return state.phase


# --------------------------------------------------------------------------
# Elite pool interaction policy
# --------------------------------------------------------------------------


class ElitePoolPolicy(ABC):
    """Extension point governing when improving solutions enter the elite pool."""

    @abstractmethod
    def should_insert(
        self,
        pool: Any,
        solution: Any,
        objective: float,
        state: SearchState,
        config: ALNSConfiguration,
        triggered_by_restart: bool,
    ) -> bool:
        """Return ``True`` when ``solution`` should be inserted into ``pool``."""

    def maybe_insert(
        self,
        pool: Any,
        solution: Any,
        objective: float,
        state: SearchState,
        config: ALNSConfiguration,
        triggered_by_restart: bool = False,
        force: bool = False,
    ) -> bool:
        """Insert ``solution`` into ``pool`` if this policy approves.

        ``force`` bypasses this policy's own timing/threshold gate
        (``should_insert``) entirely. It exists for call sites -- namely
        :meth:`ALNSSolver.update_best` -- that already know, independent
        of any elite-pool policy, that ``solution`` is a genuine new
        global-best discovery. Without it, a policy such as
        ``IntervalInsertionPolicy`` could silently drop a strictly
        better solution just because it wasn't found on an interval
        boundary, which would let the elite pool (and anything that
        reconstructs "best found" from it, e.g. multi-phase/multi-restart
        driving code) regress below a solution actually seen during the
        search. Duplicate detection still applies even when forced, so a
        solution identical to one already in the pool is not re-inserted.
        """
        if pool is None:
            return False
        if not force and not self.should_insert(
            pool, solution, objective, state, config, triggered_by_restart
        ):
            return False
        if config.elite_diversity_aware and hasattr(pool, "is_duplicate"):
            if pool.is_duplicate(solution, config.elite_duplicate_tolerance):
                return False
        pool.insert(solution)
        return True


class IntervalInsertionPolicy(ElitePoolPolicy):
    """Historical behaviour: insert at most once per ``elite_insertion_interval``."""

    def should_insert(self, pool, solution, objective, state, config, triggered_by_restart):
        return state.iteration % max(1, config.elite_insertion_interval) == 0


class ImprovementThresholdPolicy(ElitePoolPolicy):
    """Only inserts when the improvement clears a minimum absolute threshold."""

    def should_insert(self, pool, solution, objective, state, config, triggered_by_restart):
        previous_best = state.cached_best_objective
        if previous_best is None:
            return True
        return (previous_best - objective) >= config.elite_improvement_threshold


class DiversityThresholdPolicy(ElitePoolPolicy):
    """Only inserts when sufficiently different from existing elites."""

    def should_insert(self, pool, solution, objective, state, config, triggered_by_restart):
        items = _pool_items(pool)
        if not items:
            return True
        closest = min(abs(objective - s.objective()) for s in items)
        return closest >= config.elite_diversity_threshold


class AdaptiveInsertionPolicy(ElitePoolPolicy):
    """Combines improvement and diversity gating, relaxing under stagnation."""

    def __init__(self) -> None:
        self._improvement = ImprovementThresholdPolicy()
        self._diversity = DiversityThresholdPolicy()

    def should_insert(self, pool, solution, objective, state, config, triggered_by_restart):
        if state.stagnation_counter >= config.diversification_stagnation_limit:
            return True
        return self._improvement.should_insert(
            pool, solution, objective, state, config, triggered_by_restart
        ) or self._diversity.should_insert(pool, solution, objective, state, config, triggered_by_restart)


class RestartTriggeredPolicy(ElitePoolPolicy):
    """Only inserts improvements discovered immediately after a restart."""

    def should_insert(self, pool, solution, objective, state, config, triggered_by_restart):
        return triggered_by_restart


class CompositeElitePolicy(ElitePoolPolicy):
    """Inserts when any configured sub-policy approves (OR logic)."""

    def __init__(self, policies: Sequence[ElitePoolPolicy]):
        self._policies = list(policies)

    def should_insert(self, pool, solution, objective, state, config, triggered_by_restart):
        return any(
            p.should_insert(pool, solution, objective, state, config, triggered_by_restart)
            for p in self._policies
        )


def build_elite_policy(config: ALNSConfiguration) -> ElitePoolPolicy:
    """Factory translating ``config.elite_insertion_policy`` into a policy."""
    name = config.elite_insertion_policy
    if name == "interval":
        return IntervalInsertionPolicy()
    if name == "improvement_threshold":
        return ImprovementThresholdPolicy()
    if name == "diversity_threshold":
        return DiversityThresholdPolicy()
    if name == "adaptive":
        return AdaptiveInsertionPolicy()
    if name == "restart_triggered":
        return RestartTriggeredPolicy()
    if name == "composite":
        return CompositeElitePolicy(
            [ImprovementThresholdPolicy(), DiversityThresholdPolicy(), RestartTriggeredPolicy()]
        )
    return IntervalInsertionPolicy()


def _pool_items(pool: Any) -> list:
    if pool is None:
        return []
    if hasattr(pool, "solutions"):
        return list(pool.solutions)
    try:
        return list(pool)
    except TypeError:
        return []


# --------------------------------------------------------------------------
# Search controller / iteration controller extension points
# --------------------------------------------------------------------------


class SearchController(ABC):
    """Extension point for alternative search-loop orchestration strategies."""

    @abstractmethod
    def run(self, solution: Any, elite_pool: Any = None) -> Any:
        """Execute a full search and return the best solution found."""


class IterationController(ABC):
    """Extension point for the per-iteration lifecycle."""

    @abstractmethod
    def execute_iteration(self, elite_pool: Any = None) -> Any:
        """Execute exactly one iteration and return the current solution."""


class AdaptiveController(ABC):
    """Extension point bundling reward scoring, credit assignment and
    adaptive weight update scheduling into a single pluggable unit.

    :class:`ALNSSolver` composes :class:`AdaptiveWeightManager` directly
    by default; this interface exists so a future variant can replace
    the whole adaptation pipeline at once.
    """

    @abstractmethod
    def adapt(
        self,
        destroy_operator: Any,
        repair_operator: Any,
        outcome: "IterationOutcome",
        weights: AdaptiveWeightManager,
        state: SearchState,
        config: ALNSConfiguration,
    ) -> float:
        """Score ``outcome``, assign credit, and update weights if due.

        Returns the computed reward for statistics/logging purposes.
        """


# --------------------------------------------------------------------------
# Solver – orchestration only, no duplicated adaptive / restart logic
# --------------------------------------------------------------------------


class ALNSSolver(SearchController, IterationController):
    """Adaptive Large Neighbourhood Search engine.

    The constructor signature and public methods (``reset``, ``resume``,
    ``step``, ``run``, ``optimize``) are unchanged from prior revisions;
    all new collaborators are accepted as additional keyword arguments
    with defaults that reproduce historical behaviour.
    """

    def __init__(
        self,
        configuration: Optional[ALNSConfiguration] = None,
        destroy_operators: Optional[list] = None,
        repair_operators: Optional[list] = None,
        acceptance: Optional[Any] = None,
        selector: Optional[OperatorSelector] = None,
        logger: Optional[logging.Logger] = None,
        stopping_criteria: Optional[StoppingCriterion] = None,
        restart_manager: Optional[RestartManager] = None,
        neighborhood_strategy: Optional[NeighborhoodStrategy] = None,
        phase_controller: Optional[SearchPhaseStrategy] = None,
        operator_executor: Optional[OperatorExecutor] = None,
        elite_policy: Optional[ElitePoolPolicy] = None,
        selection_policy: Optional[OperatorSelectionPolicy] = None,
        restart_scheduler: Optional[RestartScheduler] = None,
        
    ):
        self.config = configuration or ALNSConfiguration()
        adaptive_config = self.config.to_adaptive_config()
        self.weights = AdaptiveWeightManager(config=adaptive_config)
        self.selector = selector or OperatorSelector(self.weights)
        self.destroy_operators = destroy_operators or [
            RandomRemoval(self.config.destroy_fraction),
            WorstRemoval(self.config.destroy_fraction),
            ShawRemoval(self.config.destroy_fraction),
            CongestionRemoval(self.config.destroy_fraction),
        ]

        self.repair_operators = repair_operators or [
            GreedyRepair(),
            Regret2Repair(),
            Regret3Repair(),
        ]
        self.acceptance = acceptance or SimulatedAnnealingAcceptance()
        self.logger = logger or logging.getLogger(__name__)
        self.logger.setLevel(self.config.LOG_LEVEL)
        self.state: Optional[SearchState] = None
        self.statistics = SearchStatistics()

        # Change 4: explicit per-operator performance tracking (calls,
        # accepted, improved_incumbent, average_improvement), updated by
        # _record_operator_performance() every iteration. Built before
        # selection_policy below since PerformanceBiasedSelection (Change 6,
        # the new default -- see ALNSConfiguration.operator_selection_policy)
        # needs a live reference to it.
        self.operator_performance: Dict[str, OperatorPerformance] = {}

        if selection_policy is not None:
            self.selection_policy = selection_policy
        elif self.config.operator_selection_policy == "performance_biased":
            self.selection_policy = PerformanceBiasedSelection(self.operator_performance)
        else:
            self.selection_policy = build_selection_policy(self.config)
        self.stopping_criteria = stopping_criteria or CompositeStoppingCriterion.default()
        self.restart_manager = restart_manager or RestartManager(
            strategy=build_restart_strategy(self.config.restart_strategy)
        )
        self.restart_scheduler = restart_scheduler or build_restart_scheduler(self.config)
        self.neighborhood_strategy = neighborhood_strategy or build_neighborhood_strategy(
            self.config, self.weights
        )
        self.phase_controller = phase_controller or FiniteStatePhaseController(self.restart_manager)
        self.operator_executor = operator_executor or OperatorExecutor(self.config, self.logger)
        self.elite_policy = elite_policy or build_elite_policy(self.config)
        self.profiler = ALNSProfiler()
    # -- lifecycle -----------------------------------------------------

    def reset(self) -> None:
        """Discard any in-progress search state and statistics."""
        self.state = None
        self.statistics = SearchStatistics()

    def resume(self) -> Optional[SearchState]:
        """Return the current (possibly in-progress) search state."""
        return self.state

    # -- search loop building blocks ------------------------------------

    def initialize_search(self, solution: Any) -> SearchState:
        """Create a fresh :class:`SearchState` seeded from ``solution``.

        Change 1: ``SearchState.started`` (the ALNS timer that
        ``check_stopping_conditions``/``MaxRuntimeCriterion`` measure
        against) is stamped fresh right here, via its
        ``field(default_factory=time.monotonic)`` default -- i.e. at the
        moment ``run()`` actually begins the search, strictly after
        whatever Phase 1 construction produced ``solution`` and after this
        solver's own (comparatively negligible) ``__init__``. Construction
        time never counts against the ALNS time budget.
        """
        start_copy = solution.copy()
        best_copy = solution.copy()
        incumbent_copy = solution.copy()
        state = SearchState(start_copy, best_copy, incumbent_copy)
        objective = solution.objective()
        state.cached_current_objective = objective
        state.cached_best_objective = objective
        state.cached_incumbent_objective = objective
        state.neighborhood_size = self.config.destroy_fraction
        state.objective_history.append(objective)
        state.phase_history.append((0, state.phase))
        self.state = state
        return state

    def check_stopping_conditions(self) -> bool:
        """Return ``True`` when the configured stopping criteria fire."""
        state = self.state
        if state is None:
            return True
        state.elapsed_time = time.monotonic() - state.started
        return self.stopping_criteria.should_stop(state, self.config)

    def execute_destroy(self) -> Tuple[Any, OperatorOutcome, float]:
        """Select and run a destroy operator; returns (operator, outcome, fraction)."""
        state = self.state
        fraction = self.neighborhood_strategy.compute(state, self.config)
        state.neighborhood_size = fraction
        operator = self.selection_policy.select(
            self.destroy_operators, self.selector, self.weights, True, self.config
        )
        outcome = self.operator_executor.execute_destroy(
            operator, state.current_solution, fraction, alternatives=self.destroy_operators
        )
        return operator, outcome, fraction

    def execute_repair(self, destroy_outcome: OperatorOutcome) -> Tuple[Any, OperatorOutcome]:
        """Select and run a repair operator against a destroy outcome."""
        partial, removed = destroy_outcome.result
        operator = self.selection_policy.select(
            self.repair_operators, self.selector, self.weights, False, self.config
        )
        outcome = self.operator_executor.execute_repair(
            operator, partial, removed, alternatives=self.repair_operators
        )
        return operator, outcome

    def evaluate_candidate(self, candidate: Any) -> Tuple[float, float]:
        """Cache and return ``(candidate_objective, improvement_over_current)``.

        ``improvement_over_current`` is positive when the candidate is
        better (lower objective) than the current solution. All other
        cached objectives (current, incumbent, best) are reused rather
        than re-evaluated.
        """
        state = self.state
        candidate_objective = candidate.objective()
        state.cached_candidate_objective = candidate_objective
        improvement = state.cached_current_objective - candidate_objective
        return candidate_objective, improvement

    def apply_acceptance(self, candidate: Any, feasible: bool) -> bool:
        """Decide whether ``candidate`` becomes the new current solution.

        Passes optional search context (progress, phase, stagnation,
        restart count, neighborhood size) to acceptance criteria that
        support it, falling back to the historical four-argument
        signature for legacy criteria.
        """
        state = self.state
        if not feasible:
            return False
        if self.config.acceptance_uses_progress and hasattr(self.acceptance, "accept_with_context"):
            return bool(
                self.acceptance.accept_with_context(
                    state.current_solution,
                    candidate,
                    state.best_solution,
                    state.iteration,
                    progress=state.search_progress(self.config.maximum_iterations),
                    phase=state.phase,
                    stagnation=state.stagnation_counter,
                    restart_count=state.restart_count,
                    neighborhood_size=state.neighborhood_size,
                )
            )
        return bool(
            self.acceptance.accept(
                state.current_solution, candidate, state.best_solution, state.iteration
            )
        )

    def update_best(
        self, candidate: Any, candidate_objective: float, feasible: bool, elite_pool: Any, triggered_by_restart: bool = False
    ) -> bool:
        """Update the global best and (optionally) the elite pool.

        This is the sole writer of ``state.best_solution``: it only ever
        fires when ``candidate_objective`` is strictly better than the
        cached best, so the incumbent-of-record can never regress here,
        and it runs independently of ``apply_acceptance`` -- a candidate
        that was rejected as the new *current* solution can still become
        the new global best, so a genuine improvement is never lost just
        because the acceptance criterion declined to walk to it.

        When a new global best is found, insertion into ``elite_pool`` is
        forced (bypassing the configured ``elite_policy``'s own
        timing/threshold gate) so that a genuine improvement is never
        dropped from the pool merely because it didn't land on an
        interval boundary or other policy-specific trigger.
        """
        state = self.state
        if not feasible or candidate_objective >= state.cached_best_objective:
            return False
        state.best_solution = candidate.copy()
        state.cached_best_objective = candidate_objective
        state.stagnation_counter = 0
        self.restart_manager.observe_improvement(state)
        if elite_pool is not None:
            self.elite_policy.maybe_insert(
                elite_pool,
                state.best_solution,
                candidate_objective,
                state,
                self.config,
                triggered_by_restart,
                force=True,
            )
        return True

    def _record_operator_performance(
        self, name: str, accepted: bool, improved_incumbent: bool, improvement: float
    ) -> None:
        """Update ``self.operator_performance[name]`` with this call's
        outcome (Change 4). Additive to whatever ``AdaptiveWeightManager``
        already records internally via ``_adapt_and_record`` -- this is the
        controller's own, directly-inspectable copy that
        ``PerformanceBiasedSelection`` (Change 6) reads from."""
        perf = self.operator_performance.setdefault(name, OperatorPerformance())
        perf.record(accepted, improved_incumbent, improvement)

    def _build_search_context(self, is_new_global_best: bool, improvement: float, feasible: bool) -> SearchContext:
        """Construct a :class:`SearchContext` from current solver state."""
        state = self.state
        return SearchContext(
            search_phase=state.phase.value,
            restart_count=state.restart_count,
            stagnation=state.stagnation_counter,
            acceptance_ratio=state.acceptance_ratio(),
            improvement_ratio=state.improvement_ratio(),
            elapsed_runtime=state.elapsed_time,
            search_progress=state.search_progress(self.config.maximum_iterations),
            is_new_global_best=is_new_global_best,
            feasible=feasible,
            successful_repair=feasible,
            triggered_by_restart=bool(state.restart_history and state.restart_history[-1][0] == state.iteration),
        )

    def _adapt_and_record(
        self,
        destroy_name: str,
        repair_name: str,
        improvement: float,
        accepted: bool,
        is_new_global_best: bool,
        feasible: bool,
    ) -> float:
        """Record the outcome in the adaptive weight manager and return the last reward."""
        context = self._build_search_context(is_new_global_best, improvement, feasible)
        self.weights.record_pair(destroy_name, repair_name, improvement, accepted, context=context)
        # Recompute operator scores when the configured scheduler is due
        # (e.g. every `operator_update_interval` iterations) -- cheap and
        # keeps `.score`-based selection policies actually adaptive,
        # rather than every call rescanning every operator.
        self.weights.maybe_update(context)
        # The reward used for statistics is the last reward stored for the destroy operator.
        return self.weights.scores[destroy_name].last_reward

    def update_statistics(
        self,
        destroy_operator: Any,
        repair_operator: Any,
        reward: float,
        accepted: bool,
        destroy_outcome: OperatorOutcome,
        repair_outcome: OperatorOutcome,
    ) -> None:
        """Record iteration-level statistics and emit a log line if due."""
        state = self.state
        self.statistics.record(
            state.iteration,
            state.cached_current_objective,
            _operator_name(destroy_operator),
            _operator_name(repair_operator),
            reward,
            accepted,
        )
        pair_key = f"{_operator_name(destroy_operator)}|{_operator_name(repair_operator)}"
        pair_stats = state.adaptive_statistics.setdefault("pair_runtimes", {})
        pair_stats[pair_key] = pair_stats.get(pair_key, 0.0) + destroy_outcome.runtime + repair_outcome.runtime

        if state.iteration % self.config.log_interval == 0:
            if self.config.structured_logging:
                self.logger.info(
                    "alns_iteration",
                    extra={
                        "iteration": state.iteration,
                        "current_objective": state.cached_current_objective,
                        "best_objective": state.cached_best_objective,
                        "operator_pair": pair_key,
                        "neighborhood_size": state.neighborhood_size,
                        "phase": state.phase.value,
                        "restart_count": state.restart_count,
                        "elapsed_time": state.elapsed_time,
                        "acceptance_ratio": state.acceptance_ratio(),
                    },
                )
            else:
                self.logger.info(
                    "iter=%d obj=%.4f best=%.4f pair=%s neighborhood=%.3f phase=%s "
                    "restart=%d elapsed=%.2fs acceptance=%.3f",
                    state.iteration,
                    state.cached_current_objective,
                    state.cached_best_objective,
                    pair_key,
                    state.neighborhood_size,
                    state.phase.value,
                    state.restart_count,
                    state.elapsed_time,
                    state.acceptance_ratio(),
                )

    def perform_restart(self, elite_pool: Any) -> None:
        """Restart the current solution using the configured strategy.

        Only ``current_solution`` / ``incumbent_solution`` are replaced
        here; ``best_solution`` is intentionally left untouched so a
        restart can never regress the incumbent-of-record.
        """
        state = self.state
        t0 = time.perf_counter()

        restart_solution = self.restart_manager.perform_restart(
            elite_pool,
            state,
            self.config,
        )

        self.profiler.restart += time.perf_counter() - t0        
        state.current_solution = restart_solution.copy()
        state.incumbent_solution = restart_solution
        state.cached_current_objective = state.current_solution.objective()
        state.cached_incumbent_objective = state.cached_current_objective
        state.restart_count += 1
        state.stagnation_counter = 0
        state.restart_history.append((state.iteration, state.cached_current_objective))
        self.logger.info(
            "restart #%d at iter=%d new_current_obj=%.4f",
            state.restart_count,
            state.iteration,
            state.cached_current_objective,
        )

    def _update_phase(self) -> None:
        interval = max(1, self.config.phase_check_interval)
        if self.state.iteration % interval != 0:
            return
        new_phase = self.phase_controller.next_phase(self.state, self.config)
        if new_phase != self.state.phase:
            self.state.phase_history.append((self.state.iteration, new_phase))
            self.state.phase_entered_at = self.state.iteration
            self.state.phase = new_phase

    # -- single-iteration and full-run orchestration --------------------

    def execute_iteration(self, elite_pool: Any = None) -> Any:
        """Run exactly one ALNS iteration and return the current solution."""
        state = self.state
        self._update_phase()
        t0 = time.perf_counter()

        destroy_operator, destroy_outcome, _fraction = self.execute_destroy()

        self.profiler.destroy += time.perf_counter() - t0
        state.neighborhood_history.append((state.iteration, state.neighborhood_size))
        if not destroy_outcome.succeeded:
            self._record_operator_performance(_operator_name(destroy_operator), False, False, 0.0)
            state.iteration += 1
            return state.current_solution
        t0 = time.perf_counter()
        repair_operator, repair_outcome = self.execute_repair(destroy_outcome)

        self.profiler.repair += time.perf_counter() - t0
        if not repair_outcome.succeeded or repair_outcome.rollback:
            self._record_operator_performance(_operator_name(destroy_operator), False, False, 0.0)
            self._record_operator_performance(_operator_name(repair_operator), False, False, 0.0)
            state.iteration += 1
            return state.current_solution

        candidate = repair_outcome.result
        feasible = repair_outcome.feasible

        t0 = time.perf_counter()

        candidate_objective, improvement = self.evaluate_candidate(candidate)

        self.profiler.objective_evaluation += (
            time.perf_counter() - t0
        )
        print(f"\nIteration {state.iteration}")
        print(f"Current objective   : {state.cached_current_objective}")
        print(f"Candidate objective : {candidate_objective}")
        print(f"Improvement         : {improvement}")
        print(f"Feasible            : {feasible}")

        t0 = time.perf_counter()
        accepted = self.apply_acceptance(candidate, feasible)
        self.profiler.acceptance += time.perf_counter() - t0

        print(f"Accepted            : {accepted}")
        is_new_incumbent = False
        if accepted:
            state.current_solution = candidate
            state.incumbent_solution = candidate
            state.cached_current_objective = candidate_objective
            state.cached_incumbent_objective = candidate_objective
            is_new_incumbent = True

        just_restarted = bool(state.restart_history) and state.restart_history[-1][0] == state.iteration
        # Runs unconditionally -- a candidate rejected by apply_acceptance
        # (e.g. worse than current, or the acceptance criterion simply
        # declined to walk to it) can still be the new global best; the
        # incumbent-of-record must not depend on whether it was accepted.
        is_new_best = self.update_best(
            candidate, candidate_objective, feasible, elite_pool, triggered_by_restart=just_restarted
        )
        if not is_new_best:
            state.stagnation_counter += 1

        # Change 4: explicit calls/accepted/improved_incumbent/average
        # improvement bookkeeping for both operators in this iteration's
        # pair -- feeds PerformanceBiasedSelection (Change 6).
        self._record_operator_performance(_operator_name(destroy_operator), accepted, is_new_best, improvement)
        self._record_operator_performance(_operator_name(repair_operator), accepted, is_new_best, improvement)

        state.record_move(accepted, improvement > 0, improvement < 0)
        state.objective_history.append(state.cached_current_objective)
        state.operator_history.append(
            (_operator_name(destroy_operator), _operator_name(repair_operator), accepted)
        )
        state.acceptance_history.append(accepted)

        # All reward/adaptation logic delegated to AdaptiveWeightManager
        reward = self._adapt_and_record(
            _operator_name(destroy_operator),
            _operator_name(repair_operator),
            improvement,
            accepted,
            is_new_best,
            feasible,
        )

        self.update_statistics(
            destroy_operator, repair_operator, reward, accepted, destroy_outcome, repair_outcome
        )

        state.iteration += 1
        # Trimming is O(number of history buffers) even when a no-op, so
        # batch it instead of paying that fixed cost every iteration --
        # buffers are allowed to grow up to `history_trim_slack` entries
        # past the cap between trims, then are cut back in one pass.
        if state.iteration % self.config.history_trim_interval == 0:
            state.trim_history(self.config.history_max_length)

        # Restart scheduling delegated to restart module, plus an explicit
        # prolonged-stagnation trigger (Change 5): even when the injected
        # RestartScheduler's own condition (interval/plateau/etc.) hasn't
        # fired, force a restart once stagnation has run longer than
        # `config.maximum_non_improving` consecutive non-improving
        # iterations. perform_restart() keeps the incumbent -- it only ever
        # replaces current_solution/incumbent_solution, never
        # best_solution -- and rebuilds current_solution via
        # RestartManager's configured strategy, i.e. a different destroy
        # neighborhood from whatever produced the stagnation.
        prolonged_stagnation = (
            self.config.maximum_non_improving is not None
            and state.stagnation_counter >= self.config.maximum_non_improving
        )
        if self.restart_scheduler.should_restart(state, self.config) or prolonged_stagnation:
            self.perform_restart(elite_pool)

        return state.current_solution

    def step(self, elite_pool: Any = None) -> Any:
        """Execute a single search iteration (legacy entry point)."""
        if self.state is None:
            raise RuntimeError(
                "step() requires an initialized search; call run() or initialize_search() first"
            )
        return self.execute_iteration(elite_pool)

    def run(self, solution: Any, elite_pool: Any = None, construction_time: float = 0.0) -> Any:
        """Run a full search starting from ``solution`` until stopping.

        ``construction_time`` (Change 1 & 2): the wall-clock time Phase 1
        construction took to produce ``solution``, measured by the caller
        *before* calling ``run()`` -- this method does no construction
        itself, so there is nothing here to time directly. Passing it
        through is purely for the printed profile (``self.profiler.report()``
        at the end of this method): it shows how much of total end-to-end
        time was construction versus ALNS search, without that time ever
        being counted against the ALNS timer itself (``SearchState.started``
        is stamped fresh in ``initialize_search()``, called below -- see
        its docstring). Omit it (the default, 0.0) if construction time
        isn't being tracked by the caller.

        Returns the incumbent (best) solution found -- ``state.best_solution``
        -- which by construction (see :meth:`update_best`) is never worse
        than any feasible candidate discovered during the search.
        """
        self.profiler.constructor_time = construction_time
        self.initialize_search(solution)
        while not self.check_stopping_conditions():
            self.execute_iteration(elite_pool)
        self.profiler.total_iterations = self.state.iteration
        self.profiler.total_search_time = time.monotonic() - self.state.started
        self.profiler.report()
        return self.state.best_solution

    def solve(self, solution: Any, elite_pool: Any = None, construction_time: float = 0.0) -> Any:
        """Alias for :meth:`run`.

        Provided as the canonical entry point whose return value is
        guaranteed to be the incumbent (best) solution found -- never the
        current or candidate solution, and never a solution worse than
        one already discovered during the search.
        """
        return self.run(solution, elite_pool, construction_time=construction_time)

    def optimize(self, solution_or_pool: Any, construction_time: float = 0.0) -> Any:
        """Run the search against a single solution or every solution in a pool.

        When given an object exposing ``.solutions`` (an elite pool), each
        contained solution is optimized in turn using the pool itself as
        the source and destination of restarts and elite insertions; the
        pool is returned. Otherwise a single solution is optimized and
        the best solution found is returned.

        Each per-solution ``run()`` call's own incumbent is captured in
        ``elite_pool`` via the forced insertion in :meth:`update_best`
        (see that method's docstring), so a best found while optimizing
        one pool member is not lost even though this loop does not keep
        that call's return value directly.
        """

        if hasattr(solution_or_pool, "solutions"):
            for candidate_solution in list(solution_or_pool):
                self.run(candidate_solution, solution_or_pool, construction_time=construction_time)
            return solution_or_pool
        return self.run(solution_or_pool, construction_time=construction_time)

    # -- export ----------------------------------------------------------

    def export_statistics(self) -> Dict[str, Any]:
        """Return a plain-data snapshot of solver-side statistics.

        This is additive to (and does not replace) whatever export
        capability ``SearchStatistics`` itself provides; it surfaces the
        richer credit-assignment, restart-effectiveness and phase-history
        data tracked by this module's collaborators.
        """
        state = self.state
        return {
            "adaptive_scores": self.weights.export(),
            "restart_statistics": dict(self.restart_manager.restart_statistics),
            "restart_effectiveness": {
                name: vars(record) for name, record in self.restart_manager.effectiveness.items()
            },
            "phase_history": list(state.phase_history) if state else [],
            "neighborhood_history": list(state.neighborhood_history) if state else [],
            "acceptance_ratio": state.acceptance_ratio() if state else 0.0,
            "improvement_ratio": state.improvement_ratio() if state else 0.0,
        }