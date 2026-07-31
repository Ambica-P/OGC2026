"""Deterministic acceptance criteria for competition-grade ALNS.

This module provides a modular, extensible framework for controlling
which candidate solutions an Adaptive Large Neighbourhood Search (ALNS)
accepts as the new incumbent.  **Acceptance controls search
diversification.  It does not own operator adaptation.**  Operator
learning, reward computation, and adaptive weight updates are entirely
external to this module; they are handled by dedicated adaptive
learning components.

Only *deterministic* acceptance policies are implemented -- no simulated
annealing or other probabilistic acceptance is included.

Public, backward-compatible API
--------------------------------
The following classes preserve their original constructor signatures
and calling conventions so that existing code continues to work
without modification:

* :class:`AcceptanceCriterion` -- abstract base class.
* :class:`HillClimbing` -- accepts only non-worsening candidates.
* :class:`ThresholdAccepting` -- accepts candidates within a threshold.
* :class:`GreatDeluge` -- accepts candidates below a decaying water level.
* :class:`RecordToRecord` -- accepts candidates within a deviation of a
  reference objective (defaulting to the best known solution).

Internally, these classes are now built on top of a reusable
framework of state tracking, statistics collection, tolerant
floating-point comparisons, and pluggable parameter schedules /
decay policies, all of which can be composed for competition-grade
tuning without touching the public API.

Design overview
----------------
* :class:`AcceptanceState` -- lightweight, incrementally maintained
  per-criterion state (iteration counters, running best, etc.).
* :class:`AcceptanceStatistics` -- aggregate acceptance statistics
  with an ``export`` method for logging / diagnostics.
* :class:`Schedule` and its subclasses -- reusable, criterion-agnostic
  parameter schedules (constant, linear, exponential, logarithmic,
  adaptive, piecewise).
* :class:`DecayPolicy` and its subclasses -- reusable water-level
  decay policies for Great Deluge.
* :class:`StatefulAcceptanceCriterion` / :class:`ScheduledAcceptanceCriterion`
  -- base classes implementing the shared bookkeeping so concrete
  criteria only implement their acceptance rule.

All acceptance decisions are O(1) per call: solution objectives are
read at most once per decision and cached locally, and no criterion
performs unbounded-size work per iteration.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from math import log
from typing import Any, Dict, List, Optional

__all__ = [
    "ToleranceConfig",
    "DEFAULT_TOLERANCE",
    "tolerant_le",
    "is_close",
    "AcceptanceState",
    "AcceptanceStatistics",
    "Schedule",
    "ConstantSchedule",
    "LinearSchedule",
    "ExponentialSchedule",
    "LogarithmicSchedule",
    "PiecewiseSchedule",
    "AdaptiveSchedule",
    "DecayPolicy",
    "ConstantDecay",
    "LinearDecay",
    "ExponentialDecay",
    "AdaptiveDecay",
    "ReferenceMode",
    "ResetPolicy",
    "AcceptanceConfig",
    "AcceptanceCriterion",
    "StatefulAcceptanceCriterion",
    "ScheduledAcceptanceCriterion",
    "HillClimbing",
    "ThresholdAccepting",
    "GreatDeluge",
    "RecordToRecord",
]


# ---------------------------------------------------------------------------
# Floating-point robustness
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ToleranceConfig:
    """Configurable tolerance for floating-point objective comparisons.

    Attributes:
        absolute: Absolute slack allowed when comparing two objectives.
        relative: Relative slack (scaled by the magnitude of the
            operands) allowed when comparing two objectives.
    """

    absolute: float = 1e-9
    relative: float = 1e-9


DEFAULT_TOLERANCE = ToleranceConfig()


def tolerant_le(a: float, b: float, tolerance: ToleranceConfig = DEFAULT_TOLERANCE) -> bool:
    """Return whether ``a <= b`` holds within ``tolerance``.

    Avoids brittle strict comparisons (``a <= b``) that can reject
    numerically-equal solutions purely due to floating-point noise.
    """
    if a <= b:
        return True
    diff = a - b
    scale = max(abs(a), abs(b), 1.0)
    return diff <= tolerance.absolute or diff <= tolerance.relative * scale


def is_close(a: float, b: float, tolerance: ToleranceConfig = DEFAULT_TOLERANCE) -> bool:
    """Return whether ``a`` and ``b`` are equal within ``tolerance``."""
    return tolerant_le(a, b, tolerance) and tolerant_le(b, a, tolerance)


def _clamp(value: float, lower: Optional[float], upper: Optional[float]) -> float:
    """Clamp ``value`` into ``[lower, upper]``, ignoring ``None`` bounds."""
    if lower is not None and value < lower:
        value = lower
    if upper is not None and value > upper:
        value = upper
    return value


# ---------------------------------------------------------------------------
# Acceptance state
# ---------------------------------------------------------------------------


@dataclass
class AcceptanceState:
    """Incrementally maintained state for a single acceptance criterion.

    All fields are updated in O(1) per acceptance decision; nothing
    here is ever recomputed from scratch during normal operation.

    Invariant: ``accepted + rejected == iteration`` after any call to
    :meth:`record`, and ``improving + worsening + equal == iteration``.
    """

    iteration: int = 0
    accepted: int = 0
    rejected: int = 0
    improving: int = 0
    worsening: int = 0
    equal: int = 0
    threshold: float = 0.0
    water_level: Optional[float] = None
    best_objective: Optional[float] = None
    last_accepted_objective: Optional[float] = None

    def record(self, accepted: bool, candidate_objective: float, current_objective: float) -> None:
        """Update counters for a single acceptance decision."""
        self.iteration += 1
        if accepted:
            self.accepted += 1
            self.last_accepted_objective = candidate_objective
            if self.best_objective is None or candidate_objective < self.best_objective:
                self.best_objective = candidate_objective
        else:
            self.rejected += 1
        if candidate_objective < current_objective:
            self.improving += 1
        elif candidate_objective > current_objective:
            self.worsening += 1
        else:
            self.equal += 1

    def reset(self, *, keep_best: bool = False) -> None:
        """Reset all counters. Optionally preserve the best objective seen."""
        preserved_best = self.best_objective if keep_best else None
        self.iteration = 0
        self.accepted = 0
        self.rejected = 0
        self.improving = 0
        self.worsening = 0
        self.equal = 0
        self.threshold = 0.0
        self.water_level = None
        self.best_objective = preserved_best
        self.last_accepted_objective = None


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


@dataclass
class AcceptanceStatistics:
    """Aggregate acceptance statistics for diagnostics and adaptation.

    Running sums are maintained incrementally so that
    :attr:`average_improvement` / :attr:`average_deterioration` are
    O(1) to compute rather than requiring a scan of decision history.
    """

    total_decisions: int = 0
    accepted: int = 0
    rejected: int = 0
    improving_accepted: int = 0
    worsening_accepted: int = 0
    equal_accepted: int = 0
    current_threshold: float = 0.0
    current_water_level: Optional[float] = None
    _improvement_sum: float = field(default=0.0, repr=False)
    _deterioration_sum: float = field(default=0.0, repr=False)

    def update(self, accepted: bool, current_objective: float, candidate_objective: float) -> None:
        """Record a single acceptance decision into the running statistics."""
        self.total_decisions += 1
        delta = candidate_objective - current_objective
        if accepted:
            self.accepted += 1
            if delta < 0:
                self.improving_accepted += 1
                self._improvement_sum += -delta
            elif delta > 0:
                self.worsening_accepted += 1
                self._deterioration_sum += delta
            else:
                self.equal_accepted += 1
        else:
            self.rejected += 1

    @property
    def acceptance_ratio(self) -> float:
        """Fraction of decisions that resulted in acceptance."""
        return self.accepted / self.total_decisions if self.total_decisions else 0.0

    @property
    def average_improvement(self) -> float:
        """Mean objective improvement across accepted improving moves."""
        return self._improvement_sum / self.improving_accepted if self.improving_accepted else 0.0

    @property
    def average_deterioration(self) -> float:
        """Mean objective deterioration across accepted worsening moves."""
        return self._deterioration_sum / self.worsening_accepted if self.worsening_accepted else 0.0

    def export(self) -> Dict[str, Any]:
        """Export statistics as a plain dictionary suitable for logging."""
        return {
            "total_decisions": self.total_decisions,
            "accepted": self.accepted,
            "rejected": self.rejected,
            "improving_accepted": self.improving_accepted,
            "worsening_accepted": self.worsening_accepted,
            "equal_accepted": self.equal_accepted,
            "acceptance_ratio": self.acceptance_ratio,
            "average_improvement": self.average_improvement,
            "average_deterioration": self.average_deterioration,
            "current_threshold": self.current_threshold,
            "current_water_level": self.current_water_level,
        }

    def reset(self) -> None:
        """Reset all accumulated statistics to zero."""
        self.total_decisions = 0
        self.accepted = 0
        self.rejected = 0
        self.improving_accepted = 0
        self.worsening_accepted = 0
        self.equal_accepted = 0
        self._improvement_sum = 0.0
        self._deterioration_sum = 0.0


# ---------------------------------------------------------------------------
# Parameter schedules
# ---------------------------------------------------------------------------


class Schedule(ABC):
    """A reusable, criterion-agnostic parameter schedule.

    Concrete schedules map an iteration index to a parameter value
    (e.g. a threshold or deviation). Adaptive schedules may also
    respond to search feedback via :meth:`update`.
    """

    @abstractmethod
    def value(self, iteration: int) -> float:
        """Return the schedule's value at ``iteration``."""
        raise NotImplementedError

    def update(self, **feedback: Any) -> None:
        """Optionally adapt internal parameters given search feedback.

        No-op by default; overridden by adaptive schedules.
        """
        return None

    def reset(self) -> None:
        """Reset the schedule to its initial configuration. No-op by default."""
        return None


@dataclass
class ConstantSchedule(Schedule):
    """A schedule that always returns the same value."""

    constant: float

    def value(self, iteration: int) -> float:
        return self.constant


@dataclass
class LinearSchedule(Schedule):
    """A schedule that decreases (or increases) linearly with iteration."""

    start: float
    slope: float
    lower: Optional[float] = None
    upper: Optional[float] = None

    def value(self, iteration: int) -> float:
        return _clamp(self.start + self.slope * iteration, self.lower, self.upper)


@dataclass
class ExponentialSchedule(Schedule):
    """A schedule that decays (or grows) geometrically with iteration."""

    start: float
    rate: float
    lower: Optional[float] = None
    upper: Optional[float] = None

    def value(self, iteration: int) -> float:
        return _clamp(self.start * (self.rate ** iteration), self.lower, self.upper)


@dataclass
class LogarithmicSchedule(Schedule):
    """A schedule that decays proportionally to ``1 / log(iteration)``."""

    start: float
    scale: float = 1.0
    lower: Optional[float] = None
    upper: Optional[float] = None

    def value(self, iteration: int) -> float:
        return _clamp(self.start / (1.0 + self.scale * log(1 + iteration)), self.lower, self.upper)


@dataclass
class PiecewiseSchedule(Schedule):
    """A schedule composed of sub-schedules active over iteration ranges.

    Attributes:
        breakpoints: A list of ``(start_iteration, schedule)`` pairs,
            sorted by ``start_iteration`` ascending. The schedule with
            the greatest ``start_iteration`` not exceeding the current
            iteration is used.
    """

    breakpoints: List[tuple]

    def value(self, iteration: int) -> float:
        active = self.breakpoints[0][1]
        for start_iteration, schedule in self.breakpoints:
            if iteration >= start_iteration:
                active = schedule
            else:
                break
        return active.value(iteration)

    def update(self, **feedback: Any) -> None:
        for _, schedule in self.breakpoints:
            schedule.update(**feedback)

    def reset(self) -> None:
        for _, schedule in self.breakpoints:
            schedule.reset()


@dataclass
class AdaptiveSchedule(Schedule):
    """A schedule that adapts its value based on the recent acceptance ratio.

    The value is nudged towards ``lower`` when acceptance is above
    ``target_acceptance_ratio`` (search is too permissive) and towards
    ``upper`` otherwise (search is too restrictive).
    """

    start: float
    increase_factor: float = 1.05
    decrease_factor: float = 0.95
    lower: Optional[float] = None
    upper: Optional[float] = None
    target_acceptance_ratio: float = 0.30
    _current: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self._current = self.start

    def value(self, iteration: int) -> float:
        return self._current

    def update(self, *, acceptance_ratio: Optional[float] = None, **feedback: Any) -> None:
        if acceptance_ratio is None:
            return
        if acceptance_ratio > self.target_acceptance_ratio:
            self._current *= self.decrease_factor
        else:
            self._current *= self.increase_factor
        self._current = _clamp(self._current, self.lower, self.upper)

    def reset(self) -> None:
        self._current = self.start


# ---------------------------------------------------------------------------
# Decay policies (Great Deluge water level)
# ---------------------------------------------------------------------------


class DecayPolicy(ABC):
    """A reusable policy for decaying the Great Deluge water level.

    Unlike a :class:`Schedule`, a decay policy is a function of the
    *previous* level rather than of the iteration index alone, since
    the water level must evolve independently of the current
    solution's objective once initialised.
    """

    @abstractmethod
    def decay(self, level: float, iteration: int) -> float:
        """Return the next water level given the current ``level``."""
        raise NotImplementedError

    def update(self, **feedback: Any) -> None:
        """Optionally adapt internal parameters given search feedback."""
        return None

    def reset(self) -> None:
        """Reset the policy to its initial configuration. No-op by default."""
        return None


@dataclass
class ConstantDecay(DecayPolicy):
    """Decrease the water level by a fixed absolute amount each iteration."""

    amount: float

    def decay(self, level: float, iteration: int) -> float:
        return level - self.amount


@dataclass
class LinearDecay(DecayPolicy):
    """Decrease the water level by a fixed rate, identical to :class:`ConstantDecay`.

    Provided as a distinct, explicitly named policy for schedule
    configuration clarity (linear-in-iteration decrement).
    """

    rate: float

    def decay(self, level: float, iteration: int) -> float:
        return level - self.rate


@dataclass
class ExponentialDecay(DecayPolicy):
    """Decrease the water level geometrically by a fixed fractional rate."""

    rate: float = 0.001

    def decay(self, level: float, iteration: int) -> float:
        return level * (1.0 - self.rate)


@dataclass
class AdaptiveDecay(DecayPolicy):
    """Decay geometrically with a rate that adapts to the acceptance ratio.

    The decay rate increases (water drops faster) when acceptance is
    above target, and decreases (water drops slower) otherwise.
    """

    base_rate: float = 0.001
    increase_factor: float = 1.10
    decrease_factor: float = 0.90
    target_acceptance_ratio: float = 0.30
    min_rate: float = 1e-6
    max_rate: float = 0.5
    _rate: float = field(init=False, default=0.0)

    def __post_init__(self) -> None:
        self._rate = self.base_rate

    def decay(self, level: float, iteration: int) -> float:
        return level * (1.0 - self._rate)

    def update(self, *, acceptance_ratio: Optional[float] = None, **feedback: Any) -> None:
        if acceptance_ratio is None:
            return
        if acceptance_ratio > self.target_acceptance_ratio:
            self._rate *= self.increase_factor
        else:
            self._rate *= self.decrease_factor
        self._rate = _clamp(self._rate, self.min_rate, self.max_rate)

    def reset(self) -> None:
        self._rate = self.base_rate


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


class ReferenceMode(str, Enum):
    """Reference-solution modes for :class:`RecordToRecord`."""

    GLOBAL_BEST = "global_best"
    CURRENT_BEST = "current_best"
    ROLLING_BEST = "rolling_best"
    ELITE = "elite"


@dataclass
class ResetPolicy:
    """Configuration for how an acceptance criterion should be reset.

    Attributes:
        keep_parameters: If True, schedules / decay policies retain
            their current configuration on reset (only runtime state
            such as counters and the water level are cleared).
        keep_statistics: If True, accumulated :class:`AcceptanceStatistics`
            are preserved across reset.
    """

    keep_parameters: bool = True
    keep_statistics: bool = False


@dataclass
class AcceptanceConfig:
    """Lightweight configuration bundle for constructing acceptance criteria.

    This groups the knobs referenced throughout this module so callers
    can assemble and reuse configurations without hardcoding constants
    at each call site. Individual criteria accept these values either
    directly (e.g. ``threshold=``) or via this bundle for convenience.
    """

    tolerance: ToleranceConfig = field(default_factory=ToleranceConfig)
    threshold: float = 0.0
    decay: float = 0.001
    deviation: float = 0.0
    schedule: Optional[Schedule] = None
    decay_policy: Optional[DecayPolicy] = None
    adaptive: bool = False
    reset_policy: ResetPolicy = field(default_factory=ResetPolicy)


# ---------------------------------------------------------------------------
# Base acceptance criteria
# ---------------------------------------------------------------------------


class AcceptanceCriterion(ABC):
    """Abstract base class for deterministic ALNS acceptance criteria.

    Subclasses implement :meth:`accept` to decide, given the current
    solution, a candidate solution, and the best solution found so
    far, whether the candidate should become the new incumbent.
    """

    @abstractmethod
    def accept(self, current: Any, candidate: Any, best: Any, iteration: int) -> bool:
        """Return True if ``candidate`` should be accepted as the new incumbent.

        Args:
            current: The current incumbent solution.
            candidate: The candidate solution under consideration.
            best: The best solution found so far.
            iteration: The current ALNS iteration index.
        """
        raise NotImplementedError

    def reset(self, **kwargs: Any) -> None:
        """Reset internal state, if any. No-op by default."""
        return None


class StatefulAcceptanceCriterion(AcceptanceCriterion):
    """Base class adding shared state tracking and statistics.

    Concrete subclasses should call :meth:`_finalize` exactly once per
    :meth:`accept` call, after reading each solution's objective at
    most once, to update :attr:`state` and :attr:`statistics`
    consistently and in O(1).
    """

    def __init__(self, *, tolerance: Optional[ToleranceConfig] = None) -> None:
        self.tolerance: ToleranceConfig = tolerance or DEFAULT_TOLERANCE
        self.state: AcceptanceState = AcceptanceState()
        self.statistics: AcceptanceStatistics = AcceptanceStatistics()

    def _finalize(self, accepted: bool, current_objective: float, candidate_objective: float) -> bool:
        """Record a decision into both state and statistics; return it unchanged."""
        self.state.record(accepted, candidate_objective, current_objective)
        self.statistics.update(accepted, current_objective, candidate_objective)
        return accepted

    def reset(self, *, keep_parameters: bool = True, keep_statistics: bool = False) -> None:
        """Reset runtime state.

        Args:
            keep_parameters: Retained for interface symmetry with
                :class:`ScheduledAcceptanceCriterion`; subclasses with
                configurable parameters (schedules, decay policies)
                override this to honour the flag.
            keep_statistics: If False (default), also clears
                accumulated :class:`AcceptanceStatistics`.
        """
        self.state.reset()
        if not keep_statistics:
            self.statistics.reset()

    def export_statistics(self) -> Dict[str, Any]:
        """Return the current acceptance statistics as a plain dictionary."""
        return self.statistics.export()


class ScheduledAcceptanceCriterion(StatefulAcceptanceCriterion):
    """Base class for criteria whose key parameter follows a :class:`Schedule`.

    Subclasses read the current parameter value via
    :meth:`_current_schedule_value` and may call :meth:`_adapt_schedule`
    after each decision to let adaptive schedules respond to the
    running acceptance ratio.
    """

    def __init__(self, schedule: Schedule, *, tolerance: Optional[ToleranceConfig] = None) -> None:
        super().__init__(tolerance=tolerance)
        self.schedule: Schedule = schedule

    def _current_schedule_value(self) -> float:
        return self.schedule.value(self.state.iteration)

    def _adapt_schedule(self) -> None:
        self.schedule.update(acceptance_ratio=self.statistics.acceptance_ratio)

    def reset(self, *, keep_parameters: bool = True, keep_statistics: bool = False) -> None:
        super().reset(keep_parameters=keep_parameters, keep_statistics=keep_statistics)
        if not keep_parameters:
            self.schedule.reset()


# ---------------------------------------------------------------------------
# Hill Climbing
# ---------------------------------------------------------------------------


class HillClimbing(StatefulAcceptanceCriterion):
    """Accept a candidate only if it is no worse than the current solution.

    Backward compatible with the original zero-argument constructor:
    ``HillClimbing()`` behaves exactly as before (equal-quality
    solutions are accepted, using an exact ``<=`` comparison up to
    floating-point tolerance).

    Args:
        accept_equal: If True (default), candidates with an objective
            equal to the current solution's (within tolerance) are
            accepted. If False, only strictly improving candidates
            are accepted.
        tolerance: Floating-point comparison tolerance.
    """

    def __init__(
        self,
        *,
        accept_equal: bool = True,
        tolerance: Optional[ToleranceConfig] = None,
    ) -> None:
        super().__init__(tolerance=tolerance)
        self.accept_equal = accept_equal

    def accept(self, current: Any, candidate: Any, best: Any, iteration: int) -> bool:
        current_objective = current.objective()
        candidate_objective = candidate.objective()
        if self.accept_equal:
            accepted = tolerant_le(candidate_objective, current_objective, self.tolerance)
        else:
            accepted = candidate_objective < current_objective and not is_close(
                candidate_objective, current_objective, self.tolerance
            )
        return self._finalize(accepted, current_objective, candidate_objective)


# ---------------------------------------------------------------------------
# Threshold Accepting
# ---------------------------------------------------------------------------


class ThresholdAccepting(ScheduledAcceptanceCriterion):
    """Accept candidates within an (optionally scheduled) threshold.

    Backward compatible with the original constructor:
    ``ThresholdAccepting(threshold=0.0)`` behaves as before, accepting
    any candidate with ``candidate.objective() <= current.objective() +
    threshold``. The ``threshold`` attribute remains readable and
    writable for compatibility; writing it installs a
    :class:`ConstantSchedule`.

    Args:
        threshold: Initial (or constant) threshold value.
        schedule: An explicit :class:`Schedule` governing the threshold
            over iterations. If given, takes precedence over
            ``threshold`` for initialisation.
        lower_limit: Optional lower bound clamp applied to the
            schedule's value.
        upper_limit: Optional upper bound clamp applied to the
            schedule's value.
        tolerance: Floating-point comparison tolerance.
    """

    def __init__(
        self,
        threshold: float = 0.0,
        *,
        schedule: Optional[Schedule] = None,
        lower_limit: Optional[float] = None,
        upper_limit: Optional[float] = None,
        tolerance: Optional[ToleranceConfig] = None,
    ) -> None:
        self._lower_limit = lower_limit
        self._upper_limit = upper_limit
        resolved_schedule = schedule if schedule is not None else ConstantSchedule(constant=threshold)
        super().__init__(resolved_schedule, tolerance=tolerance)

    @property
    def threshold(self) -> float:
        """The current threshold value, clamped to configured limits."""
        return _clamp(self._current_schedule_value(), self._lower_limit, self._upper_limit)

    @threshold.setter
    def threshold(self, value: float) -> None:
        self.schedule = ConstantSchedule(constant=value)

    def accept(self, current: Any, candidate: Any, best: Any, iteration: int) -> bool:
        current_objective = current.objective()
        candidate_objective = candidate.objective()
        threshold = self.threshold
        self.state.threshold = threshold
        self.statistics.current_threshold = threshold
        accepted = tolerant_le(candidate_objective, current_objective + threshold, self.tolerance)
        result = self._finalize(accepted, current_objective, candidate_objective)
        self._adapt_schedule()
        return result


# ---------------------------------------------------------------------------
# Great Deluge
# ---------------------------------------------------------------------------


class GreatDeluge(StatefulAcceptanceCriterion):
    """Accept candidates at or below a monotonically decaying water level.

    Backward compatible with the original constructor:
    ``GreatDeluge(level=None, decay=0.001)``. On the first call to
    :meth:`accept`, an unset ``level`` is initialised from the current
    solution's objective; thereafter the water level decays according
    to ``decay_policy`` (an :class:`ExponentialDecay` with rate
    ``decay`` by default) *independently of the evolving current
    solution* -- it is never recomputed from the current solution's
    objective, only initialised from it once.

    Args:
        level: Initial water level. If None, initialised from the
            first candidate's current-solution objective.
        decay: Fractional decay rate used to build the default
            :class:`ExponentialDecay` policy when ``decay_policy`` is
            not supplied.
        decay_policy: An explicit :class:`DecayPolicy` governing how
            the water level evolves each iteration.
        initial_level: Explicit initial level to restore to on
            parameter-preserving reset; defaults to ``level``.
        tolerance: Floating-point comparison tolerance.
    """

    def __init__(
        self,
        level: Optional[float] = None,
        decay: float = 0.001,
        *,
        decay_policy: Optional[DecayPolicy] = None,
        initial_level: Optional[float] = None,
        tolerance: Optional[ToleranceConfig] = None,
    ) -> None:
        super().__init__(tolerance=tolerance)
        self.decay = decay
        self.decay_policy: DecayPolicy = decay_policy or ExponentialDecay(rate=decay)
        self._initial_level = initial_level if initial_level is not None else level
        self._level = level

    @property
    def level(self) -> Optional[float]:
        """The current water level (None until the first decision)."""
        return self._level

    @level.setter
    def level(self, value: Optional[float]) -> None:
        self._level = value
        if self._initial_level is None:
            self._initial_level = value

    def accept(self, current: Any, candidate: Any, best: Any, iteration: int) -> bool:
        current_objective = current.objective()
        candidate_objective = candidate.objective()
        if self._level is None:
            self._level = current_objective
            self._initial_level = current_objective
        accepted = tolerant_le(candidate_objective, self._level, self.tolerance)
        self._level = self.decay_policy.decay(self._level, self.state.iteration)
        self.state.water_level = self._level
        self.statistics.current_water_level = self._level
        result = self._finalize(accepted, current_objective, candidate_objective)
        self.decay_policy.update(acceptance_ratio=self.statistics.acceptance_ratio)
        return result

    def reset(self, *, keep_parameters: bool = True, keep_statistics: bool = False) -> None:
        super().reset(keep_parameters=keep_parameters, keep_statistics=keep_statistics)
        self._level = self._initial_level if keep_parameters else None
        if not keep_parameters:
            self._initial_level = None
            self.decay_policy.reset()


# ---------------------------------------------------------------------------
# Record-to-Record Travel
# ---------------------------------------------------------------------------


class RecordToRecord(ScheduledAcceptanceCriterion):
    """Accept candidates within a deviation of a reference objective.

    Backward compatible with the original constructor:
    ``RecordToRecord(deviation=0.0)``, which accepts any candidate with
    ``candidate.objective() <= best.objective() + deviation`` -- the
    default ``reference=ReferenceMode.GLOBAL_BEST`` reproduces this
    exactly. The ``deviation`` attribute remains readable and writable
    for compatibility; writing it installs a :class:`ConstantSchedule`.

    Args:
        deviation: Initial (or constant) deviation value.
        schedule: An explicit :class:`Schedule` governing the deviation
            over iterations. If given, takes precedence over
            ``deviation`` for initialisation.
        reference: Which reference objective to compare against.
        rolling_window: Window size (in accepted candidates) used by
            ``ReferenceMode.ROLLING_BEST``.
        tolerance: Floating-point comparison tolerance.
    """

    def __init__(
        self,
        deviation: float = 0.0,
        *,
        schedule: Optional[Schedule] = None,
        reference: ReferenceMode = ReferenceMode.GLOBAL_BEST,
        rolling_window: int = 20,
        tolerance: Optional[ToleranceConfig] = None,
    ) -> None:
        resolved_schedule = schedule if schedule is not None else ConstantSchedule(constant=deviation)
        super().__init__(resolved_schedule, tolerance=tolerance)
        self.reference = reference
        self.rolling_window = rolling_window
        self._rolling: List[float] = []
        self._elite_reference: Optional[float] = None

    @property
    def deviation(self) -> float:
        """The current allowed deviation from the reference objective."""
        return self._current_schedule_value()

    @deviation.setter
    def deviation(self, value: float) -> None:
        self.schedule = ConstantSchedule(constant=value)

    def set_elite_reference(self, value: float) -> None:
        """Set the reference objective used by ``ReferenceMode.ELITE``."""
        self._elite_reference = value

    def _reference_objective(self, current: Any, best: Any) -> float:
        if self.reference == ReferenceMode.GLOBAL_BEST:
            return best.objective()
        if self.reference == ReferenceMode.CURRENT_BEST:
            return current.objective()
        if self.reference == ReferenceMode.ROLLING_BEST:
            return min(self._rolling) if self._rolling else best.objective()
        if self.reference == ReferenceMode.ELITE:
            return self._elite_reference if self._elite_reference is not None else best.objective()
        raise ValueError(f"Unknown reference mode: {self.reference!r}")

    def accept(self, current: Any, candidate: Any, best: Any, iteration: int) -> bool:
        current_objective = current.objective()
        candidate_objective = candidate.objective()
        reference_objective = self._reference_objective(current, best)
        deviation = self.deviation
        accepted = tolerant_le(candidate_objective, reference_objective + deviation, self.tolerance)
        if self.reference == ReferenceMode.ROLLING_BEST:
            self._rolling.append(candidate_objective)
            if len(self._rolling) > self.rolling_window:
                self._rolling.pop(0)
        result = self._finalize(accepted, current_objective, candidate_objective)
        self._adapt_schedule()
        return result

    def reset(self, *, keep_parameters: bool = True, keep_statistics: bool = False) -> None:
        super().reset(keep_parameters=keep_parameters, keep_statistics=keep_statistics)
        self._rolling.clear()
        if not keep_parameters:
            self._elite_reference = None