"""Search telemetry, analytics, and diagnostics for competition-grade ALNS.

This module records what happens at every ALNS iteration and turns it
into actionable, incrementally-maintained statistics: operator
effectiveness, objective trajectories, acceptance behavior, stagnation,
runtime breakdowns, restart effectiveness, and per-phase summaries.

Public, backward-compatible API
--------------------------------
:class:`SearchStatistics` keeps its original constructor (a zero-arg
dataclass with all-default fields), its original public fields
(``objective_history``, ``operator_usage``, ``operator_success``,
``improvements``, ``best_iteration``, ``stagnation_periods``,
``started``), and the original behavior of:

* ``record(it, obj, destroy, repair, improvement, accepted)``
* ``to_dict()``
* ``to_json(path=None)``
* ``to_csv(path)``

All new capabilities are additive: new keyword-only parameters on
``record()``, new keys in the dictionaries returned by ``to_dict()`` /
``to_json()``, an optional ``sections=`` argument on ``to_csv()``, and
new public attributes/methods on ``SearchStatistics``. Nothing here
changes the meaning of an existing call.

Everything is maintained incrementally (O(1) amortized per update for
all commonly-read statistics); nothing is recomputed by scanning full
history on every call.
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Deque, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "SearchStatistics",
    "SearchStatisticsError",
    "HistoryConfig",
    "RuntimeConfig",
    "ExportConfig",
    "DiagnosticsConfig",
    "SearchStatisticsConfig",
    "SearchHistory",
    "OperatorRecord",
    "OperatorStatistics",
    "ObjectiveAnalytics",
    "AcceptanceAnalytics",
    "ImprovementTracker",
    "StagnationTracker",
    "RuntimeStatistics",
    "NeighborhoodStatistics",
    "PhaseStatistics",
    "RestartStatistics",
    "DiagnosticsManager",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SearchStatisticsError(ValueError):
    """Raised for invalid configuration or clearly invalid *new* inputs.

    Subclasses ``ValueError``. Only ever raised for inputs that have no
    meaning in the original implementation (e.g. malformed runtime
    measurements passed via the new optional keyword arguments) --
    never for the original required arguments, so existing calls to
    :meth:`SearchStatistics.record` can never start raising.
    """


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _finite_or(value: Optional[float], default: float = 0.0) -> float:
    """Coerce ``value`` to a finite float, falling back to ``default``."""
    if value is None:
        return default
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _finite_or_none(value: Optional[float]) -> Optional[float]:
    """Coerce ``value`` to a finite float, or None if that is impossible."""
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _validate_runtime(value: Optional[float], label: str) -> Optional[float]:
    """Validate an optional, brand-new runtime measurement.

    Safe to be strict here: none of these keyword arguments existed in
    the original API, so no existing call site can be affected.
    """
    if value is None:
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        raise SearchStatisticsError(f"{label} runtime must be numeric, got {value!r}") from None
    if not math.isfinite(numeric) or numeric < 0:
        raise SearchStatisticsError(f"{label} runtime must be a finite, non-negative number, got {value!r}")
    return numeric


def _json_default(value: Any) -> str:
    return str(value)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class HistoryConfig:
    """Configuration for :class:`SearchHistory` and moving-window analytics.

    Attributes:
        max_length: Maximum number of entries retained per bounded
            history deque. None (the default) preserves the original
            implementation's unbounded growth.
        moving_window: Window size used by moving averages, moving
            acceptance ratio, trend/volatility, and improvement
            tracking.
    """

    max_length: Optional[int] = None
    moving_window: int = 50

    def __post_init__(self) -> None:
        if self.max_length is not None and self.max_length < 1:
            raise SearchStatisticsError("history max_length must be a positive integer or None")
        if self.moving_window < 1:
            raise SearchStatisticsError("moving_window must be a positive integer")


@dataclass
class RuntimeConfig:
    """Configuration for runtime tracking."""

    track: bool = True


@dataclass
class ExportConfig:
    """Configuration for export detail level.

    Attributes:
        detail: ``"full"`` (default) includes all expanded analytics;
            ``"compact"`` includes only the legacy keys plus a small
            operator/acceptance summary, for high-frequency exports.
    """

    detail: str = "full"

    def __post_init__(self) -> None:
        if self.detail not in ("full", "compact"):
            raise SearchStatisticsError("export detail must be 'full' or 'compact'")


@dataclass
class DiagnosticsConfig:
    """Configuration for optional diagnostics capture.

    Disabled by default to minimize runtime overhead, as required.
    """

    enabled: bool = False


@dataclass
class SearchStatisticsConfig:
    """Bundle of all internal configuration for :class:`SearchStatistics`."""

    history: HistoryConfig = field(default_factory=HistoryConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    export: ExportConfig = field(default_factory=ExportConfig)
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    # When True, record() only updates the seven legacy fields plus
    # per-operator counters (everything `export_statistics()`/logging
    # actually consumes by default) and skips the extra analytics
    # collectors (objective moments/median/trend, acceptance/improvement
    # /stagnation/phase/neighborhood trackers, full history log). Those
    # collectors are individually O(1) but each record() call fans out
    # into ~10 of them, which is pure per-iteration overhead for data
    # that is rarely read mid-search. Set to False to restore full
    # analytics (e.g. for offline analysis or a final diagnostic run).
    lightweight: bool = True


# ---------------------------------------------------------------------------
# Running numeric aggregates
# ---------------------------------------------------------------------------


class RunningMoments:
    """Incremental mean/variance/min/max via Welford's algorithm (O(1))."""

    def __init__(self) -> None:
        self.count: int = 0
        self.mean: float = 0.0
        self.minimum: float = math.inf
        self.maximum: float = -math.inf
        self._m2: float = 0.0

    def update(self, value: Optional[float]) -> None:
        value = _finite_or_none(value)
        if value is None:
            return
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        delta2 = value - self.mean
        self._m2 += delta * delta2
        if value < self.minimum:
            self.minimum = value
        if value > self.maximum:
            self.maximum = value

    @property
    def variance(self) -> float:
        return self._m2 / self.count if self.count > 1 else 0.0

    @property
    def std_dev(self) -> float:
        variance = self.variance
        return math.sqrt(variance) if variance > 0 else 0.0


class RunningMedian:
    """Exact running median via a two-heap structure (O(log n) update).

    Far cheaper than sorting the full history on every export, which
    is the "recomputation" this module is designed to avoid.
    """

    def __init__(self) -> None:
        self._lower: List[float] = []  # max-heap, values negated
        self._upper: List[float] = []  # min-heap

    def update(self, value: Optional[float]) -> None:
        value = _finite_or_none(value)
        if value is None:
            return
        if not self._lower or value <= -self._lower[0]:
            heapq.heappush(self._lower, -value)
        else:
            heapq.heappush(self._upper, value)
        if len(self._lower) > len(self._upper) + 1:
            heapq.heappush(self._upper, -heapq.heappop(self._lower))
        elif len(self._upper) > len(self._lower):
            heapq.heappush(self._lower, -heapq.heappop(self._upper))

    @property
    def value(self) -> float:
        if not self._lower:
            return 0.0
        if len(self._lower) > len(self._upper):
            return -self._lower[0]
        return (-self._lower[0] + self._upper[0]) / 2.0


class TrendTracker:
    """Linear trend (slope) and volatility over a bounded moving window.

    ``update`` is O(1) amortized; ``slope``/``volatility`` scan only
    the bounded window (size ``window``), never the full history.
    """

    def __init__(self, window: int = 50) -> None:
        self._values: Deque[float] = deque(maxlen=window)

    def update(self, value: Optional[float]) -> None:
        value = _finite_or_none(value)
        if value is not None:
            self._values.append(value)

    @property
    def slope(self) -> float:
        n = len(self._values)
        if n < 2:
            return 0.0
        mean_x = (n - 1) / 2.0
        mean_y = sum(self._values) / n
        numerator = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(self._values))
        denominator = sum((x - mean_x) ** 2 for x in range(n))
        return numerator / denominator if denominator else 0.0

    @property
    def volatility(self) -> float:
        n = len(self._values)
        if n < 2:
            return 0.0
        mean_y = sum(self._values) / n
        return math.sqrt(sum((y - mean_y) ** 2 for y in self._values) / n)


# ---------------------------------------------------------------------------
# Objective analytics
# ---------------------------------------------------------------------------


class ObjectiveAnalytics:
    """Incremental objective trajectory analytics.

    Combines running moments, a running median, a moving average, and
    a bounded-window trend/volatility estimator so that every commonly
    requested statistic is O(1) amortized to update and cheap to read.
    """

    def __init__(self, moving_window: int = 50) -> None:
        self.moments = RunningMoments()
        self.median = RunningMedian()
        self.trend = TrendTracker(moving_window)
        self._moving: Deque[float] = deque(maxlen=moving_window)

    def update(self, value: Optional[float]) -> None:
        self.moments.update(value)
        self.median.update(value)
        self.trend.update(value)
        finite = _finite_or_none(value)
        if finite is not None:
            self._moving.append(finite)

    @property
    def moving_average(self) -> float:
        return sum(self._moving) / len(self._moving) if self._moving else 0.0

    def export(self) -> Dict[str, Any]:
        return {
            "average_objective": self.moments.mean,
            "best_objective": self.moments.minimum if self.moments.count else None,
            "worst_objective": self.moments.maximum if self.moments.count else None,
            "median_objective": self.median.value,
            "objective_variance": self.moments.variance,
            "objective_std_dev": self.moments.std_dev,
            "moving_average": self.moving_average,
            "objective_slope": self.trend.slope,
            "objective_volatility": self.trend.volatility,
        }


# ---------------------------------------------------------------------------
# Acceptance analytics
# ---------------------------------------------------------------------------


class AcceptanceAnalytics:
    """Incremental acceptance/rejection statistics with a moving window."""

    def __init__(self, moving_window: int = 50) -> None:
        self.accepted: int = 0
        self.rejected: int = 0
        self.accepted_improvements: int = 0
        self.accepted_deteriorations: int = 0
        self.equal_moves: int = 0
        self._window: Deque[bool] = deque(maxlen=moving_window)

    def record(self, accepted: bool, improvement: float) -> None:
        self._window.append(bool(accepted))
        if accepted:
            self.accepted += 1
            if improvement > 0:
                self.accepted_improvements += 1
            elif improvement < 0:
                self.accepted_deteriorations += 1
            else:
                self.equal_moves += 1
        else:
            self.rejected += 1

    @property
    def total(self) -> int:
        return self.accepted + self.rejected

    @property
    def acceptance_ratio(self) -> float:
        return self.accepted / self.total if self.total else 0.0

    @property
    def rejection_ratio(self) -> float:
        return self.rejected / self.total if self.total else 0.0

    @property
    def moving_acceptance_ratio(self) -> float:
        return sum(self._window) / len(self._window) if self._window else 0.0

    def export(self) -> Dict[str, Any]:
        return {
            "accepted": self.accepted,
            "rejected": self.rejected,
            "accepted_improvements": self.accepted_improvements,
            "accepted_deteriorations": self.accepted_deteriorations,
            "equal_moves": self.equal_moves,
            "acceptance_ratio": self.acceptance_ratio,
            "rejection_ratio": self.rejection_ratio,
            "moving_acceptance_ratio": self.moving_acceptance_ratio,
        }


# ---------------------------------------------------------------------------
# Improvement tracking
# ---------------------------------------------------------------------------


class ImprovementTracker:
    """Incremental improvement analytics: streaks, frequency, moving average."""

    def __init__(self, moving_window: int = 50) -> None:
        self.cumulative_improvement: float = 0.0
        self.largest_improvement: float = 0.0
        self.improving_count: int = 0
        self.total_count: int = 0
        self.iterations_since_improvement: int = 0
        self.current_improvement_streak: int = 0
        self.current_deterioration_streak: int = 0
        self.longest_improvement_streak: int = 0
        self.longest_deterioration_streak: int = 0
        self._moving: Deque[float] = deque(maxlen=moving_window)

    def record(self, iteration: Any, improvement: float) -> None:
        self.total_count += 1
        self._moving.append(improvement)
        if improvement > 0:
            self.cumulative_improvement += improvement
            self.improving_count += 1
            self.largest_improvement = max(self.largest_improvement, improvement)
            self.iterations_since_improvement = 0
            self.current_improvement_streak += 1
            self.current_deterioration_streak = 0
            self.longest_improvement_streak = max(self.longest_improvement_streak, self.current_improvement_streak)
        else:
            self.iterations_since_improvement += 1
            self.current_improvement_streak = 0
            if improvement < 0:
                self.current_deterioration_streak += 1
                self.longest_deterioration_streak = max(
                    self.longest_deterioration_streak, self.current_deterioration_streak
                )

    @property
    def average_improvement(self) -> float:
        return self.cumulative_improvement / self.improving_count if self.improving_count else 0.0

    @property
    def improvement_frequency(self) -> float:
        return self.improving_count / self.total_count if self.total_count else 0.0

    @property
    def moving_improvement(self) -> float:
        return sum(self._moving) / len(self._moving) if self._moving else 0.0

    def export(self) -> Dict[str, Any]:
        return {
            "cumulative_improvement": self.cumulative_improvement,
            "largest_improvement": self.largest_improvement,
            "average_improvement": self.average_improvement,
            "moving_improvement": self.moving_improvement,
            "improvement_frequency": self.improvement_frequency,
            "iterations_since_improvement": self.iterations_since_improvement,
            "current_improvement_streak": self.current_improvement_streak,
            "current_deterioration_streak": self.current_deterioration_streak,
            "longest_improvement_streak": self.longest_improvement_streak,
            "longest_deterioration_streak": self.longest_deterioration_streak,
        }


# ---------------------------------------------------------------------------
# Stagnation analysis
# ---------------------------------------------------------------------------


class StagnationTracker:
    """Detects and summarizes stagnation periods (runs with no improvement)."""

    def __init__(self, max_length: Optional[int] = None) -> None:
        self.max_length = max_length
        self.current: int = 0
        self.periods: List[int] = []
        self.max_period: int = 0
        self._period_sum: int = 0
        self.restart_recoveries: int = 0

    def record(self, improved: bool) -> None:
        if improved:
            if self.current > 0:
                self.periods.append(self.current)
                self._period_sum += self.current
                self.max_period = max(self.max_period, self.current)
                if self.max_length is not None and len(self.periods) > self.max_length:
                    dropped = self.periods.pop(0)
                    self._period_sum -= dropped
            self.current = 0
        else:
            self.current += 1

    def record_restart_recovery(self) -> None:
        self.restart_recoveries += 1

    @property
    def average_stagnation(self) -> float:
        return self._period_sum / len(self.periods) if self.periods else 0.0

    def export(self) -> Dict[str, Any]:
        return {
            "current_stagnation": self.current,
            "average_stagnation": self.average_stagnation,
            "maximum_stagnation": self.max_period,
            "completed_periods": len(self.periods),
            "restart_recoveries": self.restart_recoveries,
        }


# ---------------------------------------------------------------------------
# Runtime statistics
# ---------------------------------------------------------------------------


@dataclass
class _RuntimeAccumulator:
    total: float = 0.0
    count: int = 0

    @property
    def average(self) -> float:
        return self.total / self.count if self.count else 0.0


class RuntimeStatistics:
    """Incremental runtime accumulation by category (destroy, repair, ...)."""

    def __init__(self) -> None:
        self.total_runtime: float = 0.0
        self._categories: Dict[str, _RuntimeAccumulator] = {}

    def record(self, category: str, duration: float) -> None:
        accumulator = self._categories.get(category)
        if accumulator is None:
            accumulator = _RuntimeAccumulator()
            self._categories[category] = accumulator
        accumulator.total += duration
        accumulator.count += 1
        self.total_runtime += duration

    def average(self, category: str) -> float:
        accumulator = self._categories.get(category)
        return accumulator.average if accumulator else 0.0

    def export(self) -> Dict[str, Any]:
        return {
            "total_runtime": self.total_runtime,
            "categories": {
                name: {"total": acc.total, "count": acc.count, "average": acc.average}
                for name, acc in self._categories.items()
            },
        }


# ---------------------------------------------------------------------------
# Neighborhood statistics
# ---------------------------------------------------------------------------


class NeighborhoodStatistics:
    """Tracks destroy-neighborhood size evolution."""

    def __init__(self, moving_window: int = 50) -> None:
        self.moments = RunningMoments()
        self._recent: Deque[float] = deque(maxlen=moving_window)

    def record(self, size: Optional[float]) -> None:
        size = _finite_or_none(size)
        if size is None:
            return
        self.moments.update(size)
        self._recent.append(size)

    def export(self) -> Dict[str, Any]:
        return {
            "average": self.moments.mean,
            "minimum": self.moments.minimum if self.moments.count else None,
            "maximum": self.moments.maximum if self.moments.count else None,
            "recent_distribution": list(self._recent),
        }


# ---------------------------------------------------------------------------
# Operator statistics
# ---------------------------------------------------------------------------


@dataclass
class OperatorRecord:
    """Incremental statistics for a single operator (or operator pair)."""

    name: str = ""
    executions: int = 0
    successes: int = 0
    failures: int = 0
    improvement_sum: float = 0.0
    deterioration_sum: float = 0.0
    improving_count: int = 0
    worsening_count: int = 0
    cumulative_reward: float = 0.0
    runtime_sum: float = 0.0

    @property
    def acceptance_rate(self) -> float:
        return self.successes / self.executions if self.executions else 0.0

    @property
    def success_probability(self) -> float:
        return self.acceptance_rate

    @property
    def average_improvement(self) -> float:
        return self.improvement_sum / self.improving_count if self.improving_count else 0.0

    @property
    def average_deterioration(self) -> float:
        return self.deterioration_sum / self.worsening_count if self.worsening_count else 0.0

    @property
    def average_runtime(self) -> float:
        return self.runtime_sum / self.executions if self.executions else 0.0

    def export(self) -> Dict[str, Any]:
        return {
            "executions": self.executions,
            "successes": self.successes,
            "failures": self.failures,
            "acceptance_rate": self.acceptance_rate,
            "improvement_contribution": self.improvement_sum,
            "deterioration_contribution": self.deterioration_sum,
            "average_improvement": self.average_improvement,
            "average_deterioration": self.average_deterioration,
            "cumulative_reward": self.cumulative_reward,
            "runtime": self.runtime_sum,
            "average_runtime": self.average_runtime,
            "success_probability": self.success_probability,
        }


class OperatorStatistics:
    """Tracks destroy operators, repair operators, and operator pairs
    independently, each as an :class:`OperatorRecord`."""

    def __init__(self) -> None:
        self.destroy: Dict[str, OperatorRecord] = {}
        self.repair: Dict[str, OperatorRecord] = {}
        self.pairs: Dict[Tuple[str, str], OperatorRecord] = {}

    @staticmethod
    def _get(table: Dict[Any, OperatorRecord], key: Any, name: str) -> OperatorRecord:
        record = table.get(key)
        if record is None:
            record = OperatorRecord(name=name)
            table[key] = record
        return record

    def record(
        self,
        destroy: str,
        repair: str,
        improvement: float,
        accepted: bool,
        destroy_runtime: Optional[float] = None,
        repair_runtime: Optional[float] = None,
    ) -> None:
        destroy_record = self._get(self.destroy, destroy, str(destroy))
        repair_record = self._get(self.repair, repair, str(repair))
        pair_record = self._get(self.pairs, (destroy, repair), f"{destroy}+{repair}")

        for record in (destroy_record, repair_record, pair_record):
            record.executions += 1
            if accepted:
                record.successes += 1
            else:
                record.failures += 1
            if improvement > 0:
                record.improvement_sum += improvement
                record.improving_count += 1
                record.cumulative_reward += improvement
            elif improvement < 0:
                record.deterioration_sum += -improvement
                record.worsening_count += 1

        if destroy_runtime is not None:
            destroy_record.runtime_sum += destroy_runtime
            pair_record.runtime_sum += destroy_runtime
        if repair_runtime is not None:
            repair_record.runtime_sum += repair_runtime
            pair_record.runtime_sum += repair_runtime

    def rankings(self) -> Dict[str, List[str]]:
        return {
            "destroy": sorted(self.destroy, key=lambda n: self.destroy[n].cumulative_reward, reverse=True),
            "repair": sorted(self.repair, key=lambda n: self.repair[n].cumulative_reward, reverse=True),
        }

    def export(self) -> Dict[str, Any]:
        return {
            "destroy": {name: record.export() for name, record in self.destroy.items()},
            "repair": {name: record.export() for name, record in self.repair.items()},
            "pairs": {f"{a}+{b}": record.export() for (a, b), record in self.pairs.items()},
        }


# ---------------------------------------------------------------------------
# Search phase statistics
# ---------------------------------------------------------------------------


@dataclass
class _PhaseRecord:
    iterations: int = 0
    accepted: int = 0
    improvements: int = 0
    operator_improvements: Dict[str, int] = field(default_factory=dict)


class PhaseStatistics:
    """Per-phase (intensification / diversification / recovery / restart)
    iteration, acceptance, and operator-effectiveness summaries."""

    def __init__(self) -> None:
        self._phases: Dict[str, _PhaseRecord] = {}

    def record(self, phase: Optional[str], destroy: str, repair: str, accepted: bool, improvement: float) -> None:
        if not phase:
            return
        record = self._phases.get(phase)
        if record is None:
            record = _PhaseRecord()
            self._phases[phase] = record
        record.iterations += 1
        if accepted:
            record.accepted += 1
        if improvement > 0:
            record.improvements += 1
            for name in (destroy, repair):
                key = str(name)
                record.operator_improvements[key] = record.operator_improvements.get(key, 0) + 1

    def export(self) -> Dict[str, Any]:
        result: Dict[str, Any] = {}
        for name, record in self._phases.items():
            result[name] = {
                "iterations": record.iterations,
                "accepted": record.accepted,
                "improvements": record.improvements,
                "acceptance_ratio": record.accepted / record.iterations if record.iterations else 0.0,
                "operator_improvements": dict(record.operator_improvements),
            }
        return result


# ---------------------------------------------------------------------------
# Restart statistics
# ---------------------------------------------------------------------------


class RestartStatistics:
    """Restart occurrence, strategy, and recovery-effectiveness tracking."""

    def __init__(self) -> None:
        self.count: int = 0
        self.iterations: List[Any] = []
        self.strategies: List[str] = []
        self.objective_after_restart: List[Optional[float]] = []
        self.recovery_durations: List[float] = []
        self.improvement_after_restart: List[float] = []
        self._pending_objective: Optional[float] = None
        self._pending_iteration: Optional[Any] = None

    def record_restart(self, iteration: Any, strategy: Optional[str] = None, objective: Optional[float] = None) -> None:
        self.count += 1
        self.iterations.append(iteration)
        self.strategies.append(strategy or "unknown")
        self.objective_after_restart.append(_finite_or_none(objective))
        self._pending_iteration = iteration
        self._pending_objective = _finite_or_none(objective)

    def record_recovery(self, iteration: Any, objective: Optional[float] = None) -> None:
        if self._pending_iteration is None:
            return
        try:
            duration = iteration - self._pending_iteration
        except TypeError:
            duration = None
        if duration is not None:
            self.recovery_durations.append(duration)
        objective = _finite_or_none(objective)
        if objective is not None and self._pending_objective is not None:
            self.improvement_after_restart.append(self._pending_objective - objective)
        self._pending_iteration = None
        self._pending_objective = None

    @property
    def average_recovery_duration(self) -> float:
        return sum(self.recovery_durations) / len(self.recovery_durations) if self.recovery_durations else 0.0

    def export(self) -> Dict[str, Any]:
        return {
            "count": self.count,
            "iterations": list(self.iterations),
            "strategies": list(self.strategies),
            "objective_after_restart": list(self.objective_after_restart),
            "average_recovery_duration": self.average_recovery_duration,
            "improvement_after_restart": list(self.improvement_after_restart),
        }


# ---------------------------------------------------------------------------
# Search history
# ---------------------------------------------------------------------------


@dataclass
class SearchHistory:
    """Bounded, configurable history of trajectories and events.

    Distinct from the legacy ``objective_history`` list retained on
    :class:`SearchStatistics` for compatibility: this component holds
    the *expanded* set of histories, each as a ``deque`` so that a
    configured ``max_length`` bounds memory in O(1) per append.
    """

    max_length: Optional[int] = None
    objective_trajectory: Deque[Tuple[Any, float]] = field(default_factory=deque)
    incumbent_trajectory: Deque[Tuple[Any, float]] = field(default_factory=deque)
    best_trajectory: Deque[Tuple[Any, float]] = field(default_factory=deque)
    destroy_history: Deque[str] = field(default_factory=deque)
    repair_history: Deque[str] = field(default_factory=deque)
    operator_pairs: Deque[Tuple[str, str]] = field(default_factory=deque)
    neighborhood_sizes: Deque[float] = field(default_factory=deque)
    restart_events: Deque[Any] = field(default_factory=deque)
    search_phases: Deque[str] = field(default_factory=deque)
    acceptance_decisions: Deque[bool] = field(default_factory=deque)
    improvement_history: Deque[float] = field(default_factory=deque)
    runtime_checkpoints: Deque[float] = field(default_factory=deque)

    _DEQUE_FIELDS: Tuple[str, ...] = (
        "objective_trajectory",
        "incumbent_trajectory",
        "best_trajectory",
        "destroy_history",
        "repair_history",
        "operator_pairs",
        "neighborhood_sizes",
        "restart_events",
        "search_phases",
        "acceptance_decisions",
        "improvement_history",
        "runtime_checkpoints",
    )

    def __post_init__(self) -> None:
        for attr in self._DEQUE_FIELDS:
            setattr(self, attr, deque(getattr(self, attr), maxlen=self.max_length))

    def append(
        self,
        *,
        iteration: Any,
        objective: Optional[float],
        incumbent: Optional[float],
        best: Optional[float],
        destroy: str,
        repair: str,
        neighborhood_size: Optional[float],
        phase: Optional[str],
        accepted: bool,
        improvement: float,
    ) -> None:
        if objective is not None:
            self.objective_trajectory.append((iteration, objective))
        if incumbent is not None:
            self.incumbent_trajectory.append((iteration, incumbent))
        if best is not None:
            self.best_trajectory.append((iteration, best))
        self.destroy_history.append(destroy)
        self.repair_history.append(repair)
        self.operator_pairs.append((destroy, repair))
        if neighborhood_size is not None:
            self.neighborhood_sizes.append(neighborhood_size)
        if phase is not None:
            self.search_phases.append(phase)
        self.acceptance_decisions.append(bool(accepted))
        self.improvement_history.append(improvement)

    def record_restart(self, iteration: Any) -> None:
        self.restart_events.append(iteration)

    def checkpoint_runtime(self, elapsed: float) -> None:
        self.runtime_checkpoints.append(elapsed)

    def export(self, detail: str = "full") -> Dict[str, Any]:
        if detail == "compact":
            return {
                "objective_trajectory_length": len(self.objective_trajectory),
                "restart_events": len(self.restart_events),
            }
        return {name: list(getattr(self, name)) for name in self._DEQUE_FIELDS}


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------


class DiagnosticsManager:
    """Optional, low-overhead capture of external solver diagnostics.

    Disabled by default (:attr:`enabled` False): :meth:`capture`
    becomes a no-op, so callers can unconditionally report diagnostics
    (operator rankings, adaptive weights, probabilities, acceptance
    thresholds, water levels, convergence metrics, cache statistics,
    etc.) without incurring overhead unless diagnostics are enabled.
    """

    def __init__(self, enabled: bool = False) -> None:
        self.enabled = enabled
        self._snapshots: List[Dict[str, Any]] = []

    def capture(self, iteration: Any, **payload: Any) -> None:
        if not self.enabled:
            return
        self._snapshots.append({"iteration": iteration, **payload})

    def latest(self) -> Optional[Dict[str, Any]]:
        return self._snapshots[-1] if self._snapshots else None

    def export(self) -> Dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        return {"enabled": True, "snapshots": list(self._snapshots)}


# ---------------------------------------------------------------------------
# SearchStatistics
# ---------------------------------------------------------------------------


@dataclass
class SearchStatistics:
    """Orchestrates search telemetry collection, aggregation, and export.

    The seven fields below, and the behavior of ``record()``,
    ``to_dict()``, ``to_json()``, and ``to_csv()``, are unchanged from
    the original implementation. Everything below the legacy fields is
    additive: richer, incrementally-maintained analytics delegated to
    focused internal components rather than implemented inline.
    """

    # --- Legacy public fields: unchanged name, type, order, defaults ---
    objective_history: list = field(default_factory=list)
    operator_usage: dict = field(default_factory=dict)
    operator_success: dict = field(default_factory=dict)
    improvements: list = field(default_factory=list)
    best_iteration: int = 0
    stagnation_periods: list = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    # --- New, additive configuration and components ---
    config: SearchStatisticsConfig = field(default_factory=SearchStatisticsConfig)
    history: SearchHistory = field(init=False, repr=False)
    operators: OperatorStatistics = field(init=False, repr=False)
    objective_analytics: ObjectiveAnalytics = field(init=False, repr=False)
    acceptance: AcceptanceAnalytics = field(init=False, repr=False)
    improvement: ImprovementTracker = field(init=False, repr=False)
    stagnation: StagnationTracker = field(init=False, repr=False)
    runtime_stats: RuntimeStatistics = field(init=False, repr=False)
    neighborhood: NeighborhoodStatistics = field(init=False, repr=False)
    phases: PhaseStatistics = field(init=False, repr=False)
    restarts: RestartStatistics = field(init=False, repr=False)
    diagnostics: DiagnosticsManager = field(init=False, repr=False)

    def __post_init__(self) -> None:
        window = self.config.history.moving_window
        self.history = SearchHistory(max_length=self.config.history.max_length)
        self.operators = OperatorStatistics()
        self.objective_analytics = ObjectiveAnalytics(window)
        self.acceptance = AcceptanceAnalytics(window)
        self.improvement = ImprovementTracker(window)
        self.stagnation = StagnationTracker(self.config.history.max_length)
        self.runtime_stats = RuntimeStatistics()
        self.neighborhood = NeighborhoodStatistics(window)
        self.phases = PhaseStatistics()
        self.restarts = RestartStatistics()
        self.diagnostics = DiagnosticsManager(self.config.diagnostics.enabled)

    # -- Recording ----------------------------------------------------

    def record(
        self,
        it: Any,
        obj: Optional[float],
        destroy: str,
        repair: str,
        improvement: float,
        accepted: bool,
        *,
        destroy_runtime: Optional[float] = None,
        repair_runtime: Optional[float] = None,
        evaluation_runtime: Optional[float] = None,
        acceptance_runtime: Optional[float] = None,
        neighborhood_size: Optional[float] = None,
        phase: Optional[str] = None,
        incumbent: Optional[float] = None,
        best: Optional[float] = None,
    ) -> None:
        """Record the outcome of one ALNS iteration.

        Args:
            it: Iteration index (stored as-is, exactly as before).
            obj: The iteration's objective value.
            destroy: Name of the destroy operator used.
            repair: Name of the repair operator used.
            improvement: Objective improvement (positive), deterioration
                (negative), or ``0`` for equal-quality candidates --
                identical semantics to the original implementation.
            accepted: Whether the candidate was accepted.
            destroy_runtime: Optional seconds spent in the destroy step.
            repair_runtime: Optional seconds spent in the repair step.
            evaluation_runtime: Optional seconds spent evaluating the
                candidate.
            acceptance_runtime: Optional seconds spent in acceptance
                decision-making.
            neighborhood_size: Optional destroy-neighborhood size.
            phase: Optional current search phase name (e.g.
                ``"intensification"``).
            incumbent: Optional current incumbent objective.
            best: Optional current best-known objective; if omitted and
                ``improvement > 0``, ``obj`` is used as the new best.

        All keyword-only arguments are optional and purely additive;
        omitting all of them reproduces the original implementation's
        behavior exactly, including for the seven legacy public fields.
        """
        obj = _finite_or_none(obj)
        improvement = _finite_or(improvement)
        destroy_runtime = _validate_runtime(destroy_runtime, "destroy")
        repair_runtime = _validate_runtime(repair_runtime, "repair")
        evaluation_runtime = _validate_runtime(evaluation_runtime, "evaluation")
        acceptance_runtime = _validate_runtime(acceptance_runtime, "acceptance")

        # --- legacy fields: identical semantics to the original ---
        self.objective_history.append((it, obj))
        self.improvements.append(improvement)
        for name in (destroy, repair):
            self.operator_usage[name] = self.operator_usage.get(name, 0) + 1
        if accepted:
            for name in (destroy, repair):
                self.operator_success[name] = self.operator_success.get(name, 0) + 1
        if improvement > 0:
            self.best_iteration = it

        # Per-operator counters feed the pair-runtime logging line in
        # the solver's update_statistics(), so keep these even in
        # lightweight mode -- they're already O(1) per call.
        self.operators.record(destroy, repair, improvement, accepted, destroy_runtime, repair_runtime)

        if self.config.lightweight:
            return

        # --- expanded analytics (skipped in lightweight mode) ---
        self.objective_analytics.update(obj)
        self.acceptance.record(accepted, improvement)
        self.improvement.record(it, improvement)
        self.stagnation.record(improvement > 0)
        self.phases.record(phase, destroy, repair, accepted, improvement)
        self.neighborhood.record(neighborhood_size)
        self.history.append(
            iteration=it,
            objective=obj,
            incumbent=incumbent,
            best=best if best is not None else (obj if improvement > 0 else None),
            destroy=destroy,
            repair=repair,
            neighborhood_size=neighborhood_size,
            phase=phase,
            accepted=accepted,
            improvement=improvement,
        )
        for category, duration in (
            ("destroy", destroy_runtime),
            ("repair", repair_runtime),
            ("evaluation", evaluation_runtime),
            ("acceptance", acceptance_runtime),
        ):
            if duration is not None:
                self.runtime_stats.record(category, duration)

    def record_restart(self, iteration: Any, strategy: Optional[str] = None, objective: Optional[float] = None) -> None:
        """Record a restart event. Purely additive; not required for
        the legacy per-iteration ``record()`` workflow."""
        self.restarts.record_restart(iteration, strategy, objective)
        self.history.record_restart(iteration)

    def record_recovery(self, iteration: Any, objective: Optional[float] = None) -> None:
        """Record that the search has recovered following the most
        recent restart, closing out its recovery-duration measurement."""
        self.restarts.record_recovery(iteration, objective)
        self.stagnation.record_restart_recovery()

    def record_runtime_checkpoint(self, elapsed: float) -> None:
        """Record a coarse-grained runtime checkpoint (e.g. per epoch)."""
        elapsed = _validate_runtime(elapsed, "checkpoint")
        if elapsed is not None:
            self.history.checkpoint_runtime(elapsed)

    def capture_diagnostics(self, iteration: Any, **payload: Any) -> None:
        """Capture an optional diagnostics snapshot (no-op unless
        diagnostics are enabled via :class:`DiagnosticsConfig`)."""
        self.diagnostics.capture(iteration, **payload)

    # -- Export ---------------------------------------------------------

    def to_dict(self, *, detail: Optional[str] = None) -> Dict[str, Any]:
        """Export all statistics as a plain dictionary.

        The original keys (``objective_history``, ``operator_usage``,
        ``operator_success``, ``improvements``, ``best_iteration``,
        ``stagnation_periods``, ``started``, ``runtime``,
        ``average_improvement``) are present with identical values and
        semantics to the original implementation. Additional keys hold
        the expanded analytics.

        Args:
            detail: ``"full"`` or ``"compact"``; defaults to the
                configured :attr:`SearchStatisticsConfig.export.detail`.
        """
        detail = detail or self.config.export.detail
        runtime_elapsed = time.monotonic() - self.started
        average_improvement = sum(self.improvements) / max(1, len(self.improvements))

        result: Dict[str, Any] = {
            "objective_history": list(self.objective_history),
            "operator_usage": dict(self.operator_usage),
            "operator_success": dict(self.operator_success),
            "improvements": list(self.improvements),
            "best_iteration": self.best_iteration,
            "stagnation_periods": list(self.stagnation_periods),
            "started": self.started,
            "runtime": runtime_elapsed,
            "average_improvement": average_improvement,
        }

        if detail == "compact":
            result["operators"] = self.operators.export()
            result["acceptance"] = self.acceptance.export()
            return result

        result["objective_analytics"] = self.objective_analytics.export()
        result["acceptance"] = self.acceptance.export()
        result["improvement"] = self.improvement.export()
        result["stagnation"] = self.stagnation.export()
        result["operators"] = self.operators.export()
        result["operator_rankings"] = self.operators.rankings()
        result["runtime_breakdown"] = self.runtime_stats.export()
        result["neighborhood"] = self.neighborhood.export()
        result["phases"] = self.phases.export()
        result["restarts"] = self.restarts.export()
        result["history"] = self.history.export(detail="full")
        result["diagnostics"] = self.diagnostics.export()
        result["config"] = self._config_summary()
        return result

    def _config_summary(self) -> Dict[str, Any]:
        return {
            "history_max_length": self.config.history.max_length,
            "moving_window": self.config.history.moving_window,
            "export_detail": self.config.export.detail,
            "diagnostics_enabled": self.config.diagnostics.enabled,
        }

    def to_json(self, path: Optional[str] = None, *, detail: Optional[str] = None) -> str:
        """Serialize :meth:`to_dict` to a JSON string, optionally writing
        it to ``path``. Behavior for ``to_json()`` and ``to_json(path)``
        is unchanged from the original implementation."""
        serialized = json.dumps(self.to_dict(detail=detail), default=_json_default)
        if path:
            with open(path, "w", encoding="utf8") as handle:
                handle.write(serialized)
        return serialized

    def to_csv(self, path: str, *, sections: Optional[Sequence[str]] = None) -> None:
        """Write the objective history to CSV at ``path``.

        With no ``sections`` argument (the default) this reproduces the
        original output exactly: a two-column ``iteration,objective``
        table of the full objective history. Passing ``sections``
        (any of ``"operators"``, ``"acceptance"``, ``"restarts"``)
        additionally appends structured blocks below the original
        table.
        """
        with open(path, "w", newline="", encoding="utf8") as handle:
            writer = csv.writer(handle)
            writer.writerows([["iteration", "objective"], *self.objective_history])
            if sections:
                for section in sections:
                    writer.writerow([])
                    self._write_csv_section(writer, section)

    def _write_csv_section(self, writer: "csv._writer", section: str) -> None:
        if section == "operators":
            writer.writerow(["operator_type", "name", "executions", "successes", "acceptance_rate", "cumulative_reward"])
            for kind, table in (("destroy", self.operators.destroy), ("repair", self.operators.repair)):
                for name, record in table.items():
                    writer.writerow(
                        [kind, name, record.executions, record.successes, record.acceptance_rate, record.cumulative_reward]
                    )
        elif section == "acceptance":
            writer.writerow(["metric", "value"])
            for key, value in self.acceptance.export().items():
                writer.writerow([key, value])
        elif section == "restarts":
            writer.writerow(["iteration", "strategy", "objective_after_restart"])
            for it, strategy, objective in zip(
                self.restarts.iterations, self.restarts.strategies, self.restarts.objective_after_restart
            ):
                writer.writerow([it, strategy, objective])
        else:
            raise SearchStatisticsError(f"unknown CSV export section: {section!r}")