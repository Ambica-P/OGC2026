"""Single owner of adaptive operator learning for the entire optimisation framework.

This module implements a competition-grade adaptive learning engine for
ALNS-style operator adaptation.  **All** reward computation, reward
aggregation, operator-score updates, and adaptive weight/probability
updates are centralised here.  Other modules (destroy/repair operators,
acceptance criteria, high-level search loop) **must not** duplicate
reward logic; they should request weight updates solely through this
module's public API.

The public surface (:class:`OperatorScore` and :class:`AdaptiveWeightManager`,
including the ``record()``, ``update()`` and ``weight()`` methods) is fully
backward compatible with prior revisions: existing call sites continue to
work unmodified, and the default configuration reproduces the exact numeric
behaviour of the original exponentially-smoothed implementation.

Key design principles
---------------------
* **Stateless operators** – operators themselves carry no learning state;
  all adaptive state lives inside :class:`AdaptiveWeightManager` (via the
  :class:`OperatorScore` records it owns).
* **Separation of concerns** – operator adaptation is completely decoupled
  from destroy/repair logic and from acceptance criteria.  This module
  neither knows nor cares *how* a move is generated or accepted; it only
  observes outcomes.
* **Extensible, swappable internals** – learning is decomposed into small,
  focused, swappable collaborators (reward computation, normalisation,
  weight update, exploration, credit assignment, scheduling).  Every
  collaborator is configured through :class:`AdaptiveLearningConfig` and
  injected into :class:`AdaptiveWeightManager`.  Defaults reproduce the
  historical behaviour; richer adaptive capabilities are opt-in.

Internally, the learning pipeline is:
1. **Reward** – :class:`RewardPolicy` computes a raw reward from the
   outcome (improvement, acceptance, search context).
2. **Normalisation** – :class:`NormalizationStrategy` maps the raw reward
   into a bounded, comparable range.
3. **Credit assignment** – :class:`CreditAssignmentPolicy` determines
   *when* the reward is actually applied (immediate, delayed, cumulative,
   discounted).
4. **Statistics update** – :class:`OperatorScore` accumulates all
   per‑operator counters and reward tracks.
5. **Weight update** – :class:`WeightUpdatePolicy` computes the new weight
   for each operator when ``update()`` is called.
6. **Probability shaping** – :class:`ExplorationPolicy` and
   :class:`ProbabilityPolicy` produce the final selection probabilities
   while preserving a non‑trivial exploration floor.
7. **Update scheduling** – :class:`UpdateScheduler` decides when
   ``update()`` should fire (exposed via the convenience method
   ``maybe_update()``).

All of these are bundled into :class:`AdaptiveLearningConfig` and injected
into :class:`AdaptiveWeightManager` with defaults that reproduce the
historical behaviour; callers who want the richer adaptive capabilities
can supply their own strategy objects or subclass the extension points
without touching ``AdaptiveWeightManager`` itself.
"""

from __future__ import annotations

import math
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "OperatorScore",
    "AdaptiveWeightManager",
    "AdaptiveLearningConfig",
    "SearchContext",
    "RewardComponent",
    "RewardPolicy",
    "DefaultRewardPolicy",
    "NormalizationMethod",
    "NormalizationStrategy",
    "UpdateMethod",
    "WeightUpdatePolicy",
    "ExplorationMethod",
    "ExplorationPolicy",
    "ProbabilityPolicy",
    "CreditAssignmentMethod",
    "CreditAssignmentPolicy",
    "UpdateScheduleMethod",
    "UpdateScheduler",
]


# --------------------------------------------------------------------------
# Numerical robustness helpers
# --------------------------------------------------------------------------

_EPS = 1e-12
_MIN_WEIGHT = 1e-9
_MAX_WEIGHT = 1e9


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp ``value`` into ``[lo, hi]``, coercing NaN/inf to a safe bound."""
    if value != value:  # NaN check without importing math for the hot path
        return lo
    if value == float("inf"):
        return hi
    if value == float("-inf"):
        return lo
    return max(lo, min(hi, value))


def _safe_div(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Division that never raises and never yields NaN/inf."""
    if denominator == 0 or denominator != denominator:
        return default
    result = numerator / denominator
    if result != result or result in (float("inf"), float("-inf")):
        return default
    return result


def _validate_probability(value: float) -> float:
    """Clamp a probability into ``[0, 1]``, guarding against NaN/negatives."""
    return _clamp(value, 0.0, 1.0)


def _validate_learning_rate(rate: float) -> float:
    if rate != rate or rate < 0.0 or rate > 1.0:
        raise ValueError(f"learning_rate must lie in [0, 1], got {rate!r}")
    return rate


# --------------------------------------------------------------------------
# Search context
# --------------------------------------------------------------------------


@dataclass
class SearchContext:
    """Optional search information a :class:`RewardPolicy` may consult.

    Every field is optional; reward computation degrades gracefully to
    outcome-only signals (improvement/acceptance/feasibility) whenever
    context is unavailable, preserving compatibility with callers that
    never supply one.
    """

    search_phase: Optional[str] = None
    neighborhood_size: Optional[float] = None
    restart_count: Optional[int] = None
    stagnation: Optional[int] = None
    acceptance_ratio: Optional[float] = None
    improvement_ratio: Optional[float] = None
    elapsed_runtime: Optional[float] = None
    search_progress: Optional[float] = None
    is_new_global_best: bool = False
    is_new_incumbent: bool = False
    feasible: bool = True
    successful_repair: bool = True
    diversity_delta: float = 0.0
    triggered_by_restart: bool = False


# --------------------------------------------------------------------------
# Reward framework
# --------------------------------------------------------------------------


class RewardComponent(str, Enum):
    """Individual signals that can contribute to an operator's reward.

    This enumeration is the single source of truth for reward signals
    used by the adaptive engine.  Other modules must not define their
    own reward component lists.
    """

    GLOBAL_BEST_IMPROVEMENT = "global_best_improvement"
    INCUMBENT_IMPROVEMENT = "incumbent_improvement"
    ACCEPTED_IMPROVEMENT = "accepted_improvement"
    ACCEPTED_WORSENING = "accepted_worsening"
    FEASIBLE_REPAIR = "feasible_repair"
    SUCCESSFUL_REPAIR = "successful_repair"
    DIVERSITY_IMPROVEMENT = "diversity_improvement"
    RESTART_CONTRIBUTION = "restart_contribution"
    SEARCH_PHASE_CONTRIBUTION = "search_phase_contribution"


DEFAULT_REWARD_WEIGHTS: Dict[RewardComponent, float] = {
    RewardComponent.GLOBAL_BEST_IMPROVEMENT: 3.0,
    RewardComponent.INCUMBENT_IMPROVEMENT: 2.0,
    RewardComponent.ACCEPTED_IMPROVEMENT: 1.5,
    RewardComponent.ACCEPTED_WORSENING: 0.5,
    RewardComponent.FEASIBLE_REPAIR: 0.2,
    RewardComponent.SUCCESSFUL_REPAIR: 0.2,
    RewardComponent.DIVERSITY_IMPROVEMENT: 0.3,
    RewardComponent.RESTART_CONTRIBUTION: 0.4,
    RewardComponent.SEARCH_PHASE_CONTRIBUTION: 0.1,
}


class RewardPolicy(ABC):
    """Extension point computing a raw (pre-normalisation) reward."""

    @abstractmethod
    def compute(
        self,
        improvement: float,
        accepted: bool,
        context: Optional[SearchContext],
        config: "AdaptiveLearningConfig",
    ) -> float:
        """Return the raw reward for one recorded operator outcome."""


class DefaultRewardPolicy(RewardPolicy):
    """Weighted combination of configurable reward components.

    Avoids letting raw objective differences dominate learning: the
    magnitude of ``improvement`` only gates whether the
    accepted-improvement / accepted-worsening components fire, it is not
    added into the reward directly. Component weights are supplied via
    ``AdaptiveLearningConfig.reward_weights``.
    """

    def compute(self, improvement, accepted, context, config):
        weights = config.reward_weights or DEFAULT_REWARD_WEIGHTS
        reward = 0.0
        ctx = context or SearchContext()

        if ctx.is_new_global_best:
            reward += weights.get(RewardComponent.GLOBAL_BEST_IMPROVEMENT, 0.0)
        if ctx.is_new_incumbent:
            reward += weights.get(RewardComponent.INCUMBENT_IMPROVEMENT, 0.0)
        if accepted and improvement > 0:
            reward += weights.get(RewardComponent.ACCEPTED_IMPROVEMENT, 0.0)
        if accepted and improvement <= 0:
            reward += weights.get(RewardComponent.ACCEPTED_WORSENING, 0.0)
        if ctx.feasible:
            reward += weights.get(RewardComponent.FEASIBLE_REPAIR, 0.0)
        if ctx.successful_repair:
            reward += weights.get(RewardComponent.SUCCESSFUL_REPAIR, 0.0)
        if ctx.diversity_delta > 0:
            reward += weights.get(RewardComponent.DIVERSITY_IMPROVEMENT, 0.0) * min(
                1.0, ctx.diversity_delta
            )
        if ctx.triggered_by_restart:
            reward += weights.get(RewardComponent.RESTART_CONTRIBUTION, 0.0)
        if ctx.search_phase:
            reward += weights.get(RewardComponent.SEARCH_PHASE_CONTRIBUTION, 0.0)

        return reward


# --------------------------------------------------------------------------
# Reward normalisation
# --------------------------------------------------------------------------


class NormalizationMethod(str, Enum):
    """Selects a :class:`NormalizationStrategy` via configuration."""

    MIN_MAX = "min_max"
    Z_SCORE = "z_score"
    RUNNING_MEAN = "running_mean"
    EXPONENTIAL_MOVING = "exponential_moving"
    PERCENTILE_CLIPPING = "percentile_clipping"
    NONE = "none"


class _SlidingMinMax:
    """O(1)-amortized running min/max over a fixed-size trailing window.

    Classic monotonic-deque sliding-window extremum algorithm: each push
    is O(1) amortized (each value is pushed/popped from the monotonic
    deques at most once over its lifetime in the window), replacing a
    naive ``min(history)``/``max(history)`` rescan -- which is O(window)
    -- on every single call.
    """

    __slots__ = ("_maxlen", "_count", "_min_deque", "_max_deque")

    def __init__(self, maxlen: int):
        self._maxlen = max(1, maxlen)
        self._count = 0
        self._min_deque: Deque[Tuple[int, float]] = deque()
        self._max_deque: Deque[Tuple[int, float]] = deque()

    def push(self, value: float) -> None:
        idx = self._count
        self._count += 1
        while self._min_deque and self._min_deque[-1][1] >= value:
            self._min_deque.pop()
        self._min_deque.append((idx, value))
        while self._max_deque and self._max_deque[-1][1] <= value:
            self._max_deque.pop()
        self._max_deque.append((idx, value))
        expired = idx - self._maxlen
        if self._min_deque[0][0] <= expired:
            self._min_deque.popleft()
        if self._max_deque[0][0] <= expired:
            self._max_deque.popleft()

    @property
    def minimum(self) -> float:
        return self._min_deque[0][1] if self._min_deque else 0.0

    @property
    def maximum(self) -> float:
        return self._max_deque[0][1] if self._max_deque else 0.0


class NormalizationStrategy(ABC):
    """Extension point mapping a raw reward into a bounded, comparable range.

    Each strategy maintains its own bounded window of recent raw rewards
    (never unbounded) so a single very large improvement cannot
    permanently dominate the learned weights.
    """

    def __init__(self, window: int = 200):
        self._history: Deque[float] = deque(maxlen=max(1, window))

    def _push(self, raw: float) -> None:
        self._history.append(raw)

    @abstractmethod
    def normalize(self, raw: float) -> float:
        """Return the normalised reward for ``raw``."""


class MinMaxNormalization(NormalizationStrategy):
    """Min-max normalisation using an O(1)-amortized sliding extremum.

    Behaviourally equivalent to rescanning the trailing window for
    ``min``/``max`` on every call, but does not pay an O(window) cost
    per ``record()`` -- this is the *default* normalization method, so
    it runs on every accepted/rejected iteration and is hot-path code.
    """

    def __init__(self, window: int = 200):
        super().__init__(window)
        self._extrema = _SlidingMinMax(window)

    def normalize(self, raw: float) -> float:
        self._extrema.push(raw)
        lo, hi = self._extrema.minimum, self._extrema.maximum
        if hi <= lo:
            return 0.0 if raw == 0.0 else 1.0
        return _clamp((raw - lo) / (hi - lo), 0.0, 1.0)


class ZScoreNormalization(NormalizationStrategy):
    def normalize(self, raw: float) -> float:
        self._push(raw)
        n = len(self._history)
        mean = sum(self._history) / n
        variance = sum((v - mean) ** 2 for v in self._history) / n
        std = math.sqrt(variance)
        if std < _EPS:
            return 0.0
        z = (raw - mean) / std
        return _clamp(z / 3.0, -1.0, 1.0)  # squash to roughly [-1, 1]


class RunningMeanNormalization(NormalizationStrategy):
    """Centers the reward against its running mean without rescaling spread."""

    def normalize(self, raw: float) -> float:
        self._push(raw)
        mean = sum(self._history) / len(self._history)
        return raw - mean


class ExponentialMovingNormalization(NormalizationStrategy):
    """Normalises against an exponentially decaying mean and spread."""

    def __init__(self, window: int = 200, alpha: float = 0.1):
        super().__init__(window)
        self._alpha = alpha
        self._mean: Optional[float] = None
        self._var: float = 0.0

    def normalize(self, raw: float) -> float:
        if self._mean is None:
            self._mean = raw
            return 0.0
        delta = raw - self._mean
        self._mean += self._alpha * delta
        self._var = (1 - self._alpha) * (self._var + self._alpha * delta * delta)
        std = math.sqrt(self._var)
        if std < _EPS:
            return 0.0
        return _clamp(delta / std / 3.0, -1.0, 1.0)


class PercentileClippingNormalization(NormalizationStrategy):
    """Min-max normalisation after clipping outliers past a percentile band.

    A full ``sorted(window)`` on every call is an O(n log n) operation
    on the hot path (n up to ``normalization_window``, default 200).
    Percentile bounds move slowly relative to the reward signal itself,
    so the sort is refreshed only every ``resort_interval`` pushes and
    reused in between -- an approximation of the exact windowed
    percentile that trades negligible staleness for avoiding a sort on
    (nearly) every iteration.
    """

    def __init__(
        self,
        window: int = 200,
        lower_percentile: float = 0.05,
        upper_percentile: float = 0.95,
        resort_interval: int = 20,
    ):
        super().__init__(window)
        self._lower = lower_percentile
        self._upper = upper_percentile
        self._resort_interval = max(1, resort_interval)
        self._pushes_since_sort = 0
        self._cached_lo = 0.0
        self._cached_hi = 0.0

    def _refresh_bounds(self) -> None:
        ordered = sorted(self._history)
        n = len(ordered)
        lo_idx = min(n - 1, max(0, int(self._lower * (n - 1))))
        hi_idx = min(n - 1, max(0, int(self._upper * (n - 1))))
        self._cached_lo, self._cached_hi = ordered[lo_idx], ordered[hi_idx]
        self._pushes_since_sort = 0

    def normalize(self, raw: float) -> float:
        self._push(raw)
        if self._pushes_since_sort >= self._resort_interval or not self._history:
            self._refresh_bounds()
        else:
            self._pushes_since_sort += 1
        lo, hi = self._cached_lo, self._cached_hi
        clipped = _clamp(raw, lo, hi)
        if hi <= lo:
            return 0.0
        return _clamp((clipped - lo) / (hi - lo), 0.0, 1.0)


class NoNormalization(NormalizationStrategy):
    def normalize(self, raw: float) -> float:
        return raw


def build_normalization_strategy(config: "AdaptiveLearningConfig") -> NormalizationStrategy:
    method = config.normalization_method
    window = config.normalization_window
    if method == NormalizationMethod.MIN_MAX:
        return MinMaxNormalization(window)
    if method == NormalizationMethod.Z_SCORE:
        return ZScoreNormalization(window)
    if method == NormalizationMethod.RUNNING_MEAN:
        return RunningMeanNormalization(window)
    if method == NormalizationMethod.EXPONENTIAL_MOVING:
        return ExponentialMovingNormalization(window)
    if method == NormalizationMethod.PERCENTILE_CLIPPING:
        return PercentileClippingNormalization(window)
    return NoNormalization(window)


# --------------------------------------------------------------------------
# Weight update policies
# --------------------------------------------------------------------------


class UpdateMethod(str, Enum):
    """Selects a :class:`WeightUpdatePolicy` via configuration."""

    EXPONENTIAL_MOVING_AVERAGE = "ema"
    REACTION_FACTOR = "reaction_factor"
    ADAPTIVE_PURSUIT = "adaptive_pursuit"
    PROBABILITY_MATCHING = "probability_matching"
    REINFORCEMENT_LEARNING = "reinforcement_learning"


class WeightUpdatePolicy(ABC):
    """Extension point computing a single operator's next weight.

    Implementations receive the operator's full :class:`OperatorScore`
    (already incrementally maintained by ``record()``) plus the shared
    :class:`AdaptiveLearningConfig`, and return the new weight. Weights
    are always clamped to ``[_MIN_WEIGHT, _MAX_WEIGHT]`` by the caller.
    """

    @abstractmethod
    def compute(self, record: "OperatorScore", config: "AdaptiveLearningConfig") -> float:
        """Return the updated weight for ``record``."""


class ExponentialMovingAverageUpdate(WeightUpdatePolicy):
    """Reproduces the original update formula exactly.

    ``target = success_rate * (1 + average_improvement)``;
    ``new_weight = (1 - learning_rate) * weight + learning_rate * target``.
    This is the default policy, guaranteeing byte-for-byte numeric
    backward compatibility with the historical implementation.
    """

    def compute(self, record, config):
        success_rate = _safe_div(record.successes, record.attempts)
        target = success_rate * (1.0 + record.average_improvement)
        return (1.0 - config.learning_rate) * record.score + config.learning_rate * target


class ReactionFactorUpdate(WeightUpdatePolicy):
    """Blends toward the smoothed reward using a configurable reaction factor."""

    def compute(self, record, config):
        rho = config.reaction_factor
        return (1.0 - rho) * record.score + rho * (1.0 + record.ema_reward)


class AdaptivePursuitUpdate(WeightUpdatePolicy):
    """Pursues the operator's smoothed reward, pushing weight toward it."""

    def compute(self, record, config):
        rate = config.adaptive_pursuit_rate
        target = max(0.0, 1.0 + record.ema_reward)
        return record.score + rate * (target - record.score)


class ProbabilityMatchingUpdate(WeightUpdatePolicy):
    """Weight tracks the operator's relative share of cumulative reward."""

    def compute(self, record, config):
        target = 1.0 + _safe_div(record.cumulative_reward, max(1, record.attempts))
        return (1.0 - config.learning_rate) * record.score + config.learning_rate * target


class ReinforcementLearningUpdate(WeightUpdatePolicy):
    """A simple TD(0)-style update toward the last observed reward."""

    def compute(self, record, config):
        alpha = config.learning_rate
        return record.score + alpha * (record.last_reward - record.score)


_UPDATE_POLICIES: Dict[str, Callable[[], WeightUpdatePolicy]] = {
    UpdateMethod.EXPONENTIAL_MOVING_AVERAGE.value: ExponentialMovingAverageUpdate,
    UpdateMethod.REACTION_FACTOR.value: ReactionFactorUpdate,
    UpdateMethod.ADAPTIVE_PURSUIT.value: AdaptivePursuitUpdate,
    UpdateMethod.PROBABILITY_MATCHING.value: ProbabilityMatchingUpdate,
    UpdateMethod.REINFORCEMENT_LEARNING.value: ReinforcementLearningUpdate,
}


def build_update_policy(config: "AdaptiveLearningConfig") -> WeightUpdatePolicy:
    factory = _UPDATE_POLICIES.get(config.update_method)
    return factory() if factory else ExponentialMovingAverageUpdate()


# --------------------------------------------------------------------------
# Exploration and probability management
# --------------------------------------------------------------------------


class ExplorationMethod(str, Enum):
    """Selects an :class:`ExplorationPolicy` via configuration."""

    MINIMUM_FLOOR = "minimum_floor"
    EPSILON_GREEDY = "epsilon_greedy"
    SOFTMAX = "softmax"
    ADAPTIVE = "adaptive"


class ExplorationPolicy(ABC):
    """Extension point shaping a raw probability distribution over operators.

    Guarantees every operator retains non-trivial probability mass so
    operators never permanently disappear from the search, regardless of
    how poorly they have scored historically.
    """

    @abstractmethod
    def shape(
        self, scores: Dict[str, "OperatorScore"], config: "AdaptiveLearningConfig"
    ) -> Dict[str, float]:
        """Return a name -> raw (not necessarily normalised) probability map."""


class MinimumFloorExploration(ExplorationPolicy):
    """Proportional-to-weight distribution with a hard minimum floor."""

    def shape(self, scores, config):
        floor = config.minimum_exploration_probability
        weights = {name: max(_EPS, rec.score) for name, rec in scores.items()}
        total = sum(weights.values())
        return {name: floor + (1.0 - floor * len(weights)) * (w / total) for name, w in weights.items()}


class EpsilonGreedyExploration(ExplorationPolicy):
    """With probability epsilon, uniform; otherwise concentrated on the best."""

    def shape(self, scores, config):
        if not scores:
            return {}
        epsilon = config.epsilon
        n = len(scores)
        best_name = max(scores, key=lambda name: scores[name].score)
        result = {}
        for name in scores:
            uniform_share = epsilon / n
            result[name] = uniform_share + ((1.0 - epsilon) if name == best_name else 0.0)
        return result


class SoftmaxExploration(ExplorationPolicy):
    """Boltzmann distribution over weights, tempered by ``softmax_temperature``."""

    def shape(self, scores, config):
        temperature = max(_EPS, config.softmax_temperature)
        exp_values = {name: math.exp(_clamp(rec.score / temperature, -50.0, 50.0)) for name, rec in scores.items()}
        total = sum(exp_values.values())
        if total <= _EPS:
            n = len(scores) or 1
            return {name: 1.0 / n for name in scores}
        return {name: v / total for name, v in exp_values.items()}


class AdaptiveExploration(ExplorationPolicy):
    """Floor grows with each operator's own failure streak (starvation guard)."""

    def __init__(self) -> None:
        self._base = MinimumFloorExploration()

    def shape(self, scores, config):
        base = self._base.shape(scores, config)
        adjusted = {}
        for name, rec in scores.items():
            boost = min(0.5, 0.02 * rec.consecutive_failures)
            adjusted[name] = base.get(name, 0.0) + boost
        total = sum(adjusted.values()) or 1.0
        return {name: v / total for name, v in adjusted.items()}


_EXPLORATION_POLICIES: Dict[str, Callable[[], ExplorationPolicy]] = {
    ExplorationMethod.MINIMUM_FLOOR.value: MinimumFloorExploration,
    ExplorationMethod.EPSILON_GREEDY.value: EpsilonGreedyExploration,
    ExplorationMethod.SOFTMAX.value: SoftmaxExploration,
    ExplorationMethod.ADAPTIVE.value: AdaptiveExploration,
}


def build_exploration_policy(config: "AdaptiveLearningConfig") -> ExplorationPolicy:
    factory = _EXPLORATION_POLICIES.get(config.exploration_method)
    return factory() if factory else MinimumFloorExploration()


class ProbabilityPolicy(ABC):
    """Extension point turning a raw exploration distribution into stored,
    numerically valid, temporally smoothed operator probabilities."""

    @abstractmethod
    def compute(
        self, scores: Dict[str, "OperatorScore"], config: "AdaptiveLearningConfig"
    ) -> Dict[str, float]:
        """Compute and persist ``current_probability`` on each record.

        Returns the same name -> probability mapping for convenience.
        """


class DefaultProbabilityPolicy(ProbabilityPolicy):
    """Clips, smooths against the previous probability, and renormalises."""

    def __init__(self, exploration_policy: Optional[ExplorationPolicy] = None):
        self._exploration_policy = exploration_policy

    def compute(self, scores, config):
        if not scores:
            return {}
        exploration = self._exploration_policy or build_exploration_policy(config)
        raw = exploration.shape(scores, config)

        floor = config.minimum_exploration_probability
        ceiling = config.maximum_exploration_probability
        smoothing = config.probability_smoothing

        smoothed: Dict[str, float] = {}
        for name, rec in scores.items():
            candidate = _clamp(raw.get(name, 0.0), floor, ceiling)
            previous = rec.current_probability if rec.current_probability > 0 else candidate
            smoothed[name] = smoothing * candidate + (1.0 - smoothing) * previous

        total = sum(smoothed.values())
        if total <= _EPS:
            n = len(scores)
            normalized = {name: 1.0 / n for name in scores}
        else:
            normalized = {name: _validate_probability(v / total) for name, v in smoothed.items()}

        for name, prob in normalized.items():
            scores[name].current_probability = prob
        return normalized


# --------------------------------------------------------------------------
# Credit assignment
# --------------------------------------------------------------------------


class CreditAssignmentMethod(str, Enum):
    """Selects a :class:`CreditAssignmentPolicy` via configuration."""

    IMMEDIATE = "immediate"
    DELAYED = "delayed"
    CUMULATIVE = "cumulative"
    DISCOUNTED = "discounted"


class CreditAssignmentPolicy(ABC):
    """Extension point controlling when a computed reward is actually applied.

    ``settle`` is called once per ``record()`` invocation with the
    freshly computed reward; it returns the list of ``(name, reward)``
    pairs that should be applied to operator statistics *this* call
    (immediate policies return the single pair right away; delayed
    policies may return an empty list now and mature entries on a later
    call once the configured delay has elapsed).
    """

    @abstractmethod
    def settle(
        self, name: str, reward: float, iteration: int, config: "AdaptiveLearningConfig"
    ) -> List[Tuple[str, float]]:
        """Return the ``(name, reward)`` pairs that mature at ``iteration``."""


class ImmediateCredit(CreditAssignmentPolicy):
    def settle(self, name, reward, iteration, config):
        return [(name, reward)]


class DelayedCredit(CreditAssignmentPolicy):
    """Applies each reward only after ``reward_delay`` further calls."""

    def __init__(self) -> None:
        self._pending: Deque[Tuple[int, str, float]] = deque()

    def settle(self, name, reward, iteration, config):
        self._pending.append((iteration + config.reward_delay, name, reward))
        matured: List[Tuple[str, float]] = []
        while self._pending and self._pending[0][0] <= iteration:
            _due, matured_name, matured_reward = self._pending.popleft()
            matured.append((matured_name, matured_reward))
        return matured


class CumulativeCredit(CreditAssignmentPolicy):
    """Accumulates rewards and releases the running sum every call."""

    def __init__(self) -> None:
        self._running: Dict[str, float] = {}

    def settle(self, name, reward, iteration, config):
        self._running[name] = self._running.get(name, 0.0) + reward
        return [(name, self._running[name])]


class DiscountedCredit(CreditAssignmentPolicy):
    """Applies an exponentially discounted share of the reward immediately,
    carrying the discounted remainder forward for the next call."""

    def __init__(self) -> None:
        self._carry: Dict[str, float] = {}

    def settle(self, name, reward, iteration, config):
        carried = self._carry.get(name, 0.0)
        total = reward + config.discount_factor * carried
        self._carry[name] = total * (1.0 - config.discount_release_rate)
        return [(name, total * config.discount_release_rate)]


_CREDIT_POLICIES: Dict[str, Callable[[], CreditAssignmentPolicy]] = {
    CreditAssignmentMethod.IMMEDIATE.value: ImmediateCredit,
    CreditAssignmentMethod.DELAYED.value: DelayedCredit,
    CreditAssignmentMethod.CUMULATIVE.value: CumulativeCredit,
    CreditAssignmentMethod.DISCOUNTED.value: DiscountedCredit,
}


def build_credit_policy(config: "AdaptiveLearningConfig") -> CreditAssignmentPolicy:
    factory = _CREDIT_POLICIES.get(config.credit_assignment_method)
    return factory() if factory else ImmediateCredit()


# --------------------------------------------------------------------------
# Update scheduling
# --------------------------------------------------------------------------


class UpdateScheduleMethod(str, Enum):
    """Selects an :class:`UpdateScheduler` via configuration."""

    EVERY_ITERATION = "every_iteration"
    FIXED_INTERVAL = "fixed_interval"
    ADAPTIVE_INTERVAL = "adaptive_interval"
    IMPROVEMENT_TRIGGERED = "improvement_triggered"
    RESTART_TRIGGERED = "restart_triggered"


class UpdateScheduler(ABC):
    """Extension point deciding whether ``update()`` should fire now.

    ``AdaptiveWeightManager.update()`` itself remains unconditional (as
    in the historical implementation) so external callers that manage
    their own scheduling keep working unmodified. This scheduler backs
    the additive ``maybe_update()`` convenience method for callers who
    want scheduling handled internally.
    """

    @abstractmethod
    def should_update(self, iteration: int, context: Optional[SearchContext], config: "AdaptiveLearningConfig") -> bool:
        """Return ``True`` when an update should be performed now."""


class EveryIterationSchedule(UpdateScheduler):
    def should_update(self, iteration, context, config):
        return True


class FixedIntervalSchedule(UpdateScheduler):
    def should_update(self, iteration, context, config):
        interval = max(1, config.update_interval)
        return iteration % interval == 0


class AdaptiveIntervalSchedule(UpdateScheduler):
    """Shortens the interval when the search is stagnating, per context."""

    def should_update(self, iteration, context, config):
        base = max(1, config.update_interval)
        if context and context.stagnation and context.stagnation > 0:
            interval = max(1, base // 2)
        else:
            interval = base
        return iteration % interval == 0


class ImprovementTriggeredSchedule(UpdateScheduler):
    def should_update(self, iteration, context, config):
        return bool(context and (context.is_new_global_best or context.is_new_incumbent))


class RestartTriggeredSchedule(UpdateScheduler):
    def should_update(self, iteration, context, config):
        return bool(context and context.triggered_by_restart)


_UPDATE_SCHEDULES: Dict[str, Callable[[], UpdateScheduler]] = {
    UpdateScheduleMethod.EVERY_ITERATION.value: EveryIterationSchedule,
    UpdateScheduleMethod.FIXED_INTERVAL.value: FixedIntervalSchedule,
    UpdateScheduleMethod.ADAPTIVE_INTERVAL.value: AdaptiveIntervalSchedule,
    UpdateScheduleMethod.IMPROVEMENT_TRIGGERED.value: ImprovementTriggeredSchedule,
    UpdateScheduleMethod.RESTART_TRIGGERED.value: RestartTriggeredSchedule,
}


def build_update_scheduler(config: "AdaptiveLearningConfig") -> UpdateScheduler:
    factory = _UPDATE_SCHEDULES.get(config.update_schedule_method)
    return factory() if factory else FixedIntervalSchedule()


# --------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------


@dataclass
class AdaptiveLearningConfig:
    """Bundles every tunable knob for the adaptive learning framework.

    All defaults reproduce the historical single-formula behaviour when
    used with the default policies; every other combination is opt-in.
    """

    learning_rate: float = 0.2

    reward_weights: Dict[RewardComponent, float] = field(
        default_factory=lambda: dict(DEFAULT_REWARD_WEIGHTS)
    )

    normalization_method: NormalizationMethod = NormalizationMethod.MIN_MAX
    normalization_window: int = 200

    update_method: str = UpdateMethod.EXPONENTIAL_MOVING_AVERAGE.value
    reaction_factor: float = 0.6
    adaptive_pursuit_rate: float = 0.1

    exploration_method: str = ExplorationMethod.MINIMUM_FLOOR.value
    epsilon: float = 0.1
    softmax_temperature: float = 1.0
    minimum_exploration_probability: float = 0.02
    maximum_exploration_probability: float = 0.98
    probability_smoothing: float = 0.5

    credit_assignment_method: str = CreditAssignmentMethod.IMMEDIATE.value
    reward_delay: int = 0
    discount_factor: float = 0.9
    discount_release_rate: float = 0.5

    update_schedule_method: str = UpdateScheduleMethod.EVERY_ITERATION.value
    update_interval: int = 50

    sliding_window_size: int = 100

    ema_reward_alpha: float = 0.2

    weight_min: float = _MIN_WEIGHT
    weight_max: float = _MAX_WEIGHT

    def __post_init__(self) -> None:
        self.learning_rate = _validate_learning_rate(self.learning_rate)
        if self.normalization_window <= 0:
            raise ValueError("normalization_window must be positive")
        if not (0.0 <= self.minimum_exploration_probability <= self.maximum_exploration_probability <= 1.0):
            raise ValueError("exploration probability bounds are invalid")
        if not (0.0 <= self.probability_smoothing <= 1.0):
            raise ValueError("probability_smoothing must lie in [0, 1]")
        if self.reward_delay < 0:
            raise ValueError("reward_delay must be non-negative")
        if self.sliding_window_size <= 0:
            raise ValueError("sliding_window_size must be positive")
        if not (0.0 <= self.ema_reward_alpha <= 1.0):
            raise ValueError("ema_reward_alpha must lie in [0, 1]")


# --------------------------------------------------------------------------
# Operator statistics (owned by AdaptiveWeightManager)
# --------------------------------------------------------------------------


@dataclass
class OperatorScore:
    """Complete, incrementally maintained statistics for one operator.

    ``attempts``, ``successes``, ``total_improvement``,
    ``best_improvement``, ``score`` and the ``average_improvement``
    property are the original public fields/behaviour and are preserved
    exactly: ``average_improvement`` is still ``total_improvement /
    max(1, successes)``, and ``score`` is updated only via
    :meth:`AdaptiveWeightManager.update`. Every other field is additive.

    **Operators themselves are stateless** – all learning state resides
    in the :class:`AdaptiveWeightManager` that owns instances of this
    class.
    """

    # -- original public fields --
    attempts: int = 0
    successes: int = 0
    total_improvement: float = 0.0
    best_improvement: float = 0.0
    score: float = 1.0

    # -- expanded counters --
    failures: int = 0
    accepted_moves: int = 0
    rejected_moves: int = 0
    improving_moves: int = 0
    worsening_moves: int = 0
    equal_moves: int = 0
    total_deterioration: float = 0.0
    worst_deterioration: float = 0.0

    # -- reward tracking --
    cumulative_reward: float = 0.0
    normalized_reward: float = 0.0
    ema_reward: float = 0.0
    last_reward: float = 0.0

    # -- probability tracking --
    current_probability: float = 0.0

    # -- bookkeeping --
    last_iteration_updated: int = 0
    consecutive_successes: int = 0
    consecutive_failures: int = 0

    # -- sliding windows (bounded; configured length applied lazily) --
    _acceptance_window: Deque[bool] = field(default_factory=lambda: deque(maxlen=100), repr=False)
    _reward_window: Deque[float] = field(default_factory=lambda: deque(maxlen=100), repr=False)

    @property
    def average_improvement(self) -> float:
        """Preserved exactly: ``total_improvement / max(1, successes)``."""
        return self.total_improvement / max(1, self.successes)

    @property
    def average_deterioration(self) -> float:
        return _safe_div(self.total_deterioration, self.worsening_moves)

    @property
    def success_rate(self) -> float:
        return _safe_div(self.successes, self.attempts)

    @property
    def current_weight(self) -> float:
        """Alias for :attr:`score`, matching the framework's terminology."""
        return self.score

    def usage_frequency(self, total_attempts: int) -> float:
        """This operator's share of all recorded attempts across operators."""
        return _safe_div(self.attempts, total_attempts)

    def windowed_acceptance_rate(self) -> float:
        if not self._acceptance_window:
            return 0.0
        return sum(1 for a in self._acceptance_window if a) / len(self._acceptance_window)

    def windowed_average_reward(self) -> float:
        if not self._reward_window:
            return 0.0
        return sum(self._reward_window) / len(self._reward_window)

    def resize_windows(self, size: int) -> None:
        """Resize the sliding-window buffers, preserving their most recent contents."""
        if self._acceptance_window.maxlen != size:
            self._acceptance_window = deque(self._acceptance_window, maxlen=max(1, size))
        if self._reward_window.maxlen != size:
            self._reward_window = deque(self._reward_window, maxlen=max(1, size))

    def apply_outcome(self, improvement: float, accepted: bool) -> None:
        """Update the expanded counters for one recorded outcome.

        Kept separate from the original attempts/successes bookkeeping
        performed directly in :meth:`AdaptiveWeightManager.record` so
        that method can preserve its exact historical statement order.
        """
        if accepted:
            self.accepted_moves += 1
            self.consecutive_successes += 1
            self.consecutive_failures = 0
        else:
            self.rejected_moves += 1
            self.failures += 1
            self.consecutive_failures += 1
            self.consecutive_successes = 0

        if improvement > 0:
            self.improving_moves += 1
        elif improvement < 0:
            self.worsening_moves += 1
            self.total_deterioration += -improvement
            self.worst_deterioration = max(self.worst_deterioration, -improvement)
        else:
            self.equal_moves += 1

        self._acceptance_window.append(accepted)

    def apply_reward(self, reward: float, normalized: float, iteration: int, alpha: float) -> None:
        """Update reward-tracking fields for one recorded outcome."""
        self.cumulative_reward += reward
        self.normalized_reward = normalized
        self.last_reward = reward
        self.last_iteration_updated = iteration
        self.ema_reward = (
            normalized if self.attempts <= 1 else alpha * normalized + (1 - alpha) * self.ema_reward
        )
        self._reward_window.append(normalized)


# --------------------------------------------------------------------------
# Adaptive weight manager (single owner of all adaptation state)
# --------------------------------------------------------------------------


@dataclass
class AdaptiveWeightManager:
    """Learns and maintains per‑operator weights and probabilities.

    ``record()``, ``update()`` and ``weight()`` are preserved exactly:
    with the default configuration, calling this class exactly as before
    (``AdaptiveWeightManager(learning_rate)``, then ``record(name,
    improvement, accepted)``, ``update()``, ``weight(name)``) reproduces
    the historical numeric results. Everything else is additive.

    **This class is the single owner of all adaptive operator learning.**
    No other module should compute rewards, update operator scores, or
    maintain adaptive weights.  Destroy/repair operators and acceptance
    criteria remain completely decoupled and must interact with
    adaptation solely through this module's public API.
    """

    learning_rate: float = 0.2
    scores: Dict[str, OperatorScore] = field(default_factory=dict)

    config: Optional[AdaptiveLearningConfig] = None
    reward_policy: Optional[RewardPolicy] = None
    update_policy: Optional[WeightUpdatePolicy] = None
    probability_policy: Optional[ProbabilityPolicy] = None
    exploration_policy: Optional[ExplorationPolicy] = None
    credit_policy: Optional[CreditAssignmentPolicy] = None
    update_scheduler: Optional[UpdateScheduler] = None

    pair_scores: Dict[str, OperatorScore] = field(default_factory=dict, repr=False)
    _normalizer: NormalizationStrategy = field(init=False, repr=False)
    _iteration: int = field(default=0, init=False, repr=False)
    _update_count: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        self.learning_rate = _validate_learning_rate(self.learning_rate)
        if self.config is None:
            self.config = AdaptiveLearningConfig(learning_rate=self.learning_rate)
        else:
            self.config.learning_rate = _validate_learning_rate(self.config.learning_rate)

        self.reward_policy = self.reward_policy or DefaultRewardPolicy()
        self.update_policy = self.update_policy or build_update_policy(self.config)
        self.exploration_policy = self.exploration_policy or build_exploration_policy(self.config)
        self.probability_policy = self.probability_policy or DefaultProbabilityPolicy(self.exploration_policy)
        self.credit_policy = self.credit_policy or build_credit_policy(self.config)
        self.update_scheduler = self.update_scheduler or build_update_scheduler(self.config)
        self._normalizer = build_normalization_strategy(self.config)

    # -- public API (preserved) -----------------------------------------

    def record(
        self,
        name: str,
        improvement: float,
        accepted: bool = False,
        *,
        context: Optional[SearchContext] = None,
        pair: Optional[str] = None,
        iteration: Optional[int] = None,
        reward: Optional[float] = None,
    ) -> None:
        """Record one operator outcome.

        Preserves the original positional signature and statement-level
        behaviour exactly: ``attempts`` always increments, and
        ``successes`` / ``total_improvement`` / ``best_improvement``
        update only when ``accepted and improvement > 0``. Optional
        keyword arguments extend the framework (reward computation,
        pairwise credit assignment, explicit iteration numbering, and a
        pre-computed reward override) without changing the meaning of a
        legacy call that supplies none of them.
        """
        record = self.scores.setdefault(name, OperatorScore())
        record.resize_windows(self.config.sliding_window_size)

        # -- original behaviour, preserved verbatim --
        record.attempts += 1
        if accepted and improvement > 0:
            record.successes += 1
            record.total_improvement += improvement
            record.best_improvement = max(record.best_improvement, improvement)

        # -- expanded bookkeeping (additive) --
        record.apply_outcome(improvement, accepted)

        current_iteration = iteration if iteration is not None else self._iteration
        raw_reward = reward if reward is not None else self.reward_policy.compute(
            improvement, accepted, context, self.config
        )
        normalized = self._normalizer.normalize(raw_reward)

        for settled_name, settled_reward in self.credit_policy.settle(
            name, normalized, current_iteration, self.config
        ):
            target = self.scores.setdefault(settled_name, OperatorScore())
            target.apply_reward(settled_reward, settled_reward, current_iteration, self.config.ema_reward_alpha)

        if pair:
            pair_record = self.pair_scores.setdefault(pair, OperatorScore())
            pair_record.attempts += 1
            if accepted and improvement > 0:
                pair_record.successes += 1
                pair_record.total_improvement += improvement
                pair_record.best_improvement = max(pair_record.best_improvement, improvement)
            pair_record.apply_outcome(improvement, accepted)
            pair_record.apply_reward(raw_reward, normalized, current_iteration, self.config.ema_reward_alpha)

        self._iteration = max(self._iteration, current_iteration + 1)

    def update(self) -> None:
        """Recompute every operator's weight and probability.

        With the default :class:`ExponentialMovingAverageUpdate` policy
        this reproduces the original formula exactly:
        ``target = success_rate * (1 + average_improvement)``,
        ``score = (1 - learning_rate) * score + learning_rate * target``,
        clamped away from zero. Remains unconditional (no internal
        scheduling), matching the historical signature and behaviour.
        """
        for record in self.scores.values():
            target = self.update_policy.compute(record, self.config)
            record.score = _clamp(target, self.config.weight_min, self.config.weight_max)
        for record in self.pair_scores.values():
            target = self.update_policy.compute(record, self.config)
            record.score = _clamp(target, self.config.weight_min, self.config.weight_max)

        if self.scores:
            self.probability_policy.compute(self.scores, self.config)
        self._update_count += 1

    def weight(self, name: str) -> float:
        """Return the current weight for ``name`` (creating it if absent).

        Preserved exactly: no side effects beyond lazy creation, same
        return value semantics as the original implementation.
        """
        return self.scores.setdefault(name, OperatorScore()).score

    # -- additive public API ---------------------------------------------

    def maybe_update(self, context: Optional[SearchContext] = None) -> bool:
        """Call :meth:`update` only if the configured scheduler approves.

        Purely additive convenience wrapper; ``update()`` itself remains
        unconditional for callers that manage their own scheduling.
        """
        if self.update_scheduler.should_update(self._iteration, context, self.config):
            self.update()
            return True
        return False

    def probability(self, name: str) -> float:
        """Return the current selection probability for ``name``."""
        record = self.scores.get(name)
        return record.current_probability if record else 0.0

    def pair_weight(self, destroy_name: str, repair_name: str) -> float:
        """Return the current weight for a destroy-repair pair, if tracked."""
        key = f"{destroy_name}|{repair_name}"
        record = self.pair_scores.get(key)
        return record.score if record else 0.0

    def record_pair(
        self,
        destroy_name: str,
        repair_name: str,
        improvement: float,
        accepted: bool = False,
        context: Optional[SearchContext] = None,
    ) -> None:
        """Convenience wrapper recording a destroy operator, a repair
        operator, and their pair in a single call."""
        pair_key = f"{destroy_name}|{repair_name}"
        self.record(destroy_name, improvement, accepted, context=context, pair=pair_key)
        self.record(repair_name, improvement, accepted, context=context)

    def rankings(self, pairwise: bool = False) -> List[Tuple[str, float]]:
        """Operators (or pairs) ranked by current weight, best first."""
        table = self.pair_scores if pairwise else self.scores
        return sorted(((name, rec.score) for name, rec in table.items()), key=lambda kv: -kv[1])

    def export(self) -> Dict[str, Any]:
        """Return a plain-data snapshot of all learning diagnostics."""
        total_attempts = sum(rec.attempts for rec in self.scores.values())

        def _snapshot(rec: OperatorScore) -> Dict[str, Any]:
            return {
                "attempts": rec.attempts,
                "successes": rec.successes,
                "failures": rec.failures,
                "accepted_moves": rec.accepted_moves,
                "rejected_moves": rec.rejected_moves,
                "improving_moves": rec.improving_moves,
                "worsening_moves": rec.worsening_moves,
                "equal_moves": rec.equal_moves,
                "total_improvement": rec.total_improvement,
                "total_deterioration": rec.total_deterioration,
                "average_improvement": rec.average_improvement,
                "average_deterioration": rec.average_deterioration,
                "best_improvement": rec.best_improvement,
                "worst_deterioration": rec.worst_deterioration,
                "cumulative_reward": rec.cumulative_reward,
                "normalized_reward": rec.normalized_reward,
                "ema_reward": rec.ema_reward,
                "current_probability": rec.current_probability,
                "current_weight": rec.current_weight,
                "last_reward": rec.last_reward,
                "last_iteration_updated": rec.last_iteration_updated,
                "consecutive_successes": rec.consecutive_successes,
                "consecutive_failures": rec.consecutive_failures,
                "usage_frequency": rec.usage_frequency(total_attempts),
                "windowed_acceptance_rate": rec.windowed_acceptance_rate(),
                "windowed_average_reward": rec.windowed_average_reward(),
            }

        return {
            "operators": {name: _snapshot(rec) for name, rec in self.scores.items()},
            "pairs": {name: _snapshot(rec) for name, rec in self.pair_scores.items()},
            "rankings": self.rankings(),
            "pair_rankings": self.rankings(pairwise=True),
            "update_count": self._update_count,
            "iteration": self._iteration,
        }