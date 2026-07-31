"""Adaptive operator selection for competition-grade ALNS.

This module selects which destroy/repair operator to apply at each
ALNS iteration. It preserves the original, minimal public surface --
:class:`SelectionMethod` and :class:`OperatorSelector` with their
original ``__init__``/``select`` signatures and behavior -- while
replacing the internal implementation with a modular, extensible
framework of selection strategies, probability management, exploration
control, and statistics collection suitable for competition use.

Public, backward-compatible API
--------------------------------
* :class:`SelectionMethod` -- retains ``ROULETTE``, ``PROBABILITY``,
  ``WEIGHTED``, ``TOURNAMENT``, and ``UCB`` with their original string
  values, plus new methods appended without altering existing ones.
* :class:`OperatorSelector` -- ``OperatorSelector(weights=None,
  method=SelectionMethod.ROULETTE, seed=None)`` and
  ``selector.select(operators)`` behave exactly as before: given a
  non-empty sequence of operator objects (each exposing an optional
  ``.name`` attribute), an operator is returned; an empty sequence
  raises a ``ValueError``.

Everything else in this module is an internal extension point that
existing code does not need to know about.
"""

from __future__ import annotations

import math
import random
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .adaptive_weights import AdaptiveWeightManager

__all__ = [
    "SelectionMethod",
    "OperatorSelector",
    "OperatorSelectionError",
    "ColdStartStrategy",
    "ProbabilityConfig",
    "ExplorationConfig",
    "TournamentConfig",
    "UCBConfig",
    "PursuitConfig",
    "SoftmaxConfig",
    "RankConfig",
    "SelectorConfig",
    "SelectionStatistics",
    "OperatorStat",
    "ProbabilityPolicy",
    "ExplorationPolicy",
    "TournamentPolicy",
    "UCBPolicy",
    "AdaptivePursuitPolicy",
    "SelectionContext",
    "SelectionStrategy",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class OperatorSelectionError(ValueError):
    """Raised for invalid operator sets or selector configurations.

    Subclasses ``ValueError`` so existing ``except ValueError`` handlers
    around the original ``raise ValueError('no operators')`` continue
    to work unmodified.
    """


# ---------------------------------------------------------------------------
# Selection methods
# ---------------------------------------------------------------------------


class SelectionMethod(str, Enum):
    """Identifies which :class:`SelectionStrategy` to use.

    The first five members and their string values are unchanged from
    the original implementation; later members extend the framework.
    """

    ROULETTE = "roulette"
    PROBABILITY = "probability"
    WEIGHTED = "weighted"
    TOURNAMENT = "tournament"
    UCB = "ucb"
    ADAPTIVE_PURSUIT = "adaptive_pursuit"
    PROBABILITY_MATCHING = "probability_matching"
    SOFTMAX = "softmax"
    EPSILON_GREEDY = "epsilon_greedy"
    RANK_BASED = "rank_based"
    BOLTZMANN = "boltzmann"


class ColdStartStrategy(str, Enum):
    """Initialization strategy applied to operators with no usable weight."""

    UNIFORM = "uniform"
    OPTIMISTIC = "optimistic"
    NEUTRAL = "neutral"
    INHERITED = "inherited"
    ADAPTIVE = "adaptive"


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


def _argmax(values: Sequence[float]) -> int:
    """Return the index of the largest value (first occurrence on ties)."""
    best_index = 0
    best_value = values[0]
    for i in range(1, len(values)):
        if values[i] > best_value:
            best_value = values[i]
            best_index = i
    return best_index


def _weighted_index(rng: random.Random, probabilities: Sequence[float]) -> int:
    """Sample an index according to a (assumed normalized) probability vector."""
    r = rng.random()
    cumulative = 0.0
    last = len(probabilities) - 1
    for i, p in enumerate(probabilities):
        cumulative += p
        if r <= cumulative:
            return i
    return last


def _softmax(values: Sequence[float], temperature: float) -> List[float]:
    """Numerically stable softmax over ``values`` at the given ``temperature``."""
    n = len(values)
    if n == 0:
        return []
    cleaned = [_finite_or(v) for v in values]
    scaled = [v / temperature for v in cleaned]
    peak = max(scaled)
    exps = [math.exp(v - peak) for v in scaled]
    total = sum(exps)
    if total <= 0 or not math.isfinite(total):
        return [1.0 / n] * n
    return [e / total for e in exps]


def _cold_start_value(strategy: ColdStartStrategy, known_weights: Sequence[float]) -> float:
    """Compute an initial weight for an operator with no usable weight yet."""
    finite = [w for w in known_weights if w is not None and math.isfinite(w) and w > 0]
    if not finite:
        return 1.0
    mean = sum(finite) / len(finite)
    if strategy == ColdStartStrategy.UNIFORM:
        return mean
    if strategy == ColdStartStrategy.OPTIMISTIC:
        return max(finite) * 1.1
    if strategy == ColdStartStrategy.NEUTRAL:
        return 1.0
    if strategy == ColdStartStrategy.INHERITED:
        return mean
    if strategy == ColdStartStrategy.ADAPTIVE:
        spread = (max(finite) - min(finite)) if len(finite) > 1 else 0.0
        return mean + 0.5 * spread
    return mean


# ---------------------------------------------------------------------------
# AdaptiveWeightManager integration helpers
# ---------------------------------------------------------------------------
#
# These helpers read from an AdaptiveWeightManager (or any compatible
# object) defensively: only ``.weight(name)`` is assumed to always be
# present, matching the original implementation's contract. Richer
# signals (probabilities, confidence, moving averages, attempt counts)
# are used opportunistically when available, and ignored otherwise, so
# the framework degrades gracefully to "basic weights only".


def _get_weight(manager: Any, name: str) -> Optional[float]:
    getter = getattr(manager, "weight", None)
    if not callable(getter):
        return None
    try:
        value = getter(name)
    except Exception:
        return None
    return _finite_or(value, default=float("nan")) if value is not None else None


def _get_attempts(manager: Any, name: str) -> int:
    scores = getattr(manager, "scores", None)
    if isinstance(scores, dict):
        entry = scores.get(name)
        if entry is not None:
            return int(_finite_or(getattr(entry, "attempts", 0), default=0.0))
    counts = getattr(manager, "selection_counts", None)
    if isinstance(counts, dict) and name in counts:
        return int(_finite_or(counts.get(name), default=0.0))
    counter = getattr(manager, "selection_count", None)
    if callable(counter):
        try:
            return int(_finite_or(counter(name), default=0.0))
        except Exception:
            return 0
    return 0


def _get_probability(manager: Any, name: str) -> Optional[float]:
    getter = getattr(manager, "probability", None)
    if not callable(getter):
        return None
    try:
        value = getter(name)
    except Exception:
        return None
    return _finite_or(value, default=float("nan")) if value is not None else None


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class ProbabilityConfig:
    """Configuration for :class:`ProbabilityPolicy`.

    Attributes:
        floor: Minimum probability assigned to any operator after
            normalization, or None to disable.
        ceiling: Maximum probability assigned to any operator after
            normalization, or None to disable.
        smoothing: Blend factor in ``[0, 1]`` towards the uniform
            distribution; ``0`` disables smoothing.
        clip_negative: If True, negative weights are treated as zero.
    """

    floor: Optional[float] = None
    ceiling: Optional[float] = None
    smoothing: float = 0.0
    clip_negative: bool = True

    def __post_init__(self) -> None:
        if not 0.0 <= self.smoothing <= 1.0:
            raise OperatorSelectionError("smoothing must be within [0, 1]")
        if self.floor is not None and self.floor < 0.0:
            raise OperatorSelectionError("floor must be non-negative")
        if self.ceiling is not None and self.ceiling > 1.0:
            raise OperatorSelectionError("ceiling must not exceed 1.0")
        if self.floor is not None and self.ceiling is not None and self.floor > self.ceiling:
            raise OperatorSelectionError("floor must not exceed ceiling")


@dataclass
class ExplorationConfig:
    """Configuration for :class:`ExplorationPolicy`.

    Attributes:
        epsilon: Probability of a fully random (exploratory) selection,
            applied before delegating to the configured method.
        min_probability: Minimum probability floor applied by
            :class:`WeightedStrategy` to avoid operator starvation.
        adaptive: If True, ``epsilon`` decays multiplicatively by
            ``decay`` after each exploratory decision, bounded below
            by ``minimum_epsilon``.
        force_unused: If True, an operator that has never been
            selected is forced to be chosen before falling back to the
            configured method.
        decay: Multiplicative decay factor applied to ``epsilon`` when
            ``adaptive`` is True.
        minimum_epsilon: Lower bound for ``epsilon`` under decay.
    """

    epsilon: float = 0.0
    min_probability: float = 0.0
    adaptive: bool = False
    force_unused: bool = False
    decay: float = 1.0
    minimum_epsilon: float = 0.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.epsilon <= 1.0:
            raise OperatorSelectionError("epsilon must be within [0, 1]")
        if not 0.0 <= self.min_probability <= 1.0:
            raise OperatorSelectionError("min_probability must be within [0, 1]")
        if not 0.0 < self.decay <= 1.0:
            raise OperatorSelectionError("decay must be within (0, 1]")
        if not 0.0 <= self.minimum_epsilon <= 1.0:
            raise OperatorSelectionError("minimum_epsilon must be within [0, 1]")


@dataclass
class TournamentConfig:
    """Configuration for :class:`TournamentPolicy`.

    Defaults reproduce the original tournament behavior: a
    without-replacement sample of size ``min(3, n_operators)``, with
    the highest-probability contender winning deterministically.
    """

    size: int = 3
    probabilistic: bool = False
    adaptive_size: bool = False
    with_replacement: bool = False
    min_size: int = 2
    max_size: Optional[int] = None

    def __post_init__(self) -> None:
        if self.size < 1:
            raise OperatorSelectionError("tournament size must be at least 1")
        if self.min_size < 1:
            raise OperatorSelectionError("tournament min_size must be at least 1")
        if self.max_size is not None and self.max_size < self.min_size:
            raise OperatorSelectionError("tournament max_size must be >= min_size")


@dataclass
class UCBConfig:
    """Configuration for :class:`UCBPolicy`.

    Attributes:
        exploration_constant: The ``c`` constant in the UCB1 bonus
            term ``c * sqrt(ln(total) / attempts)``.
        optimistic_bonus: Bonus added to operators with zero recorded
            attempts, guaranteeing every operator is tried at least
            once before the exploration term dominates selection.
    """

    exploration_constant: float = math.sqrt(2.0)
    optimistic_bonus: float = 1e6

    def __post_init__(self) -> None:
        if self.exploration_constant < 0.0:
            raise OperatorSelectionError("exploration_constant must be non-negative")
        if self.optimistic_bonus < 0.0:
            raise OperatorSelectionError("optimistic_bonus must be non-negative")


@dataclass
class PursuitConfig:
    """Configuration for :class:`AdaptivePursuitPolicy` (Adaptive Pursuit)."""

    learning_rate: float = 0.1
    min_probability: float = 0.05

    def __post_init__(self) -> None:
        if not 0.0 < self.learning_rate <= 1.0:
            raise OperatorSelectionError("learning_rate must be within (0, 1]")
        if not 0.0 < self.min_probability < 1.0:
            raise OperatorSelectionError("min_probability must be within (0, 1)")


@dataclass
class SoftmaxConfig:
    """Configuration shared by Softmax and Boltzmann selection."""

    temperature: float = 1.0
    min_temperature: float = 1e-3

    def __post_init__(self) -> None:
        if self.min_temperature <= 0.0:
            raise OperatorSelectionError("min_temperature must be positive")


@dataclass
class RankConfig:
    """Configuration for rank-based (linear ranking) selection."""

    selection_pressure: float = 1.5

    def __post_init__(self) -> None:
        if not 1.0 < self.selection_pressure <= 2.0:
            raise OperatorSelectionError("selection_pressure must be within (1, 2]")


@dataclass
class SelectorConfig:
    """Bundle of all internal configuration for :class:`OperatorSelector`.

    All fields default to values that reproduce the original selector's
    observable behavior; opting into new capabilities requires
    explicitly overriding the relevant sub-configuration.
    """

    probability: ProbabilityConfig = field(default_factory=ProbabilityConfig)
    exploration: ExplorationConfig = field(default_factory=ExplorationConfig)
    tournament: TournamentConfig = field(default_factory=TournamentConfig)
    ucb: UCBConfig = field(default_factory=UCBConfig)
    pursuit: PursuitConfig = field(default_factory=PursuitConfig)
    softmax: SoftmaxConfig = field(default_factory=SoftmaxConfig)
    rank: RankConfig = field(default_factory=RankConfig)
    initialization: ColdStartStrategy = ColdStartStrategy.UNIFORM
    strict_unique_names: bool = False


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


@dataclass
class OperatorStat:
    """Incrementally maintained statistics for a single operator slot."""

    name: str = ""
    selection_count: int = 0
    exploration_count: int = 0
    exploitation_count: int = 0
    weight_sum: float = 0.0
    probability_sum: float = 0.0
    ucb_bonus_sum: float = 0.0
    tournament_wins: int = 0

    @property
    def average_weight(self) -> float:
        return self.weight_sum / self.selection_count if self.selection_count else 0.0

    @property
    def average_probability(self) -> float:
        return self.probability_sum / self.selection_count if self.selection_count else 0.0


class SelectionStatistics:
    """Incremental, O(1)-per-update statistics across operator slots.

    Operators are tracked by their *positional index* within the most
    recent call's operator sequence rather than by name, so duplicate
    operator names never collide.
    """

    def __init__(self) -> None:
        self._stats: Dict[int, OperatorStat] = {}
        self.total_selections: int = 0

    def _entry(self, index: int, name: str) -> OperatorStat:
        stat = self._stats.get(index)
        if stat is None:
            stat = OperatorStat(name=name)
            self._stats[index] = stat
        elif name and not stat.name:
            stat.name = name
        return stat

    def has_selections(self, index: int) -> bool:
        stat = self._stats.get(index)
        return stat is not None and stat.selection_count > 0

    def record_selection(self, index: int, name: str, weight: float, probability: float, exploring: bool) -> None:
        stat = self._entry(index, name)
        stat.selection_count += 1
        stat.weight_sum += weight
        stat.probability_sum += probability
        if exploring:
            stat.exploration_count += 1
        else:
            stat.exploitation_count += 1
        self.total_selections += 1

    def record_ucb_bonus(self, index: int, name: str, bonus: float) -> None:
        self._entry(index, name).ucb_bonus_sum += bonus

    def record_tournament_win(self, index: int, name: str) -> None:
        self._entry(index, name).tournament_wins += 1

    def selection_probability(self, index: int) -> float:
        if self.total_selections == 0:
            return 0.0
        stat = self._stats.get(index)
        return (stat.selection_count / self.total_selections) if stat else 0.0

    def export(self) -> Dict[str, Any]:
        """Export all statistics as a plain, JSON-serializable dictionary.

        Keys are operator names, unless multiple tracked slots share
        the same name (duplicate operator names), in which case each
        key is disambiguated with its positional index so no entry is
        silently overwritten.
        """
        name_counts: Dict[str, int] = {}
        for stat in self._stats.values():
            name_counts[stat.name] = name_counts.get(stat.name, 0) + 1

        operators: Dict[str, Any] = {}
        for index, stat in self._stats.items():
            if not stat.name:
                key = str(index)
            elif name_counts[stat.name] > 1:
                key = f"{stat.name}[{index}]"
            else:
                key = stat.name
            operators[key] = {
                "index": index,
                "selection_count": stat.selection_count,
                "selection_probability": self.selection_probability(index),
                "exploration_count": stat.exploration_count,
                "exploitation_count": stat.exploitation_count,
                "average_weight": stat.average_weight,
                "average_probability": stat.average_probability,
                "ucb_bonus_sum": stat.ucb_bonus_sum,
                "tournament_wins": stat.tournament_wins,
            }
        return {"total_selections": self.total_selections, "operators": operators}

    def reset(self) -> None:
        self._stats.clear()
        self.total_selections = 0


# ---------------------------------------------------------------------------
# Probability management
# ---------------------------------------------------------------------------


class ProbabilityPolicy:
    """Converts raw operator weights into a valid probability distribution.

    Guarantees, for any non-empty input (including weights that are
    zero, negative, ``NaN``, or infinite): the output is a list of the
    same length, every entry is finite and non-negative, and the
    entries sum to (very close to) ``1.0``.
    """

    def __init__(self, config: ProbabilityConfig) -> None:
        self.config = config

    def normalize(self, weights: Sequence[float]) -> List[float]:
        n = len(weights)
        if n == 0:
            return []
        cleaned = [self._clean(w) for w in weights]
        total = sum(cleaned)
        if total <= 0.0 or not math.isfinite(total):
            probs = [1.0 / n] * n
        else:
            probs = [w / total for w in cleaned]
        if self.config.smoothing:
            uniform = 1.0 / n
            probs = [(1.0 - self.config.smoothing) * p + self.config.smoothing * uniform for p in probs]
        if self.config.floor is not None or self.config.ceiling is not None:
            probs = self._clip(probs)
        return self._renormalize(probs, n)

    def _clean(self, weight: Optional[float]) -> float:
        value = _finite_or(weight, default=0.0)
        if self.config.clip_negative and value < 0.0:
            return 0.0
        return value

    def _clip(self, probs: List[float]) -> List[float]:
        floor = self.config.floor
        ceiling = self.config.ceiling
        clipped = []
        for p in probs:
            if floor is not None and p < floor:
                p = floor
            if ceiling is not None and p > ceiling:
                p = ceiling
            clipped.append(p)
        return clipped

    @staticmethod
    def _renormalize(probs: List[float], n: int) -> List[float]:
        total = sum(probs)
        if total <= 0.0 or not math.isfinite(total):
            return [1.0 / n] * n
        return [p / total for p in probs]


# ---------------------------------------------------------------------------
# Exploration
# ---------------------------------------------------------------------------


class ExplorationPolicy:
    """Cross-cutting exploration control applied ahead of method dispatch.

    Two independent mechanisms are provided: a global epsilon-greedy
    override (:meth:`should_explore`) and forced exploration of
    never-selected operators (:meth:`pick_unused`), plus a probability
    floor helper used by :class:`WeightedStrategy` to prevent
    starvation of rarely-selected operators.
    """

    def __init__(self, config: ExplorationConfig) -> None:
        self.config = config
        self._epsilon = config.epsilon

    @property
    def epsilon(self) -> float:
        return self._epsilon

    def should_explore(self, rng: random.Random) -> bool:
        if self._epsilon <= 0.0:
            return False
        explore = rng.random() < self._epsilon
        if self.config.adaptive:
            self._epsilon = max(self.config.minimum_epsilon, self._epsilon * self.config.decay)
        return explore

    def pick_unused(self, names: Sequence[str], statistics: SelectionStatistics, rng: random.Random) -> Optional[int]:
        if not self.config.force_unused:
            return None
        unused = [i for i in range(len(names)) if not statistics.has_selections(i)]
        if not unused:
            return None
        return rng.choice(unused)

    def apply_floor(self, probabilities: List[float]) -> List[float]:
        if self.config.min_probability <= 0.0 or not probabilities:
            return probabilities
        n = len(probabilities)
        floor = min(self.config.min_probability, 1.0 / n)
        adjusted = [max(p, floor) for p in probabilities]
        total = sum(adjusted)
        if total <= 0.0 or not math.isfinite(total):
            return [1.0 / n] * n
        return [p / total for p in adjusted]

    def reset(self) -> None:
        self._epsilon = self.config.epsilon


# ---------------------------------------------------------------------------
# Tournament
# ---------------------------------------------------------------------------


class TournamentPolicy:
    """Configurable tournament selection among randomly drawn contenders."""

    def __init__(self, config: TournamentConfig) -> None:
        self.config = config

    def _effective_size(self, n_operators: int, iteration: int) -> int:
        size = self.config.size
        if self.config.adaptive_size:
            growth = min(iteration // 100, self.config.size)
            size = self.config.size + growth
            upper = self.config.max_size if self.config.max_size is not None else n_operators
            size = max(self.config.min_size, min(size, upper))
        return max(1, min(size, n_operators))

    def run(
        self,
        n_operators: int,
        probabilities: Sequence[float],
        rng: random.Random,
        iteration: int = 0,
    ) -> Tuple[int, List[int]]:
        """Run one tournament; return ``(winner_index, contender_indices)``."""
        size = self._effective_size(n_operators, iteration)
        if self.config.with_replacement:
            contenders = [rng.randrange(n_operators) for _ in range(size)]
        else:
            contenders = rng.sample(range(n_operators), min(size, n_operators))
        if self.config.probabilistic:
            winner = self._probabilistic_winner(contenders, probabilities, rng)
        else:
            winner = max(contenders, key=lambda i: probabilities[i])
        return winner, contenders

    @staticmethod
    def _probabilistic_winner(contenders: Sequence[int], probabilities: Sequence[float], rng: random.Random) -> int:
        weights = [probabilities[i] for i in contenders]
        total = sum(weights)
        if total <= 0.0 or not math.isfinite(total):
            return rng.choice(contenders)
        r = rng.random() * total
        cumulative = 0.0
        for index, weight in zip(contenders, weights):
            cumulative += weight
            if r <= cumulative:
                return index
        return contenders[-1]


# ---------------------------------------------------------------------------
# UCB
# ---------------------------------------------------------------------------


class UCBPolicy:
    """Proper UCB1-style bandit scoring built on robust attempt statistics."""

    def __init__(self, config: UCBConfig) -> None:
        self.config = config

    def scores(self, weights: Sequence[float], attempts: Sequence[int], total_attempts: int) -> List[float]:
        log_total = math.log(total_attempts) if total_attempts > 1 else 0.0
        scores = []
        for weight, attempted in zip(weights, attempts):
            base = _finite_or(weight, default=0.0)
            if attempted <= 0:
                scores.append(base + self.config.optimistic_bonus)
            else:
                bonus = self.config.exploration_constant * math.sqrt(log_total / attempted)
                scores.append(base + bonus)
        return scores


# ---------------------------------------------------------------------------
# Adaptive Pursuit
# ---------------------------------------------------------------------------


class AdaptivePursuitPolicy:
    """Maintains and updates a pursuit probability vector per operator set.

    Implements the classic Adaptive Pursuit rule (Thierens, 2005): the
    probability of the currently best-performing operator is pursued
    upward towards a maximum, while all others decay towards a shared
    minimum, at a configurable learning rate.
    """

    def __init__(self, config: PursuitConfig) -> None:
        self.config = config
        self._vectors: Dict[Tuple[str, ...], List[float]] = {}

    def probabilities(self, names: Sequence[str], weights: Sequence[float]) -> List[float]:
        n = len(names)
        key = tuple(names)
        vector = self._vectors.get(key)
        if vector is None or len(vector) != n:
            vector = [1.0 / n] * n
        best_index = _argmax(weights)
        p_min = min(self.config.min_probability, 1.0 / n)
        p_max = 1.0 - p_min * (n - 1)
        beta = self.config.learning_rate
        updated = [
            p + beta * ((p_max if i == best_index else p_min) - p)
            for i, p in enumerate(vector)
        ]
        total = sum(updated)
        if total <= 0.0 or not math.isfinite(total):
            updated = [1.0 / n] * n
        else:
            updated = [p / total for p in updated]
        self._vectors[key] = updated
        return updated

    def reset(self) -> None:
        self._vectors.clear()


# ---------------------------------------------------------------------------
# Strategy framework
# ---------------------------------------------------------------------------


@dataclass
class SelectionContext:
    """Per-call context passed to a :class:`SelectionStrategy`.

    All fields are read-only from a strategy's perspective; caching and
    mutation of shared state live in the policies, not the context.
    """

    operators: Sequence[Any]
    names: List[str]
    weights: List[float]
    probabilities: List[float]
    rng: random.Random
    statistics: SelectionStatistics
    weight_manager: Any
    iteration: int


class SelectionStrategy(ABC):
    """Interface implemented by every selectable operator-selection method.

    Adding a new :class:`SelectionMethod` requires only a new
    ``SelectionStrategy`` implementation registered in
    :meth:`OperatorSelector._build_strategies`; no changes to
    :class:`OperatorSelector` itself are required.
    """

    @abstractmethod
    def select(self, context: SelectionContext) -> int:
        """Return the index within ``context.operators`` to select."""
        raise NotImplementedError


class RouletteStrategy(SelectionStrategy):
    """Plain roulette-wheel sampling over the normalized probability vector."""

    def select(self, context: SelectionContext) -> int:
        return _weighted_index(context.rng, context.probabilities)


class ProbabilityStrategy(SelectionStrategy):
    """Sampling over an explicitly normalized probability distribution."""

    def select(self, context: SelectionContext) -> int:
        return _weighted_index(context.rng, context.probabilities)


class WeightedStrategy(SelectionStrategy):
    """Weighted sampling with a starvation-preventing probability floor."""

    def __init__(self, exploration_policy: ExplorationPolicy) -> None:
        self.exploration_policy = exploration_policy

    def select(self, context: SelectionContext) -> int:
        probs = self.exploration_policy.apply_floor(list(context.probabilities))
        return _weighted_index(context.rng, probs)


class TournamentStrategy(SelectionStrategy):
    """Tournament selection delegating to :class:`TournamentPolicy`."""

    def __init__(self, tournament_policy: TournamentPolicy) -> None:
        self.tournament_policy = tournament_policy

    def select(self, context: SelectionContext) -> int:
        winner, _contenders = self.tournament_policy.run(
            len(context.operators), context.probabilities, context.rng, context.iteration
        )
        context.statistics.record_tournament_win(winner, context.names[winner])
        return winner


class UCBStrategy(SelectionStrategy):
    """Deterministic UCB1 selection delegating to :class:`UCBPolicy`."""

    def __init__(self, ucb_policy: UCBPolicy) -> None:
        self.ucb_policy = ucb_policy

    def select(self, context: SelectionContext) -> int:
        attempts = [_get_attempts(context.weight_manager, name) for name in context.names]
        total_attempts = sum(attempts)
        scores = self.ucb_policy.scores(context.weights, attempts, total_attempts)
        best_index = _argmax(scores)
        bonus = scores[best_index] - _finite_or(context.weights[best_index])
        context.statistics.record_ucb_bonus(best_index, context.names[best_index], bonus)
        return best_index


class AdaptivePursuitStrategy(SelectionStrategy):
    """Adaptive Pursuit selection delegating to :class:`AdaptivePursuitPolicy`."""

    def __init__(self, pursuit_policy: AdaptivePursuitPolicy) -> None:
        self.pursuit_policy = pursuit_policy

    def select(self, context: SelectionContext) -> int:
        probs = self.pursuit_policy.probabilities(context.names, context.weights)
        return _weighted_index(context.rng, probs)


class ProbabilityMatchingStrategy(SelectionStrategy):
    """Samples proportionally to the weight manager's own probabilities when
    available, falling back to the locally normalized probability vector."""

    def __init__(self, probability_policy: ProbabilityPolicy) -> None:
        self.probability_policy = probability_policy

    def select(self, context: SelectionContext) -> int:
        manager_probs = [_get_probability(context.weight_manager, name) for name in context.names]
        if all(p is not None for p in manager_probs):
            probs = self.probability_policy.normalize(manager_probs)  # type: ignore[arg-type]
        else:
            probs = context.probabilities
        return _weighted_index(context.rng, probs)


class SoftmaxStrategy(SelectionStrategy):
    """Softmax (Gibbs) sampling over operator weights at a fixed temperature."""

    def __init__(self, config: SoftmaxConfig) -> None:
        self.config = config

    def select(self, context: SelectionContext) -> int:
        temperature = max(self.config.temperature, self.config.min_temperature)
        probs = _softmax(context.weights, temperature)
        return _weighted_index(context.rng, probs)


class BoltzmannStrategy(SoftmaxStrategy):
    """Boltzmann-distribution selection; numerically identical to Softmax."""


class EpsilonGreedyStrategy(SelectionStrategy):
    """With probability epsilon selects uniformly at random, else greedily."""

    def __init__(self, exploration_policy: ExplorationPolicy) -> None:
        self.exploration_policy = exploration_policy

    def select(self, context: SelectionContext) -> int:
        epsilon = self.exploration_policy.config.epsilon
        if epsilon > 0.0 and context.rng.random() < epsilon:
            return context.rng.randrange(len(context.operators))
        return _argmax(context.weights)


class RankBasedStrategy(SelectionStrategy):
    """Linear ranking selection: probability depends on rank, not magnitude."""

    def __init__(self, config: RankConfig) -> None:
        self.config = config

    def select(self, context: SelectionContext) -> int:
        n = len(context.weights)
        if n == 1:
            return 0
        order = sorted(range(n), key=lambda i: context.weights[i])
        ranks = [0] * n
        for rank, index in enumerate(order):
            ranks[index] = rank
        sp = self.config.selection_pressure
        probs = [
            ((2.0 - sp) + 2.0 * rank * (sp - 1.0) / (n - 1)) / n
            for rank in ranks
        ]
        total = sum(probs)
        if total <= 0.0 or not math.isfinite(total):
            probs = [1.0 / n] * n
        else:
            probs = [p / total for p in probs]
        return _weighted_index(context.rng, probs)


# ---------------------------------------------------------------------------
# Operator metadata caching
# ---------------------------------------------------------------------------


class _OperatorCache:
    """Caches the operator-name list keyed by operator object identity.

    Avoids rebuilding the name list on every call when the same
    operator sequence (by identity) is passed repeatedly, which is the
    common case in an ALNS main loop.
    """

    __slots__ = ("_signature", "_names")

    def __init__(self) -> None:
        self._signature: Optional[Tuple[int, ...]] = None
        self._names: List[str] = []

    def resolve(self, operators: Sequence[Any]) -> List[str]:
        signature = tuple(id(op) for op in operators)
        if signature == self._signature:
            return self._names
        names = [getattr(op, "name", op.__class__.__name__) for op in operators]
        self._signature = signature
        self._names = names
        return names


# ---------------------------------------------------------------------------
# Operator selector
# ---------------------------------------------------------------------------


class OperatorSelector:
    """Selects an operator from a set of candidates each ALNS iteration.

    Backward compatible with the original constructor and call
    convention:

    >>> selector = OperatorSelector(weights, SelectionMethod.ROULETTE, seed=42)
    >>> chosen = selector.select(operators)

    Args:
        weights: An :class:`AdaptiveWeightManager`-compatible object
            exposing at least a ``weight(name) -> float`` method. If
            None, a default :class:`AdaptiveWeightManager` is created.
        method: The :class:`SelectionMethod` (or its string value) used
            by default.
        seed: Optional seed for the internal random number generator,
            guaranteeing reproducible operator sequences.
        config: Optional :class:`SelectorConfig` controlling
            exploration, tournaments, UCB, probability normalization,
            cold-start initialization, and related behavior. Defaults
            reproduce the original selector's observable behavior.
    """

    def __init__(
        self,
        weights: Optional[Any] = None,
        method: Any = SelectionMethod.ROULETTE,
        seed: Optional[int] = None,
        *,
        config: Optional[SelectorConfig] = None,
    ) -> None:
        self.weights = weights if weights is not None else AdaptiveWeightManager()
        self.method = SelectionMethod(method)
        self.rng = random.Random(seed)
        self.config = config or SelectorConfig()

        self._probability_policy = ProbabilityPolicy(self.config.probability)
        self._exploration_policy = ExplorationPolicy(self.config.exploration)
        self._tournament_policy = TournamentPolicy(self.config.tournament)
        self._ucb_policy = UCBPolicy(self.config.ucb)
        self._pursuit_policy = AdaptivePursuitPolicy(self.config.pursuit)

        self.statistics = SelectionStatistics()
        self._cache = _OperatorCache()
        self._strategies: Dict[SelectionMethod, SelectionStrategy] = self._build_strategies()

    def _build_strategies(self) -> Dict[SelectionMethod, SelectionStrategy]:
        return {
            SelectionMethod.ROULETTE: RouletteStrategy(),
            SelectionMethod.PROBABILITY: ProbabilityStrategy(),
            SelectionMethod.WEIGHTED: WeightedStrategy(self._exploration_policy),
            SelectionMethod.TOURNAMENT: TournamentStrategy(self._tournament_policy),
            SelectionMethod.UCB: UCBStrategy(self._ucb_policy),
            SelectionMethod.ADAPTIVE_PURSUIT: AdaptivePursuitStrategy(self._pursuit_policy),
            SelectionMethod.PROBABILITY_MATCHING: ProbabilityMatchingStrategy(self._probability_policy),
            SelectionMethod.SOFTMAX: SoftmaxStrategy(self.config.softmax),
            SelectionMethod.EPSILON_GREEDY: EpsilonGreedyStrategy(self._exploration_policy),
            SelectionMethod.RANK_BASED: RankBasedStrategy(self.config.rank),
            SelectionMethod.BOLTZMANN: BoltzmannStrategy(self.config.softmax),
        }

    def _resolve_metadata(self, operators: Sequence[Any]) -> Tuple[List[str], List[float]]:
        names = self._cache.resolve(operators)
        if self.config.strict_unique_names and len(set(names)) != len(names):
            raise OperatorSelectionError(f"duplicate operator names detected: {names}")
        raw = [_get_weight(self.weights, name) for name in names]
        cleaned: List[Optional[float]] = [
            w if (w is not None and math.isfinite(w) and w > 0.0) else None for w in raw
        ]
        resolved: List[float] = []
        for value in cleaned:
            if value is None:
                known = [w for w in resolved if w is not None] or [w for w in cleaned if w is not None]
                resolved.append(_cold_start_value(self.config.initialization, known))
            else:
                resolved.append(value)
        return names, resolved

    def select(self, operators: Sequence[Any]) -> Any:
        """Select and return one operator from ``operators``.

        Raises:
            OperatorSelectionError: If ``operators`` is empty (a
                subclass of ``ValueError``, matching the original
                exception type).
        """
        if not operators:
            raise OperatorSelectionError("no operators")

        names, weights = self._resolve_metadata(operators)
        probabilities = self._probability_policy.normalize(weights)

        forced_index = self._exploration_policy.pick_unused(names, self.statistics, self.rng)
        if forced_index is not None:
            index = forced_index
            exploring = True
        elif self._exploration_policy.should_explore(self.rng):
            index = self.rng.randrange(len(operators))
            exploring = True
        else:
            context = SelectionContext(
                operators=operators,
                names=names,
                weights=weights,
                probabilities=probabilities,
                rng=self.rng,
                statistics=self.statistics,
                weight_manager=self.weights,
                iteration=self.statistics.total_selections,
            )
            index = self._strategies[self.method].select(context)
            exploring = False

        self.statistics.record_selection(index, names[index], weights[index], probabilities[index], exploring)
        return operators[index]

    def export_statistics(self) -> Dict[str, Any]:
        """Return the current selection statistics as a plain dictionary."""
        return self.statistics.export()

    def reset_statistics(self) -> None:
        """Clear accumulated selection statistics without touching weights."""
        self.statistics.reset()

    def reset(self) -> None:
        """Reset all internal adaptive state (statistics, exploration,
        pursuit vectors) while keeping configuration and the weight
        manager untouched."""
        self.statistics.reset()
        self._exploration_policy.reset()
        self._pursuit_policy.reset()