"""Small, dependency-free restart policies used by the ALNS controller."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class RestartRecord:
    attempts: int = 0
    successes: int = 0

    @property
    def success_rate(self) -> float:
        return self.successes / self.attempts if self.attempts else 0.0


class RestartStrategy:
    def choose(self, elite_pool: Any, state: Any, config: Any) -> Any:
        if elite_pool is not None and len(elite_pool):
            solutions = list(elite_pool)
            return min(solutions, key=lambda solution: solution.objective())
        return state.best_solution


class WeightedEliteRestart(RestartStrategy):
    def choose(self, elite_pool: Any, state: Any, config: Any) -> Any:
        if elite_pool is not None and len(elite_pool):
            solutions = list(elite_pool)
            weights = [1.0 / (1.0 + max(0.0, solution.objective())) for solution in solutions]
            return random.choices(solutions, weights=weights, k=1)[0]
        return super().choose(elite_pool, state, config)


class RestartManager:
    def __init__(self, strategy: Optional[RestartStrategy] = None):
        self.strategy = strategy or RestartStrategy()
        self.restart_statistics = {}
        self.effectiveness = {}

    def observe_improvement(self, state: Any) -> None:
        return None

    def perform_restart(self, elite_pool: Any, state: Any, config: Any) -> Any:
        name = type(self.strategy).__name__
        record = self.effectiveness.setdefault(name, RestartRecord())
        record.attempts += 1
        solution = self.strategy.choose(elite_pool, state, config)
        if solution is None:
            raise RuntimeError("Cannot restart ALNS without a starting solution.")
        record.successes += 1
        self.restart_statistics[name] = record.attempts
        return solution


class RestartScheduler:
    def should_restart(self, state: Any, config: Any) -> bool:
        interval = int(getattr(config, "restart_interval", 0) or 0)
        return interval > 0 and state.iteration > 0 and state.iteration % interval == 0


def build_restart_strategy(name: str) -> RestartStrategy:
    if name == "weighted_elite":
        return WeightedEliteRestart()
    return RestartStrategy()


def build_restart_scheduler(config: Any) -> RestartScheduler:
    return RestartScheduler()


__all__ = [
    "RestartManager",
    "RestartStrategy",
    "RestartScheduler",
    "build_restart_strategy",
    "build_restart_scheduler",
]