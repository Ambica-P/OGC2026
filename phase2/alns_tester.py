"""
Comprehensive Integration Test for ALNS Framework
Self-contained - no external dependencies beyond the ALNS modules themselves.
"""

import unittest
import random
import math
import time
import tempfile
import json
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Set, Tuple
from collections import defaultdict
from abc import ABC, abstractmethod

# ---------------------------------------------------------------------------
# Mock classes to replace phase1 dependencies
# ---------------------------------------------------------------------------

class MockCandidateGenerator:
    """Mock candidate generator for testing."""
    def generate(self, solution, block_id, start, end):
        """Generate mock candidates."""
        # Create a simple mock candidate
        class MockCandidate:
            def __init__(self, block_id, bay, placement):
                self.block_id = block_id
                self.bay = bay
                self.placement = placement
                self.feasible = True
                self.objective_delta = -random.uniform(0, 5)
                self.workload_balance = random.uniform(0, 1)
                self.congestion_score = random.uniform(0, 1)
                self.utilization_score = random.uniform(0, 1)
                
        # Generate 3-5 candidates
        candidates = []
        for i in range(random.randint(3, 5)):
            bay = random.randint(0, 2)
            placement = MockPlacement(
                block_id=block_id,
                bay_id=bay,
                orient_idx=0,
                entry_time=start + i,
                exit_time=end + i + 1
            )
            candidates.append(MockCandidate(block_id, bay, placement))
        return candidates

class MockPlacement:
    def __init__(self, block_id, bay_id, orient_idx, entry_time, exit_time):
        self.block_id = block_id
        self.bay_id = bay_id
        self.orient_idx = orient_idx
        self.entry_time = entry_time
        self.exit_time = exit_time

class MockMoveEvaluator:
    def metrics(self, candidate):
        return {
            'objective': -candidate.objective_delta if hasattr(candidate, 'objective_delta') else 0,
            'workload_balance': candidate.workload_balance if hasattr(candidate, 'workload_balance') else 0.5,
            'congestion': candidate.congestion_score if hasattr(candidate, 'congestion_score') else 0.5,
            'utilization': candidate.utilization_score if hasattr(candidate, 'utilization_score') else 0.5,
            'fragmentation': random.uniform(0, 1),
            'support_quality': random.uniform(0, 1),
            'preference': random.uniform(0, 1),
            'temporal_feasibility': 1.0,
            'spatial_quality': random.uniform(0, 1)
        }

# Patch the imports
import importlib
import types

# Create mock phase1 module
phase1_module = types.ModuleType('phase1')
phase1_module.candidate_generator = types.ModuleType('phase1.candidate_generator')
phase1_module.candidate_generator.CandidateGenerator = MockCandidateGenerator
phase1_module.move_evaluator = types.ModuleType('phase1.move_evaluator')
phase1_module.move_evaluator.MoveEvaluator = MockMoveEvaluator
phase1_module.solution = types.ModuleType('phase1.solution')

def mock_raw(instance):
    return instance.raw_instance if hasattr(instance, 'raw_instance') else {}

phase1_module.solution.raw = mock_raw

# Add to sys.modules
sys.modules['phase1'] = phase1_module
sys.modules['phase1.candidate_generator'] = phase1_module.candidate_generator
sys.modules['phase1.move_evaluator'] = phase1_module.move_evaluator
sys.modules['phase1.solution'] = phase1_module.solution

# Now import the actual modules
try:
    from  .phase2.adaptive_weights import (
        AdaptiveWeightManager, AdaptiveLearningConfig, SearchContext,
        RewardComponent, DEFAULT_REWARD_WEIGHTS
    )
    from  .phase2.acceptance import (
        HillClimbing, ThresholdAccepting, GreatDeluge, RecordToRecord,
        ReferenceMode, DEFAULT_TOLERANCE
    )
    from  .phase2.destroy_operators import (
        DestroyOperator, RandomRemoval, WorstRemoval, ShawRemoval,
        CongestionRemoval, SpatialClusterRemoval, TemporalClusterRemoval,
        HighWorkloadRemoval, LargeBlockRemoval, CriticalBlockRemoval,
        WorstPreferenceRemoval, WorstTardinessRemoval, BayRemoval,
        OrientationRemoval, CraneConflictRemoval, FragmentationRemoval,
        AdaptiveRandomRemoval, DestroyConfig, OperatorStats
    )
    from  .phase2.repair_operators import (
        RepairOperator, GreedyRepair, Regret2Repair, Regret3Repair,
        BeamRepair, AdaptiveRepair, RepairConfig, EvaluationWeights
    )
    from  .phase2.operator_selection import (
        OperatorSelector, SelectionMethod, SelectorConfig,
        ExplorationConfig, TournamentConfig, UCBConfig,
        OperatorSelectionError
    )
    from  .phase2.search_statistics import SearchStatistics, SearchStatisticsConfig
    from  .phase2.alns import (
        ALNSSolver, ALNSConfiguration, SearchState,
        NeighborhoodSize, SearchPhase, StoppingCriterion,
        CompositeStoppingCriterion, MaxIterationsCriterion,
        MaxRuntimeCriterion, TargetObjectiveCriterion,
        OperatorFailureAction
    )
except ImportError as e:
    print(f"Error importing modules: {e}")
    print("Make sure all ALNS module files are in the current directory.")
    sys.exit(1)

# ---------------------------------------------------------------------------
# Mock solution and instance classes for testing
# ---------------------------------------------------------------------------

@dataclass
class Placement:
    """Mock placement for testing."""
    block_id: int
    bay_id: int
    orient_idx: int
    entry_time: int
    exit_time: int
    x: int = 0
    y: int = 0

@dataclass
class MockSolution:
    """Mock solution for testing ALNS components."""
    assignments: Dict[int, Placement]
    instance: Any
    _objective: float = 0.0
    
    def __post_init__(self):
        self._bay_occupancy: Dict[int, List[Placement]] = defaultdict(list)
        for p in self.assignments.values():
            self._bay_occupancy[p.bay_id].append(p)
    
    def objective(self) -> float:
        return self._objective
    
    def copy(self) -> 'MockSolution':
        return MockSolution(
            assignments={k: v for k, v in self.assignments.items()},
            instance=self.instance,
            _objective=self._objective
        )
    
    def remove(self, block_id: int) -> None:
        if block_id in self.assignments:
            p = self.assignments.pop(block_id)
            if p.bay_id in self._bay_occupancy:
                self._bay_occupancy[p.bay_id] = [
                    x for x in self._bay_occupancy[p.bay_id] 
                    if x.block_id != block_id
                ]
    
    def insert(self, placement: Any) -> None:
        if hasattr(placement, 'placement'):
            # Handle candidate wrapper
            p = placement.placement
        else:
            p = placement
        self.assignments[p.block_id] = p
        self._bay_occupancy[p.bay_id].append(p)
    
    @property
    def state(self):
        """Mock state for destroy operators."""
        class MockState:
            def __init__(self, solution):
                self.bay_occupancy = solution._bay_occupancy
                self.spatial_idx = {}
                self.temporal_idx = MockTemporalIndex()
                self.congestion = {0: 0.5, 1: 0.3, 2: 0.7}
                self.workload = {0: 10.0, 1: 5.0, 2: 15.0}
                self.skyline = {}
                self.free_rects = {}
                self._bay_areas = {0: 100.0, 1: 100.0, 2: 100.0}
        return MockState(self)

class MockTemporalIndex:
    def overlapping(self, entry: int, exit: int) -> List[int]:
        return []

class MockInstance:
    def __init__(self, n_blocks: int = 20, n_bays: int = 3):
        self.raw_instance = {
            'blocks': [
                {
                    'workload': random.uniform(1, 10),
                    'processing_time': random.randint(5, 20),
                    'release_time': random.randint(0, 10),
                    'due_time': random.randint(20, 50),
                    'bay_preferences': [random.random() for _ in range(n_bays)],
                    'orientations': [{'width': 1, 'height': 1} for _ in range(random.randint(1, 3))]
                }
                for _ in range(n_blocks)
            ],
            'bays': [
                {'width': 10, 'height': 10}
                for _ in range(n_bays)
            ]
        }
        self.n_bays = n_bays
        self.n_blocks = n_blocks

def create_test_solution(n_blocks: int = 20, n_bays: int = 3) -> MockSolution:
    """Create a test solution with random placements."""
    instance = MockInstance(n_blocks, n_bays)
    assignments = {}
    for i in range(n_blocks):
        bay = random.randint(0, n_bays - 1)
        assignments[i] = Placement(
            block_id=i,
            bay_id=bay,
            orient_idx=0,
            entry_time=random.randint(0, 10),
            exit_time=random.randint(20, 50)
        )
    sol = MockSolution(assignments, instance)
    sol._objective = random.uniform(100, 1000)
    return sol

# ---------------------------------------------------------------------------
# Test Classes
# ---------------------------------------------------------------------------

class TestALNSFramework(unittest.TestCase):
    """Comprehensive test suite for the ALNS framework."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.n_blocks = 20
        self.n_bays = 3
        self.solution = create_test_solution(self.n_blocks, self.n_bays)
        self.destroy_operators = [
            RandomRemoval(0.15),
            WorstRemoval(0.15),
            ShawRemoval(0.15),
            CongestionRemoval(0.15)
        ]
        self.repair_operators = [
            GreedyRepair(),
            Regret2Repair(),
            Regret3Repair()
        ]
        self.config = ALNSConfiguration(
            maximum_iterations=100,
            operator_update_interval=10,
            adaptive_learning_rate=0.2,
            neighborhood_size=NeighborhoodSize.ADAPTIVE
        )
        
    def test_adaptive_weights_basic(self):
        """Test basic adaptive weights functionality."""
        manager = AdaptiveWeightManager(learning_rate=0.2)
        
        # Test weight initialization
        self.assertEqual(manager.weight("operator1"), 1.0)
        
        # Test recording and update
        manager.record("operator1", improvement=5.0, accepted=True)
        manager.record("operator1", improvement=3.0, accepted=True)
        manager.update()
        
        # Weight should have increased
        self.assertGreater(manager.weight("operator1"), 1.0)
        
        # Test probability calculation
        prob = manager.probability("operator1")
        self.assertGreater(prob, 0.0)
        self.assertLessEqual(prob, 1.0)
        
        # Test rankings
        rankings = manager.rankings()
        self.assertEqual(len(rankings), 1)
        self.assertEqual(rankings[0][0], "operator1")
        
    def test_adaptive_weights_pair_recording(self):
        """Test pair recording in adaptive weights."""
        manager = AdaptiveWeightManager(learning_rate=0.2)
        
        manager.record_pair("destroy1", "repair1", improvement=5.0, accepted=True)
        manager.record_pair("destroy1", "repair1", improvement=3.0, accepted=True)
        manager.update()
        
        # Check individual weights
        self.assertGreater(manager.weight("destroy1"), 1.0)
        self.assertGreater(manager.weight("repair1"), 1.0)
        
        # Check pair weight
        pair_weight = manager.pair_weight("destroy1", "repair1")
        self.assertGreater(pair_weight, 1.0)
        
        # Check pair rankings
        pair_rankings = manager.rankings(pairwise=True)
        self.assertEqual(len(pair_rankings), 1)
        
    def test_adaptive_weights_with_context(self):
        """Test adaptive weights with search context."""
        manager = AdaptiveWeightManager(learning_rate=0.2)
        context = SearchContext(
            search_phase="intensification",
            stagnation=0,
            acceptance_ratio=0.5,
            is_new_global_best=True,
            feasible=True
        )
        
        manager.record("operator1", improvement=10.0, accepted=True, context=context)
        manager.update()
        
        # With global best improvement, reward should be higher
        self.assertGreater(manager.weight("operator1"), 1.0)
        
        # Test with rejection
        context2 = SearchContext(
            search_phase="diversification",
            stagnation=5,
            acceptance_ratio=0.1,
            is_new_global_best=False,
            feasible=False
        )
        manager.record("operator1", improvement=-2.0, accepted=False, context=context2)
        manager.update()
        
        # Weight should still be positive due to minimum floor
        self.assertGreater(manager.weight("operator1"), 0.0)
        
    def test_destroy_operators(self):
        """Test destroy operator functionality."""
        solution = create_test_solution(20, 3)
        
        for operator in self.destroy_operators:
            # Test count method
            k = operator.count(solution)
            self.assertGreater(k, 0)
            self.assertLessEqual(k, len(solution.assignments))
            
            # Test rank method
            ranked = operator.rank(solution)
            self.assertEqual(len(ranked), len(solution.assignments))
            self.assertEqual(set(ranked), set(solution.assignments.keys()))
            
            # Test destroy method
            partial, removed = operator.destroy(solution)
            self.assertIsNotNone(partial)
            self.assertTrue(len(removed) > 0)
            self.assertTrue(all(bid in removed for bid in removed))
            self.assertTrue(all(bid not in partial.assignments for bid in removed))
            
            # Test statistics collection
            stats = operator.export_stats()
            self.assertIn('name', stats)
            self.assertIn('executions', stats)
            self.assertEqual(stats['executions'], 1)
            
    def test_repair_operators(self):
        """Test repair operator functionality."""
        solution = create_test_solution(20, 3)
        
        # Remove some blocks first
        destroyer = RandomRemoval(0.3)
        partial, removed = destroyer.destroy(solution)
        
        for operator in self.repair_operators:
            # Test repair method
            repaired = operator.repair(partial, removed)
            self.assertIsNotNone(repaired)
            # Should have all blocks back (or at least tried to)
            self.assertEqual(len(repaired.assignments), len(solution.assignments))
            
    def test_operator_selection(self):
        """Test operator selection policies."""
        weights = AdaptiveWeightManager(learning_rate=0.2)
        selector = OperatorSelector(weights, SelectionMethod.ROULETTE)
        
        operators = ["op1", "op2", "op3", "op4"]
        
        # Test selection with weights
        for _ in range(10):
            weights.record(random.choice(operators), random.uniform(-1, 5), accepted=True)
        weights.update()
        
        for _ in range(20):
            chosen = selector.select(operators)
            self.assertIn(chosen, operators)
            
        # Test statistics
        stats = selector.export_statistics()
        self.assertIn('total_selections', stats)
        self.assertIn('operators', stats)
        self.assertEqual(stats['total_selections'], 20)
        
    def test_acceptance_criteria(self):
        """Test acceptance criteria."""
        current = create_test_solution(10)
        current._objective = 100.0
        candidate = create_test_solution(10)
        candidate._objective = 90.0
        best = current.copy()
        
        # Hill Climbing
        hc = HillClimbing()
        self.assertTrue(hc.accept(current, candidate, best, 0))
        candidate._objective = 110.0
        self.assertFalse(hc.accept(current, candidate, best, 0))
        
        # Threshold Accepting
        ta = ThresholdAccepting(threshold=15.0)
        candidate._objective = 115.0
        self.assertTrue(ta.accept(current, candidate, best, 0))
        candidate._objective = 116.0
        self.assertFalse(ta.accept(current, candidate, best, 0))
        
        # Great Deluge
        gd = GreatDeluge(level=100.0, decay=0.01)
        candidate._objective = 99.0
        self.assertTrue(gd.accept(current, candidate, best, 0))
        # Water level should have decayed
        self.assertLess(gd.level, 100.0)
        
    def test_search_statistics(self):
        """Test search statistics collection."""
        stats = SearchStatistics()
        
        # Test recording
        for i in range(10):
            stats.record(
                it=i,
                obj=100.0 - i * 5,
                destroy="RandomRemoval",
                repair="GreedyRepair",
                improvement=5.0,
                accepted=True,
                destroy_runtime=0.1,
                repair_runtime=0.2,
                neighborhood_size=0.15,
                phase="intensification"
            )
            
        # Test export
        data = stats.to_dict()
        self.assertIn('objective_history', data)
        self.assertEqual(len(data['objective_history']), 10)
        self.assertIn('operator_usage', data)
        self.assertIn('acceptance', data)
        
        # Test JSON export
        json_str = stats.to_json()
        self.assertIsInstance(json_str, str)
        parsed = json.loads(json_str)
        self.assertIn('objective_history', parsed)
        
    def test_alns_solver_basic(self):
        """Test basic ALNS solver functionality."""
        solver = ALNSSolver(
            configuration=self.config,
            destroy_operators=self.destroy_operators,
            repair_operators=self.repair_operators,
            acceptance=HillClimbing()
        )
        
        # Test initialization
        state = solver.initialize_search(self.solution)
        self.assertIsNotNone(state)
        self.assertEqual(state.cached_current_objective, self.solution.objective())
        self.assertEqual(state.cached_best_objective, self.solution.objective())
        
        # Test single iteration
        result = solver.execute_iteration()
        self.assertIsNotNone(result)
        self.assertEqual(solver.state.iteration, 1)
        
        # Test run
        solver.reset()
        best = solver.run(self.solution)
        self.assertIsNotNone(best)
        self.assertLessEqual(best.objective(), self.solution.objective())
        
    def test_alns_solver_with_restarts(self):
        """Test ALNS solver with restarts."""
        config = ALNSConfiguration(
            maximum_iterations=50,
            restart_interval=10,
            operator_update_interval=5
        )
        
        solver = ALNSSolver(
            configuration=config,
            destroy_operators=self.destroy_operators,
            repair_operators=self.repair_operators,
            acceptance=ThresholdAccepting(threshold=10.0)
        )
        
        best = solver.run(self.solution)
        self.assertIsNotNone(best)
        
    def test_alns_solver_stopping_criteria(self):
        """Test ALNS solver stopping criteria."""
        # Max iterations
        config = ALNSConfiguration(maximum_iterations=10)
        solver = ALNSSolver(configuration=config)
        best = solver.run(self.solution)
        self.assertEqual(solver.state.iteration, 10)
        
        # Max runtime
        config = ALNSConfiguration(maximum_iterations=1000, maximum_runtime=0.1)
        solver = ALNSSolver(configuration=config)
        start = time.time()
        best = solver.run(self.solution)
        elapsed = time.time() - start
        self.assertLess(elapsed, 0.5)  # Should stop within ~0.1s
        
    def test_adaptive_learning_config(self):
        """Test adaptive learning configuration."""
        config = AdaptiveLearningConfig(
            learning_rate=0.3,
            normalization_method="min_max",
            exploration_method="softmax",
            softmax_temperature=0.5,
            minimum_exploration_probability=0.05,
            update_interval=10
        )
        
        manager = AdaptiveWeightManager(config=config)
        
        # Test that config was applied correctly
        self.assertEqual(manager.config.learning_rate, 0.3)
        self.assertEqual(manager.config.normalization_method, "min_max")
        
    def test_composite_stopping_criteria(self):
        """Test composite stopping criteria."""
        # OR composition
        criteria = CompositeStoppingCriterion(
            [MaxIterationsCriterion(), MaxRuntimeCriterion()],
            mode="or"
        )
        
        config = ALNSConfiguration(maximum_iterations=5)
        solver = ALNSSolver(
            configuration=config,
            stopping_criteria=criteria
        )
        
        solver.run(self.solution)
        self.assertEqual(solver.state.iteration, 5)
        
    def test_destroy_operator_stats(self):
        """Test destroy operator statistics collection."""
        operator = RandomRemoval(0.15, cfg=DestroyConfig(diagnostics=True))
        solution = create_test_solution(20, 3)
        
        # Run multiple destroys
        for _ in range(5):
            partial, removed = operator.destroy(solution)
            
        stats = operator.export_stats()
        self.assertEqual(stats['executions'], 5)
        self.assertGreater(stats['removed_blocks'], 0)
        self.assertGreater(stats['average_removal_size'], 0)
        
    def test_edge_cases(self):
        """Test edge cases and error handling."""
        # Empty solution
        empty_solution = MockSolution({}, MockInstance(0))
        destroyer = RandomRemoval(0.15)
        with self.assertRaises(ValueError):
            destroyer.destroy(empty_solution)
            
        # No operators
        selector = OperatorSelector(AdaptiveWeightManager())
        with self.assertRaises(OperatorSelectionError):
            selector.select([])
            
        # Very small iterations
        config = ALNSConfiguration(maximum_iterations=1)
        solver = ALNSSolver(configuration=config)
        best = solver.run(self.solution)
        self.assertIsNotNone(best)
        self.assertEqual(solver.state.iteration, 1)
        
        # Zero learning rate
        manager = AdaptiveWeightManager(learning_rate=0.0)
        manager.record("op1", 10.0, accepted=True)
        manager.update()
        self.assertEqual(manager.weight("op1"), 1.0)  # Should not change


class TestALNSIntegration(unittest.TestCase):
    """End-to-end integration tests for the ALNS framework."""
    
    def test_end_to_end_search(self):
        """Complete end-to-end search test."""
        n_blocks = 30
        n_bays = 4
        solution = create_test_solution(n_blocks, n_bays)
        
        destroy_ops = [
            RandomRemoval(0.15),
            WorstRemoval(0.15),
            ShawRemoval(0.15),
            CongestionRemoval(0.15),
            HighWorkloadRemoval(0.15),
            BayRemoval(0.15),
            AdaptiveRandomRemoval(0.15)
        ]
        
        repair_ops = [
            GreedyRepair(),
            Regret2Repair(),
            Regret3Repair(),
            AdaptiveRepair()
        ]
        
        config = ALNSConfiguration(
            maximum_iterations=50,
            operator_update_interval=10,
            restart_interval=25,
            adaptive_learning_rate=0.2,
            neighborhood_size=NeighborhoodSize.ADAPTIVE,
            min_destroy_fraction=0.05,
            max_destroy_fraction=0.40,
            log_interval=20
        )
        
        solver = ALNSSolver(
            configuration=config,
            destroy_operators=destroy_ops,
            repair_operators=repair_ops,
            acceptance=ThresholdAccepting(threshold=10.0)
        )
        
        start_obj = solution.objective()
        best = solver.run(solution)
        end_obj = best.objective()
        
        # Should find a better solution
        self.assertLessEqual(end_obj, start_obj)
        
        # Check that all components worked together
        state = solver.state
        self.assertIsNotNone(state)
        self.assertEqual(state.iteration, config.maximum_iterations)
        self.assertGreater(len(state.objective_history), 0)
        
        # Check improvement
        improvement = (start_obj - end_obj) / start_obj * 100 if start_obj > 0 else 0
        print(f"Improvement: {improvement:.2f}%")
        self.assertGreaterEqual(improvement, 0)


def run_tests():
    """Run all tests with detailed output."""
    # Set up test runner
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # Add test classes
    suite.addTests(loader.loadTestsFromTestCase(TestALNSFramework))
    suite.addTests(loader.loadTestsFromTestCase(TestALNSIntegration))
    
    # Run with verbosity
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print summary
    print("\n" + "="*60)
    print(f"Tests run: {result.testsRun}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print(f"Skipped: {len(result.skipped)}")
    print("="*60)
    
    return result


if __name__ == "__main__":
    # Create the test file
    print("Running ALNS Framework Tests...")
    print("="*60)
    result = run_tests()
    
    if result.wasSuccessful():
        print("\n✅ All tests passed!")
    else:
        print("\n❌ Some tests failed.")
        sys.exit(1)