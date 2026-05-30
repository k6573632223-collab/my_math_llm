"""
Reasoning API unit tests
"""

import unittest
from unittest.mock import Mock, MagicMock
from core.reasoning_api import ReasoningAPI
from core.reasoning.reasoning_chain import ReasoningMethod


class TestReasoningAPI(unittest.TestCase):
    """Reasoning API test class"""

    def setUp(self):
        """Test setup"""
        # Create mock models
        self.mock_modelA = Mock()
        self.mock_modelB = Mock()

        # Configure mock behavior
        self.mock_modelA.generate_parse.return_value = """
        <parse>
        type: arithmetic
        expression: "2 + 3 * 4"
        target: compute
        </parse>
        """

        self.mock_modelB.generate_solution.return_value = "The result is 14"

        # Create API instance
        self.api = ReasoningAPI(
            modelA=self.mock_modelA,
            modelB=self.mock_modelB
        )

    def test_initialization(self):
        """Test initialization"""
        self.assertIsNotNone(self.api)
        self.assertEqual(self.api.stats["total_problems"], 0)
        self.assertEqual(self.api.stats["successful"], 0)
        self.assertEqual(self.api.stats["failed"], 0)

    def test_solve_arithmetic(self):
        """Test solving arithmetic problems"""
        problem = "Calculate 2 + 3 * 4"

        result = self.api.solve(problem)

        # Verify basic structure
        self.assertIn("problem", result)
        self.assertIn("ir", result)
        self.assertIn("solver_result", result)
        self.assertIn("solution", result)
        self.assertIn("reasoning_chain", result)
        self.assertIn("verification", result)
        self.assertIn("explanation", result)

        # Verify problem text
        self.assertEqual(result["problem"], problem)

        # Verify success status
        self.assertTrue(result["success"])

        # Verify IR type
        self.assertEqual(result["ir"]["type"], "arithmetic")

        # Verify solver result
        self.assertEqual(result["solver_result"]["status"], "ok")
        self.assertEqual(result["solver_result"]["solution"], 14)

        # Verify stats update
        self.assertEqual(self.api.stats["total_problems"], 1)
        self.assertEqual(self.api.stats["successful"], 1)

    def test_solve_with_different_methods(self):
        """Test different reasoning methods"""
        problem = "Calculate 5 * 6"

        # Test Chain-of-Thought
        result_cot = self.api.solve(problem, ReasoningMethod.CHAIN_OF_THOUGHT)
        self.assertTrue(result_cot["success"])

        # Test Step-by-Step
        result_sbs = self.api.solve(problem, ReasoningMethod.STEP_BY_STEP)
        self.assertTrue(result_sbs["success"])

        # Verify reasoning method recorded
        self.assertEqual(
            result_cot["reasoning_chain"]["method"],
            ReasoningMethod.CHAIN_OF_THOUGHT.value
        )

    def test_error_handling(self):
        """Test error handling"""
        # Configure mock model to throw exception
        self.mock_modelA.generate_parse.side_effect = Exception("Parse failed")

        problem = "Invalid problem"
        result = self.api.solve(problem)

        # Verify error result
        self.assertFalse(result["success"])
        self.assertIn("error", result)
        self.assertEqual(result["error"], "Parse failed")

        # Verify stats update
        self.assertEqual(self.api.stats["total_problems"], 1)
        self.assertEqual(self.api.stats["failed"], 1)

    def test_state_management(self):
        """Test state management"""
        problem = "Calculate 3 + 4"

        # Initial state
        initial_state = self.api.state_manager.get_current_state()
        self.assertIsNone(initial_state)

        # Solve problem
        result = self.api.solve(problem)

        # Verify state update
        current_state = self.api.state_manager.get_current_state()
        self.assertIsNotNone(current_state)
        self.assertIn("problem_text", current_state)
        self.assertIn("ir_type", current_state)
        self.assertIn("solver_result", current_state)

        # Verify state history
        history = self.api.state_manager.get_history()
        self.assertGreater(len(history), 0)

    def test_explanation_generation(self):
        """Test explanation generation"""
        problem = "Calculate 8 / 2"

        result = self.api.solve(problem)

        # Verify explanation structure
        explanation = result["explanation"]
        self.assertIn("level", explanation)
        self.assertIn("sections", explanation)
        self.assertIn("metadata", explanation)

        # Verify explanation content
        sections = explanation["sections"]
        self.assertIn("Problem Understanding", sections)
        self.assertIn("Reasoning Process", sections)
        self.assertIn("Tool Usage", sections)
        self.assertIn("Result Verification", sections)
        self.assertIn("Key Insights", sections)

    def test_verification(self):
        """Test result verification"""
        problem = "Calculate 10 - 5"

        result = self.api.solve(problem)

        # Verify verification result
        verification = result["verification"]
        self.assertIn("status", verification)
        self.assertIn("checks", verification)
        self.assertIn("overall_passed", verification)

        # Verify check items
        self.assertGreater(len(verification["checks"]), 0)

        # Verify overall result
        self.assertTrue(verification["overall_passed"])

    def test_stats_calculation(self):
        """Test stats calculation"""
        # Solve multiple problems
        problems = [
            "Calculate 1 + 1",
            "Calculate 2 * 2",
            "Calculate 3 / 0"  # This will fail
        ]

        # Configure third problem to fail
        def side_effect(problem):
            if "3 / 0" in problem:
                raise Exception("Division by zero")
            return """
            <parse>
            type: arithmetic
            expression: "1 + 1"
            target: compute
            </parse>
            """

        self.mock_modelA.generate_parse.side_effect = side_effect

        for problem in problems:
            try:
                self.api.solve(problem)
            except:
                pass

        # Get stats
        stats = self.api.get_stats()

        # Verify stats
        self.assertEqual(stats["total_problems"], 3)
        self.assertEqual(stats["successful"], 2)
        self.assertEqual(stats["failed"], 1)
        self.assertAlmostEqual(stats["success_rate"], 2/3)
        self.assertGreater(stats["avg_time"], 0)

    def test_reset_stats(self):
        """Test resetting stats"""
        # Solve some problems first
        self.api.solve("Calculate 1 + 1")
        self.api.solve("Calculate 2 + 2")

        # Verify stats are non-zero
        self.assertEqual(self.api.stats["total_problems"], 2)

        # Reset stats
        self.api.reset_stats()

        # Verify stats are reset
        self.assertEqual(self.api.stats["total_problems"], 0)
        self.assertEqual(self.api.stats["successful"], 0)
        self.assertEqual(self.api.stats["failed"], 0)
        self.assertEqual(self.api.stats["total_time"], 0.0)


if __name__ == '__main__':
    unittest.main()
