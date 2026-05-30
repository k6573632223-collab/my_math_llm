"""
End-to-end tests for the complete math reasoning pipeline.
Tests the full ReasoningAPI interface end-to-end.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import unittest
from core.reasoning_api import ReasoningAPI


class TestE2EPipeline(unittest.TestCase):
    """End-to-end tests using the ReasoningAPI."""

    @classmethod
    def setUpClass(cls):
        cls.api = ReasoningAPI()

    def test_basic_arithmetic(self):
        """Simple arithmetic from input to solution."""
        result = self.api.solve("2 + 3 * 4")
        self.assertTrue(result["success"])
        self.assertEqual(result["solver_result"]["solution"], 14)
        self.assertIn("explanation", result)
        self.assertIn("reasoning_chain", result)

    def test_complex_arithmetic(self):
        """Complex arithmetic with exponents and parentheses."""
        # Use pow() function for power to avoid Python bitwise XOR semantics
        result = self.api.solve("pow(2, 3) + 4 * (5 + 1)")
        self.assertTrue(result["success"])
        self.assertEqual(result["solver_result"]["solution"], 32)

    def test_error_handling(self):
        """Division by zero should be handled gracefully."""
        result = self.api.solve("1 / 0")
        self.assertFalse(result["success"])

    def test_result_structure(self):
        """Ensure all expected keys in the result."""
        result = self.api.solve("10 - 5")
        self.assertIn("problem", result)
        self.assertIn("ir", result)
        self.assertIn("solver_result", result)
        self.assertIn("solution", result)
        self.assertIn("reasoning_chain", result)
        self.assertIn("verification", result)
        self.assertIn("explanation", result)
        self.assertIn("state_history", result)
        self.assertIn("stats", result)
        self.assertIn("timestamp", result)

    def test_state_persistence(self):
        """State manager tracks history."""
        self.api.solve("1 + 1")
        self.api.solve("2 + 2")
        stats = self.api.get_stats()
        self.assertGreaterEqual(stats["total_problems"], 2)
        self.assertGreater(stats["success_rate"], 0)


if __name__ == "__main__":
    unittest.main()
