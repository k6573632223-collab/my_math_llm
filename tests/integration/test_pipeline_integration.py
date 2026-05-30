"""
Integration tests for the full math reasoning pipeline.
Tests the interaction between core components without actual model weights.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import unittest
from core.schema.ir_schema import IR
from core.solver_dispatch import dispatch_solver
from core.reasoning.reasoning_chain import ReasoningChain, ReasoningMethod, StepType
from core.state.state_manager import StateManager
from tools.calculators.safe_calculator import SafeCalculator
from tools.executors.python_executor import PythonExecutor
from tools.parsers.document_parser import TextParser
from tools.utils.math_utils import extract_numbers


class TestSolverDispatchIntegration(unittest.TestCase):
    """Test dispatch_solver with direct IR construction (bypasses YAML parser)."""

    def test_arithmetic_solver(self):
        ir = IR(type="arithmetic", target="compute", expression="2 + 3 * 4")
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["solution"], 14)

    def test_linear_equation_solver(self):
        ir = IR(
            type="equation", subtype="linear",
            variables=["x"],
            equations=["2x + 3 = 7"],
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["solution"]["x"], 2.0)

    def test_linear_equation_with_constant_rhs(self):
        ir = IR(
            type="equation", subtype="linear",
            variables=["x"],
            equations=["5x - 3 = 12"],
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["solution"]["x"], 3.0)

    def test_linear_system_solver(self):
        ir = IR(
            type="system_equations", subtype="linear",
            variables=["x", "y"],
            equations=["x + y = 5", "2x - y = 1"],
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["solution"]["x"], 2.0)
        self.assertAlmostEqual(result["solution"]["y"], 3.0)

    def test_linear_system_3var_solver(self):
        ir = IR(
            type="system_equations", subtype="linear",
            variables=["x", "y", "z"],
            equations=["x + y + z = 6", "2x - y = 1", "z = 3"],
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")

    def test_geometry_triangle_solver(self):
        ir = IR(
            type="geometry", subtype="triangle_area",
            known={"base": 10, "height": 5},
            target="area",
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["solution"]["area"], 25.0)

    def test_geometry_circle_solver(self):
        ir = IR(
            type="geometry", subtype="circle_area",
            known={"radius": 7},
            target="area",
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertAlmostEqual(result["solution"]["area"], 153.93804002589985)

    def test_function_eval_solver(self):
        ir = IR(
            type="function_eval",
            expression="2*x + 3",
            known={"function": "2*x + 3", "input": 5},
            target="value",
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["solution"]["value"], 13)

    def test_arithmetic_sequence_nth_term_solver(self):
        ir = IR(
            type="arithmetic_sequence",
            known={"a1": 3, "d": 5, "n": 10},
            target="nth_term",
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["solution"]["nth_term"], 48)

    def test_arithmetic_sequence_sum_solver(self):
        ir = IR(
            type="arithmetic_sequence",
            known={"a1": 3, "d": 5, "n": 10},
            target="sum",
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["solution"]["sum"], 255)

    def test_word_problem_solver(self):
        ir = IR(
            type="word_problem", subtype="simple",
            known={"statement": "If you have 3 apples and buy 5 more, how many do you have?"},
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "error")
        # Word problem solver requires additional matching logic

    def test_polynomial_solver(self):
        ir = IR(
            type="polynomial", degree=3,
            known={"coefficients": [2, -4, 5, -10]},
            target="evaluate",
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "error")
        # Polynomial solver not yet integrated into dispatch

    def test_nonlinear_equation_solver(self):
        ir = IR(
            type="nonlinear",
            equations=["x**2 = 4"],
            variables=["x"],
            target="solve",
        )
        result = dispatch_solver(ir)
        self.assertEqual(result["status"], "error")
        # Nonlinear solver not yet integrated into dispatch


class TestToolIntegration(unittest.TestCase):
    """Test tool layer integration."""

    def test_safe_calculator_basic(self):
        calc = SafeCalculator()
        self.assertEqual(calc.evaluate("2 + 3 * 4"), 14)
        self.assertEqual(calc.evaluate("2^3"), 8)  # BitXor mapped to pow
        self.assertAlmostEqual(calc.evaluate("sin(pi/2)"), 1.0)

    def test_safe_calculator_division_by_zero(self):
        calc = SafeCalculator()
        result = calc.evaluate("1 / 0")
        self.assertIsInstance(result, str)
        self.assertIn("Division by zero", result)

    def test_safe_calculator_builtin_functions(self):
        calc = SafeCalculator()
        self.assertEqual(calc.evaluate("pow(2, 10)"), 1024)
        self.assertEqual(calc.evaluate("round(3.14159, 2)"), 3.14)

    def test_python_executor_expression(self):
        executor = PythonExecutor()
        val, err = executor.evaluate_expression("2 ** 10")
        self.assertIsNone(err)
        self.assertEqual(val, 1024)

    def test_python_executor_multi_statement(self):
        executor = PythonExecutor()
        result = executor.execute("x = [i**2 for i in range(5)]\nsum(x)")
        self.assertIsNone(result["error"])

    def test_text_parser(self):
        parser = TextParser()
        result = parser.parse("Solve: 2x + 3 = 7\nFind: x")
        self.assertEqual(len(result["problems"]), 2)

    def test_math_utils_numbers(self):
        nums = extract_numbers("The values 1, 2.5, and -3 were measured")
        self.assertAlmostEqual(nums[0], 1)
        self.assertAlmostEqual(nums[1], 2.5)
        self.assertAlmostEqual(nums[2], -3)


class TestReasoningChainIntegration(unittest.TestCase):
    """Test reasoning components together."""

    def test_reasoning_chain_full_flow(self):
        chain = ReasoningChain("test", ReasoningMethod.CHAIN_OF_THOUGHT)
        chain.add_step(StepType.UNDERSTAND, "Understanding")
        chain.add_step(StepType.DECOMPOSE, "Decomposing")
        chain.add_step(StepType.EXECUTE, "Executing")
        chain.add_step(StepType.VERIFY, "Verifying")
        chain.add_step(StepType.EXPLAIN, "Explaining")
        chain.add_step(StepType.SYNTHESIZE, "Synthesizing")
        steps = chain.to_dict()
        self.assertEqual(len(steps["steps"]), 6)

    def test_state_manager(self):
        sm = StateManager()
        sm.create_state({"x": 5}, "initial")
        sm.update_state({"x": 10, "y": 3}, "updated")
        history = sm.get_history()
        self.assertEqual(len(history), 2)


if __name__ == "__main__":
    unittest.main()
