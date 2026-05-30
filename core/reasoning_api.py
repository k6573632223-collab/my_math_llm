"""
Unified Reasoning API
Provides a complete reasoning pipeline interface
"""

from typing import Dict, Any, Optional
import logging
from datetime import datetime

from core.schema.ir_schema import IR
from core.parsers.parser_interface import parse_text_to_ir
from core.solver_dispatch import dispatch_solver
from core.reasoning.reasoning_chain import ReasoningChain, ReasoningMethod, StepType
from core.state.state_manager import StateManager, ConsistencyChecker
from core.explainability.explainability_layer import ExplainabilityLayer, ExplanationLevel
from tools.calculators.safe_calculator import SafeCalculator


class ReasoningAPI:
    """Unified Reasoning API"""
    
    def __init__(self, 
                 modelA=None, 
                 modelB=None,
                 log_level=logging.INFO):
        """
        Initialize the Reasoning API
        
        Args:
            modelA: Parsing model
            modelB: Solving model
            log_level: Logging level
        """
        self.modelA = modelA
        self.modelB = modelB
        self.calculator = SafeCalculator()
        
        # Initialize components
        self.state_manager = StateManager()
        self.explainability = ExplainabilityLayer()
        
        # Setup logging
        self.logger = self._setup_logger(log_level)
        
        # Statistics
        self.stats = {
            "total_problems": 0,
            "successful": 0,
            "failed": 0,
            "total_time": 0.0
        }
    
    def _setup_logger(self, level):
        """Set up the logger"""
        logger = logging.getLogger(__name__)
        logger.setLevel(level)
        
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
        
        return logger
    
    def solve(self, problem_text: str, method: ReasoningMethod = ReasoningMethod.CHAIN_OF_THOUGHT) -> Dict[str, Any]:
        """
        Solve a math problem
        
        Args:
            problem_text: The problem text
            method: The reasoning method
            
        Returns:
            A result dictionary containing the full reasoning process
        """
        self.logger.info(f"Starting to solve problem: {problem_text[:50]}...")
        start_time = datetime.now()
        
        try:
            # 1. Create reasoning chain
            reasoning_chain = ReasoningChain(problem_text, method)
            reasoning_chain.add_step(
                StepType.UNDERSTAND,
                f"Understanding problem: {problem_text}"
            )
            
            # 2. Initial state
            initial_state = {
                "problem_text": problem_text,
                "method": method.value,
                "start_time": start_time.isoformat()
            }
            self.state_manager.create_state(initial_state, "Initial state")
            
            # 3. Parse the problem
            parse_text = self._parse_problem(problem_text, reasoning_chain)
            
            # 4. Convert to IR
            ir = self._convert_to_ir(parse_text, reasoning_chain)
            
            # 5. Solve
            solver_result = self._solve_with_tools(ir, reasoning_chain)
            
            # 6. Generate solution
            solution_text = self._generate_solution(parse_text, solver_result, reasoning_chain)
            
            # 7. Verify result
            verification = self._verify_result(solver_result, reasoning_chain)
            
            # 8. Generate explanation
            explanation = self._generate_explanation(reasoning_chain, solver_result)
            
            # 9. Update statistics
            self._update_stats(start_time, success=True)
            
            # 10. Return complete result
            result = self._build_result(
                problem_text, ir, solver_result, solution_text,
                reasoning_chain, verification, explanation
            )
            
            self.logger.info("Problem solved successfully")
            return result
            
        except Exception as e:
            self.logger.error(f"Error solving problem: {str(e)}")
            self._update_stats(start_time, success=False)
            
            # Return error result
            return self._build_error_result(problem_text, str(e))
    
    def _parse_problem(self, problem_text: str, reasoning_chain: ReasoningChain) -> str:
        """Parse the problem"""
        self.logger.debug("Parsing problem")
        reasoning_chain.add_step(
            StepType.DECOMPOSE,
            "Decomposing the problem into a parseable structure"
        )
        
        if self.modelA:
            parse_text = self.modelA.generate_parse(problem_text)
            reasoning_chain.add_step(
                StepType.EXECUTE,
                f"Parsed problem using ModelA, obtained YAML representation",
                result={"parse_text_length": len(parse_text)}
            )
        else:
            # If no ModelA, use simple parsing
            # Strip leading non-math tokens like 'Calculate', 'Solve', 'Find' etc.
            expression = problem_text.strip()
            # Remove common prefixes
            for prefix in ['calculate ', 'Calculate ', 'solve ', 'Solve ', 'find ', 'Find ',
                           'evaluate ', 'Evaluate ', 'compute ', 'Compute ']:
                if expression.startswith(prefix):
                    expression = expression[len(prefix):]
                    break
            # Wrap expression in quotes to ensure safe YAML parsing (avoid 2 + 3 * 4 being parsed as a number)
            safe_expr = expression.replace('"', '\\"')
            parse_text = f"<parse>\ntype: arithmetic\nexpression: \"{safe_expr}\"\ntarget: compute\n</parse>"
            reasoning_chain.add_step(
                StepType.EXECUTE,
                "Using default parser",
                result={"parse_text": parse_text}
            )
        
        return parse_text
    
    def _convert_to_ir(self, parse_text: str, reasoning_chain: ReasoningChain) -> IR:
        """Convert to IR"""
        self.logger.debug("Converting to IR")
        reasoning_chain.add_step(
            StepType.DECOMPOSE,
            "Converting parsed result to intermediate representation (IR)"
        )
        
        try:
            ir = parse_text_to_ir(parse_text)
            reasoning_chain.add_step(
                StepType.EXECUTE,
                f"Successfully converted to IR: {ir.type}/{ir.subtype}",
                result={"ir_type": ir.type, "ir_subtype": ir.subtype}
            )
            
            # Update state
            self.state_manager.update_state({
                "ir_type": ir.type,
                "ir_subtype": ir.subtype,
                "variables": ir.variables,
                "equations": ir.equations
            }, "IR conversion complete")
            
            return ir
            
        except Exception as e:
            reasoning_chain.add_step(
                StepType.VERIFY,
                f"IR conversion failed: {str(e)}",
                result={"error": str(e)}
            )
            raise
    
    def _solve_with_tools(self, ir: IR, reasoning_chain: ReasoningChain) -> Dict[str, Any]:
        """Solve using tools"""
        self.logger.debug(f"Solving with tools: {ir.type}/{ir.subtype}")
        reasoning_chain.add_step(
            StepType.TOOL_SELECT,
            f"Selecting solving tools, problem type: {ir.type}/{ir.subtype}"
        )
        
        # Select tool based on problem type
        if ir.type == "arithmetic" and ir.expression is not None:
            # Use safe calculator
            reasoning_chain.add_step(
                StepType.EXECUTE,
                f"Using safe calculator to compute: {ir.expression}"
            )
            
            result = self.calculator.evaluate(ir.expression)
            # Check if result is an error string (string return from calculator)
            is_error = isinstance(result, str) and result.startswith(("Calculation error:", "Security error:", "Unknown error:"))
            solver_result = {
                "status": "error" if is_error else "ok",
                "solution": result,
                "type": "arithmetic",
                "meta": {"method": "safe_calculator"}
            }
            
        else:
            # Use existing solvers
            reasoning_chain.add_step(
                StepType.EXECUTE,
                f"Using solver dispatch system"
            )
            
            solver_result = dispatch_solver(ir)
        
        reasoning_chain.add_step(
            StepType.VERIFY,
            f"Solving complete, status: {solver_result.get('status')}",
            result={"solver_status": solver_result.get('status')}
        )
        
        # Update state
        self.state_manager.update_state({
            "solver_result": solver_result,
            "solution": solver_result.get('solution')
        }, "Solving complete")
        
        return solver_result
    
    def _generate_solution(self, parse_text: str, solver_result: Dict[str, Any], 
                          reasoning_chain: ReasoningChain) -> str:
        """Generate solution text"""
        self.logger.debug("Generating solution")
        reasoning_chain.add_step(
            StepType.SYNTHESIZE,
            "Synthesizing solver results into a solution"
        )
        
        if self.modelB and solver_result.get('status') == 'ok':
            solution_text = self.modelB.generate_solution(parse_text)
            reasoning_chain.add_step(
                StepType.EXECUTE,
                "Generated solution text using ModelB",
                result={"solution_text_length": len(solution_text)}
            )
        else:
            # Generate simple solution
            if solver_result.get('status') == 'ok':
                solution_text = f"Solution: {solver_result.get('solution')}"
            else:
                solution_text = f"Solving failed: {solver_result.get('message', 'Unknown error')}"
            
            reasoning_chain.add_step(
                StepType.EXECUTE,
                "Generated default solution",
                result={"solution_text": solution_text}
            )
        
        return solution_text
    
    def _verify_result(self, solver_result: Dict[str, Any], reasoning_chain: ReasoningChain) -> Dict[str, Any]:
        """Verify the result"""
        self.logger.debug("Verifying result")
        reasoning_chain.add_step(
            StepType.VERIFY,
            "Verifying correctness and consistency of the solver result"
        )
        
        verification = {
            "status": solver_result.get('status'),
            "checks": []
        }
        
        # Check 1: Status check
        if solver_result.get('status') == 'ok':
            verification["checks"].append({
                "name": "Status check",
                "passed": True,
                "message": "Solving status is normal"
            })
        else:
            verification["checks"].append({
                "name": "Status check",
                "passed": False,
                "message": f"Solving failed: {solver_result.get('message')}"
            })
        
        # Check 2: Numeric sanity
        if solver_result.get('status') == 'ok' and 'solution' in solver_result:
            solution = solver_result['solution']
            if isinstance(solution, (int, float)):
                if abs(solution) > 1e10:
                    verification["checks"].append({
                        "name": "Numeric range check",
                        "passed": False,
                        "message": "Result value is too large"
                    })
                elif abs(solution) < 1e-10 and solution != 0:
                    verification["checks"].append({
                        "name": "Numeric precision check",
                        "passed": True,
                        "message": "Result is close to zero, be aware of numerical errors"
                    })
                else:
                    verification["checks"].append({
                        "name": "Numeric range check",
                        "passed": True,
                        "message": "Value is within a reasonable range"
                    })
        
        # Check 3: Consistency check
        current_state = self.state_manager.get_current_state()
        if current_state:
            completeness = ConsistencyChecker.check_completeness(
                ["problem_text", "ir_type", "solver_result"],
                current_state
            )
            verification["checks"].append({
                "name": "State completeness check",
                "passed": completeness["complete"],
                "message": f"Completeness: {completeness['complete']}",
                "details": completeness
            })
        
        # Overall verification result
        all_passed = all(check["passed"] for check in verification["checks"])
        verification["overall_passed"] = all_passed
        
        reasoning_chain.add_step(
            StepType.VERIFY,
            f"Verification complete, overall result: {'Passed' if all_passed else 'Failed'}",
            result={"verification": verification}
        )
        
        return verification
    
    def _generate_explanation(self, reasoning_chain: ReasoningChain, 
                            solver_result: Dict[str, Any]) -> Dict[str, Any]:
        """Generate explanation"""
        self.logger.debug("Generating explanation")
        reasoning_chain.add_step(
            StepType.EXPLAIN,
            "Generating explanation of the reasoning process"
        )
        
        explanation = self.explainability.generate_explanation(
            reasoning_chain,
            solver_result,
            ExplanationLevel.STANDARD
        )
        
        reasoning_chain.add_step(
            StepType.EXPLAIN,
            "Explanation generation complete",
            result={"explanation_level": explanation.level.value}
        )
        
        return explanation.to_dict()
    
    def _build_result(self, problem_text: str, ir: IR, solver_result: Dict[str, Any],
                     solution_text: str, reasoning_chain: ReasoningChain,
                     verification: Dict[str, Any], explanation: Dict[str, Any]) -> Dict[str, Any]:
        """Build the complete result"""
        # Determine overall success based on solver status
        overall_success = solver_result.get('status') == 'ok'
        return {
            "problem": problem_text,
            "ir": ir.__dict__,
            "solver_result": solver_result,
            "solution": solution_text,
            "reasoning_chain": reasoning_chain.to_dict(),
            "verification": verification,
            "explanation": explanation,
            "state_history": self.state_manager.get_history(),
            "stats": self.stats.copy(),
            "timestamp": datetime.now().isoformat(),
            "success": overall_success
        }
    
    def _build_error_result(self, problem_text: str, error_message: str) -> Dict[str, Any]:
        """Build an error result"""
        return {
            "problem": problem_text,
            "error": error_message,
            "success": False,
            "timestamp": datetime.now().isoformat(),
            "stats": self.stats.copy()
        }
    
    def _update_stats(self, start_time: datetime, success: bool):
        """Update statistics"""
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        self.stats["total_problems"] += 1
        self.stats["total_time"] += duration
        
        if success:
            self.stats["successful"] += 1
        else:
            self.stats["failed"] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get statistics"""
        stats = self.stats.copy()
        if stats["total_problems"] > 0:
            stats["success_rate"] = stats["successful"] / stats["total_problems"]
            stats["avg_time"] = stats["total_time"] / stats["total_problems"]
        else:
            stats["success_rate"] = 0.0
            stats["avg_time"] = 0.0
        
        return stats
    
    def reset_stats(self):
        """Reset statistics"""
        self.stats = {
            "total_problems": 0,
            "successful": 0,
            "failed": 0,
            "total_time": 0.0
        }
    
    def save_state(self, filepath: str):
        """Save state to file"""
        self.state_manager.save_to_file(filepath)
    
    def load_state(self, filepath: str):
        """Load state from file"""
        self.state_manager.load_from_file(filepath)