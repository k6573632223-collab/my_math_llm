"""
Explainability Layer
Generates explanations and visualizations of the reasoning process
"""

from typing import Dict, Any, List, Optional
import json
from datetime import datetime
from dataclasses import dataclass
from enum import Enum


class ExplanationLevel(Enum):
    """Explanation level"""
    MINIMAL = "minimal"      # Minimal explanation
    STANDARD = "standard"    # Standard explanation
    DETAILED = "detailed"    # Detailed explanation
    DEBUG = "debug"          # Debug level


@dataclass
class Explanation:
    """Explanation object"""
    level: ExplanationLevel
    sections: Dict[str, str]
    metadata: Dict[str, Any]
    
    def to_text(self) -> str:
        """Convert to text format"""
        text = f"Explanation level: {self.level.value}\n"
        text += "=" * 40 + "\n"
        
        for section, content in self.sections.items():
            text += f"\n{section}:\n"
            text += "-" * 20 + "\n"
            text += content + "\n"
        
        return text
    
    def to_html(self) -> str:
        """Convert to HTML format"""
        html = f"""
        <div class="explanation">
            <h3>Explanation level: {self.level.value}</h3>
            <div class="timestamp">Generated at: {datetime.now().isoformat()}</div>
        """
        
        for section, content in self.sections.items():
            html += f"""
            <div class="section">
                <h4>{section}</h4>
                <pre>{content}</pre>
            </div>
            """
        
        html += "</div>"
        return html
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary"""
        return {
            "level": self.level.value,
            "sections": self.sections,
            "metadata": self.metadata
        }


class ExplainabilityLayer:
    """Explainability layer"""
    
    def __init__(self):
        self.explanations = []
    
    def generate_explanation(self, 
                           reasoning_chain: Any,
                           solver_result: Dict[str, Any],
                           level: ExplanationLevel = ExplanationLevel.STANDARD) -> Explanation:
        """Generate an explanation"""
        
        sections = {}
        
        # 1. Problem understanding explanation
        sections["Problem Understanding"] = self._explain_problem_understanding(reasoning_chain)
        
        # 2. Reasoning process explanation
        sections["Reasoning Process"] = self._explain_reasoning_process(reasoning_chain, level)
        
        # 3. Tool usage explanation
        sections["Tool Usage"] = self._explain_tool_usage(reasoning_chain, solver_result)
        
        # 4. Result verification explanation
        sections["Result Verification"] = self._explain_result_verification(solver_result)
        
        # 5. Key insights
        sections["Key Insights"] = self._explain_key_insights(reasoning_chain, solver_result)
        
        metadata = {
            "generated_at": datetime.now().isoformat(),
            "explanation_id": f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            "level": level.value
        }
        
        explanation = Explanation(
            level=level,
            sections=sections,
            metadata=metadata
        )
        
        self.explanations.append(explanation)
        return explanation
    
    def _explain_problem_understanding(self, reasoning_chain: Any) -> str:
        """Explain problem understanding"""
        if hasattr(reasoning_chain, 'problem_text'):
            problem_text = reasoning_chain.problem_text
        else:
            problem_text = "Unknown problem"
        
        explanation = f"Original problem: {problem_text}\n\n"
        
        # Analyze problem type
        if "equation" in problem_text.lower() or "solve" in problem_text.lower():
            explanation += "Problem type: Equation solving\n"
        elif "geometry" in problem_text.lower() or "area" in problem_text.lower() or "volume" in problem_text.lower():
            explanation += "Problem type: Geometry calculation\n"
        elif "calculate" in problem_text.lower() or "arithmetic" in problem_text.lower():
            explanation += "Problem type: Arithmetic operation\n"
        else:
            explanation += "Problem type: Comprehensive application\n"
        
        return explanation
    
    def _explain_reasoning_process(self, reasoning_chain: Any, level: ExplanationLevel) -> str:
        """Explain the reasoning process"""
        explanation = ""
        
        if hasattr(reasoning_chain, 'steps'):
            steps = reasoning_chain.steps
            explanation += f"Number of reasoning steps: {len(steps)}\n\n"
            
            for i, step in enumerate(steps, 1):
                if hasattr(step, 'step_type'):
                    step_type = step.step_type.value if hasattr(step.step_type, 'value') else str(step.step_type)
                    content = step.content
                    
                    explanation += f"Step {i} ({step_type}):\n"
                    explanation += f"  {content}\n"
                    
                    if level in [ExplanationLevel.DETAILED, ExplanationLevel.DEBUG]:
                        if hasattr(step, 'result') and step.result:
                            explanation += f"  Result: {step.result}\n"
                    
                    explanation += "\n"
        
        return explanation
    
    def _explain_tool_usage(self, reasoning_chain: Any, solver_result: Dict[str, Any]) -> str:
        """Explain tool usage"""
        explanation = ""
        
        if solver_result.get("type"):
            explanation += f"Solver type: {solver_result['type']}\n"
        
        if solver_result.get("meta", {}).get("method"):
            explanation += f"Computation method: {solver_result['meta']['method']}\n"
        
        if solver_result.get("status") == "ok":
            explanation += "Tool usage status: Success\n"
            if "solution" in solver_result:
                explanation += f"Computation result: {solver_result['solution']}\n"
        else:
            explanation += f"Tool usage status: Failed - {solver_result.get('message', 'Unknown error')}\n"
        
        return explanation
    
    def _explain_result_verification(self, solver_result: Dict[str, Any]) -> str:
        """Explain result verification"""
        explanation = ""
        
        if solver_result.get("status") == "ok":
            explanation += "Result status: Verification passed\n"
            
            # Check numeric sanity
            if "solution" in solver_result:
                solution = solver_result["solution"]
                if isinstance(solution, (int, float)):
                    if abs(solution) > 1e10:
                        explanation += "Warning: Result value is too large, recommend checking input\n"
                    elif abs(solution) < 1e-10 and solution != 0:
                        explanation += "Note: Result is close to zero, may be numerical error\n"
        
        else:
            explanation += "Result status: Verification failed\n"
            explanation += f"Error message: {solver_result.get('message', 'Unknown error')}\n"
        
        return explanation
    
    def _explain_key_insights(self, reasoning_chain: Any, solver_result: Dict[str, Any]) -> str:
        """Explain key insights"""
        insights = []
        
        # Insight 1: Problem complexity
        if hasattr(reasoning_chain, 'steps'):
            num_steps = len(reasoning_chain.steps)
            if num_steps > 5:
                insights.append("This is a complex problem requiring multi-step reasoning")
            else:
                insights.append("This is a relatively simple problem")
        
        # Insight 2: Solution method
        if solver_result.get("meta", {}).get("method"):
            method = solver_result["meta"]["method"]
            insights.append(f"Used {method} method for solving")
        
        # Insight 3: Result characteristics
        if solver_result.get("status") == "ok" and "solution" in solver_result:
            solution = solver_result["solution"]
            if isinstance(solution, (int, float)):
                if solution == 0:
                    insights.append("Result is 0, may indicate a balanced state or special case")
                elif solution < 0:
                    insights.append("Result is negative, may have special meaning in certain contexts")
        
        # Insight 4: Potential issues
        if solver_result.get("status") != "ok":
            insights.append("Encountered issues during solving, may need to adjust the method or check input")
        
        explanation = "\n".join([f"• {insight}" for insight in insights])
        return explanation if explanation else "No key insights available"
    
    def visualize_reasoning_tree(self, reasoning_chain: Any) -> str:
        """Visualize the reasoning tree"""
        if not hasattr(reasoning_chain, 'to_tree_dict'):
            return "Reasoning tree visualization not available"
        
        tree_data = reasoning_chain.to_tree_dict()
        
        # Simple text visualization
        def visualize_node(node, depth=0):
            indent = "  " * depth
            result = f"{indent}├─ {node['thought']} (Score: {node.get('score', 0)})\n"
            
            for child in node.get("children", []):
                result += visualize_node(child, depth + 1)
            
            return result
        
        visualization = "Reasoning tree visualization:\n"
        visualization += "=" * 40 + "\n"
        visualization += visualize_node(tree_data)
        
        return visualization
    
    def generate_step_explanation(self, step: Any) -> str:
        """Generate explanation for a single step"""
        explanation = ""
        
        if hasattr(step, 'step_type'):
            step_type = step.step_type.value if hasattr(step.step_type, 'value') else str(step.step_type)
            explanation += f"Step type: {step_type}\n"
        
        if hasattr(step, 'content'):
            explanation += f"Step content: {step.content}\n"
        
        if hasattr(step, 'result'):
            explanation += f"Step result: {step.result}\n"
        
        # Add type-specific explanation
        if hasattr(step, 'step_type'):
            if "understand" in step_type.lower():
                explanation += "\nThis step aims to understand the essence and requirements of the problem."
            elif "decompose" in step_type.lower():
                explanation += "\nThis step decomposes a complex problem into simpler sub-problems."
            elif "tool" in step_type.lower():
                explanation += "\nThis step selects the appropriate tool to solve the problem."
            elif "execute" in step_type.lower():
                explanation += "\nThis step executes the specific calculation or operation."
            elif "verify" in step_type.lower():
                explanation += "\nThis step verifies the correctness of the result."
        
        return explanation
    
    def save_explanations(self, filepath: str):
        """Save all explanations to file"""
        data = {
            "explanations": [exp.to_dict() for exp in self.explanations],
            "total_count": len(self.explanations),
            "saved_at": datetime.now().isoformat()
        }
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)