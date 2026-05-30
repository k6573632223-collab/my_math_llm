"""
Reasoning Chain System
Implements Chain-of-Thought, Tree-of-Thought, State-of-Thought and other reasoning methods
"""

from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional
from enum import Enum
import json
import time


class ReasoningMethod(Enum):
    """Reasoning method enum"""
    CHAIN_OF_THOUGHT = "chain_of_thought"
    TREE_OF_THOUGHT = "tree_of_thought"
    STATE_OF_THOUGHT = "state_of_thought"
    STEP_BY_STEP = "step_by_step"


class StepType(Enum):
    """Reasoning step type"""
    UNDERSTAND = "understand"
    DECOMPOSE = "decompose"
    TOOL_SELECT = "tool_select"
    EXECUTE = "execute"
    VERIFY = "verify"
    SYNTHESIZE = "synthesize"
    EXPLAIN = "explain"


@dataclass
class ReasoningStep:
    """A single reasoning step"""
    step_type: StepType
    content: str
    result: Optional[Any] = None
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self):
        return {
            "step_type": self.step_type.value,
            "content": self.content,
            "result": self.result,
            "timestamp": self.timestamp,
            "metadata": self.metadata
        }


@dataclass
class ReasoningChain:
    """Reasoning chain"""
    problem_text: str
    method: ReasoningMethod = ReasoningMethod.CHAIN_OF_THOUGHT
    steps: List[ReasoningStep] = field(default_factory=list)
    state: Dict[str, Any] = field(default_factory=dict)
    
    def add_step(self, step_type: StepType, content: str, result=None, metadata=None):
        """Add a reasoning step"""
        step = ReasoningStep(
            step_type=step_type,
            content=content,
            result=result,
            metadata=metadata or {}
        )
        self.steps.append(step)
        return step
    
    def get_last_step(self) -> Optional[ReasoningStep]:
        """Get the last step"""
        return self.steps[-1] if self.steps else None
    
    def update_state(self, key: str, value: Any):
        """Update state"""
        self.state[key] = value
    
    def get_state(self, key: str, default=None):
        """Get state"""
        return self.state.get(key, default)
    
    def to_dict(self):
        """Convert to dictionary"""
        return {
            "problem_text": self.problem_text,
            "method": self.method.value,
            "steps": [step.to_dict() for step in self.steps],
            "state": self.state
        }
    
    def to_json(self):
        """Convert to JSON"""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)
    
    def get_explanation(self) -> str:
        """Generate explanation text"""
        explanation = f"Problem: {self.problem_text}\n"
        explanation += f"Reasoning method: {self.method.value}\n\n"
        
        for i, step in enumerate(self.steps, 1):
            explanation += f"Step {i} ({step.step_type.value}):\n"
            explanation += f"  Content: {step.content}\n"
            if step.result:
                explanation += f"  Result: {step.result}\n"
            explanation += "\n"
        
        return explanation


class TreeOfThoughtNode:
    """Tree-of-Thought node"""
    def __init__(self, thought: str, parent=None):
        self.thought = thought
        self.parent = parent
        self.children = []
        self.score = 0.0
        self.metadata = {}
    
    def add_child(self, thought: str):
        """Add a child node"""
        child = TreeOfThoughtNode(thought, parent=self)
        self.children.append(child)
        return child


class TreeOfThought:
    """Tree-of-Thought reasoning tree"""
    def __init__(self, root_thought: str):
        self.root = TreeOfThoughtNode(root_thought)
        self.current = self.root
    
    def expand(self, thoughts: List[str]):
        """Expand child nodes of the current node"""
        for thought in thoughts:
            self.current.add_child(thought)
    
    def select_best_child(self) -> Optional[TreeOfThoughtNode]:
        """Select the best child node"""
        if not self.current.children:
            return None
        return max(self.current.children, key=lambda x: x.score)
    
    def to_tree_dict(self):
        """Convert to tree dictionary"""
        def node_to_dict(node):
            return {
                "thought": node.thought,
                "score": node.score,
                "children": [node_to_dict(child) for child in node.children]
            }
        return node_to_dict(self.root)