"""
State Management System
Manages state throughout the reasoning process, ensuring consistency and recoverability.
"""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List
import json
import time
import hashlib


@dataclass
class StateSnapshot:
    """State snapshot"""
    state_id: str
    timestamp: float
    data: Dict[str, Any]
    parent_id: Optional[str] = None
    description: str = ""

    def to_dict(self):
        return {
            "state_id": self.state_id,
            "timestamp": self.timestamp,
            "data": self.data,
            "parent_id": self.parent_id,
            "description": self.description
        }


class StateManager:
    """State manager"""

    def __init__(self, initial_state: Optional[Dict[str, Any]] = None):
        self.states: Dict[str, StateSnapshot] = {}
        self.current_state_id: Optional[str] = None
        self.state_history: List[str] = []

        if initial_state:
            self.create_state(initial_state, "Initial state")

    def _generate_state_id(self, data: Dict[str, Any]) -> str:
        """Generate a state ID"""
        data_str = json.dumps(data, sort_keys=True)
        return hashlib.md5(data_str.encode()).hexdigest()[:16]

    def create_state(self, data: Dict[str, Any], description: str = "") -> str:
        """Create a new state"""
        state_id = self._generate_state_id(data)

        snapshot = StateSnapshot(
            state_id=state_id,
            timestamp=time.time(),
            data=data.copy(),
            parent_id=self.current_state_id,
            description=description
        )

        self.states[state_id] = snapshot
        self.current_state_id = state_id
        self.state_history.append(state_id)

        return state_id

    def update_state(self, updates: Dict[str, Any], description: str = "") -> str:
        """Update the current state"""
        if not self.current_state_id:
            return self.create_state(updates, description)

        current_state = self.states[self.current_state_id].data.copy()
        current_state.update(updates)

        return self.create_state(current_state, description)

    def get_current_state(self) -> Optional[Dict[str, Any]]:
        """Get the current state"""
        if not self.current_state_id:
            return None
        return self.states[self.current_state_id].data.copy()

    def get_state(self, state_id: str) -> Optional[Dict[str, Any]]:
        """Get a specific state by ID"""
        if state_id not in self.states:
            return None
        return self.states[state_id].data.copy()

    def rollback(self, state_id: str) -> bool:
        """Rollback to a specific state"""
        if state_id not in self.states:
            return False

        self.current_state_id = state_id
        # Truncate history
        idx = self.state_history.index(state_id)
        self.state_history = self.state_history[:idx + 1]

        return True

    def get_state_diff(self, state_id1: str, state_id2: str) -> Dict[str, Any]:
        """Get the diff between two states"""
        state1 = self.get_state(state_id1)
        state2 = self.get_state(state_id2)

        if not state1 or not state2:
            return {}

        diff = {}
        all_keys = set(state1.keys()) | set(state2.keys())

        for key in all_keys:
            val1 = state1.get(key)
            val2 = state2.get(key)

            if val1 != val2:
                diff[key] = {"from": val1, "to": val2}

        return diff

    def get_history(self) -> List[Dict[str, Any]]:
        """Get state history"""
        history = []
        for state_id in self.state_history:
            snapshot = self.states[state_id]
            history.append({
                "state_id": state_id,
                "timestamp": snapshot.timestamp,
                "description": snapshot.description,
                "data_summary": {k: type(v).__name__ for k, v in snapshot.data.items()}
            })
        return history

    def save_to_file(self, filepath: str):
        """Save state to file"""
        data = {
            "states": {k: v.to_dict() for k, v in self.states.items()},
            "current_state_id": self.current_state_id,
            "state_history": self.state_history
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)

    def load_from_file(self, filepath: str):
        """Load state from file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)

        self.states = {}
        for state_id, state_data in data["states"].items():
            self.states[state_id] = StateSnapshot(
                state_id=state_data["state_id"],
                timestamp=state_data["timestamp"],
                data=state_data["data"],
                parent_id=state_data.get("parent_id"),
                description=state_data.get("description", "")
            )

        self.current_state_id = data["current_state_id"]
        self.state_history = data["state_history"]


class ConsistencyChecker:
    """Consistency checker"""

    @staticmethod
    def check_numeric_consistency(values: List[float], tolerance: float = 1e-6) -> bool:
        """Check numeric consistency"""
        if len(values) < 2:
            return True

        for i in range(1, len(values)):
            if abs(values[i] - values[0]) > tolerance:
                return False

        return True

    @staticmethod
    def check_logical_consistency(statements: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Check logical consistency"""
        issues = []

        # Check for contradictory statements
        for i, stmt1 in enumerate(statements):
            for j, stmt2 in enumerate(statements[i+1:], i+1):
                if stmt1.get("negation_of") == stmt2.get("id"):
                    issues.append({
                        "type": "contradiction",
                        "statement1": stmt1,
                        "statement2": stmt2
                    })

        return {
            "consistent": len(issues) == 0,
            "issues": issues
        }

    @staticmethod
    def check_completeness(required_fields: List[str], state: Dict[str, Any]) -> Dict[str, Any]:
        """Check completeness"""
        missing = [field for field in required_fields if field not in state]

        return {
            "complete": len(missing) == 0,
            "missing_fields": missing
        }
