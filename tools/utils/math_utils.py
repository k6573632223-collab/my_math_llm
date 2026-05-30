"""
Utility functions for the tool layer.
"""

import re
from typing import List, Optional, Any


def extract_numbers(text: str) -> List[float]:
    """Extract all numeric values from a text string."""
    return [float(x) for x in re.findall(r"-?\d+\.?\d*", text)]


def extract_variables(text: str) -> List[str]:
    """Extract variable names from a math expression."""
    # Match single-letter variables (common in math)
    return sorted(set(re.findall(r"\b([a-z])\b", text)))
