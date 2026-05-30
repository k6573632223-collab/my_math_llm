from dataclasses import dataclass, field
from typing import List, Dict, Optional, Any


@dataclass
class IR:
    """
    Unified Intermediate Representation for mathematical problems.

    Design goals:
    - Coverage: arithmetic / single-variable equations / multi-variable systems / polynomial / nonlinear / geometry / word problems
    - Structured: all information is stored as fields, making it easy for Python solvers to consume
    - Extensible: new problem types can be added via type / subtype / meta fields
    """

    # Top-level type: arithmetic / equation / system_equations / geometry / word_problem ...
    type: str

    # Subtype: linear / quadratic / polynomial / nonlinear / triangle_area / distance ...
    subtype: Optional[str] = None

    # Variable names involved in solving (e.g. ["x"] or ["x", "y", "z"])
    variables: Optional[List[str]] = None

    # List of equations (as strings), e.g. ["x^2 + y^2 = 25", "x^3 - y = 2"]
    equations: Optional[List[str]] = None

    # Known quantities (geometry, word problems, etc.), e.g. {"base": 10, "height": 5}
    known: Optional[Dict[str, Any]] = None

    # Unknown quantities to solve for, e.g. ["x", "y", "z", "area", "distance"]
    unknown: Optional[List[str]] = None

    # Polynomial degree (meaningful only for polynomial type), e.g. 2 / 3 / 7
    degree: Optional[int] = None

    # Task target: solve_for_unknowns / compute_area / compute_distance / verify etc.
    target: str = "solve_for_unknowns"

    # Raw expression string (arithmetic, general-purpose expressions, etc.)
    expression: Optional[str] = None

    # Extra information (units, constraints, numerical ranges, initial values, etc.)
    meta: Dict[str, Any] = field(default_factory=dict)
