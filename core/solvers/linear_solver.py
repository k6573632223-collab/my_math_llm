"""
Linear equation solver with robust parsing.
Handles explicit ax + by = c form and carries constant terms to RHS.
Supports implicit coefficients (x + y = 5), subtraction (2x - y = 1),
and explicit coefficients (1x + 1y = 5).
"""

from typing import Dict, List, Tuple
import re
import numpy as np
from core.schema.ir_schema import IR


def _tokenize_lhs(lhs: str) -> List[Tuple[str, str]]:
    """Tokenize LHS into (sign, term) pairs.

    Splits on + and - while preserving the sign with each term.
    Returns list of (sign_char, term_string).
    """
    tokens = []
    # Normalize: ensure first term has an explicit sign
    s = lhs.strip()
    if s and s[0] not in "+-":
        s = "+" + s

    # Split on + or - (but keep the delimiter)
    # Use regex to find the next sign
    i = 0
    while i < len(s):
        # Grab the sign
        sign = s[i]
        i += 1
        # Grab characters until next sign or end
        term_start = i
        while i < len(s) and s[i] not in "+-":
            i += 1
        term = s[term_start:i].strip()
        if term:
            tokens.append((sign, term))
    return tokens


def _parse_term(term: str, variables: List[str]) -> Tuple[float, str, float]:
    """Parse a single term into (coefficient, variable_name, constant_value).

    A term is either:
    - a variable term: 2x, x, -3y (coefficient + variable)
    - a constant term: 3, 7 (just a number)

    Returns (coeff_or_const, var_or_empty, const_part).
    For variable terms: const_part is 0
    For constant terms: coeff is 0, var is '', const_part is the value
    """
    term = term.strip()
    if not term:
        return (0.0, "", 0.0)

    # Check if this term contains a variable
    for v in variables:
        if v in term:
            # Extract coefficient before the variable
            parts = term.split(v, 1)  # split on first occurrence
            coeff_str = parts[0].strip()
            if coeff_str == "" or coeff_str == "+":
                return (1.0, v, 0.0)
            elif coeff_str == "-":
                return (-1.0, v, 0.0)
            else:
                return (float(coeff_str), v, 0.0)

    # No variable found — constant term
    try:
        return (0.0, "", float(term))
    except ValueError:
        raise ValueError(f"Cannot parse term as number: {term!r}")


def _parse_linear_equations(ir: IR):
    """
    Parse linear equations into matrix A and vector b.

    Handles:
      - 2x = 4
      - 2x + 3 = 7          (constant 3 carried to RHS: 2x = 4 -> x = 2)
      - 1x + 1y = 5
      - 2x - 1y = 1         (implicit negative)
      - x + y = 5, 2x - y = 1 (implicit coefficient 1)
      - 5x - 3 = 12
    """
    vars_ = ir.variables or []
    eqs = ir.equations or []
    n = len(vars_)
    m = len(eqs)

    if n == 0 or m == 0:
        raise ValueError("No variables or equations provided")

    A = np.zeros((m, n), dtype=float)
    b = np.zeros(m, dtype=float)
    sign_map = {"+": 1.0, "-": -1.0}

    for i, eq in enumerate(eqs):
        parts = eq.split("=")
        if len(parts) != 2:
            raise ValueError(f"Equation '{eq}' does not contain exactly one '='")
        left_raw, right_raw = parts

        # Evaluate RHS
        try:
            rhs = float(eval(right_raw.strip(), {"__builtins__": {}}))
        except Exception as e:
            raise ValueError(f"Cannot evaluate RHS of '{eq}': {e}")

        # Tokenize LHS
        tokens = _tokenize_lhs(left_raw)

        # Process each token: variable terms go to A, constants carry to RHS (subtracted)
        for sign_char, term in tokens:
            sign = sign_map.get(sign_char, 1.0)
            coeff, var_name, const_val = _parse_term(term, vars_)

            if var_name:
                # Variable term: add sign * coeff to A
                j = vars_.index(var_name)
                A[i, j] += sign * coeff
            else:
                # Constant term: carry to RHS (subtract sign * const from RHS)
                rhs -= sign * const_val

        b[i] = rhs

    return A, b


def solve_linear_system(ir: IR) -> Dict:
    """
    Solve linear equation systems using numpy.linalg.solve.
    Handles single-variable and multi-variable systems.
    """
    try:
        A, b = _parse_linear_equations(ir)
        x = np.linalg.solve(A, b)
        solution = {}
        for var, val in zip(ir.variables, x):
            solution[var] = float(val)

        return {
            "status": "ok",
            "solution": solution,
            "type": "linear_system",
            "meta": {"method": "numpy.linalg.solve"}
        }
    except Exception as e:
        return {"status": "error", "message": str(e), "type": "linear_system"}
