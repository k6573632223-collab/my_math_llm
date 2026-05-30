from typing import Dict
import numpy as np
from core.schema.ir_schema import IR

def _parse_linear_equations(ir: IR):
    """
    Parse linear equations into matrix A and vector b:
    equations:
      - 3x + 5y = 12
      - 2x + 6y = 16
    variables: [x, y]
    """
    vars_ = ir.variables or []
    eqs = ir.equations or []
    n = len(vars_)
    m = len(eqs)

    A = np.zeros((m, n), dtype=float)
    b = np.zeros(m, dtype=float)

    for i, eq in enumerate(eqs):
        left, right = eq.split("=")
        right = right.strip()
        b[i] = float(eval(right, {"__builtins__": {}}))

        # Simple linear parsing: assumes form like ax + by + cz
        # Can be enhanced with sympy parsing later for robustness
        expr = left.replace("-", "+-")
        terms = expr.split("+")
        for term in terms:
            term = term.strip()
            if not term:
                continue
            coeff = ""
            var = None
            for v in vars_:
                if v in term:
                    var = v
                    coeff = term.replace(v, "")
                    break
            if var is None:
                continue
            if coeff in ["", "+"]:
                c = 1.0
            elif coeff == "-":
                c = -1.0
            else:
                c = float(coeff)
            j = vars_.index(var)
            A[i, j] += c

    return A, b


def solve_linear_system(ir: IR) -> Dict:
    """
    Handle:
    - Single-variable linear equations (degenerate to 1x1)
    - Multi-variable linear equation systems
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
