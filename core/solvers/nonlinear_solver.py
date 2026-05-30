from typing import Dict, List
from core.schema.ir_schema import IR

def solve_nonlinear_system(ir: IR) -> Dict:
    """
    Handle multi-variable nonlinear equation systems:
    <parse>
    type: system_equations
    subtype: nonlinear
    variables: [x, y]
    equations:
      - x^2 + y^2 = 25
      - x^3 - y = 2
    </parse>
    """
    try:
        import sympy as sp

        vars_symbols = sp.symbols(" ".join(ir.variables))
        equations = []

        for eq in ir.equations:
            left, right = eq.split("=")
            expr = sp.sympify(left) - sp.sympify(right)
            equations.append(expr)

        # Initial guess: default to 1,1,1,..., can be overridden via meta
        init_guess: List[float] = [1.0] * len(vars_symbols)
        sol = sp.nsolve(equations, vars_symbols, init_guess)

        if not isinstance(sol, (list, tuple)):
            sol = [sol]

        solution = {}
        for var, val in zip(ir.variables, sol):
            solution[var] = float(val.evalf())

        return {
            "status": "ok",
            "solution": solution,
            "type": "nonlinear_system",
            "meta": {"method": "sympy.nsolve"}
        }
    except Exception as e:
        return {"status": "error", "message": str(e), "type": "nonlinear_system"}
