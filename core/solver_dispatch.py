"""
Module: solver_dispatch

This module serves as the dispatch center for routing IR objects to their
corresponding solvers. It centralizes the decision-making process, based
on the IR's type and subtype fields.

Supported Types:
- arithmetic
- equation (linear, quadratic, polynomial)
- system_equations (linear, nonlinear)
- geometry
- word_problem
- arithmetic_sequence
- function_eval

"""

from core.schema.ir_schema import IR

# Import all solvers
from core.solvers.arithmetic_solver import solve_arithmetic
from core.solvers.linear_solver import solve_linear_system
from core.solvers.polynomial_solver import solve_polynomial
from core.solvers.nonlinear_solver import solve_nonlinear_system
from core.solvers.geometry_solver import solve_geometry
from core.solvers.word_problem_solver import solve_word_problem
from core.solvers.sequence_solver import solve_arithmetic_sequence
from core.solvers.function_solver import solve_function_eval


def dispatch_solver(ir: IR):
    """
    Dispatch to the corresponding solver based on IR's type / subtype.
    This is the "traffic hub" of the entire system and does no mathematical computation.
    """

    # -------------------------
    # 1. Arithmetic
    # -------------------------
    if ir.type == "arithmetic":
        return solve_arithmetic(ir)

    # -------------------------
    # 2. Single-variable equations (linear / quadratic / polynomial)
    # -------------------------
    if ir.type == "equation":

        # Linear (single variable)
        if ir.subtype == "linear":
            return solve_linear_system(ir)

        # Quadratic (single variable)
        if ir.subtype == "quadratic":
            return solve_polynomial(ir)

        # Polynomial (any degree)
        if ir.subtype == "polynomial":
            return solve_polynomial(ir)

        return {
            "status": "error",
            "message": f"Unknown equation subtype: {ir.subtype}",
            "type": "equation"
        }

    # -------------------------
    # 3. Systems of equations (linear / nonlinear)
    # -------------------------
    if ir.type == "system_equations":

        # Multi-variable linear systems
        if ir.subtype == "linear":
            return solve_linear_system(ir)

        # Multi-variable nonlinear systems
        if ir.subtype == "nonlinear":
            return solve_nonlinear_system(ir)

        return {
            "status": "error",
            "message": f"Unknown system_equations subtype: {ir.subtype}",
            "type": "system_equations"
        }

    # -------------------------
    # 4. Geometry
    # -------------------------
    if ir.type == "geometry":
        return solve_geometry(ir)

    # -------------------------
    # 5. Word problems
    # -------------------------
    if ir.type == "word_problem":
        return solve_word_problem(ir)

    # -------------------------
    # 6. Arithmetic sequence
    # -------------------------
    if ir.type == "arithmetic_sequence":
        return solve_arithmetic_sequence(ir)

    # -------------------------
    # 7. Function evaluation
    # -------------------------
    if ir.type == "function_eval":
        return solve_function_eval(ir)

    # -------------------------
    # 8. Unknown type
    # -------------------------
    return {
        "status": "error",
        "message": f"Unknown IR type: {ir.type}",
        "type": "unknown"
    }
