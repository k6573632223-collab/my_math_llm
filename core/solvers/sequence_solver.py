from typing import Dict
from core.schema.ir_schema import IR


def solve_arithmetic_sequence(ir: IR) -> Dict:
    """
    Handle arithmetic sequences:
    <parse>
    type: arithmetic_sequence
    known:
      a1: 19
      d: 3
      n: 10
    target: nth_term
    </parse>

    Formulas:
    - nth_term: a_n = a1 + (n-1)*d
    - sum: S_n = (n/2)*(2*a1 + (n-1)*d)
    """
    known = ir.known or {}
    a1 = known.get("a1")
    d = known.get("d")
    n = known.get("n")

    if a1 is None or d is None or n is None:
        return {
            "status": "error",
            "message": "Missing a1, d, or n in arithmetic_sequence",
            "type": "arithmetic_sequence"
        }

    a1 = float(a1)
    d = float(d)
    n = int(n)
    target = ir.target

    if target in ("nth_term", "solve_for_unknowns"):
        nth = a1 + (n - 1) * d
        return {
            "status": "ok",
            "solution": {"nth_term": nth, "a1": a1, "d": d, "n": n},
            "type": "arithmetic_sequence",
            "meta": {"target": "nth_term"}
        }

    if target == "sum":
        total = (n / 2) * (2 * a1 + (n - 1) * d)
        return {
            "status": "ok",
            "solution": {"sum": total, "a1": a1, "d": d, "n": n},
            "type": "arithmetic_sequence",
            "meta": {"target": "sum"}
        }

    return {
        "status": "error",
        "message": f"Unknown target for arithmetic_sequence: {target}",
        "type": "arithmetic_sequence"
    }
