from typing import Dict
from core.schema.ir_schema import IR


def solve_function_eval(ir: IR) -> Dict:
    """
    Handle function evaluation:
    <parse>
    type: function_eval
    function: 9x + 5
    input: -5
    target: value
    </parse>

    Evaluates f(input) by parsing the expression and substituting x.
    Uses sympy if available, otherwise falls back to a simple string replacement + eval.
    """
    func_str = ir.expression
    if not func_str:
        func_str = ir.known.get("function") if ir.known else None
    if not func_str:
        return {
            "status": "error",
            "message": "Missing function expression",
            "type": "function_eval"
        }

    input_val = ir.known.get("input") if ir.known else None
    if input_val is None:
        return {
            "status": "error",
            "message": "Missing input value",
            "type": "function_eval"
        }

    try:
        import sympy as sp
        x = sp.symbols("x")
        expr = sp.sympify(func_str)
        result = float(expr.subs(x, float(input_val)))
        return {
            "status": "ok",
            "solution": {"value": result, "input": input_val, "function": func_str},
            "type": "function_eval",
            "meta": {"method": "sympy.subs"}
        }
    except ImportError:
        # Fallback: simple string replacement
        try:
            result = eval(func_str.replace("x", f"({input_val})"), {"__builtins__": {}})
            return {
                "status": "ok",
                "solution": {"value": float(result), "input": input_val, "function": func_str},
                "type": "function_eval",
                "meta": {"method": "eval_fallback"}
            }
        except Exception as e2:
            return {
                "status": "error",
                "message": f"Failed to evaluate function: {e2}",
                "type": "function_eval"
            }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e),
            "type": "function_eval"
        }
