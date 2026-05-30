from core.schema.ir_schema import IR

def solve_arithmetic(ir: IR):
    """
    Handle arithmetic expressions:
    <parse>
    type: arithmetic
    expression: "12 + 37 - 5 * 2"
    target: compute
    </parse>
    """
    expr = ir.expression
    if not expr:
        return {"status": "error", "message": "Missing expression in IR", "type": "arithmetic"}

    try:
        # Can be replaced with a safer parser later
        result = eval(expr, {"__builtins__": {}})
        return {
            "status": "ok",
            "solution": result,
            "type": "arithmetic",
            "meta": {"method": "eval"}
        }
    except Exception as e:
        return {"status": "error", "message": str(e), "type": "arithmetic"}
