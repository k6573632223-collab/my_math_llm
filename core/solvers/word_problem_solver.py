from typing import Dict
from core.schema.ir_schema import IR

def solve_word_problem(ir: IR) -> Dict:
    """
    Supported types:
    - distance: speed, time -> distance
    - cost: price, quantity -> total_cost
    """
    if ir.subtype == "distance":
        speed = ir.known.get("speed")
        time = ir.known.get("time")
        if speed is None or time is None:
            return {"status": "error", "message": "Missing speed or time", "type": "word_problem"}
        distance = float(speed) * float(time)
        return {
            "status": "ok",
            "solution": {"distance": distance},
            "type": "word_problem",
            "meta": {"subtype": "distance"}
        }

    if ir.subtype == "cost":
        price = ir.known.get("price")
        quantity = ir.known.get("quantity")
        if price is None or quantity is None:
            return {"status": "error", "message": "Missing price or quantity", "type": "word_problem"}
        total = float(price) * float(quantity)
        return {
            "status": "ok",
            "solution": {"total_cost": total},
            "type": "word_problem",
            "meta": {"subtype": "cost"}
        }

    return {"status": "error", "message": f"Unknown word_problem subtype: {ir.subtype}", "type": "word_problem"}
