from typing import Dict
from core.schema.ir_schema import IR
import math

def solve_geometry(ir: IR) -> Dict:
    """
    Supported types:
    - triangle_area: base, height -> area
    - circle_area: radius -> area
    """
    if ir.subtype == "triangle_area":
        base = ir.known.get("base")
        height = ir.known.get("height")
        if base is None or height is None:
            return {"status": "error", "message": "Missing base or height", "type": "geometry"}
        area = 0.5 * float(base) * float(height)
        return {
            "status": "ok",
            "solution": {"area": area},
            "type": "geometry",
            "meta": {"subtype": "triangle_area"}
        }

    if ir.subtype == "circle_area":
        radius = ir.known.get("radius")
        if radius is None:
            return {"status": "error", "message": "Missing radius", "type": "geometry"}
        area = math.pi * float(radius) ** 2
        return {
            "status": "ok",
            "solution": {"area": area},
            "type": "geometry",
            "meta": {"subtype": "circle_area"}
        }

    return {"status": "error", "message": f"Unknown geometry subtype: {ir.subtype}", "type": "geometry"}
