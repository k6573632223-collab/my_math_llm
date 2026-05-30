# generate_yaml_ir.py
import re
from fractions import Fraction

# -------------------- Text normalization --------------------
def normalize_text(raw: str) -> str:
    s = raw.replace("\r", "\n")

    # Split stuck-together English
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([a-zA-Z])([0-9])", r"\1 \2", s)
    s = re.sub(r"([0-9])([a-zA-Z])", r"\1 \2", s)

    # Key: 297x -> 29 7x
    s = re.sub(r"(\d)(\d)([a-zA-Z])", r"\1 \2 \3", s)

    # Special glued keywords
    s = re.sub(r"Solvethesystem", "Solve the system", s, flags=re.I)
    s = re.sub(r"Solvetheequation", "Solve the equation", s, flags=re.I)
    s = re.sub(r"Solvethequadraticequation", "Solve the quadratic equation", s, flags=re.I)
    s = re.sub(r"Arectangle", "A rectangle", s, flags=re.I)
    s = re.sub(r"Finditsarea", "Find its area", s, flags=re.I)

    # Add spaces around symbols
    s = re.sub(r"([=+\-*/()^])", r" \1 ", s)

    # Collapse multiple spaces
    s = re.sub(r"\s+", " ", s).strip()
    return s


# -------------------- Function evaluation --------------------
def detect_function_eval(text: str):
    m_def = re.search(r"([a-zA-Z]\w*)\s*\(\s*([a-zA-Z])\s*\)\s*=\s*([^,]+)", text)
    m_call = re.search(r"([a-zA-Z]\w*)\s*\(\s*([\-]?\d+\/?\d*|\d+\.\d+|\d+)\s*\)", text)

    if m_def and m_call:
        name_def, arg_name, expr = m_def.group(1), m_def.group(2), m_def.group(3).strip()
        name_call, call_tok = m_call.group(1), m_call.group(2).strip()
        if name_def == name_call:
            try:
                val = float(Fraction(call_tok))
            except:
                val = None
            return name_def, arg_name, expr, val
    return None


# -------------------- Single linear equation --------------------
def detect_single_equation(text: str):
    if "solve the equation" not in text.lower():
        return None
    m = re.search(r"([^\n]+=[^\n]+)", text)
    return m.group(1).strip() if m else None


# -------------------- Quadratic equation --------------------
def detect_quadratic(text: str):
    if "solve the quadratic equation" not in text.lower():
        return None
    m = re.search(r"([^\n]+=[^\n]+)", text)
    return m.group(1).strip() if m else None


# -------------------- Arithmetic sequence --------------------
def detect_arithmetic_sequence(text: str):
    m = re.search(
        r"first\s*term\s*(\d+).*?difference\s*(\d+).*?(\d+)\s*-\s*th",
        text, re.I
    )
    if m:
        a1 = int(m.group(1))
        d = int(m.group(2))
        n = int(m.group(3))
        return a1, d, n
    return None


# -------------------- Linear system (stable version) --------------------
def detect_linear_system(text: str):
    parts = re.split(r"=", text)
    eqs = []
    buffer = ""

    for part in parts:
        part = part.strip()
        if not part:
            continue

        if buffer == "":
            buffer = part
        else:
            eq = buffer + " = " + part
            eq = re.sub(r"\s+", " ", eq).strip()
            if re.search(r"[xyXY]", eq):
                eqs.append(eq)
            buffer = part

    if len(eqs) >= 2:
        return eqs[:2]
    return None


# -------------------- Rectangle area --------------------
def detect_rectangle_area(text: str):
    if "rectangle" not in text.lower():
        return None
    nums = re.findall(r"\d+", text)
    nums = [int(n) for n in nums]
    if len(nums) >= 2:
        return nums[0], nums[1]
    return None


# -------------------- Main parser --------------------
def generate_yaml_ir(problem: str):
    raw = problem.strip()
    text = normalize_text(raw)

    # 1. Linear system
    eqs = detect_linear_system(text)
    if eqs:
        return {
            "type": "algebra",
            "subtype": "linear_system_2x2",
            "known": {},
            "unknown": ["x", "y"],
            "equations": eqs,
            "constraints": [],
            "goal": "solve for x and y",
            "meta": {"raw_problem": raw, "normalized_problem": text}
        }

    # 2. Function evaluation
    fe = detect_function_eval(text)
    if fe:
        name, arg_name, expr, val = fe
        return {
            "type": "algebra",
            "subtype": "function_evaluation",
            "known": {"function": expr, "arg": val},
            "unknown": ["value"],
            "equations": [f"value = {expr.replace(arg_name, str(val))}"],
            "constraints": [],
            "goal": f"compute {name}({val})",
            "meta": {"raw_problem": raw, "normalized_problem": text}
        }

    # 3. Single linear equation
    eq = detect_single_equation(text)
    if eq:
        return {
            "type": "algebra",
            "subtype": "linear_equation",
            "known": {},
            "unknown": ["x"],
            "equations": [eq],
            "constraints": [],
            "goal": "solve for x",
            "meta": {"raw_problem": raw, "normalized_problem": text}
        }

    # 4. Quadratic equation
    quad = detect_quadratic(text)
    if quad:
        return {
            "type": "algebra",
            "subtype": "quadratic_equation",
            "known": {},
            "unknown": ["x"],
            "equations": [quad],
            "constraints": [],
            "goal": "solve the quadratic equation",
            "meta": {"raw_problem": raw, "normalized_problem": text}
        }

    # 5. Arithmetic sequence
    seq = detect_arithmetic_sequence(text)
    if seq:
        a1, d, n = seq
        return {
            "type": "sequence",
            "subtype": "arithmetic_sequence_nth_term",
            "known": {"a1": a1, "d": d, "n": n},
            "unknown": ["a_n"],
            "equations": ["a_n = a1 + (n - 1) * d"],
            "constraints": [],
            "goal": f"compute the {n}-th term",
            "meta": {"raw_problem": raw, "normalized_problem": text}
        }

    # 6. Rectangle area
    rect = detect_rectangle_area(text)
    if rect:
        a, b = rect
        return {
            "type": "geometry",
            "subtype": "rectangle_area",
            "known": {"length": a, "width": b},
            "unknown": ["area"],
            "equations": ["area = length * width"],
            "constraints": [],
            "goal": "compute area",
            "meta": {"raw_problem": raw, "normalized_problem": text}
        }

    # Fallback
    return {
        "type": "unknown",
        "subtype": None,
        "known": {},
        "unknown": [],
        "equations": [],
        "constraints": [],
        "goal": "solve the problem",
        "meta": {"raw_problem": raw, "normalized_problem": text}
    }
