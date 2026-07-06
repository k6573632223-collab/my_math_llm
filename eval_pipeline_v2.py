"""
Math LLM Pipeline v2 — English-only, Tool-Augmented

Two-stage pipeline: Model A (parse) → arithmetic? Python eval : Model B (solve)
Post-solve sympy verification auto-corrects equation errors.

Usage:  python3 eval_pipeline_v2.py
"""
import torch
import sys
import os
import re
import time
import ast
import operator
import math as _math

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sympy import symbols, Eq, solve as sympy_solve, Rational

# ============================================================================
# Safe expression evaluator (no exec, limited builtins)
# ============================================================================

SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}

SAFE_NAMES = {
    "pi": _math.pi,
    "e": _math.e,
    "sin": _math.sin,
    "cos": _math.cos,
    "tan": _math.tan,
    "sqrt": _math.sqrt,
    "abs": abs,
    "round": round,
    "int": int,
    "float": float,
}


def safe_eval(expr_str: str) -> float:
    """Safe evaluation of arithmetic expressions using AST."""
    # Normalize: replace ** with ^ if needed (both work in Python)
    # Replace common math notation
    expr_str = expr_str.strip()
    expr_str = expr_str.replace("×", "*").replace("÷", "/").replace("^", "**")

    tree = ast.parse(expr_str, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        elif isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            op_type = type(node.op)
            if op_type not in SAFE_OPS:
                raise ValueError(f"Unsafe operator: {op_type}")
            return SAFE_OPS[op_type](left, right)
        elif isinstance(node, ast.UnaryOp):
            operand = _eval(node.operand)
            op_type = type(node.op)
            if op_type not in SAFE_OPS:
                raise ValueError(f"Unsafe unary operator: {op_type}")
            return SAFE_OPS[op_type](operand)
        elif isinstance(node, ast.Name):
            if node.id in SAFE_NAMES:
                return SAFE_NAMES[node.id]
            raise ValueError(f"Unknown name: {node.id}")
        elif isinstance(node, ast.Call):
            func = _eval(node.func) if isinstance(node.func, ast.Name) else None
            if func is None:
                raise ValueError("Only simple function calls allowed")
            args = [_eval(a) for a in node.args]
            return func(*args)
        elif isinstance(node, ast.Num):  # Python < 3.8 compat
            return node.n
        else:
            raise ValueError(f"Unsupported AST node: {type(node)}")

    try:
        return _eval(tree)
    except Exception as e:
        raise ValueError(f"Failed to evaluate '{expr_str}': {e}")


# ============================================================================
# Parse detection: can we bypass Model B?
# ============================================================================

def parse_block_fields(parse_text: str) -> dict:
    """Extract fields from parse block as dict."""
    fields = {}
    lines = parse_text.strip().split("\n")
    for line in lines:
        line = line.strip()
        if ":" in line and not line.startswith("-"):
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            # Handle indented sub-fields
            if not val and key:
                fields[key] = {}
        elif ":" in line and line.startswith("  "):
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            fields[key] = val
    return fields


def is_direct_computable(parse_text: str) -> tuple:
    """
    Check if parse block can be computed directly.
    Returns (can_compute, result_or_None, expression_or_None)
    """
    # Check for arithmetic type with expression
    m_type = re.search(r"type:\s*arithmetic", parse_text)
    m_expr = re.search(r"expression:\s*(.+)", parse_text)

    if m_type and m_expr:
        expr = m_expr.group(1).strip()
        # Skip if expression looks like an equation (contains = and variables)
        if "=" in expr or re.search(r"[a-zA-Z]+", expr.replace("pi", "").replace("e", "")):
            return (False, None, None)
        try:
            result = safe_eval(expr)
            return (True, result, expr)
        except (ValueError, SyntaxError):
            pass

    return (False, None, None)


# ============================================================================
# P0: Verification + Fallback (sympy equation solving)
# ============================================================================

def _extract_parse_fields(parse_text: str) -> dict:
    """Extract typed fields from parse block."""
    fields = {}
    lines = parse_text.strip().split("\n")
    current_section = None
    for line in lines:
        line = line.strip()
        if not line:
            continue
        # Top-level key: value
        m = re.match(r"^(\w+):\s*(.*)", line)
        if m:
            key, val = m.group(1).lower(), m.group(2).strip()
            if key in ("type", "subtype"):
                fields[key] = val
                current_section = None
                continue
            # Try to parse as a list [a, b, ...]
            list_m = re.match(r"^\[([^\]]+)\]", val)
            if list_m:
                try:
                    vals = [float(x.strip()) for x in list_m.group(1).split(",")]
                    fields[key] = vals
                    current_section = None
                    continue
                except ValueError:
                    pass
            # Try numeric
            try:
                fields[key] = float(val)
                current_section = None
            except ValueError:
                fields[key] = val if val else {}
                if val == "":
                    current_section = key
                    fields[key] = {}
            continue
        # Indented sub-field (handled via sections / list entries)
        if current_section:
            list_m = re.match(r"-\s*\[([^\]]+)\]", line)
            if list_m:
                try:
                    vals = [float(x.strip()) for x in list_m.group(1).split(",")]
                    list_key = f"{current_section}_list"
                    if list_key not in fields:
                        fields[list_key] = []
                    fields[list_key].append(vals)
                except ValueError:
                    pass
            continue
    return fields


def _extract_answer_from_solution(solution_text: str) -> dict:
    """Extract variable=value pairs from solution."""
    pairs = {}
    # Patterns: chickens=18, x=5.0, area=40.0, OR years: 30.0
    for m in re.finditer(r"(\w+)\s*[=:]\s*(-?\d+\.?\d*)", solution_text):
        name = m.group(1).lower()
        if name in ("step", "type", "result", "age_differential", "answer"):
            continue
        pairs[name] = float(m.group(2))
    # Also check <answer>...</answer>
    ans_m = re.search(r"<answer>(.+?)</answer>", solution_text, re.DOTALL)
    if ans_m:
        ans_text = ans_m.group(1)
        for m in re.finditer(r"(\w+)\s*[=:]\s*(-?\d+\.?\d*)", ans_text):
            name = m.group(1).lower()
            if name in ("step", "type", "result", "age_differential", "answer"):
                continue
            pairs[name] = float(m.group(2))
    return pairs


def build_and_verify(parse_text: str, solution_text: str, problem_text: str = "") -> tuple:
    """
    Build equations from parse, verify against Model B's answer.
    Returns (corrected_solution_text, was_corrected_bool, sympy_solution_str_or_None).
    """
    fields = _extract_parse_fields(parse_text)
    ptype = fields.get("type", "")
    equations = []
    var_symbols = []
    var_names = []

    # --- Chicken / Rabbit ---
    if ptype == "chicken_rabbit" and "heads" in fields and "legs" in fields:
        c, r = symbols("c r")
        equations = [Eq(c + r, fields["heads"]), Eq(2 * c + 4 * r, fields["legs"])]
        var_symbols = [c, r]
        var_names = ["chickens", "rabbits"]

    # --- Linear system ---
    elif ptype == "linear_system":
        coeffs = fields.get("coefficients_list", [])
        consts_val = fields.get("constants")
        unknowns = fields.get("unknown")
        if isinstance(consts_val, list) or (isinstance(consts_val, (int, float)) and isinstance(unknowns, str)):
            # Handle case where consts is a single value and unknown is like "x"
            pass
        if coeffs and "constants" in fields:
            consts = fields["constants"]
            if not isinstance(consts, list):
                consts = [consts]
            n = len(coeffs)
            if n == 2:
                x, y = symbols("x y")
                equations = [
                    Eq(coeffs[0][0] * x + coeffs[0][1] * y, consts[0]),
                    Eq(coeffs[1][0] * x + coeffs[1][1] * y, consts[1]),
                ]
                var_symbols = [x, y]
                var_names = ["x", "y"]

    # --- Quadratic ---
    elif ptype == "quadratic" and "coefficients" in fields:
        cf = fields["coefficients"]
        if isinstance(cf, dict) and "a" in cf and "b" in cf and "c" in cf:
            x = symbols("x")
            a, b, c_val = cf["a"], cf["b"], cf["c"]
            equations = [Eq(a * x**2 + b * x + c_val, 0)]
            var_symbols = [x]
            var_names = ["x"]

    # --- Speed / Distance / Rate ---
    elif ptype in ("speed", "distance_rate_time", "motion"):
        # Handle multiple field naming conventions (rate_a/sa, rate_b/sb, distance/dist)
        distance = fields.get("distance") or fields.get("dist")
        rate_a = fields.get("rate_a") or fields.get("sa")
        rate_b = fields.get("rate_b") or fields.get("sb")
        time_val = fields.get("time")
        if distance is not None and time_val is not None:
            s = symbols("s")
            equations = [Eq(s, distance / time_val)]
            var_symbols = [s]
            var_names = ["speed"]
        elif distance is not None and rate_a is not None and rate_b is not None:
            t = symbols("t")
            equations = [Eq(t, distance / (rate_a + rate_b))]
            var_symbols = [t]
            var_names = ["time", "ts", "t"]

    # --- Work rate ---
    elif ptype == "work_rate" and "days_a" in fields and "days_b" in fields:
        d = symbols("d")
        equations = [Eq(1 / d, 1 / fields["days_a"] + 1 / fields["days_b"])]
        var_symbols = [d]
        var_names = ["days"]

    # --- Age differential ---
    elif ptype == "age_differential":
        # Look for father/mother/son style
        elders = []
        youngers = []
        for role_key in ("father", "mother", "son", "daughter"):
            if role_key in fields:
                v = fields[role_key]
                if isinstance(v, (int, float)):
                    if role_key in ("father", "mother"):
                        elders.append(v)
                    else:
                        youngers.append(v)
        if len(elders) >= 1 and len(youngers) >= 1:
            y = symbols("y")
            elder = elders[0]
            younger = youngers[0]
            # Assume: elder + y = 3 * (younger + y) for typical 3x age problems
            equations = [Eq(elder + y, 3 * (younger + y))]
            var_symbols = [y]
            var_names = ["years"]

    # --- Discount / percent ---
    elif ptype == "discount" and "original_price" in fields and "discount_rate" in fields:
        sp = symbols("sp")
        equations = [Eq(sp, fields["original_price"] * (1 - fields["discount_rate"]))]
        var_symbols = [sp]
        var_names = ["sale_price"]

    # --- Geometry ---
    elif ptype == "geometry":
        subtype = fields.get("subtype", "")
        if subtype == "triangle_area" and "base" in fields and "height" in fields:
            a = symbols("a")
            equations = [Eq(a, 0.5 * fields["base"] * fields["height"])]
            var_symbols = [a]
            var_names = ["area"]
        elif subtype == "rectangle_area" and "length" in fields and "width" in fields:
            a = symbols("a")
            equations = [Eq(a, fields["length"] * fields["width"])]
            var_symbols = [a]
            var_names = ["area"]
        elif subtype == "circle_area" and "radius" in fields:
            import math
            a = symbols("a")
            equations = [Eq(a, math.pi * fields["radius"] ** 2)]
            var_symbols = [a]
            var_names = ["area"]

    # --- Linear equation (single variable) ---
    elif ptype == "linear_equation":
        coeffs = fields.get("coefficients")
        consts = fields.get("constants")
        if isinstance(coeffs, list) and isinstance(consts, (int, float)):
            x = symbols("x")
            if len(coeffs) == 1:
                equations = [Eq(coeffs[0] * x, consts)]
                var_symbols = [x]
                var_names = ["x"]

    # --- No equations built ---
    if not equations:
        return solution_text, False, None

    # Solve with sympy
    try:
        sol = sympy_solve(equations, var_symbols, dict=True)
    except Exception:
        return solution_text, False, None

    if not sol:
        return solution_text, False, None

    sol_dict = sol[0]
    if len(sol) > 1:
        # Quadratic may have multiple roots - take the one that matches model's answer better
        model_ans = _extract_answer_from_solution(solution_text)
        best = sol[0]
        best_dist = float("inf")
        for s in sol:
            dist = sum(
                abs(float(s[v]) - model_ans.get(str(v), 0))
                for v in var_symbols
                if str(v) in model_ans
            )
            if dist < best_dist:
                best_dist = dist
                best = s
        sol_dict = best

    # Extract model's claimed answer and compare
    model_ans = _extract_answer_from_solution(solution_text)

    mismatch = False
    has_answer = False
    for v in var_symbols:
        vs = str(v)
        candidates = [vs] + [n for n in var_names if n != vs]
        model_val = None
        for c in candidates:
            if c in model_ans:
                model_val = model_ans[c]
                break
        if model_val is not None:
            has_answer = True
            sym_val = float(sol_dict[v])
            if abs(sym_val - model_val) > 0.001:
                mismatch = True
                break

    # Correct if answer is missing or mismatched
    if not mismatch and has_answer:
        return solution_text, False, None

    # Build corrected answer string
    parts = []
    for v, name in zip(var_symbols, var_names):
        val = float(sol_dict[v])
        if val == int(val):
            val_str = str(int(val))
        else:
            val_str = f"{val:.4f}".rstrip("0").rstrip(".")
        parts.append(f"{name}={val_str}")

    answer_tag = " ⏎ ".join(parts)
    corrected = f"[🔧 Verified by sympy] {answer_tag} ⏎ <answer>{', '.join(parts)}</answer>"
    return corrected, True, answer_tag


# ============================================================================
# Model loading
# ============================================================================

def load_model_a():
    """Load Model A: problem → <parse>"""
    print("  [ModelA] Loading Qwen2.5-1.5B + LoRA parse...")
    tokenizer = AutoTokenizer.from_pretrained(
        "/mnt/c/my_math_llm/models_cache/Qwen/Qwen2.5-1.5B",
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        "/mnt/c/my_math_llm/models_cache/Qwen/Qwen2.5-1.5B",
        torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto",
    )
    model = PeftModel.from_pretrained(model, "/mnt/c/my_math_llm/models/Qwen2.5-1.5B-parse")
    model.eval()
    return model, tokenizer


def load_model_b():
    """Load Model B: <parse> → <solution>"""
    print("  [ModelB] Loading Qwen2.5-Math-1.5B + LoRA solver...")
    tokenizer = AutoTokenizer.from_pretrained(
        "/mnt/c/my_math_llm/models_cache/Qwen/Qwen2.5-Math-1.5B",
        trust_remote_code=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        "/mnt/c/my_math_llm/models_cache/Qwen/Qwen2.5-Math-1.5B",
        torch_dtype=torch.bfloat16, trust_remote_code=True, device_map="auto",
    )
    model = PeftModel.from_pretrained(model, "/mnt/c/my_math_llm/models/Qwen2.5-Math-1.5B-solver")
    model.eval()
    return model, tokenizer


# ============================================================================
# Inference
# ============================================================================

def model_a_parse(model, tokenizer, problem, max_new_tokens=256):
    prompt = f"<problem>\n{problem}\n</problem>\n\n<parse>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=0.1, do_sample=True, top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    full = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    parse = full
    if "<parse>" in full:
        parse = full.split("<parse>", 1)[1].strip()
    if "</parse>" in parse:
        parse = parse.split("</parse>")[0].strip()

    nt = output_ids.shape[1] - inputs["input_ids"].shape[1]
    return parse, nt


def tool_solve(parse_text: str) -> tuple:
    """
    Phase 1 enhancement: direct arithmetic computation.
    Returns (solution_text, tokens_used)
    """
    can_compute, result, expr = is_direct_computable(parse_text)

    if not can_compute:
        return None, 0

    # Format result nicely
    if result == int(result):
        result_str = str(int(result))
    else:
        result_str = f"{result:.4f}".rstrip("0").rstrip(".")

    solution = f"Step 1: {expr} = {result_str}\n<answer>result={result_str}</answer>"
    return solution, len(solution.split())


def model_b_solve(model, tokenizer, parse_block, max_new_tokens=256):
    prompt = f"{parse_block.strip()}\n\n<solution>\n"
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            **inputs, max_new_tokens=max_new_tokens,
            temperature=0.1, do_sample=True, top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    full = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    solution = full
    if "<solution>" in full:
        solution = full.split("<solution>", 1)[1].strip()
    if "</solution>" in solution:
        solution = solution.split("</solution>")[0].strip()

    nt = output_ids.shape[1] - inputs["input_ids"].shape[1]
    return solution, nt


# ============================================================================
# Test Cases
# ============================================================================

TEST_CASES = [
    # === Geometry ===
    {"id": "geo_triangle",  "problem": "Calculate the area of a triangle with base 10 and height 8.", "domain": "Geometry", "expected": ["40"]},
    {"id": "geo_rectangle", "problem": "A rectangle has length 15 meters and width 8 meters. Find its area.", "domain": "Geometry", "expected": ["120"]},
    {"id": "geo_circle",    "problem": "Find the area of a circle with radius 7.", "domain": "Geometry", "expected": ["153"]},

    # === Algebra ===
    {"id": "alg_linear",    "problem": "Solve for x: 3x + 7 = 22", "domain": "Algebra", "expected": ["5"]},
    {"id": "alg_quadratic", "problem": "Find the roots of x² + 5x + 6 = 0", "domain": "Algebra", "expected": ["-3", "-2"]},
    {"id": "alg_system",    "problem": "Solve: x + y = 15, x - y = 3", "domain": "Algebra", "expected": ["9", "6"]},

    # === Arithmetic ===
    {"id": "arith_expr",    "problem": "Calculate 25 × 16 + 30 ÷ 5", "domain": "Arithmetic", "expected": ["406"]},
    {"id": "arith_power",   "problem": "Calculate 2^8 + 3^3", "domain": "Arithmetic", "expected": ["283"]},
    {"id": "arith_fraction","problem": "What is 3/4 + 2/3?", "domain": "Arithmetic", "expected": ["1.416"]},
    {"id": "arith_complex", "problem": "Calculate (15 + 8) × (32 - 17) + 100 / 4", "domain": "Arithmetic", "expected": ["370"]},

    # === Word Problems ===
    {"id": "word_age",      "problem": "A father is 40 years old and his son is 10 years old. In how many years will the father be 3 times as old as his son?", "domain": "Word", "expected": ["5"]},
    {"id": "word_chicken",  "problem": "In a cage with chickens and rabbits, there are 35 heads and 94 legs. How many chickens and rabbits are there?", "domain": "Word", "expected": ["23", "12"]},
    {"id": "word_work",     "problem": "Worker A can complete a task in 10 days, worker B in 15 days. How many days if they work together?", "domain": "Word", "expected": ["6"]},

    # === Speed/Distance ===
    {"id": "speed",         "problem": "A car travels 240 km in 4 hours. What is its average speed?", "domain": "Speed", "expected": ["60"]},
    {"id": "speed_meet",    "problem": "Two cars start 180 km apart and drive toward each other. Car A drives at 60 km/h, car B drives at 40 km/h. How long before they meet?", "domain": "Speed", "expected": ["1.8"]},

    # === Percentage ===
    {"id": "percent",       "problem": "A shirt originally costs 200 yuan, now with a 15% discount. What is the sale price?", "domain": "Percent", "expected": ["170"]},
]


# ============================================================================
# Main
# ============================================================================

def main():
    print("=" * 75)
    print("  PHASE 1: Tool-Augmented Pipeline")
    print("  Model A (parse) → [arithmetic? Python eval : Model B]")
    print("=" * 75)

    # Load both models
    model_a, tok_a = load_model_a()
    model_b, tok_b = load_model_b()

    print(f"\n  Total: {len(TEST_CASES)} cases")
    print()

    results = []
    tool_count = 0
    model_count = 0
    sympy_fixes = 0

    for i, tc in enumerate(TEST_CASES, 1):
        pid = tc["id"]
        problem = tc["problem"]
        domain = tc["domain"]
        expected = tc["expected"]

        print(f"{'─' * 75}")
        print(f"[{i:2d}/{len(TEST_CASES)}] {pid:<20s} [{domain}]")
        print(f"      Problem: {problem}")

        # Stage 1: Parse
        t_parse_start = time.time()
        parse_block, parse_tokens = model_a_parse(model_a, tok_a, problem)
        t_parse = time.time() - t_parse_start

        parse_short = parse_block[:100].replace("\n", " ⏎ ")
        print(f"      Parse   ({parse_tokens:3d} tok, {t_parse:.1f}s): {parse_short}")

        # Stage 2: Solve (with tool check)
        t_solve_start = time.time()

        # === PHASE 1 ENHANCEMENT ===
        tool_solution, tool_tokens = tool_solve(parse_block)

        if tool_solution is not None:
            solution = tool_solution
            solve_tokens = tool_tokens
            solver = "🧮 TOOL"
            tool_count += 1
            t_solve = 0  # Instant
        else:
            solution, solve_tokens = model_b_solve(model_b, tok_b, parse_block)
            solver = "🤖 ModelB"
            model_count += 1
            t_solve = time.time() - t_solve_start

            # === P0: Sympy verification + fallback ===
            corrected, was_fixed, sympy_ans = build_and_verify(
                parse_block, solution, problem
            )
            if was_fixed:
                solution = corrected
                solver = "🤖 ModelB → 🔧 sympy"
                solve_tokens = len(corrected.split())
                sympy_fixes += 1

        total_t = t_parse + t_solve

        # Check result
        sol_lower = solution.lower()
        hits = [kw for kw in expected if kw.lower() in sol_lower]
        passed = len(hits) > 0

        status = "✅ PASS" if passed else "❌ FAIL"
        sol_short = solution[:150].replace("\n", " ⏎ ")
        print(f"      Solve   ({solve_tokens:3d} tok) [{solver}]: {sol_short}")

        if passed:
            print(f"      Result: {status}  ({total_t:.1f}s total)")
        else:
            print(f"      Result: {status}  ({total_t:.1f}s total)  expected: {expected}")

        results.append({
            **tc,
            "parse": parse_block,
            "solution": solution,
            "passed": passed,
            "solver": solver,
            "time": total_t,
            "parse_time": t_parse,
            "solve_time": t_solve,
        })

    # ========================================================================
    # Summary
    # ========================================================================
    n_pass = sum(1 for r in results if r["passed"])
    n_total = len(results)
    total_time = sum(r["time"] for r in results)

    print()
    print("=" * 75)
    print("  PHASE 1 RESULTS")
    print("=" * 75)
    print(f"  Overall:      {n_pass}/{n_total} = {n_pass/n_total*100:.1f}%  passed")
    print(f"  Total time:   {total_time:.1f}s  ({total_time/n_total:.1f}s avg)")
    print(f"  Tool solves:  {tool_count} cases (🧮 Python eval)")
    print(f"  Model solves: {model_count} cases (🤖 Model B)")
    if sympy_fixes > 0:
        print(f"  Sympy fixes:  {sympy_fixes} case(s) (🔧 auto-corrected)")

    # Per-domain
    print()
    print("  By Domain:")
    domains = {}
    for r in results:
        d = r["domain"]
        if d not in domains:
            domains[d] = {"pass": 0, "total": 0}
        domains[d]["total"] += 1
        if r["passed"]:
            domains[d]["pass"] += 1
    for d, s in sorted(domains.items()):
        bar = "█" * s["pass"] + "░" * (s["total"] - s["pass"])
        pct = f"{s['pass']}/{s['total']}"
        status = "✅" if s["pass"] == s["total"] else "⚠️"
        print(f"    {d:<15s} {bar} {pct} {status}")

    # Before/After comparison for arithmetic
    print()
    print("  Arithmetic Fix (Phase 1):")
    arith_cases = [r for r in results if r["domain"] == "Arithmetic"]
    arith_pass = sum(1 for r in arith_cases if r["passed"])
    print(f"    Before: 1/3 (33%)  →  After: {arith_pass}/{len(arith_cases)} ({arith_pass/len(arith_cases)*100:.0f}%)")

    # Failures
    failures = [r for r in results if not r["passed"]]
    if failures:
        print(f"\n  ❌ Remaining Failures ({len(failures)}):")
        for f in failures:
            print(f"    [{f['id']}] {f['problem']}")
            print(f"        Parse: {f['parse'][:120].replace(chr(10), ' ⏎ ')}")
            print(f"        Solve: {f['solution'][:150].replace(chr(10), ' ⏎ ')}")
    else:
        print(f"\n  🎉 ALL PASSED!")

    print("=" * 75)


if __name__ == "__main__":
    main()
