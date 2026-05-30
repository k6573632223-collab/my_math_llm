"""
Generate ModelB training data from ModelA's human-written parse blocks.

Pipeline:
  1. Read modelA_train.txt (blocks of <problem> + <parse>)
  2. Extract each <parse> block
  3. Parse YAML -> IR object via parser_interface
  4. Map the data's type names to solver-compatible types
  5. Dispatch to solver -> get steps + answer
  6. Write out <parse> + <solution> pairs

The type mapping is necessary because the human-written data uses descriptive
type names (e.g. "equation_system", "geometry_area") while the solver dispatch
uses more general names (e.g. "system_equations", "geometry").
"""

import re
import yaml
from core.parsers.parser_interface import parse_text_to_ir
from core.solver_dispatch import dispatch_solver
from core.schema.ir_schema import IR

INPUT_PATH = "data/modelA_train.txt"
OUTPUT_PATH = "data/modelB_train.txt"


# Type mapping: data type -> (solver_type, subtype)
# This is the bridge between human-written YAML format and the solver dispatch.
TYPE_MAP = {
    "equation_system":    ("system_equations", "linear"),
    "geometry_area":      ("geometry", None),
    "linear_equation":    ("equation", "linear"),
    "quadratic_equation": ("equation", "quadratic"),
    "arithmetic_sequence": ("arithmetic_sequence", None),
    "function_eval":      ("function_eval", None),
}


def extract_parse_block(text: str) -> str:
    """Extract <parse> ... </parse> (including tags)"""
    m = re.search(r"<parse>(.*?)</parse>", text, re.DOTALL)
    if not m:
        return None
    return m.group(0)


def remap_ir(ir: IR) -> IR:
    """
    Map the data's type/subtype to what the solver dispatch expects.
    Also rewrites geometry_area known fields (width, height -> rectangle_area).
    """
    mapped_type, mapped_subtype = TYPE_MAP.get(ir.type, (None, None))
    if mapped_type is None:
        return ir  # No remapping needed, pass through

    # Deep copy-ish: create new IR with mapped fields
    remapped = IR(
        type=mapped_type,
        subtype=mapped_subtype if mapped_subtype else ir.subtype,
        variables=ir.variables,
        equations=ir.equations,
        known=ir.known,
        unknown=ir.unknown,
        degree=ir.degree,
        target=ir.target,
        expression=ir.expression,
        meta=ir.meta,
    )

    # Special handling: geometry_area with width/height -> triangle_area
    if ir.type == "geometry_area":
        known = ir.known or {}
        if "width" in known and "height" in known:
            remapped.subtype = "triangle_area"
            remapped.known = {"base": known["width"], "height": known["height"]}

    # Special handling: linear_equation has single equation under "equation" key
    if ir.type == "linear_equation":
        known = ir.known or {}
        eq_str = known.get("equation") or ir.expression
        if eq_str:
            remapped.equations = [eq_str]
        # Variables field might not be set
        if not remapped.variables and ir.unknown:
            remapped.variables = [ir.unknown] if isinstance(ir.unknown, str) else ir.unknown

    # Special handling: quadratic_equation
    # equations already set in yaml_dict_to_ir, but ensure variables
    if ir.type == "quadratic_equation":
        if not remapped.variables and ir.unknown:
            unknowns = ir.unknown if isinstance(ir.unknown, list) else [ir.unknown]
            # variables for polynomial solver should be e.g. ['x']
            remapped.variables = unknowns
            # also make sure unknown is a list
            remapped.unknown = unknowns

    # Special handling: function_eval reads function/input from known
    if ir.type == "function_eval":
        known = ir.known or {}
        remapped.expression = known.get("function") or ir.expression
        # input is stored as meta or in known

    return remapped


def _normalize_math_expr(expr: str) -> str:
    """
    Normalize math expressions from human-written format to sympy-compatible format.

    Fixes:
      - 9x + 5 -> 9*x + 5  (implicit multiplication)
      - 1x^2 + 3x + -1 -> 1*x**2 + 3*x - 1  (caret -> **, fix +-)
      - x^2 -> x**2
    """
    if not expr:
        return expr

    # 1. Replace ^ with **
    expr = expr.replace("^", "**")

    # 2. Insert * between number and variable: 9x -> 9*x, 1x -> 1*x
    # Also handles negative: -6x -> -6*x (but preserve standalone - signs)
    expr = re.sub(r'(\d)([a-zA-Z])', r'\1*\2', expr)

    # 3. Insert * between variable and number (like x^2 -> not needed, but safe)
    #    (not strictly needed but harmless)

    # 4. Fix +- to just -  (strange formatting from data)
    expr = expr.replace("+-", "-")
    expr = expr.replace("-+", "-")

    # 5. Clean up double operators
    expr = expr.replace("--", "+")

    return expr.strip()


def yaml_dict_to_ir(yaml_data: dict) -> IR:
    """
    Convert a parsed YAML dict (from a <parse> block) directly to an IR object.
    This is a more flexible version that handles the various schemas in the data.
    """
    ir_type = yaml_data.get("type", "unknown")

    # equation_system: variables, equations, unknown
    if ir_type == "equation_system":
        unknowns = yaml_data.get("unknown", [])
        if isinstance(unknowns, str):
            unknowns = [unknowns]
        return IR(
            type=ir_type,
            variables=yaml_data.get("variables", []),
            equations=yaml_data.get("equations", []),
            unknown=unknowns,
        )

    # geometry_area: shape, known, target
    if ir_type == "geometry_area":
        return IR(
            type=ir_type,
            known=yaml_data.get("known", {}),
            target=yaml_data.get("target", "area"),
        )

    # linear_equation: equation, unknown
    # DO NOT normalize — the linear solver has its own internal parser
    if ir_type == "linear_equation":
        eq_raw = yaml_data.get("equation", "")
        return IR(
            type=ir_type,
            expression=eq_raw,
            known={"equation": eq_raw},
            unknown=yaml_data.get("unknown", "x"),
        )

    # quadratic_equation: equation, unknown
    # Normalize for sympy's polynomial solver
    if ir_type == "quadratic_equation":
        eq_raw = yaml_data.get("equation", "")
        eq_norm = _normalize_math_expr(eq_raw)
        return IR(
            type=ir_type,
            expression=eq_norm,
            known={"equation": eq_norm},
            equations=[eq_norm],
            unknown=yaml_data.get("unknown", "x"),
            degree=2,
        )

    # arithmetic_sequence: known {a1, d, n}, target
    if ir_type == "arithmetic_sequence":
        return IR(
            type=ir_type,
            known=yaml_data.get("known", {}),
            target=yaml_data.get("target", "nth_term"),
        )

    # function_eval: function, input, target
    if ir_type == "function_eval":
        func_raw = yaml_data.get("function", "")
        func_norm = _normalize_math_expr(func_raw)
        return IR(
            type=ir_type,
            expression=func_norm,
            known={"input": yaml_data.get("input"),
                   "function": func_norm},
            target=yaml_data.get("target", "value"),
        )

    # Fallback: pass through as-is
    return IR(type=ir_type, **{k: v for k, v in yaml_data.items() if k != "type"})


def parse_block_to_ir(parse_block: str) -> IR:
    """
    Parse the text inside a <parse> block into an IR object.
    We use direct YAML parsing instead of parse_text_to_ir because the
    data uses different schemas than what the parser expects.
    """
    # Extract text between <parse> tags
    m = re.match(r"<parse>\s*(.*?)\s*</parse>", parse_block, re.DOTALL)
    if not m:
        return None

    yaml_text = m.group(1)
    try:
        yaml_data = yaml.safe_load(yaml_text)
    except Exception as e:
        print(f"YAML parse error: {e}")
        return None

    if not isinstance(yaml_data, dict):
        return None

    return yaml_dict_to_ir(yaml_data)


def build_solution_text(steps: list, answer):
    """Format solver steps and answer into <solution> text"""
    lines = ["<solution>"]
    for i, step in enumerate(steps, 1):
        lines.append(f"Step {i}: {step}")
    lines.append(f"<answer>{answer}</answer>")
    lines.append("</solution>")
    return "\n".join(lines)


def solver_to_steps_and_answer(solver_output: dict):
    """
    Convert solver output into:
    - steps: list[str]
    - answer: single value or dict
    """
    if solver_output["status"] != "ok":
        return ["Unable to solve the problem."], "unknown"

    sol = solver_output["solution"]

    # Special case: arithmetic_solver returns a single scalar
    if not isinstance(sol, dict):
        steps = [f"result = {sol}"]
        answer = sol
        return steps, answer

    # 1. Single variable (e.g. area = 24, nth_term = 46)
    if len(sol) == 1:
        var, val = list(sol.items())[0]
        steps = [f"{var} = {val}"]
        answer = val
        return steps, answer

    # 2. Multiple variables (e.g. x=2, y=3)
    steps = [f"{k} = {v}" for k, v in sol.items()]
    answer = sol
    return steps, answer


def main():
    with open(INPUT_PATH, "r", encoding="utf8") as f:
        raw = f.read().strip()

    blocks = raw.split("\n\n\n")

    samples = []
    errors = 0
    by_type = {}

    for i, block in enumerate(blocks):
        parse_block = extract_parse_block(block)
        if not parse_block:
            continue

        # Parse YAML -> IR
        ir = parse_block_to_ir(parse_block)
        if ir is None:
            errors += 1
            continue

        # Remap type for solver
        ir = remap_ir(ir)

        # Track type stats
        by_type[ir.type] = by_type.get(ir.type, 0) + 1

        # Dispatch solver
        solver_output = dispatch_solver(ir)

        # Convert to steps + answer
        steps, answer = solver_to_steps_and_answer(solver_output)

        # Build <solution>
        solution_text = build_solution_text(steps, answer)

        # Assemble training sample
        sample = f"{parse_block}\n\n{solution_text}"
        samples.append(sample)

    # Write to file
    with open(OUTPUT_PATH, "w", encoding="utf8") as f:
        f.write("\n\n".join(samples))

    print(f"ModelB training data generated: {OUTPUT_PATH}")
    print(f"Total samples generated: {len(samples)}")
    print(f"Parse errors: {errors}")
    print(f"\nBy solver type:")
    for t, c in sorted(by_type.items()):
        print(f"  {t}: {c}")

    # Summary
    solved = sum(1 for s in samples if "Unable to solve" not in s)
    unsolved = len(samples) - solved
    print(f"\nSolved: {solved} / {len(samples)} ({solved/len(samples)*100:.1f}%)")
    print(f"Unsolved: {unsolved} / {len(samples)} ({unsolved/len(samples)*100:.1f}%)")


if __name__ == "__main__":
    main()
