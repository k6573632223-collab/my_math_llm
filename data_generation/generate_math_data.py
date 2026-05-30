import random
from pathlib import Path

OUTPUT_A = "data/modelA_train.txt"
OUTPUT_B = "data/modelB_train.txt"

Path("data").mkdir(exist_ok=True)


# ============================================================
# 1) Linear system (2 variables)
# ============================================================
def gen_linear_system():
    a, b, c = random.randint(1, 9), random.randint(1, 9), random.randint(1, 30)
    d, e, f = random.randint(1, 9), random.randint(1, 9), random.randint(1, 30)

    problem = (
        "Solve the system:\n"
        f"{a}x + {b}y = {c}\n"
        f"{d}x + {e}y = {f}"
    )

    parse = (
        "type: equation_system\n"
        "variables: [x, y]\n"
        "equations:\n"
        f"  - {a}x + {b}y = {c}\n"
        f"  - {d}x + {e}y = {f}\n"
        "unknown: [x, y]\n"
    )

    det = a * e - b * d
    if det == 0:
        return None

    x = (c * e - b * f) / det
    y = (a * f - c * d) / det

    result = f"x = {x}\ny = {y}"
    solution = (
        f"Use elimination. Determinant Δ = {det}. "
        f"Then x = {x}, y = {y}."
    )

    return problem, parse, result, solution


# ============================================================
# 2) Single linear equation ax + b = c
# ============================================================
def gen_linear_equation():
    a = random.randint(1, 9)
    b = random.randint(1, 9)
    c = random.randint(1, 30)

    problem = f"Solve the equation: {a}x + {b} = {c}"

    parse = (
        "type: linear_equation\n"
        f"equation: {a}x + {b} = {c}\n"
        "unknown: x\n"
    )

    x = (c - b) / a

    result = f"x = {x}"
    solution = f"Solve for x: subtract {b}, then divide by {a}."

    return problem, parse, result, solution


# ============================================================
# 3) Quadratic equation ax^2 + bx + c = 0
# ============================================================
def gen_quadratic():
    a = random.randint(1, 5)
    b = random.randint(-10, 10)
    c = random.randint(-10, 10)

    problem = f"Solve the quadratic equation: {a}x^2 + {b}x + {c} = 0"

    parse = (
        "type: quadratic_equation\n"
        f"equation: {a}x^2 + {b}x + {c} = 0\n"
        "unknown: x\n"
    )

    disc = b*b - 4*a*c
    if disc < 0:
        return None

    x1 = (-b + disc**0.5) / (2*a)
    x2 = (-b - disc**0.5) / (2*a)

    result = f"x1 = {x1}\nx2 = {x2}"
    solution = f"Use quadratic formula. Discriminant = {disc}."

    return problem, parse, result, solution


# ============================================================
# 4) Geometry: rectangle area
# ============================================================
def gen_rectangle_area():
    w = random.randint(1, 20)
    h = random.randint(1, 20)

    problem = f"A rectangle has width {w} and height {h}. Find its area."

    parse = (
        "type: geometry_area\n"
        "shape: rectangle\n"
        f"known:\n  width: {w}\n  height: {h}\n"
        "target: area\n"
    )

    area = w * h

    result = f"area = {area}"
    solution = f"Area = width * height = {w} * {h} = {area}."

    return problem, parse, result, solution


# ============================================================
# 5) Arithmetic sequence
# ============================================================
def gen_arithmetic_sequence():
    a1 = random.randint(1, 20)
    d = random.randint(1, 10)
    n = random.randint(5, 15)

    problem = (
        f"In an arithmetic sequence with first term {a1} and difference {d}, "
        f"find the {n}-th term."
    )

    parse = (
        "type: arithmetic_sequence\n"
        f"known:\n  a1: {a1}\n  d: {d}\n  n: {n}\n"
        "target: nth_term\n"
    )

    an = a1 + (n - 1) * d

    result = f"a_n = {an}"
    solution = f"Use a_n = a1 + (n - 1)d = {an}."

    return problem, parse, result, solution


# ============================================================
# 6) Function evaluation f(x) = ax + b
# ============================================================
def gen_function_eval():
    a = random.randint(1, 10)
    b = random.randint(-10, 10)
    x = random.randint(-5, 5)

    problem = f"Given f(x) = {a}x + {b}, find f({x})."

    parse = (
        "type: function_eval\n"
        f"function: {a}x + {b}\n"
        f"input: {x}\n"
        "target: value\n"
    )

    y = a * x + b

    result = f"f({x}) = {y}"
    solution = f"Substitute x = {x} into f(x)."

    return problem, parse, result, solution


# ============================================================
# Registry of all generators
# ============================================================
GENERATORS = [
    gen_linear_system,
    gen_linear_equation,
    gen_quadratic,
    gen_rectangle_area,
    gen_arithmetic_sequence,
    gen_function_eval,
]


# ============================================================
# Main generator
# ============================================================
def generate(n=50000):
    with open(OUTPUT_A, "w", encoding="utf8") as fa, \
         open(OUTPUT_B, "w", encoding="utf8") as fb:

        for _ in range(n):
            gen = random.choice(GENERATORS)
            sample = gen()
            if sample is None:
                continue

            problem, parse, result, solution = sample

            # Model A
            fa.write("<problem>\n")
            fa.write(problem + "\n")
            fa.write("</problem>\n\n")

            fa.write("<parse>\n")
            fa.write(parse)
            fa.write("</parse>\n\n\n")

            # Model B
            fb.write("<problem>\n")
            fb.write(problem + "\n")
            fb.write("</problem>\n\n")

            fb.write("<result>\n")
            fb.write(result + "\n")
            fb.write("</result>\n\n")

            fb.write("<solution>\n")
            fb.write(solution + "\n")
            fb.write("</solution>\n\n\n")

    print("Data generation complete.")
    print(f"Model A data: {OUTPUT_A}")
    print(f"Model B data: {OUTPUT_B}")


if __name__ == "__main__":
    generate(50000)
