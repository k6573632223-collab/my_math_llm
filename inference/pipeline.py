from core.parsers.parser_interface import parse_text_to_ir
from core.solver_dispatch import dispatch_solver


def run_pipeline(problem_text, modelA, modelB):
    # 1. ModelA → YAML parse
    parse_text = modelA.generate_parse(problem_text)

    # 2. YAML → IR
    ir = parse_text_to_ir(parse_text)

    # 3. Python solver
    solver_result = dispatch_solver(ir)

    # 4. ModelB → solution text
    solution_text = modelB.generate_solution(parse_text)

    return {
        "parse": parse_text,
        "ir": ir.__dict__,
        "result": solver_result,
        "solution": solution_text,
    }
