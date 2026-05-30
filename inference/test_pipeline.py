"""
End-to-end inference test for MyMathLLM 2.0
Tests ModelA (problem->parse) and ModelB (parse->solution) with finalized checkpoints.
Loads models in float32 on MPS to avoid NaN issues.
"""
import torch
import json
import sys
import os

os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from inference.pipeline import run_pipeline


def load_modelA_32(path):
    """Load ModelA in float32 to avoid NaN bf16 issues on MPS"""
    from transformers import AutoTokenizer, GPT2LMHeadModel
    from models.parser_model.interface import ModelAInterface as ModelA
    import os as _os
    base = _os.path.dirname(_os.path.dirname(__file__))
    p = _os.path.join(base, path)
    tokenizer = AutoTokenizer.from_pretrained(p, use_fast=False)
    model = GPT2LMHeadModel.from_pretrained(p, torch_dtype=torch.float32)
    return ModelA(model=model, tokenizer=tokenizer)


def load_modelB_32(path):
    """Load ModelB in float32"""
    from transformers import AutoTokenizer, GPT2LMHeadModel
    from models.solver_model.interface import ModelBInterface as ModelB
    import os as _os
    base = _os.path.dirname(_os.path.dirname(__file__))
    p = _os.path.join(base, path)
    tokenizer = AutoTokenizer.from_pretrained(p, use_fast=False)
    model = GPT2LMHeadModel.from_pretrained(p, torch_dtype=torch.float32)
    return ModelB(model=model, tokenizer=tokenizer)


def test_one(problem, label, modelA, modelB):
    print(f"\n{'='*60}")
    print(f"  PROBLEM: {label}")
    print(f"{'='*60}")
    print(problem)
    print()

    wrapped = f"<problem>\n{problem}\n</problem>"

    try:
        output = run_pipeline(wrapped, modelA, modelB)
    except Exception as e:
        print(f"\n❌ Pipeline error: {e}")
        import traceback
        traceback.print_exc()
        return None

    print(f"\n{'─'*20} PARSE (ModelA) {'─'*20}")
    print(output.get("parse", "N/A")[:600])

    print(f"\n{'─'*20} IR {'─'*20}")
    ir = output.get("ir", {})
    if isinstance(ir, dict):
        # Clean up for readability
        clean = {k: v for k, v in ir.items() if not k.startswith("_")}
        print(json.dumps(clean, indent=2, default=str)[:600])
    else:
        print(ir)

    print(f"\n{'─'*20} SOLVER RESULT {'─'*20}")
    print(str(output.get("result", "N/A"))[:300])

    print(f"\n{'─'*20} SOLUTION (ModelB) {'─'*20}")
    sol = output.get("solution", "N/A")
    print(str(sol)[:600])

    return output


def main():
    print("MyMathLLM 2.0 — End-to-End Inference Test")
    print("Loading models in float32...\n")

    modelA = load_modelA_32("modelA/modelA_parse")
    modelB = load_modelB_32("modelB/checkpoints_gpt2")
    print("✅ Models loaded.\n")

    problems = [
        ("area_rect", "A rectangle has a length of 8 and a width of 3. What is its area?"),
        ("add", "What is 15 + 27?"),
        ("multiply", "What is 7 times 9?"),
        ("area_triangle", "A triangle has base 10 and height 6. What is its area?"),
        ("system_eq", "Solve the system: 5x + 6y = 29, 7x + 7y = 26"),
    ]

    results = {}
    for label, problem in problems:
        out = test_one(problem, label, modelA, modelB)
        results[label] = out

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    for label, out in results.items():
        if out is None:
            print(f"  ❌ {label}: pipeline error")
            continue
        parse = out.get("parse", "")
        result = out.get("result", "N/A")
        parse_ok = "<parse>" in str(parse) and len(str(parse)) > 50
        status = "✅" if parse_ok else "⚠️"
        print(f"  {status} {label}: parse={'OK' if parse_ok else 'SHORT'}, result={result}")


if __name__ == "__main__":
    main()
