import sys
from inference.pipeline import run_pipeline
from inference.load_models import load_modelA, load_modelB


def read_multiline():
    print("Enter problem (empty line to finish):")
    lines = []
    for line in sys.stdin:
        line = line.rstrip("\n")
        if line.strip() == "":
            break
        lines.append(line)
    return "\n".join(lines)


def main():
    print("MyMathLLM 2.0 - Math Reasoning Engine\n")

    # Note: model paths may need adjustment based on actual locations
    # If model files don't exist, train them first or download pretrained models
    try:
        modelA = load_modelA("modelA/modelA_parse_yaml/checkpoint-1400")
    except:
        print("Warning: ModelA load failed, using mock model")
        modelA = None
    
    try:
        modelB = load_modelB("modelB/checkpoints_gpt2")
    except:
        print("Warning: ModelB load failed, using mock model")
        modelB = None

    while True:
        problem = read_multiline()
        if problem.lower() == "exit":
            break

        wrapped = f"<problem>\n{problem}\n</problem>"

        out = run_pipeline(wrapped, modelA, modelB)

        print("\n=== PARSE ===")
        print(out["parse"])

        print("\n=== SOLVER ===")
        print(out["result"])

        print("\n=== SOLUTION ===")
        print(out["solution"])

        print("\n============================\n")


if __name__ == "__main__":
    main()
