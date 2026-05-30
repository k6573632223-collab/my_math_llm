# rewrite_to_yaml.py - Generate YAML training data compatible with the solver
import re
import yaml
from generate_yaml_ir import generate_yaml_ir   # Uses your final integrated parser

INPUT_PATH = "data/modelA_train_clean.txt"
OUTPUT_PATH = "data/modelA_train_yaml.txt"
PARTIAL_PATH = "data/modelA_train_yaml_partial.txt"


# -------------------- Extract <problem> ... </problem> --------------------
def extract_problem_blocks(text):
    pattern = re.compile(r"(<problem>.*?</problem>)", re.S)
    return pattern.findall(text)


# -------------------- Generate YAML block --------------------
def make_yaml_block(problem_block):
    # Extract problem inner text
    m = re.search(r"<problem>(.*?)</problem>", problem_block, re.S)
    problem_text = m.group(1).strip() if m else problem_block.strip()

    # Call unified parser
    ir = generate_yaml_ir(problem_text)

    # Rule: only type=unknown counts as partial
    is_partial = (ir.get("type") == "unknown")

    # Convert to YAML
    yaml_text = yaml.dump(ir, sort_keys=False, allow_unicode=True).strip()

    # Generate final block
    new_block = f"<problem>\n{problem_text}\n</problem>\n\n<parse>\n{yaml_text}\n</parse>"
    return new_block, is_partial, ir


# -------------------- Main flow --------------------
def main():
    with open(INPUT_PATH, "r", encoding="utf8") as f:
        raw = f.read()

    blocks = extract_problem_blocks(raw)
    output_blocks = []
    partial_blocks = []

    for b in blocks:
        new_block, is_partial, ir = make_yaml_block(b)
        output_blocks.append(new_block)

        if is_partial:
            partial_blocks.append({
                "problem": re.search(r"<problem>(.*?)</problem>", b, re.S).group(1).strip(),
                "ir_meta": ir.get("meta", {})
            })

    # Write main YAML file
    with open(OUTPUT_PATH, "w", encoding="utf8") as f:
        f.write("\n\n".join(output_blocks))

    # Write partial file
    if partial_blocks:
        with open(PARTIAL_PATH, "w", encoding="utf8") as f:
            for p in partial_blocks:
                f.write("---\n")
                f.write("problem:\n")
                f.write(p["problem"] + "\n")
                f.write("meta:\n")
                f.write(yaml.dump(p["ir_meta"], sort_keys=False, allow_unicode=True))
                f.write("\n")

    print("YAML training file saved to:", OUTPUT_PATH)
    if partial_blocks:
        print("Partial/ambiguous samples saved to:", PARTIAL_PATH)


if __name__ == "__main__":
    main()
