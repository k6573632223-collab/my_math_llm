import re

def fix_spacing(text):
    # Merge split characters like "l e n g t h" -> "length"
    text = re.sub(r"(?<=\w)\s+(?=\w)", "", text)
    return text

input_path = "data/modelA_train.txt"
output_path = "data/modelA_train_clean.txt"

with open(input_path, "r", encoding="utf8") as f:
    raw = f.read()

cleaned = fix_spacing(raw)

with open(output_path, "w", encoding="utf8") as f:
    f.write(cleaned)

print("Cleaned file saved to:", output_path)
