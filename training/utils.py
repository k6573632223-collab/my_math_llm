import re

def preprocess_samples(file_path, pattern_start, tokenizer, max_length):
    """
    Preprocess samples by extracting text blocks and computing token alignment.

    Args:
        file_path (str): Path to the raw data file.
        pattern_start (str): Start token for solution alignment.
        tokenizer: Pretrained tokenizer.
        max_length (int): Maximum token length.

    Returns:
        List[Dict]: Preprocessed samples with input IDs, attention masks, and aligned labels.
    """
    with open(file_path, "r", encoding="utf8") as f:
        raw = f.read().strip()

    # Segment samples by blank lines
    blocks = re.split(r"\n\s*\n", raw) if pattern_start == "<parse>" else re.split(r"\n\n(?=<solution>)", raw)
    blocks = [b.strip() for b in blocks if b.strip()]

    preprocessed = []
    for block in blocks:
        if pattern_start not in block:
            continue

        sol_start = block.find(pattern_start)
        input_enc = tokenizer(
            block,
            max_length=max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = input_enc["input_ids"][0]
        attention_mask = input_enc["attention_mask"][0]
        prefix = block[:sol_start]
        sol_start_idx = len(
            tokenizer(
                prefix, truncation=True, max_length=max_length
            )["input_ids"]
        )

        labels = input_ids.clone()
        labels[:sol_start_idx] = -100

        preprocessed.append({
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        })

    return preprocessed