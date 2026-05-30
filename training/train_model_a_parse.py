"""
ModelA training script: problem text -> structured parse representation

Trains a GPT-2 model to take a <problem> block and generate a <parse> block.
The model learns to produce structured intermediate representations (IR)
for mathematical problems.

Changes from v1:
- Adds <problem>/<parse>/<result> as special tokens (single token IDs)
- Uses fp32 exclusively for MPS stability
- Fixed label masking: single-pass tokenization, find <parse> token position
"""

import os
import re
import sys
from dataclasses import dataclass

import torch
from torch.utils.data import Dataset

from transformers import (
    AutoTokenizer,
    GPT2LMHeadModel,
    TrainingArguments,
    Trainer,
)


# ============================
# Configuration
# ============================
@dataclass
class Config:
    data_path: str = "data/modelA_train.txt"
    output_dir: str = "modelA/modelA_v2"

    max_length: int = 128  # Most samples ~50 tokens, 128 is generous
    lr: float = 5e-5
    batch_size: int = 8
    num_train_epochs: float = 1.0

    weight_decay: float = 0.01
    logging_steps: int = 100
    save_steps: int = 1000
    save_total_limit: int = 3
    gradient_accumulation_steps: int = 2
    warmup_steps: int = 100

    # fp32 for MPS stability (bf16 can produce NaN logits on M1/M2)
    bf16: bool = False
    fp16: bool = False


import sys
import argparse

# Parse CLI args for resume / overrides
parser = argparse.ArgumentParser()
parser.add_argument('--resume', action='store_true', help='Resume from existing checkpoint')
parser.add_argument('--epochs', type=float, default=None, help='Override num_train_epochs')
args, _ = parser.parse_known_args()

cfg = Config()
if args.epochs is not None:
    cfg.num_train_epochs = args.epochs


# Special tokens to add to the tokenizer
SPECIAL_TOKENS = [
    "<problem>",
    "</problem>",
    "<parse>",
    "</parse>",
    "<result>",
    "</result>",
]


# ============================
# Dataset
# ============================
class ModelAParseDataset(Dataset):
    """
    Data format (blank-line separated pairs):

    <problem>
    ...natural language problem...
    </problem>

    <parse>
    type: ...
    target: ...
    </parse>
    """

    def __init__(self, path: str, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(path, "r", encoding="utf8") as f:
            raw = f.read().strip()

        # Split into sample blocks by blank lines
        blocks = re.split(r"\n\s*\n", raw)
        blocks = [b.strip() for b in blocks if b.strip()]

        # Pair: two consecutive blocks form one sample (<problem> + <parse>)
        self.texts: list[str] = []
        for i in range(0, len(blocks) - 1, 2):
            combined = blocks[i] + "\n\n" + blocks[i + 1]
            if "<problem>" in combined and "<parse>" in combined:
                self.texts.append(combined)

        print(f"Loaded {len(self.texts)} samples (ModelA parse task)")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        # Find <parse> start position
        parse_str = "<parse>"
        parse_start = text.find(parse_str)
        assert parse_start != -1, f"Sample missing {parse_str}:\n{text[:200]}"

        # Tokenize ONCE
        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]

        # Find the token position of <parse> in the tokenized sequence.
        # We search the decoded token strings rather than relying on
        # a separate tokenization pass (which can produce different splits).
        tokens = self.tokenizer.convert_ids_to_tokens(input_ids.tolist())

        try:
            parse_token_idx = tokens.index("<parse>")
        except ValueError:
            # Fallback: find "<parse>" substring in decoded tokens
            # This handles cases where special tokens weren't properly added
            parse_token_idx = 0
            for i, t in enumerate(tokens):
                if t == "<parse>" or "<parse>" in self.tokenizer.decode([input_ids[i].item()]):
                    parse_token_idx = i
                    break
            if parse_token_idx == 0:
                # Absolute fallback: estimate from character position ratio
                ratio = parse_start / len(text)
                parse_token_idx = int(ratio * (enc["attention_mask"][0].sum().item()))
                if parse_token_idx <= 0:
                    parse_token_idx = 1

        labels = input_ids.clone()
        labels[:parse_token_idx] = -100  # Mask <problem> section, only train on <parse>

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ============================
# Main flow
# ============================
def main(cfg: Config):
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    # Check for checkpoint to resume from
    resume_checkpoint = None
    if args.resume:
        checkpoints = sorted([
            d for d in os.listdir(cfg.output_dir)
            if d.startswith("checkpoint-") and os.path.isdir(os.path.join(cfg.output_dir, d))
        ])
        if checkpoints:
            resume_checkpoint = os.path.join(cfg.output_dir, checkpoints[-1])
            print(f"Resuming from checkpoint: {resume_checkpoint}")
        else:
            print("No checkpoints found, starting from scratch.")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=False)

    # Add special tokens for control flow
    added = tokenizer.add_special_tokens({
        "additional_special_tokens": SPECIAL_TOKENS
    })
    print(f"Added {added} special tokens to tokenizer")
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading model (GPT-2)...")
    if resume_checkpoint:
        model = GPT2LMHeadModel.from_pretrained(
            resume_checkpoint,
            torch_dtype=torch.float32,
            ignore_mismatched_sizes=True,
        )
    else:
        model = GPT2LMHeadModel.from_pretrained(
            "gpt2",
            torch_dtype=torch.float32,
        )

    # Resize embeddings to account for new special tokens
    model.resize_token_embeddings(len(tokenizer))
    model.config.n_positions = cfg.max_length
    model.config.n_ctx = cfg.max_length
    
    # For resumption: saved wpe.weight is [1024,768] but config says 128
    if resume_checkpoint:
        actual_positions = model.transformer.wpe.weight.shape[0]
        model.config.n_positions = actual_positions
        model.config.n_ctx = actual_positions

    print("Loading dataset...")
    train_dataset = ModelAParseDataset(cfg.data_path, tokenizer, cfg.max_length)

    if len(train_dataset) < 200:
        eval_dataset = train_dataset
    else:
        eval_dataset = torch.utils.data.Subset(train_dataset, list(range(200)))

    print("Setting up Trainer...")
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_train_epochs,

        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        max_grad_norm=0.5,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type="cosine",

        # fp32 only for MPS stability
        bf16=False,
        fp16=False,

        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to="none",

        dataloader_num_workers=0,
        remove_unused_columns=False,

        # Use MPS device
        use_cpu=(device == "cpu"),
    )

    trainer = Trainer(
        model=model.to(device),
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    print("Training ModelA (problem -> parse)...")
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    print("Saving final model & tokenizer...")
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)

    print(f"Done! ModelA saved to: {cfg.output_dir}")


if __name__ == "__main__":
    main(cfg)
