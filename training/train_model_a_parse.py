"""
ModelA training script: problem text -> structured representation (YAML-like parse)
Training objective: mask the <problem> section, train only on the <parse> output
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
# Configuration (M4 Mac -> MPS optimized)
# ============================
@dataclass
class Config:
    data_path: str = "data/modelA_train.txt"
    output_dir: str = "modelA/modelA_parse"

    max_length: int = 1024
    lr: float = 5e-5
    batch_size: int = 1
    num_train_epochs: float = 1.0

    weight_decay: float = 0.01
    logging_steps: int = 100
    save_steps: int = 1000
    save_total_limit: int = 3
    gradient_accumulation_steps: int = 8
    warmup_steps: int = 100

    # Use bf16 for MPS (M-series native support)
    bf16: bool = True

cfg = Config()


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
    variables: ...
    ...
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

        # Find <parse> start position, mark as training target
        parse_start = text.find("<parse>")
        assert parse_start != -1, f"Sample missing <parse>:\n{text[:200]}"

        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]

        # Compute token start of <parse> section
        prefix = text[:parse_start]
        parse_token_start = len(
            self.tokenizer(
                prefix,
                truncation=True,
                max_length=self.max_length,
            )["input_ids"]
        )

        labels = input_ids.clone()
        labels[:parse_token_start] = -100   # Mask out <problem>, train only on <parse>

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
    if "--resume" in sys.argv:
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
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading model (GPT-2)...")
    if resume_checkpoint:
        model = GPT2LMHeadModel.from_pretrained(
            resume_checkpoint,
            torch_dtype=torch.float16 if cfg.bf16 else torch.float32,
        )
    else:
        model = GPT2LMHeadModel.from_pretrained(
            "gpt2",
            torch_dtype=torch.float16 if cfg.bf16 else torch.float32,
        )
    model.resize_token_embeddings(len(tokenizer))
    model.config.n_positions = cfg.max_length
    model.config.n_ctx = cfg.max_length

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

        # MPS only supports bf16
        bf16=cfg.bf16,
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
