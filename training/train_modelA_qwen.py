"""
ModelA training: Qwen2.5-1.5B fine-tune for problem → structured parse

Replaces the old GPT-2 based train_model_a_parse.py with Qwen2.5 architecture.
"""
import os
import re
import argparse
from dataclasses import dataclass, field

import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)


@dataclass
class Config:
    model_name: str = "/mnt/c/my_math_llm/models_cache/Qwen/Qwen2.5-1.5B"
    data_path: str = "/home/eric/data/modelA_train.txt"
    output_dir: str = "models/Qwen2.5-1.5B-parse"

    max_length: int = 512
    lr: float = 2e-5
    batch_size: int = 4
    grad_accum: int = 4
    num_epochs: float = 5.0
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    save_steps: int = 500
    logging_steps: int = 50
    save_total_limit: int = 3

    # Use bf16 if GPU supports it (RTX 5080 does)
    bf16: bool = True
    fp16: bool = False

    # LoRA
    use_lora: bool = True
    lora_r: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.05


class ParseDataset(Dataset):
    """<problem>...</problem> + <parse>...</parse> → causal LM training."""

    def __init__(self, path: str, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length

        with open(path, "r", encoding="utf8") as f:
            raw = f.read().strip()

        blocks = re.split(r"\n\s*\n", raw)
        blocks = [b.strip() for b in blocks if b.strip()]

        self.texts = []
        for i in range(0, len(blocks) - 1, 2):
            combined = blocks[i] + "\n\n" + blocks[i + 1]
            if "<problem>" in combined and "<parse>" in combined:
                self.texts.append(combined)

        print(f"Loaded {len(self.texts)} samples (ModelA parse)")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]

        enc = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding=False,
            return_tensors=None,
        )

        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
        }


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--resume", action="store_true")
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--test-run", action="store_true", help="Run on 1000 samples only")
    p.add_argument("--no-lora", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    cfg = Config()
    if args.epochs is not None:
        cfg.num_epochs = args.epochs
    if args.no_lora:
        cfg.use_lora = False

    os.makedirs(cfg.output_dir, exist_ok=True)

    # --- Tokenizer ---
    print(f"Loading tokenizer: {cfg.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # --- Model ---
    print(f"Loading model: {cfg.model_name}")
    dtype = torch.bfloat16 if cfg.bf16 else torch.float16
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        torch_dtype=dtype,
        trust_remote_code=True,
        device_map={"": "cuda:0"},
    )

    # Enable gradient checkpointing for memory efficiency
    model.gradient_checkpointing_enable()

    if cfg.use_lora:
        from peft import LoraConfig, get_peft_model, TaskType
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # --- Dataset ---
    print(f"Loading data: {cfg.data_path}")
    dataset = ParseDataset(cfg.data_path, tokenizer, cfg.max_length)
    if args.test_run:
        n = min(1000, len(dataset))
        dataset = torch.utils.data.Subset(dataset, range(n))
        cfg.output_dir += "_test"
        cfg.num_epochs = 1
        cfg.save_steps = 1000000  # Don't save during test run
        print(f"TEST RUN: {n} samples, 1 epoch")

    eval_size = min(200, len(dataset))
    train_dataset = torch.utils.data.Subset(dataset, range(eval_size, len(dataset)))
    eval_dataset = torch.utils.data.Subset(dataset, range(eval_size))

    # --- Data Collator ---
    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8,
    )

    # --- Training Args ---
    effective_bs = cfg.batch_size * cfg.grad_accum
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        num_train_epochs=cfg.num_epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        warmup_ratio=cfg.warmup_ratio,
        weight_decay=cfg.weight_decay,
        max_grad_norm=cfg.max_grad_norm,
        lr_scheduler_type="cosine",

        bf16=cfg.bf16,
        fp16=cfg.fp16,

        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to="none",

        dataloader_num_workers=4,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        optim="adamw_torch_fused",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )

    print(f"Training ModelA (Qwen2.5-1.5B), "
          f"samples={len(train_dataset)}, "
          f"batch={cfg.batch_size}x{cfg.grad_accum}={effective_bs}, "
          f"epochs={cfg.num_epochs}, lora={cfg.use_lora}")

    trainer.train()

    print(f"Saving model to {cfg.output_dir}")
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print("Done!")


if __name__ == "__main__":
    main()
