"""
Continue training ModelA for MORE steps by using max_steps instead of epochs.
This avoids HuggingFace Trainer's confusing resume/epoch logic.
"""
import os
import re
import sys
import torch
from torch.utils.data import Dataset
from dataclasses import dataclass
from transformers import AutoTokenizer, GPT2LMHeadModel, TrainingArguments, Trainer


@dataclass
class Config:
    data_path: str = "data/modelA_train.txt"
    output_dir: str = "modelA/modelA_parse"
    max_length: int = 1024
    lr: float = 3e-5
    batch_size: int = 1
    max_steps: int = 17646        # 3 epochs total (5882 * 3)
    weight_decay: float = 0.01
    logging_steps: int = 100
    save_steps: int = 1000
    save_total_limit: int = 5
    gradient_accumulation_steps: int = 8
    warmup_steps: int = 50
    bf16: bool = True


class ModelAParseDataset(Dataset):
    def __init__(self, path: str, tokenizer, max_length: int):
        self.tokenizer = tokenizer
        self.max_length = max_length
        with open(path, "r", encoding="utf8") as f:
            raw = f.read().strip()
        blocks = re.split(r"\n\s*\n", raw)
        blocks = [b.strip() for b in blocks if b.strip()]
        self.texts: list[str] = []
        for i in range(0, len(blocks) - 1, 2):
            combined = blocks[i] + "\n\n" + blocks[i + 1]
            if "<problem>" in combined and "<parse>" in combined:
                self.texts.append(combined)
        print(f"Loaded {len(self.texts)} samples (ModelA)")

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        parse_start = text.find("<parse>")
        assert parse_start != -1
        enc = self.tokenizer(text, max_length=self.max_length, truncation=True,
                             padding="max_length", return_tensors="pt")
        input_ids = enc["input_ids"][0]
        attention_mask = enc["attention_mask"][0]
        prefix = text[:parse_start]
        parse_token_start = len(self.tokenizer(prefix, truncation=True,
                                                max_length=self.max_length)["input_ids"])
        labels = input_ids.clone()
        labels[:parse_token_start] = -100
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def main():
    cfg = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Device: {device}")

    checkpoints = sorted([
        d for d in os.listdir(cfg.output_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(cfg.output_dir, d))
    ], key=lambda x: int(x.split("-")[1]))

    if not checkpoints:
        print("No checkpoints found!")
        sys.exit(1)

    resume_ckpt = os.path.join(cfg.output_dir, checkpoints[-1])
    resumed_step = int(resume_ckpt.split("-")[-1])
    print(f"Resuming from: {resume_ckpt} (step {resumed_step})")
    print(f"Target: {cfg.max_steps} total steps ({cfg.max_steps - resumed_step} more steps)")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading model from checkpoint...")
    model = GPT2LMHeadModel.from_pretrained(
        resume_ckpt, torch_dtype=torch.float16 if cfg.bf16 else torch.float32
    )
    model.resize_token_embeddings(len(tokenizer))
    model.config.n_positions = cfg.max_length
    model.config.n_ctx = cfg.max_length

    print("Loading dataset...")
    train_dataset = ModelAParseDataset(cfg.data_path, tokenizer, cfg.max_length)
    eval_dataset = torch.utils.data.Subset(train_dataset, list(range(min(200, len(train_dataset)))))

    print(f"Setting up Trainer with max_steps={cfg.max_steps}...")
    training_args = TrainingArguments(
        output_dir=cfg.output_dir,
        max_steps=cfg.max_steps,                # Total steps, not epochs
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.lr,
        weight_decay=cfg.weight_decay,
        max_grad_norm=0.5,
        warmup_steps=cfg.warmup_steps,
        lr_scheduler_type="cosine",
        bf16=cfg.bf16, fp16=False,

        logging_steps=cfg.logging_steps,
        save_steps=cfg.save_steps,
        save_total_limit=cfg.save_total_limit,
        report_to="none",
        dataloader_num_workers=0,
        remove_unused_columns=False,
        use_cpu=(device == "cpu"),
        # Override checkpoint so we start fresh step counter:
        # We'll manually update trainer_state to make HF think we're at resumed_step
    )

    trainer = Trainer(
        model=model.to(device),
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    # Manually set trainer state to resumed step so it continues from there
    trainer.state.global_step = resumed_step
    trainer.state.epoch = resumed_step / max(1, len(train_dataset) // cfg.gradient_accumulation_steps)

    print(f"Starting training from step {trainer.state.global_step}...")
    print(f"  (This will run {(cfg.max_steps - resumed_step)} more steps to reach {cfg.max_steps})")
    print(f"  Estimated time: ~{(cfg.max_steps - resumed_step) * 5.5 / 3600:.1f} hours")

    trainer.train(resume_from_checkpoint=resume_ckpt)

    print("Saving final model & tokenizer...")
    trainer.save_model(cfg.output_dir)
    tokenizer.save_pretrained(cfg.output_dir)
    print(f"Done! ModelA saved to: {cfg.output_dir}")


if __name__ == "__main__":
    main()
