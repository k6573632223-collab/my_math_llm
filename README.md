# My Math LLM 🎯

A two-stage math problem-solving pipeline: **parse** then **solve**, backed by tool-augmented verification.

- **Model A** (Qwen2.5-1.5B + LoRA): natural language → structured parse
- **Model B** (Qwen2.5-Math-1.5B + LoRA): parse → step-by-step solution
- **Safety net**: Python `eval` for arithmetic, `sympy` for equation verification

## Quick Start

```bash
pip install -r requirements.txt
```

### Evaluate

```bash
python3 eval_pipeline_v2.py
```

Output: 16 English math problems across 6 domains, with per-case pass/fail and summary.

### Train

```bash
bash phase2_train.sh
```

Sequentially trains Model A then Model B, followed by evaluation.

## Pipeline

```
Problem (English)
  │
  ▼
Model A (parse) ──→ structured fields (type, known values, unknowns)
  │
  ├─ arithmetic expression? ──→ 🧮 Python eval ──→ answer
  │
  └─ other? ──→ Model B (step-by-step solve)
                  │
                  └─ 🔧 sympy verification ──→ matches? ✅
                                             ──→ wrong?  🔧 auto-correct
```

## Performance

16-case English test set: **100% pass rate**

| Domain | Cases | Result |
|--------|-------|--------|
| Geometry | 3 | ✅ |
| Algebra | 3 | ✅ |
| Arithmetic | 4 | ✅ |
| Word Problems | 3 | ✅ |
| Speed/Distance | 2 | ✅ |
| Percentage | 1 | ✅ |

- 4 cases solved directly by Python eval (arithmetic)
- 9 cases solved correctly by Model B alone
- 3 cases auto-corrected by sympy (chicken-rabbit, age differential, meeting time)

## Project Structure

```
my_math_llm/
├── eval_pipeline_v2.py          # Main evaluation pipeline (THE entry point)
├── phase2_train.sh              # Train Model A + Model B + eval
│
├── training/                    # Training scripts
│   ├── train_modelA_qwen.py     # Model A: Qwen2.5-1.5B + LoRA → parse
│   └── train_modelB_qwen.py     # Model B: Qwen2.5-Math-1.5B + LoRA → solve
│
├── data_generation/             # Synthetic training data generation
│   ├── generate_math_data.py
│   └── generate_modelB_data.py
│
├── data/                        # Generated training data (gitignored)
│   ├── modelA_train.txt
│   └── modelB_parse_train.txt
│
├── models/                      # Trained LoRA adapters (gitignored)
│   ├── Qwen2.5-1.5B-parse/
│   └── Qwen2.5-Math-1.5B-solver/
│
├── models_cache/                # Base model weights (gitignored)
│
├── scripts/                     # Utility scripts
│   ├── clean_data.py
│   └── retrain_modelA_2more_epochs.py
│
├── core/                        # Legacy architecture (pre-v2, not in active use)
├── tools/                       # Legacy tool implementations
├── inference/                   # Legacy inference pipeline
├── tests/                       # Legacy tests
│
├── docs/                        # Documentation
├── logs/                        # Training/eval logs (gitignored)
├── requirements.txt
└── README.md
```

## Dependencies

- `torch`, `transformers`, `peft` — model loading & inference
- `sympy` — equation verification & auto-correction
- `accelerate` — multi-GPU training
- `datasets` — data loading

## Notes

- **English only**. Chinese support was dropped — Model A's parse training data lacks Chinese age/word problem coverage, and the 1.5B base models are English-optimized.
- **Safety net matters**. Without sympy verification, Model B fails on ~25% of non-arithmetic cases (equation solving errors in a 1.5B model). The verification layer catches and corrects these.
- **Training time**: Model A ~14h, Model B ~25h on a single GPU.
- **Legacy code** in `_legacy_*` directories is pre-v2 architectural scaffold. Not actively used but preserved for reference.
