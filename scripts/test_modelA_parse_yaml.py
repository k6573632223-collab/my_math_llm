import torch
from transformers import AutoTokenizer, GPT2LMHeadModel

# Update to your latest checkpoint (e.g. checkpoint-1000 or checkpoint-2000)
model_path = "modelA_parse_yaml/checkpoint-1000"

print("Loading tokenizer & model...")
tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=False)
model = GPT2LMHeadModel.from_pretrained(model_path)
model.eval()

# Test with a simple geometry problem
prompt = """<problem>
A rectangle has a length of 8 and a width of 3. What is its area?
</problem>

<parse>
"""

inputs = tokenizer(prompt, return_tensors="pt")

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=200,
        do_sample=False,                 # Parser must be deterministic
        eos_token_id=tokenizer.eos_token_id,
    )

print("Generated YAML parse:")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
