from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("gpt2", use_fast=False)
tokenizer.pad_token = tokenizer.eos_token
tokenizer.save_pretrained("modelA_parse")

print("Tokenizer saved to modelA_parse/")
