"""
ModelA inference interface.

Wraps a trained GPT-2 model that converts problem descriptions in <problem>...</problem>
blocks into structured parse output in <parse>...</parse> blocks.
"""

import torch
from core.parsers.parser_interface import extract_parse_block


# Special tokens that should have been added during training
KNOWN_SPECIAL_TOKENS = [
    "<problem>",
    "</problem>",
    "<parse>",
    "</parse>",
    "<result>",
    "</result>",
]


class ModelAInterface:
    """ModelA: Problem text -> structured parse representation."""

    def __init__(self, model, tokenizer, max_length=1024):
        self.model = model
        self.model.eval()

        # Always run inference in fp32 for stability (especially on MPS)
        if self.model.dtype != torch.float32:
            self.model = self.model.to(dtype=torch.float32)

        self.tokenizer = tokenizer
        self.max_length = max_length

        # Ensure tokenizer has eos_token
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = "</s>"
            self.tokenizer.add_special_tokens({"eos_token": "</s>"})
            self.model.resize_token_embeddings(len(self.tokenizer))

        # Verify special tokens are known
        vocab = self.tokenizer.get_vocab()
        self._has_special_tokens = "<problem>" in vocab
        if not self._has_special_tokens:
            print(
                "Warning: ModelA tokenizer missing special tokens "
                "('<problem>', '<parse>', etc). "
                "They will be tokenized as individual characters."
            )

    @torch.no_grad()
    def generate_parse(self, problem_text: str) -> str:
        """Generate a parse block from a problem description.

        Args:
            problem_text: A natural language math problem string.
                May or may not already contain <problem> tags.

        Returns:
            A string containing the <parse> block, or the raw model output
            if no <parse> tag was generated.
        """
        # Build prompt: wrap in <problem> tags if not already
        if problem_text.strip().startswith("<problem>"):
            prompt = problem_text + "\n\n<parse>\n"
        else:
            prompt = f"<problem>\n{problem_text.strip()}\n</problem>\n\n<parse>\n"

        inputs = self.tokenizer(prompt, return_tensors="pt")
        # Move inputs to the same device as the model
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )

        # Decode WITH special tokens to preserve <parse>/</parse> boundaries
        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=False)

        # Extract the <parse>...</parse> block
        if "<parse>" in text:
            try:
                block = extract_parse_block(text)
                return f"<parse>\n{block}\n</parse>"
            except ValueError:
                # Fallback: manual extraction from raw text (still has special tokens)
                rest = text.split("<parse>", 1)[1]
                if "</parse>" in rest:
                    rest = rest.split("</parse>")[0]
                # Remove trailing special tokens
                for tok in ["<|endoftext|>", "</s>"]:
                    if tok in rest:
                        rest = rest.split(tok)[0]
                return f"<parse>\n{rest.strip()}\n</parse>"

        # No <parse> tag at all — return raw output as fallback, without special tokens
        no_special = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
        return no_special.strip()
