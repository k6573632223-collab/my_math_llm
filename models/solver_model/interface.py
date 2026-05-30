import torch


class ModelBInterface:
    """ModelB: Parse representation -> natural language solution."""

    def __init__(self, model, tokenizer, max_length=1024):
        self.model = model
        self.model.eval()

        # Cast to fp32 for inference stability (especially on MPS)
        if self.model.dtype != torch.float32:
            self.model = self.model.to(dtype=torch.float32)

        self.tokenizer = tokenizer
        self.max_length = max_length

        # Ensure tokenizer has eos_token
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = "</s>"
            self.tokenizer.add_special_tokens({"eos_token": "</s>"})
            self.model.resize_token_embeddings(len(self.tokenizer))

    @torch.no_grad()
    def generate_solution(self, parse_text: str) -> str:
        """Generate a solution from a parse representation.

        Input format expected:
            <parse>
            type: ...
            ...
            </parse>
        """
        prompt = f"{parse_text}\n\n<solution>\n"
        inputs = self.tokenizer(prompt, return_tensors="pt")

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        )

        text = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)

        # Extract <solution>...</solution> section
        if "<solution>" in text:
            text = text.split("<solution>", 1)[1]
            if "</solution>" in text:
                text = text.split("</solution>")[0]
            text = "<solution>\n" + text.strip() + "\n</solution>"

        return text.strip()
