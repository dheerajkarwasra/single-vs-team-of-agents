"""Qwen generation with token counts on the Colab GPU."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import MAX_NEW_TOKENS, MODEL_NAME, TEMPERATURE


class LLM:
    def __init__(self, name=MODEL_NAME, *, max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE):
        if not torch.cuda.is_available():
            raise RuntimeError("Select a GPU runtime in Google Colab before running the study.")
        self.name = name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16).to("cuda")

    def generate(self, prompt):
        """Accept a new prompt or an explicit conversation. No hidden chat state."""
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        inputs = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.model.device)
        output = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
        )
        prompt_tokens = int(inputs["input_ids"].shape[1])
        new_tokens = output[0][prompt_tokens:]
        return {
            "model": self.name,
            "messages": messages,
            "text": self.tokenizer.decode(new_tokens, skip_special_tokens=True),
            "input_tokens": prompt_tokens,
            "output_tokens": int(len(new_tokens)),
            "tokens": prompt_tokens + int(len(new_tokens)),
        }
