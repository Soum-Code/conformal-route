"""Prompt format and option-letter logits from a Hugging Face causal language model."""

import hashlib
import math

from .data import LETTERS

PROMPT = (
    "Answer the multiple-choice question. Reply with only the letter of the correct option.\n\n"
    "{question}\n\n{options}\n\nAnswer:"
)
PROMPT_ID = hashlib.sha256(PROMPT.encode()).hexdigest()[:12]


def build_prompt(question, options):
    return PROMPT.format(question=question, options="\n".join(f"{k}. {v}" for k, v in zip(LETTERS, options)))


class HFScorer:
    def __init__(self, model_name, revision=None, dtype=None, device="cpu"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision)
        self.tokenizer.padding_side = "right"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, revision=revision, dtype=dtype and getattr(torch, dtype), device_map={"": device}
        ).eval()
        if dtype:  # 4-bit checkpoints carry their own compute type, and a T4 has no hardware bfloat16
            for m in self.model.modules():
                if hasattr(m, "compute_dtype"):
                    m.compute_dtype = getattr(torch, dtype)
        self.name, self.device = model_name, device
        self.revision = revision
        self.precision = "4bit" if getattr(self.model, "is_loaded_in_4bit", False) else str(self.model.dtype).split(".")[-1]
        ids = [self.tokenizer.encode(c, add_special_tokens=False) for c in LETTERS]
        if any(len(i) != 1 for i in ids):
            raise ValueError("every option letter must be a single token")
        self.letter_ids = [i[0] for i in ids]

    def score(self, items):
        """Return one (option logits, probability mass on the option letters) pair per item."""
        torch = self.torch
        texts = [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": build_prompt(i["question"], i["options"])}], tokenize=False, add_generation_prompt=True
            )
            for i in items
        ]
        batch = self.tokenizer(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(self.device)
        with torch.inference_mode():
            hidden = self.model.model(**batch).last_hidden_state
            last = batch["attention_mask"].sum(1) - 1
            logits = self.model.lm_head(hidden[torch.arange(len(items), device=hidden.device), last]).float()
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"{self.name} produced non-finite logits")
            log_probs = logits.log_softmax(-1)[:, self.letter_ids].cpu().tolist()
        out = []
        for item, row in zip(items, log_probs):
            row = row[: len(item["options"])]
            out.append((row, sum(math.exp(v) for v in row)))
        return out
