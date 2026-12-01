"""Frozen code-LLM embedding view (2026-11-28 experiment): Qwen2.5-Coder-0.5B, mean-pooled hidden states of a few
layers (decoder layers are probed best in the middle, so several depths are kept), length-sorted dynamic batching.
fp32: the Quadro P2000 (Pascal) has very slow fp16. Output float16 [N, len(layers) * hidden]."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from ..config import get_logger, resolve_project_path

log = get_logger("qwen")


class QwenEncoder:
    def __init__(self, model_dir: str | Path, layers: list[int], max_length: int = 512, token_budget: int = 4096,
                 device: str | None = None) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.model_dir = resolve_project_path(model_dir)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        self.model = AutoModel.from_pretrained(self.model_dir, dtype=torch.float32, attn_implementation="sdpa")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()
        self.layers = [int(layer) for layer in layers]
        self.max_length = int(max_length)
        self.token_budget = int(token_budget)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        self.dim = self.model.config.hidden_size * len(self.layers)

    def export_config(self) -> dict:
        return {"model_dir": str(self.model_dir), "layers": self.layers, "max_length": self.max_length,
                "pooling": "mean", "dtype": "float32"}

    def encode(self, texts: list[str], progress_every: int = 0) -> np.ndarray:
        torch = self.torch
        ids = self.tokenizer(texts, add_special_tokens=False, truncation=True, max_length=self.max_length)["input_ids"]
        ids = [seq or [self.pad_id] for seq in ids]
        order = np.argsort([len(seq) for seq in ids], kind="stable")
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        position, done, started = 0, 0, time.perf_counter()
        while position < len(order):
            batch, longest = [], 0
            while position < len(order):
                candidate = max(longest, len(ids[order[position]]))
                if batch and candidate * (len(batch) + 1) > self.token_budget:
                    break
                longest = candidate
                batch.append(order[position])
                position += 1
            width = max(len(ids[i]) for i in batch)
            input_ids = torch.full((len(batch), width), self.pad_id, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for row, index in enumerate(batch):                    # right padding + mask (causal model, mean pooling)
                input_ids[row, : len(ids[index])] = torch.tensor(ids[index])
                mask[row, : len(ids[index])] = 1
            input_ids, mask = input_ids.to(self.device), mask.to(self.device)
            with torch.inference_mode():
                hidden = self.model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True).hidden_states
            weights = mask.unsqueeze(-1).float()
            pooled = [((hidden[layer].float() * weights).sum(1) / weights.sum(1).clamp(min=1.0)) for layer in self.layers]
            out[batch] = torch.cat(pooled, dim=1).cpu().numpy()
            done += len(batch)
            if progress_every and (done // progress_every) != ((done - len(batch)) // progress_every):
                log.info("encoded %d/%d (%.1f fn/s)", done, len(texts), done / max(time.perf_counter() - started, 1e-6))
        return out
