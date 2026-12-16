"""Repeat the locked fit. Test-only edits share a single fitted state.

The runner checks the dataset, ordered slots, test IDs and pinned snapshot
before calling this module. The state directory belongs to exactly one fit.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile

from frozen import fit


def _identity(records, train, test, seed):
    """Bind the stored state to the ordered training inputs and original split."""
    h = hashlib.sha256()
    for i in train:
        record = records[i]
        h.update(fit.json_bytes([str(i), int(record["target"]), fit.digest(record["func"].encode())]))
    return dict(schema=1, seed=seed, train_sha256=h.hexdigest(),
                test_ids_sha256=fit.digest(fit.json_bytes(list(map(str, test)))),
                pretrained_sha256=fit.WEIGHTS_SHA256, config=fit.UNIX,
                engine_sha256=fit.file_sha(Path(__file__)), fit_sha256=fit.file_sha(Path(fit.__file__)))


def _save(model, folder, identity):
    import torch

    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix=".stage-") as temp:
        stage = Path(temp) / "state"
        stage.mkdir()
        path = stage / "checkpoint.pt"
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, path)
        meta = dict(identity=identity, sha256=fit.file_sha(path), num_bytes=path.stat().st_size)
        (stage / "checkpoint.json").write_bytes(fit.json_bytes(meta))
        if folder.exists():
            raise FileExistsError(f"Checkpoint appeared during training: {folder}")
        stage.rename(folder)
    print(f"Saved fitted state: {folder}", flush=True)


def _load(model, folder, identity):
    import torch

    path = folder / "checkpoint.pt"
    meta = json.loads((folder / "checkpoint.json").read_bytes())
    if (meta["identity"] != identity or meta["num_bytes"] != path.stat().st_size
            or meta["sha256"] != fit.file_sha(path)):
        raise ValueError(f"Checkpoint or training identity mismatch: {folder}")
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    print(f"Reused verified fitted state: {folder}", flush=True)


def _train(model, tokenizer, records, train, seed, device):
    # Follow frozen.fit.fit_unixcoder without a second random initialization,
    # altered slot order, new schedule, validation step, or mixed precision.
    import numpy as np
    import torch

    cfg = fit.UNIX
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    positives = sum(records[i]["target"] for i in train)
    weight = min((len(train) - positives) / positives, cfg["pos_weight_cap"])
    criterion = torch.nn.BCEWithLogitsLoss(reduction="sum", pos_weight=torch.tensor(weight, device=device))
    rng = np.random.default_rng(seed)
    micro = cfg["batch_size"]
    effective = micro * cfg["grad_accum"]
    for epoch in range(cfg["epochs"]):
        model.train()
        shuffled = np.asarray(train)[rng.permutation(len(train))]
        for start in range(0, len(train), effective):
            block = shuffled[start:start + effective]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(block), micro):
                ids = block[offset:offset + micro]
                target = torch.tensor([records[i]["target"] for i in ids], dtype=torch.float32, device=device)
                batch = tokenizer([records[i]["func"] for i in ids], truncation=True, padding=True,
                                  max_length=cfg["max_len"], return_tensors="pt")
                inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
                (criterion(model(inputs), target) / len(block)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
        print(f"Finished epoch {epoch + 1}/{cfg['epochs']}", flush=True)


def _token_batch(tokenizer, texts):
    cap = fit.UNIX["max_len"]
    batch = tokenizer(texts, truncation=True, padding=True, max_length=cap, return_tensors="pt")
    batch = {k: batch[k] for k in ("input_ids", "attention_mask")}
    lengths = batch["attention_mask"].sum(1).tolist()
    visible = [row[:n] for row, n in zip(batch["input_ids"].tolist(), lengths, strict=True)]
    # Count special tokens, too. A length of exactly 512 need not be truncated.
    capped = [i for i, n in enumerate(lengths) if n == cap]
    if capped:
        uncut = tokenizer([texts[i] for i in capped], truncation=False, padding=False,
                          verbose=False)["input_ids"]
        for i, row in zip(capped, uncut, strict=True):
            lengths[i] = len(row)
            if lengths[i] < cap:
                raise ValueError("Inconsistent pre-truncation length")
    return batch, visible, lengths


def _score(model, tokenizer, records, test, device, variants):
    import torch

    micro = fit.UNIX["batch_size"]
    scores = {k: [] for k in ("raw", *variants)}
    tokens = {k: [] for k in scores} if variants else {}
    if tokenizer.padding_side != "right" or tokenizer.pad_token_id is None:
        raise ValueError("Expected pinned tokenizer with right padding")
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(test), micro):
            ids = test[start:start + micro]
            raw = [records[i]["func"] for i in ids]
            texts = {"raw": raw}
            texts.update({k: [fn(s) for s in raw] for k, fn in variants.items()})
            batches = {k: _token_batch(tokenizer, texts[k]) for k in texts}
            # Same width for every intervention on this batch. Variable padding
            # can otherwise change GPU arithmetic even for unchanged token IDs.
            width = max(b[0]["input_ids"].shape[1] for b in batches.values())
            for k, (batch, visible, lengths) in batches.items():
                pad = width - batch["input_ids"].shape[1]
                if pad:
                    for col, fill in (("input_ids", tokenizer.pad_token_id), ("attention_mask", 0)):
                        batch[col] = torch.nn.functional.pad(batch[col], (0, pad), value=fill)
                values = model({key: t.to(device) for key, t in batch.items()}).cpu().tolist()
                if len(values) != len(ids) or not all(math.isfinite(v) for v in values):
                    raise ValueError(f"Non-finite or incomplete scores in {k}")
                scores[k].extend(values)
                if variants:
                    for i, n in enumerate(lengths):
                        changed = visible[i] != batches["raw"][1][i]
                        text_changed = texts[k][i] != raw[i]
                        if changed and not text_changed:
                            raise ValueError(f"Tokenizer inconsistency for {k}, ID {ids[i]}")
                        if not changed and values[i] != scores["raw"][start+i]:
                            raise ValueError(f"Identical visible tokens gave different logits for {k}, ID {ids[i]}")
                        tokens[k].append(dict(length=n, changed=changed, text_changed=text_changed,
                                              cut=n > fit.UNIX["max_len"]))
    return scores, tokens


def run(records, train, test, seed, checkpoint, device, state_dir, variants):
    """Seed replication on fixed slots. Only raw-control jobs need state_dir."""
    if type(seed) is not int or seed not in (43, 44):
        raise ValueError("Only training seeds 43 and 44 are in this follow-up.")
    if "raw" in variants or not all(callable(fn) for fn in variants.values()):
        raise ValueError("Raw inputs are implicit. Supply named test-only transforms.")
    if not len(train) or not len(test) or set(train) & set(test):
        raise ValueError("Invalid training or held-out cohort")
    if len(train) != len(set(train)) or len(test) != len(set(test)):
        raise ValueError("Repeated ID in fit or test")
    if {records[i]["target"] for i in train} != {0, 1}:
        raise ValueError("Both classes must be present in training")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not variants and state_dir is None:
        scores = fit.fit_unixcoder(records, train, test, seed, checkpoint, device)
        if len(scores) != len(test) or not all(math.isfinite(v) for v in scores):
            raise ValueError("Non-finite or incomplete scores")
        return {"raw": scores}, {}

    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False,
                                        attn_implementation="eager")
    encoder.gradient_checkpointing_enable()

    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.head = torch.nn.Sequential(torch.nn.Dropout(fit.UNIX["dropout"]),
                                            torch.nn.Linear(encoder.config.hidden_size, 1))

        def forward(self, batch):
            hidden = self.encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.head(pooled).squeeze(-1)

    model = Detector().to(device)
    folder = None if state_dir is None else Path(state_dir)
    identity = _identity(records, train, test, seed) if folder is not None else None
    if folder is not None and folder.exists():
        _load(model, folder, identity)
    else:
        _train(model, tokenizer, records, train, seed, device)
        if folder is not None:
            _save(model, folder, identity)
    return _score(model, tokenizer, records, test, device, variants)
