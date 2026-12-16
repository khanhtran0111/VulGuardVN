"""R4: CodeBERT on Devign, adapted from CodeXGLUE Code-Code/Defect-detection/code/{run.py,model.py} at ac74a628.

Kept from the reference (README command): microsoft/codebert-base, RobertaForSequenceClassification with one output,
sigmoid + the reference binary log-loss, input ' '.join(func.split()) truncated to 398 tokens + CLS/SEP and padded to
400, 5 epochs, global train batch 32 (DataParallel splits it over the visible GPUs, as the reference does), eval batch
64, learning rate 2e-5, Adam epsilon 1e-8, weight decay 0, max grad norm 1, linear schedule with 10% warmup over
epochs * batches, fp32, validation accuracy after every epoch, best = highest 4-digit-rounded accuracy, earliest on ties,
probability > 0.5 means label 1. dropout_probability and early stopping keep their reference defaults (0, off).

Adaptations (recorded in settings.json "deviations"):
  * Data are read from function.json with the R4/R3.1 ID lists, in the plan's order, instead of prepared JSONL files.
  * torch.optim.AdamW replaces transformers.AdamW (removed in transformers 5); same lr, eps, weight decay, bias
    correction.
  * RandomSampler gets its own torch.Generator seeded with the run seed, so the paired matched/clean arms (same length)
    see the same shuffled positions; the reference uses the global torch RNG.
  * With --grad-accum k > 1 (only if 32 does not fit), micro-batches of 32/k are accumulated and the schedule counts
    optimizer updates. Default 1.
  * Hooks write train_ids.txt, valid.csv (p1..p5), call r4.py choose, then test.csv (p_best, p_last) and the official
    predictions.txt; checkpoints stay outside the output folder.

    python r4_train.py --kit KIT --functions function.json --model MODEL_DIR --run codebert_matched_43 \
        --scores scores --lock plan --config settings.json --source r4_train.py [--tmp /kaggle/tmp]
    python r4_train.py ... --timing-only          # one epoch on the arm; times one validation pass (discarded); no test
"""
import argparse
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

BLOCK, EPOCHS, BATCH, EVAL_BATCH, LR, EPS, WD, CLIP, SEED_REF = 400, 5, 32, 64, 2e-5, 1e-8, 0.0, 1.0, 123456


def set_seed(seed):
    random.seed(seed)
    os.environ["PYHTONHASHSEED"] = str(seed)   # sic, as in the reference
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True


class Rows(Dataset):
    def __init__(self, tokenizer, functions, ids):
        self.ids = list(ids)
        self.x, self.y = [], []
        for i in self.ids:
            code = " ".join(functions[i]["func"].split())
            toks = [tokenizer.cls_token] + tokenizer.tokenize(code)[:BLOCK - 2] + [tokenizer.sep_token]
            src = tokenizer.convert_tokens_to_ids(toks)
            self.x.append(src + [tokenizer.pad_token_id] * (BLOCK - len(src)))
            self.y.append(int(functions[i]["target"]))

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, k):
        return torch.tensor(self.x[k]), torch.tensor(self.y[k])


class Model(torch.nn.Module):
    """model.py of the reference (dropout on the logits, default p = 0)."""

    def __init__(self, encoder, p=0.0):
        super().__init__()
        self.encoder = encoder
        self.dropout = torch.nn.Dropout(p)

    def forward(self, input_ids, labels=None):
        logits = self.dropout(self.encoder(input_ids, attention_mask=input_ids.ne(1))[0])
        prob = torch.sigmoid(logits)
        if labels is None:
            return prob
        labels = labels.float()
        loss = torch.log(prob[:, 0] + 1e-10) * labels + torch.log((1 - prob)[:, 0] + 1e-10) * (1 - labels)
        return -loss.mean(), prob


def probabilities(model, data, device):
    loader = DataLoader(data, sampler=SequentialSampler(data), batch_size=EVAL_BATCH, num_workers=2, pin_memory=True)
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device))[:, 0].float().cpu().numpy())
    model.train()
    return np.concatenate(out).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path, required=True, help="Journal_R4 folder (R4/ and devign/ inside)")
    ap.add_argument("--functions", type=Path, required=True)
    ap.add_argument("--model", required=True, help="local snapshot of microsoft/codebert-base")
    ap.add_argument("--run", required=True)
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--lock", type=Path)
    ap.add_argument("--config", type=Path)
    ap.add_argument("--source", type=Path, nargs="+")
    ap.add_argument("--tmp", type=Path, default=Path("/tmp/r4_ckpt"))
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--timing-only", action="store_true")
    ap.add_argument("--smoke", type=int, default=0, help="CPU check: train on N rows, score N rows, no exports")
    ap.add_argument("--dry-export", action="store_true",
                    help="pipeline check only: 2 batches per epoch and SYNTHETIC probabilities; refuses to run on GPU")
    a = ap.parse_args()
    for k in ("kit", "functions", "scores", "lock", "config", "tmp"):
        if getattr(a, k) is not None:
            setattr(a, k, getattr(a, k).resolve())
    a.source = [p.resolve() for p in a.source] if a.source else a.source

    model_name, arm, seed = a.run.split("_")
    seed = int(seed)
    assert model_name == "codebert" and arm in ("full", "matched", "clean"), a.run
    sys.path.insert(0, str(a.kit / "R4"))
    from export_scores import record_train_ids, save_columns  # advisor's hooks
    plan = json.loads((a.kit / "devign" / "train_test_ids.json").read_bytes())
    functions = json.loads(a.functions.read_bytes())
    train_ids = plan["train"][arm]
    test_ids = plan["test"]
    valid_ids = sorted(set(range(len(functions))) - set(test_ids) - set(plan["train"]["full"]))
    assert len(valid_ids) == len(test_ids) == 2732
    if a.smoke:
        train_ids, valid_ids, test_ids = train_ids[:a.smoke], valid_ids[:a.smoke], test_ids[:a.smoke]

    from transformers import RobertaConfig, RobertaForSequenceClassification, RobertaTokenizer
    from transformers import get_linear_schedule_with_warmup
    import transformers

    n_gpu = torch.cuda.device_count()
    if a.dry_export and n_gpu:
        raise SystemExit("--dry-export is a CPU-only pipeline check")
    rng = np.random.default_rng(0)
    device = torch.device("cuda" if n_gpu else "cpu")
    set_seed(seed)
    config = RobertaConfig.from_pretrained(a.model)
    config.num_labels = 1
    tokenizer = RobertaTokenizer.from_pretrained(a.model)
    model = Model(RobertaForSequenceClassification.from_pretrained(a.model, config=config))

    train = Rows(tokenizer, functions, train_ids)
    out = a.scores / a.run
    if not a.smoke and not a.timing_only:
        record_train_ids(out, train.ids)               # the ordered IDs held by the dataset, before shuffling
    valid = test = None
    if not a.timing_only:
        valid = Rows(tokenizer, functions, valid_ids) if not a.dry_export else Rows(tokenizer, {i: dict(func="x", target=functions[i]["target"]) for i in valid_ids}, valid_ids)

    micro = BATCH // a.grad_accum
    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(train, sampler=RandomSampler(train, generator=gen), batch_size=micro, num_workers=4,
                        pin_memory=True)
    updates_per_epoch = -(-len(loader) // a.grad_accum)
    epochs = 1 if a.timing_only else EPOCHS
    max_steps = EPOCHS * updates_per_epoch          # schedule always spans the 5 planned epochs
    model.to(device)
    no_decay = ["bias", "LayerNorm.weight"]
    groups = [{"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
               "weight_decay": WD},
              {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
               "weight_decay": 0.0}]
    optimizer = torch.optim.AdamW(groups, lr=LR, eps=EPS)
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=max_steps * 0.1,
                                                num_training_steps=max_steps)
    net = torch.nn.DataParallel(model) if n_gpu > 1 else model
    receipt = dict(run=a.run, seed=seed, arm=arm, n_train=len(train), n_gpu=n_gpu,
                   gpu=[torch.cuda.get_device_name(i) for i in range(n_gpu)], micro_batch=micro,
                   grad_accum=a.grad_accum, global_batch=BATCH, batches_per_epoch=len(loader),
                   updates_per_epoch=updates_per_epoch, max_steps=max_steps, warmup_steps=max_steps * 0.1,
                   versions=dict(python=platform.python_version(), torch=torch.__version__,
                                 transformers=transformers.__version__, numpy=np.__version__),
                   epochs=[])
    a.tmp.mkdir(parents=True, exist_ok=True)
    best_acc, best_epoch, vprobs = -1.0, None, {}
    net.zero_grad()
    t_start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        if n_gpu:
            torch.cuda.synchronize()
        losses = []
        for step, (x, y) in enumerate(loader):
            if a.dry_export and step == 2:
                break
            loss, _ = net(x.to(device), y.to(device))
            if n_gpu > 1:
                loss = loss.mean()
            if a.grad_accum > 1:
                loss = loss / a.grad_accum
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            losses.append(loss.item())
            if (step + 1) % a.grad_accum == 0 or step + 1 == len(loader):
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()
        if n_gpu:
            torch.cuda.synchronize()
        rec = dict(epoch=epoch, train_seconds=time.time() - t0, mean_loss=float(np.mean(losses)),
                   max_memory_gb=[torch.cuda.max_memory_allocated(i) / 2**30 for i in range(n_gpu)])
        if not a.timing_only:
            t1 = time.time()
            p = rng.uniform(0.01, 0.99, len(valid)) if a.dry_export else probabilities(net, valid, device)
            acc = round(float(np.mean((p > 0.5) == np.array(valid.y))), 4)
            vprobs[f"p{epoch}"] = p
            rec.update(valid_seconds=time.time() - t1, valid_acc=acc)
            if acc > best_acc:                       # reference rule: strict improvement keeps the earliest epoch
                best_acc, best_epoch = acc, epoch
                torch.save(model.state_dict(), a.tmp / f"{a.run}_best.bin")
        receipt["epochs"].append(rec)
        print(json.dumps(rec), flush=True)
    receipt["total_train_loop_seconds"] = time.time() - t_start
    if a.timing_only:                                # time validation scoring only; nothing is kept or scored
        timing_valid = Rows(tokenizer, functions, valid_ids)
        t1 = time.time()
        probabilities(net, timing_valid, device)
        receipt["valid_scoring_seconds_2732"] = time.time() - t1
    if a.timing_only or a.smoke:
        out.mkdir(parents=True, exist_ok=True)
        (out / ("timing.json" if a.timing_only else "smoke.json")).write_text(json.dumps(receipt, indent=1))
        print("DONE", a.run, "timing-only" if a.timing_only else "smoke", flush=True)
        return

    save_columns(out, valid.ids, **vprobs)
    cmd = [sys.executable, "-B", str(a.kit / "R4" / "r4.py"), "choose", "--functions", str(a.functions),
           "--config", str(a.config), "--source", *map(str, a.source), "--lock", str(a.lock),
           "--scores", str(a.scores), "--run", a.run]
    subprocess.run(cmd, check=True, cwd=a.kit / "R4")
    sel = json.loads((out / "selection.json").read_bytes())
    assert sel["best_epoch"] == best_epoch, (sel["best_epoch"], best_epoch)

    test = (Rows(tokenizer, functions, test_ids) if not a.dry_export
            else Rows(tokenizer, {i: dict(func="x", target=functions[i]["target"]) for i in test_ids}, test_ids))
    t2 = time.time()
    score = (lambda m, d, dev: rng.uniform(0.01, 0.99, len(d))) if a.dry_export else probabilities
    p_last = score(net, test, device)                # the model is still at epoch 5
    if best_epoch == EPOCHS:
        p_best = p_last
    else:
        model.load_state_dict(torch.load(a.tmp / f"{a.run}_best.bin", map_location=device))
        p_best = score(net, test, device)
    save_columns(out, test.ids, p_best=p_best, p_last=p_last)
    with (out / "predictions.txt").open("x") as fh:  # official evaluator format, selected checkpoint
        fh.writelines(f"{i}\t{int(v > 0.5)}\n" for i, v in zip(test.ids, p_best))
    receipt.update(best_epoch=best_epoch, test_seconds=time.time() - t2, total_seconds=time.time() - t_start)
    (out / "receipt.json").write_text(json.dumps(receipt, indent=1))
    (a.tmp / f"{a.run}_best.bin").unlink(missing_ok=True)
    print("DONE", a.run, "best epoch", best_epoch, flush=True)


if __name__ == "__main__":
    main()
