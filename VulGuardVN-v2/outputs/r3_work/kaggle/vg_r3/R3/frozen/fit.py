"""Fit the matched train arms and score one fixed test cohort using source text alone.

Example (paths relative to your current directory):
  python fit.py --functions function.json --design design.json --model tfidf --out scores.csv
  python fit.py --functions function.json --design design.json --model unixcoder --checkpoint /models/unixcoder-base-nine --out b7.csv

Use --prepare-only before opening model outcomes. It records the exact run request,
including the design, model source and software hashes. A repeated command resumes
completed arms. Use a different output path for a different run.
"""
import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import platform
import shutil
import tempfile
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path


ARMS = ("exposed", "control")
REPO = "microsoft/unixcoder-base-nine"
REVISION = "5f0dc256eb0904af496d427451da5d7f90261676"
WEIGHTS_SHA256 = "e28385bb916434983692dfdd57f5c78c64f92d4a26614965d1e9d150b4a37145"
GIT_BLOBS = {"config.json": "e65703ddf947d05150f3ba637d8592d669caceaf",
             "merges.txt": "3f858fa9616e055207ec6c7dd516603eb4bc1b0c",
             "special_tokens_map.json": "e97d1993365bb21c88f390e8703e4c1af564821f",
             "tokenizer_config.json": "5fa4f3ad23f71b576620081b14a2b0514578f29c",
             "vocab.json": "fd9a856533a99599d7b406d521df5667d58e40f6"}
TFIDF = dict(max_features=50000, lowercase=False, ngram_range=[1, 2], sublinear_tf=True,
             token_pattern=r"[A-Za-z_]\w*|\d+|[^\w\s]", solver="liblinear", C=1.0, max_iter=1000)
UNIX = dict(epochs=2, max_len=512, batch_size=8, grad_accum=4, lr=2e-5,
            weight_decay=0.01, pos_weight_cap=20, dropout=0.1, pooling="masked_mean",
            schedule="constant", precision="fp32", grad_checkpointing=True, grad_clip=1.0,
            shuffle="paired slot permutation", validation_selection=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_bytes(value):
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")


def publish(path, data, keep_first=False):
    """Immutable, atomic publication. Concurrent writers may only publish identical bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not keep_first and path.read_bytes() != data:
            raise ValueError(f"Existing artifact differs: {path}. Choose a separate output for a different run.")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
        stream.write(data)
    try:
        try:
            os.link(temp, path)
        except FileExistsError:
            if not keep_first and path.read_bytes() != data:
                raise ValueError(f"Concurrent artifact differs: {path}")
    finally:
        temp.unlink(missing_ok=True)


def read_inputs(raw_path, design_path):
    design_bytes = design_path.read_bytes()
    design = json.loads(design_bytes)
    raw = raw_path.read_bytes()
    raw_hash = digest(raw)
    if design.get("schema") != 1 or design.get("raw_sha256") != raw_hash:
        raise ValueError("Unsupported design or source function.json does not match the design hash.")
    records = json.loads(raw)
    for key in ("train_exposed", "train_control", "test", "validation"):
        ids = design[key]
        if not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < len(records) for i in ids):
            raise ValueError(f"{key} must contain raw integer offsets in range.")
        if len(set(ids)) != len(ids) or (not ids and key != "validation"):
            raise ValueError(f"Duplicate IDs or empty cohort in {key}.")
    test = set(design["test"])
    valid = set(design["validation"])
    if valid & test:
        raise ValueError("Validation/test IDs overlap.")
    labels = []
    for arm in ARMS:
        train = design[f"train_{arm}"]
        if set(train) & (valid | test):
            raise ValueError(f"Train/held-out IDs overlap in {arm}.")
        counts = Counter(records[i]["target"] for i in train)
        if set(counts) != {0, 1}:
            raise ValueError("Each train arm needs both binary classes.")
        labels.append(counts)
    if labels[0] != labels[1] or set(design["train_exposed"]) == set(design["train_control"]):
        raise ValueError("The two arms need distinct, equally sized training sets with matched class counts.")
    # Sorting each arm separately would change the random minibatch slots of shared rows.
    exposed, control = (set(design[f"train_{arm}"]) for arm in ARMS)
    pairs = design["matched_train_ids"]
    if not all(isinstance(pair, list) and len(pair) == 2 and all(type(i) is int for i in pair) for pair in pairs):
        raise ValueError("Invalid donor/control correspondence.")
    donors = [pair[0] for pair in pairs]
    replacements = [pair[1] for pair in pairs]
    if (set(donors) != exposed - control or set(replacements) != control - exposed
            or len(pairs) != len(set(donors)) or len(pairs) != len(set(replacements))):
        raise ValueError("Matched pairs must cover precisely the differing training rows, once each.")
    if any((records[a]["project"], records[a]["target"]) != (records[b]["project"], records[b]["target"]) for a, b in pairs):
        raise ValueError("A donor/control pair has different project or training label.")
    shared = sorted(exposed & control)
    design["train_exposed"] = shared + donors
    design["train_control"] = shared + replacements
    return records, design, digest(design_bytes)


def snapshot_source(path, stage):
    required = {*GIT_BLOBS, "pytorch_model.bin"}
    if path is None:
        from huggingface_hub import snapshot_download
        path = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=sorted(required)))
    if not path.is_dir():
        raise ValueError(f"Missing UniXcoder snapshot directory: {path}")
    files = {p.name: p for p in path.iterdir()
             if p.is_file() and p.suffix.lower() in {".json", ".bin", ".safetensors", ".txt", ".model", ".tiktoken"}}
    if required - set(files):
        raise ValueError(f"Missing pinned weight/tokenizer/config files: {required-set(files)}")
    for name, expected in GIT_BLOBS.items():
        blob = files[name].read_bytes().replace(b"\r\n", b"\n")
        git_digest = hashlib.sha1(f"blob {len(blob)}\0".encode() + blob).hexdigest()
        if git_digest != expected:
            raise ValueError(f"Incorrect pinned model/tokenizer file: {name}")
    if file_sha(files["pytorch_model.bin"]) != WEIGHTS_SHA256:
        raise ValueError("Checkpoint weights differ from the pinned pretrained UniXcoder release.")
    # A Kaggle input may also contain another tokenizer or checkpoint. Expose only
    # the six verified files to Transformers, without modifying that input.
    if set(files) - required:
        for name in sorted(required):
            src, dst = files[name].resolve(), stage / name
            try:
                os.link(src, dst)
            except OSError:
                try:
                    dst.symlink_to(src)
                except OSError:
                    shutil.copyfile(src, dst)
        path = stage
    return path, {"repo": REPO, "revision": REVISION, "weights_sha256": WEIGHTS_SHA256,
                  "metadata_sha256": {name: file_sha(files[name]) for name in GIT_BLOBS}}


def fit_tfidf(records, train, test, seed):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression

    config = TFIDF.copy()
    classifier = LogisticRegression(random_state=seed, **{k: config.pop(k) for k in ("solver", "C", "max_iter")})
    config["ngram_range"] = tuple(config["ngram_range"])
    vectorizer = TfidfVectorizer(**config)
    vectors = vectorizer.fit_transform(records[i]["func"] for i in train)
    classifier.fit(vectors, [records[i]["target"] for i in train])
    return classifier.decision_function(vectorizer.transform(records[i]["func"] for i in test)).tolist()


def fit_unixcoder(records, train, test, seed, checkpoint, device):
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False, attn_implementation="eager")
    encoder.gradient_checkpointing_enable()
    class Detector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = encoder
            self.head = torch.nn.Sequential(torch.nn.Dropout(UNIX["dropout"]), torch.nn.Linear(encoder.config.hidden_size, 1))

        def forward(self, batch):
            hidden = self.encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)
            return self.head(pooled).squeeze(-1)

    def inputs(ids):
        batch = tokenizer([records[i]["func"] for i in ids], truncation=True,
                          padding=True, max_length=UNIX["max_len"], return_tensors="pt")
        return {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}

    model = Detector().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=UNIX["lr"], weight_decay=UNIX["weight_decay"])
    positives = sum(records[i]["target"] for i in train)
    weight = min((len(train) - positives) / positives, UNIX["pos_weight_cap"])
    criterion = torch.nn.BCEWithLogitsLoss(reduction="sum", pos_weight=torch.tensor(weight, device=device))
    rng = np.random.default_rng(seed)
    micro = UNIX["batch_size"]
    effective = micro * UNIX["grad_accum"]
    for epoch in range(UNIX["epochs"]):
        model.train()
        shuffled = np.asarray(train)[rng.permutation(len(train))]
        for start in range(0, len(train), effective):
            block = shuffled[start:start + effective]
            optimizer.zero_grad(set_to_none=True)
            for offset in range(0, len(block), micro):
                ids = block[offset:offset + micro]
                target = torch.tensor([records[i]["target"] for i in ids], dtype=torch.float32, device=device)
                (criterion(model(inputs(ids)), target) / len(block)).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), UNIX["grad_clip"])
            optimizer.step()
        print(f"Finished epoch {epoch + 1}/{UNIX['epochs']}", flush=True)
    model.eval()
    scores = []
    with torch.inference_mode():
        for start in range(0, len(test), micro):
            scores.extend(model(inputs(test[start:start + micro])).cpu().tolist())
    return scores


def run(args):
    with tempfile.TemporaryDirectory(prefix="vg-pinned-model-") as stage:
        execute(args, Path(stage))


def execute(args, stage):
    records, design, design_hash = read_inputs(args.functions, args.design)
    software = {"python": platform.python_version(), "numpy": version("numpy")}
    if args.model == "unixcoder":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        device = args.device or "cuda"
        if device == "cuda" and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use a GPU runtime or pass --device cpu explicitly.")
        for name in ("torch", "transformers", "tokenizers"):
            software[name] = version(name)
        software.update(device=device, torch_cuda=torch.version.cuda,
                        hardware=torch.cuda.get_device_name(0) if device == "cuda" else platform.machine())
        checkpoint, source = snapshot_source(args.checkpoint, stage)
        config = UNIX
    else:
        if args.checkpoint or args.device:
            raise ValueError("--checkpoint and --device apply only to UniXcoder.")
        for name in ("scipy", "scikit-learn"):
            software[name] = version(name)
        source, config = {"implementation": "sklearn"}, TFIDF
    request = dict(schema=1, design_sha256=design_hash, raw_sha256=design["raw_sha256"],
                   fit_sha256=file_sha(Path(__file__)), model=args.model, seed=args.seed,
                   config=config, model_source=source, versions=software)
    parts = Path(str(args.out) + ".parts")
    frozen = json_bytes(request)
    publish(parts / "request.json", frozen)
    if args.prepare_only:
        print(f"Prepared {parts / 'request.json'}")
        return
    request_hash = digest(frozen)
    by_arm = {}
    duration = {}
    for arm in ARMS:
        path = parts / f"{arm}.json"
        timer_path = parts / f"{arm}.time.json"
        if path.exists():
            bundle = json.loads(path.read_bytes())
            if bundle["request_sha256"] != request_hash or bundle["arm"] != arm or bundle["logits_sha256"] != digest(json_bytes(bundle["logits"])):
                raise ValueError(f"Cached arm identity or integrity check failed: {path}")
            scores = bundle["logits"]
        else:
            train = design[f"train_{arm}"]
            print(f"Fitting {args.model} / {arm} on {len(train)} rows", flush=True)
            start = time.perf_counter()
            if args.model == "tfidf":
                scores = fit_tfidf(records, train, design["test"], args.seed)
            else:
                scores = fit_unixcoder(records, train, design["test"], args.seed, checkpoint, device)
                gc.collect()
                if device == "cuda":
                    torch.cuda.empty_cache()
            elapsed = time.perf_counter() - start
            bundle = dict(arm=arm, request_sha256=request_hash, logits=scores, logits_sha256=digest(json_bytes(scores)))
            # Timing varies on a re-fit. Preserve the first completed time associated with these logits.
            timer = dict(arm=arm, request_sha256=request_hash, logits_sha256=bundle["logits_sha256"], wall_seconds=elapsed)
            publish(timer_path, json_bytes(timer), keep_first=True)
            publish(path, json_bytes(bundle))
        if len(scores) != len(design["test"]) or not all(math.isfinite(v) for v in scores):
            raise ValueError(f"Invalid logits for arm {arm}.")
        by_arm[arm] = scores
        timer = json.loads(timer_path.read_bytes())
        if (timer["request_sha256"] != request_hash or timer["arm"] != arm or timer["logits_sha256"] != bundle["logits_sha256"]
                or not math.isfinite(timer["wall_seconds"]) or timer["wall_seconds"] < 0):
            raise ValueError(f"Cached timing receipt mismatches the completed arm: {timer_path}")
        duration[arm] = timer["wall_seconds"]
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(["id", "score_exposed", "score_control"])
    writer.writerows(zip(design["test"], by_arm["exposed"], by_arm["control"], strict=True))
    data = buffer.getvalue().encode("utf-8")
    publish(args.out, data)
    publish(Path(str(args.out) + ".meta.json"), json_bytes(dict(**request, scores_sha256=digest(data))))
    timing = dict(schema=1, model=args.model, seed=args.seed, request_sha256=request_hash, scores_sha256=digest(data),
                  wall_seconds=duration, scope="Elapsed fitting and predicting per arm, including model initialization. Excludes download/checks. Not billed GPU hours.")
    publish(Path(str(args.out) + ".timing.json"), json_bytes(timing))
    print(f"Wrote {args.out}, {args.out}.meta.json and {args.out}.timing.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--functions", required=True, type=Path, help="Raw Devign function.json used by design.py")
    parser.add_argument("--design", required=True, type=Path, help="Locked fixed-test design JSON")
    parser.add_argument("--model", required=True, choices=["tfidf", "unixcoder"])
    parser.add_argument("--seed", type=int, default=42, help="Identical seed for both arms (default 42)")
    parser.add_argument("--out", type=Path, required=True, help="One paired logit CSV; reuse this path to resume each completed arm")
    parser.add_argument("--checkpoint", type=Path, help="Local pinned pretrained snapshot, or omit for an online download of the locked revision")
    parser.add_argument("--device", choices=["cuda", "cpu"], help="UniXcoder only, defaults to CUDA")
    parser.add_argument("--prepare-only", action="store_true", help="Write the immutable run specification, without fitting or scoring")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in [0, 2**32)")
    run(args)


if __name__ == "__main__":
    main()
