# Running R3 on Kaggle or from the command line

## 1. Inputs

Make a private copy of the `CHAY_R3.ipynb` notebook. The files in the R3 folder must stay intact. They can be placed in a private Kaggle Dataset and attached to the notebook. Keep `frozen/seed42.r2` as it is. It is an archive of the N1–N4 scores and reports, extracted from the student's ZIP with unneeded files removed. It holds no weights. Do not unpack nested files.

| Variable in the first cell | How to fill it in |
|---|---|
| `KIT` | The folder **containing** `r3.py`. Leave empty if the notebook can find a single copy by itself. |
| `WORK` | A writable location. On Kaggle leave it empty to use `/kaggle/working/R3_work`. |
| `DEVIGN` | Absolute path to the pilot's `function.json`. SHA-256 starts with `0a3b2d56`. Do not re-save the JSON. |
| `BIGVUL` | `bigvul/source/records.csv` as in N3–N4. SHA-256 starts with `aa5f4fd7`. |
| `BV_DESIGN` | `bigvul/bv_plan/design.json` of the one-donor arm, SHA-256 `75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6`. |
| `MODEL` | The folder of the pretrained snapshot used in R2. Needed for `gpu_check` and `run`. If set during `prepare`, the code checks the weights before the GPU is switched on. |
| `LOCK` | Path to the **file** `devign.lock.json` or `bigvul.lock.json` saved externally. Used only in `run` and `summarize`. |
| `RUN_ROOTS` | List of result folders, used only in `summarize`. Each root contains `devign` or `bigvul` subfolders. Leave empty when summarizing in the same session as the training runs. |

Example paths for the Big-Vul set. Replace the placeholder folder names with the real ones in your session.

```python
KIT = "/kaggle/input/kit-r3/R3"
BIGVUL = "/kaggle/input/bv-r2/bigvul/source/records.csv"
BV_DESIGN = "/kaggle/input/bv-r2/bigvul/bv_plan/design.json"
MODEL = "/kaggle/input/unixcoder-r2/snapshot"
LOCK = "/kaggle/input/locks-r3/bigvul.lock.json"
```

Do not rebuild the Big-Vul design from a different copy of the data. If a hash does not match, find the original file. CRLF/LF conversion, an added BOM or re-indented JSON can all change the hash. To keep the bytes, move files inside a ZIP and unpack them unchanged.

### Environment

The CPU phases need Python 3.11 or later and NumPy. The GPU phases also need PyTorch with CUDA, plus Transformers and Tokenizers compatible with the old snapshot. Reuse the R2 Kaggle environment where possible. The N1 record shows Python 3.13.16, NumPy 2.1.3, torch 2.11.0+cu130, Transformers 5.20.2 and Tokenizers 0.23.3. The code does not install packages or download models. Do not downgrade or upgrade between runs of the same study. If the environment has changed, record the change and interpret the two new seeds separately.

The snapshot is `microsoft/unixcoder-base-nine` at revision `5f0dc256eb0904af496d427451da5d7f90261676`, with `pytorch_model.bin`, `config.json`, `vocab.json`, `merges.txt`, `special_tokens_map.json` and `tokenizer_config.json`. The weights are checked against SHA-256 `e28385bb916434983692dfdd57f5c78c64f92d4a26614965d1e9d150b4a37145`, and the other five files against the Git hashes used in R2. Choose the folder that directly contains all six files.

## 2. CPU before GPU

Read `protocol.json`. All seed 42 results are already known. This analysis checks stability on the same IDs; it does not open an independent test set.

1. Choose `PHASE="prepare"`, `DATASET="devign"` and fill in `DEVIGN`. Run the whole notebook. Check that 181/181 changed functions are positive. The code re-checks the hashes of all cx and cx_dao data against N2.
2. Still with `prepare`, switch to `DATASET="bigvul"` and fill in `BIGVUL` and `BV_DESIGN`. Check 20,271 IDs, 864 positives, 330 clusters, 246 matched donors and 775 positives per training arm. The program counts how many functions the conservative filter actually edits. The `check_ids` sample is drawn by ID hash, not by score.
3. Use `check_ids` to compare a few samples against the original data. Look at unchanged functions too, and at the reasons the filter skipped some. The new share of affected functions may be lower than the old probe suggested. Do not loosen the filter based on test results. If an implementation bug is found before the GPU runs, fix it and save a new version with the reason.
4. Save the two locks as generated, together with the R3 code, in a timestamped private Dataset version. Check the SHA-256 of the re-attached files. Do not back-date anything. The local creation time and the hash only support integrity checks; the evidence for when the locks were filed is the Kaggle version history.
5. Optionally choose `cpu_r2` with Big-Vul to add the direct difference D(donor) − D(no donor), and the seed 42 raw–cx intervals on the full set. Only the original design is needed, since the scores are included. This computation does not use the seed 43 or 44 results.

To inspect the changes without printing function bodies, run the following in the same notebook right after the Big-Vul `prepare`. The original code always stays on the machine that runs it.

```python
import sys, json
sys.path.insert(0, str(root))
import study, layout
from pathlib import Path
plan = json.loads((work/"locks"/"bigvul.lock.json").read_bytes())["plan"]
data, _, _ = study.load("bigvul", Path(BIGVUL), Path(BV_DESIGN))
for variant, ids in plan["layout"]["check_ids"].items():
    for uid in ids[:3]:
        print(variant, uid, layout.audit(data[uid]["func"]))
del data
```

To trace the origin of a cue, compare the pre-change column of the released file with `records.csv` using the ID mapping from the R2 preparation. Record the version, the line-ending style and the number of spaces/tabs removed at the start of the function or at line ends. If a saved copy of the original code is available for comparison, state which part appears at each stage. Without such a comparison, limit conclusions to the data version that was checked.

## 3. GPU

Run `gpu_check` once in the real environment. The code trains on eight dummy samples and uses four dummy samples to check scoring, token lengths, and saving and loading weights. The test state is deleted afterwards. Do not put the test results in any scientific table. If it fails, fix the problem before spending many GPU hours on the study.

Use `PHASE="run"` and point `LOCK`, `MODEL` and the data of the right dataset again. By default both seeds run with `MAX_GPUS=2`. With a single GPU, the runner processes them in turn. To force a single GPU, set `MAX_GPUS=1`.

| Dataset | STAGE | Per seed |
|---|---|---|
| Devign | `raw` | One control fit on the original code. Saves the checkpoint, scores raw and the version with the final LF added to functions that lack it. |
| Devign | `cx` | Two fits, exposed `cx_e` and control `cx_c`. Whitespace collapsed in train and test, original labels. |
| Devign | `flip` | Two fits, `flip_e` and `flip_c`, matching R2's cx_dao. Flips the labels of exactly 907 donors in E and 907 control functions in C. Test labels unchanged. |
| Big-Vul | `raw` | One control fit; saves the checkpoint and scores the same 20,271 functions as raw, trail, lead and both. |
| Big-Vul | `cx` | One control fit on cx with true labels. |

`all` runs the matching rows of the table in order. The two seeds can run in parallel on two GPUs. Each seed uses the same configuration as R2: two epochs, batch 8, gradient accumulation 4 and at most 512 tokens. Both Devign arms have 11,292 training functions with 10,385 positions in common. Positives per arm go from 5,945 to 6,072 under the flip. Class weights are recomputed as in R2. This setup measures sensitivity to the paired intervention; it is not enough to prove that label copying is the only mechanism.

Raw and the minimal edits use the same weights within each seed. To avoid numerical differences from padding, all variants in a scoring batch share the same width. Every ID whose visible tokens are identical must get the same logit. Every original and variant score actually calls the model. If a mismatch appears, the check stops. True lengths include special tokens. The `never_cut` set is the intersection of the functions not truncated in raw, trail, lead and both.

## 4. Saving, splitting sessions and resuming

After each session, save the whole `R3_work/runs` tree and the logs. Example layout of one run:

```text
runs/bigvul/s43/raw/
    request.json
    state/checkpoint.pt
    state/checkpoint.json
    scores.csv
    done.json
```

- Each raw checkpoint is about 0.5 GB. Keep at least a few GB free for saved state and temporary files. The cx and flip runs save only scores and receipts.
- To continue in the same writable folder, reuse exactly the same configuration. The code checks hashes and skips finished runs. A raw run whose `state` was saved can be re-scored without refitting. A run that had not finished training restarts from the beginning. There is no mid-epoch resume.
- In a new session that only needs the next stage, keep the old output as a read-only input. Select only the missing `STAGE` and `SEEDS` instead of re-running `all`. Merge them through `RUN_ROOTS` when summarizing.
- To continue scoring from a saved checkpoint in another session, copy that run's whole folder from the old output to the same place under the new `WORK/runs`. Do this only if the target folder does not exist yet.

```python
from pathlib import Path
from shutil import copytree
old = Path("/kaggle/input/output-truoc/R3_work/runs/bigvul/s43/raw")
new = Path("/kaggle/working/R3_work/runs/bigvul/s43/raw")
copytree(old, new)
```

Then use `STAGE="raw"`, `SEEDS=[43]`, with the right model, lock and environment. Do not move the weight file on its own, and do not reuse the state of another seed. If the read-only folder already has finished runs, no copy is needed for summarizing.

## 5. Summarizing and sending results

Choose `PHASE="summarize"` and fill in `LOCK`, plus `BV_DESIGN` for Big-Vul. No GPU, `MODEL` or function data is needed. Run each dataset separately. If the sessions were saved separately, for example:

```python
RUN_ROOTS = [
    "/kaggle/input/r3-raw/R3_work/runs",
    "/kaggle/input/r3-cx/R3_work/runs",
    "/kaggle/input/r3-flip/R3_work/runs",
]
```

If part of the results is still in the current session, add `"/kaggle/working/R3_work/runs"` to the list. Remove paths that do not exist. If two different receipts are found for the same run, the code stops. Compare the logs and find the cause; do not choose by score.

Read [METRICS.md](METRICS.md). Each report ZIP contains the lock, the protocol, the CSV tables, the JSON results, per-ID scores, library versions and receipts. It contains no function code or weights. Also send the lock and session times, the GPUs used and notes on anything unusual. Durations in the receipts cover only the latest execution of each task, not every attempt or start-up time.

### From the command line

Open a terminal in the `R3` folder and replace the example paths with real files. The commands below write their results to `work`. Between the prepare phase and the GPU runs, save the locks and use exactly the saved copies.

```bash
python r3.py prepare devign --data /data/function.json --out work/locks
python r3.py prepare bigvul --data /data/records.csv --design /data/bv_plan/design.json --out work/locks
python check_gpu.py --model /model/snapshot
python r3.py run devign --data /data/function.json --model /model/snapshot --lock work/locks/devign.lock.json --out work/runs
python r3.py run bigvul --data /data/records.csv --design /data/bv_plan/design.json --model /model/snapshot --lock work/locks/bigvul.lock.json --out work/runs
python r3.py summarize devign --runs work/runs --lock work/locks/devign.lock.json --out work/reports
python r3.py summarize bigvul --design /data/bv_plan/design.json --runs work/runs --lock work/locks/bigvul.lock.json --out work/reports
```

To split runs, add `--stage raw --seeds 43` to the relevant `run` command. To merge several sessions, use `--runs work1/runs work2/runs`. The R2 CPU side command:

```bash
python cpu/kiem_chung.py frozen/seed42.r2 --bigvul-design /data/bv_plan/design.json --out cpu_r2_bigvul.json
```

For Devign only, drop the `--bigvul-design` argument and its path. Choose a new output name if the file already exists.
