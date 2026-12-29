# Test coverage and file provenance

## Tested on the machine that built the kit

- Python 3.12, NumPy 2.3.5 and PyTorch 2.8.0 CPU. The training code was tried on a tiny embedding model and a mock tokenizer to check the R2 loop, checkpoint saving and reloading, and detection of a wrong seed, changed ordering and corrupt files. Mock results are not used as experimental evidence.
- The notebook's `prepare` and `cpu_r2` were run on the original Devign data and the real N1 and N2 scores. Checked: both R2 data hashes for cx and cx_dao, 2,732 test IDs, 181 functions missing the LF. The vocabulary and merges of the old snapshot were used to cross-check the token-change flags independently; all 2,732 IDs match, 102 of them changed.
- D(donor) minus D(no donor) for seed 42 was re-checked at about 0.099735. This is a post hoc estimate. The file `cpu/devign_da_kiem.json` is the R2 reference result and contains no new-seed results.
- For Big-Vul, checked: the hashes and order of the 20,271 IDs in the three R2 score tables, the filter on synthetic text cases, the ranking computations and an example of merging several sessions. The code re-checks the hashes of the design and of `records.csv` before running on real data.
- Merging results from several sessions was tried, including rejection of a missing seed or an edited score table, and packaging of reports without weights. Cluster computations were tested on mock data, including ties.

## To be checked on Kaggle

The build machine did not have the full UniXcoder weights, the original Big-Vul one-donor data and design, or a T4 GPU. Loading Transformers on Windows also ran into a limitation of the regex library. Seeds 43 and 44 were not run, and GPU time, the reach of the formatting changes on real Big-Vul data and the results of the interventions were not checked. Run `gpu_check` with the original snapshot and check the locks on the machine that runs the study.

Use the R2 environment if available: Python 3.11 or later, NumPy and PyTorch for the synthetic test suite. Open a terminal in the `R3` folder and run:

```bash
python -B -m unittest discover -s tests -v
```

Without PyTorch, some tests skip themselves. That is not the same as the training tests passing. The test suite does not load models or open research source files outside the kit. ZIPs created by the tests live in a temporary folder and are deleted afterwards.

## Input provenance

- `frozen/fit.py` is the original used in R2, kept for reference. Run it only through `r3.py`. `read_inputs` orders the Devign training positions exactly as in the pilot. Arms with no scoring-time intervention use the original training function directly. The raw arm uses `engine.py` so that it can save weights and score the edited versions at the same time.
- `frozen/bv_reader.py` keeps the design-reading and checking functions from the R2 `bigvul/score_cpu.py`. It does not re-match the pairs.
- `frozen/seed42.r2` is a compressed archive of the CSV and JSON files from N1–N4 in `R2_GPU.zip`. The original file has SHA-256 `b28310cc48b5195292612afcd546a25b8ef482f0cdf244a93bab0b8890d3ef91`. It contains no student run code and no checkpoints.
- `frozen/design.json` is the original Devign lock, SHA-256 `25d1aaf55fc9d99fade4e714e312e5a4c4c741b19da2f6b38d1017cb983742ec`. The variant checker keeps both the test labels and the training positions.
- `MANIFEST.sha256` lists the hashes of every other file in the released kit. Keep the kit within the research team because it contains per-ID scores. The locks for the R3 runs must be created and saved before the GPU runs, where the experiment is run.
