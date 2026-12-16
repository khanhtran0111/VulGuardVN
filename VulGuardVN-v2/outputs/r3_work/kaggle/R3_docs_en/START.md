# VulGuardVN · R3
## More seeds and formatting interventions

Open **CHAY_R3.ipynb** and edit only the settings cell. This kit reuses the R2 data. It includes the seed 42 scores it needs, the Devign design and the CPU checks. There is no need to download the old ZIPs again if the inputs listed below are still available.

**Start writing the paper now.** This is a supplementary verification round. Do not create a new split, and do not run the LLM, multi-donor Big-Vul or the `fit` phase of the old notebook.

### Preparation

- Unzip and keep the `R3` folder tree intact. Import the notebook into Kaggle and attach this code folder as a private Dataset. The folder that contains `r3.py` is `KIT`. Do not upload the notebook on its own.
- Devign needs the original `function.json`. The kit already includes the pilot's `design.json`.
- Big-Vul needs `records.csv` and the `design.json` of the **one-donor** design, lock `75f49855…`. Do not use data from the multi-donor design.
- The GPU runs use the **pretrained** `microsoft/unixcoder-base-nine` model folder, as in R2. Do not reuse the fine-tuned seed 42 weights.
- Use the same Kaggle environment as N1–N4 if it is still available. See [RUN_GUIDE.md](RUN_GUIDE.md) for filling in paths, splitting sessions and recovering from interruptions.

### Follow this order

| Step | PHASE | What to do |
|---|---|---|
| 1. CPU | `prepare` | Run `DATASET="devign"`, then `"bigvul"`. Read the check figures and the sample of formatted IDs. Save **both** files in `R3_work/locks` to a Kaggle Dataset version before any training. Keep the SHA-256 values and the upload time. |
| 2. GPU | `gpu_check` | Run once per new environment. It only uses dummy samples to test the model and reload the checkpoint. Wait for `GPU_CHECK_OK`. |
| 3. GPU Devign | `run` | Choose `devign` and point `LOCK` to the saved Devign lock. Keep `STAGE="all"`, `SEEDS=[43,44]`. Each seed runs raw-control with the LF test, then the two cx arms, then the two cx_dao arms. |
| 4. GPU Big-Vul | `run` | Switch to `bigvul` and its lock. Each seed runs raw-control, saves the checkpoint and scores trail, lead and both, then trains a separate cx-control. |
| 5. CPU | `summarize` | Run once per dataset when both seeds are complete. Read `warnings` and `summary.csv`. See [METRICS.md](METRICS.md) before interpreting. |

Each notebook run performs **one phase on one dataset**. Both datasets can be prepared and locked in the same CPU session. If the Big-Vul inputs are missing, Devign can proceed on its own after its lock is saved.

**If GPU time is short**, choose `STAGE="raw"`, then `"cx"`, and finally `"flip"` for Devign only. Always save the output before closing a session. Do not recreate the locks between sessions. Do not use the result of one stage to decide whether to report the next.

### Workload and outputs

| Dataset | New training runs | Estimated T4-hours before extra inference |
|---|---:|---:|
| Devign | 5 runs × 2 seeds | 9.5 |
| Big-Vul | 2 runs × 2 seeds | 3.8–4.0 |

The estimate is based on R2. Scoring the three Big-Vul variants, start-up, data loading and checkpoint saving come on top. With 2 T4s, each GPU handles one seed. With a single T4, the code runs them in sequence.

Send back `GUI_THAY_R3_devign.zip` and `GUI_THAY_R3_bigvul.zip` from `R3_work/reports/<dataset>/`, together with a link to or details of the Kaggle version that holds the locks, the logs and notes on anything unusual. Keep the four raw checkpoints (two datasets × two seeds) separately so they can be re-checked. The weights do not need to be sent.

Running `cpu_r2` to re-check seed 42 is **optional**. Its instructions are in [cpu/START.md](cpu/START.md). The old Devign analysis is already computed. For a CI on the difference in D between the two Big-Vul groups at seed 42, choose `cpu_r2` with `DATASET="bigvul"` and also send `cpu_r2_bigvul.json`. This needs only a CPU and the original design file.

The three interventions are described in [FORMATTING.md](FORMATTING.md). See [TESTING.md](TESTING.md) for what has been tested and the limits.
