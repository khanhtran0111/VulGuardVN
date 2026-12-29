# vg-r3b · extra Big-Vul layout variants scored with the raw R3 checkpoints

- `code/layout2.py`, `code/score_layout2.py`: R3b code (the supervisor's R3 kit is not modified; R3 is imported read-only).
- `locks/bigvul_r3b.lock.json`: SHA-256 `2c97ae96108d59b61e2b4a30d7b262ffc64f7acd3b6fe094a368a3f1ad4658df`, created 2026-12-14T02:29:02+00:00.

Variants: wsline (whitespace-only lines become empty lines), dedent (remove leading indentation on code lines),
flat (remove all leading and trailing spaces/tabs on every line). Primary contrast: raw − flat, ROC-AUC, all 20,271 anchors,
mean of seeds 43 and 44, same weights within each seed. No retraining.
The Kaggle Dataset version that contains this file is the external timestamp of the locks.
