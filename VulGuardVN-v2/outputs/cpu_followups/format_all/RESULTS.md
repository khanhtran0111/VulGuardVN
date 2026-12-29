# Formatting cues on all four datasets (CPU, exploratory, 13 Dec 2026)

A logistic regression sees only layout features and never reads the code content. It is fit on train and scored with ROC-AUC on test. Scripts: `whitespace_probe.py`, `length_control.py`. Output: `length_control.json`.

| Dataset (split) | Length only | Whitespace only | Whitespace + length |
|---|---|---|---|
| Devign (official CodeXGLUE, original code) | 0.523 | 0.573 | 0.582 |
| Big-Vul (locked design) | 0.744 | 0.903 | 0.901 |
| ReVeal (HF split) | 0.679 | 0.665 | 0.680 |
| PrimeVul v0.1 (official split) | 0.826 | 0.769 | 0.819 |

- Devign and Big-Vul carry formatting cues beyond what length explains. In Devign the cue is concentrated in the 14% of positives that lack a final LF (precision 100%), so the full-set AUC understates it.
- ReVeal and PrimeVul show **no** whitespace cue beyond length.
- PrimeVul has a very strong **length confound**: length alone reaches AUC 0.83.
- The same-commit experiment cannot be built on these two datasets:
  - ReVeal (HF release) has no commit IDs.
  - PrimeVul keeps all functions of a commit on the same side: only 2 of 686 test commits appear in train, and only one before/after-fix pair is split between train and test.
