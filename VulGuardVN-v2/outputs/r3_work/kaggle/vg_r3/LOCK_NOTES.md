# vg-r3 · the supervisor's R3 kit and the two locks

- `R3/`: copied unchanged from the R3.1 kit (`VulGuardVN_R3_1_Khanh.zip`), matches `R3/MANIFEST.sha256`.
- `locks/devign.lock.json`: SHA-256 `d09ac8bbffa98d1a3a7c7071d7eaf05b2bdaa3c801d8d5ca8bad31aeb333fa68`
- `locks/bigvul.lock.json`: SHA-256 `cf9bc6d0cfc1ced18036af856b9f539cf74ebb831edfb5b05a6201c36d6e87c8`

The two locks were created with `r3.py prepare` on the local machine on 13 Dec 2026, before any seed 43/44 training run.
The Kaggle Dataset version that contains this file is the external timestamp of the locks.

Known at lock time: all R2 seed 42 results (N1–N4); the R3.1 CPU analyses (52 functions, the 2,526-ID set,
three TF-IDF arms on the official partition); the Big-Vul with/without-donor check at seed 42; an upstream source check of
a sample of Devign functions (lines containing only a closing brace are missing in one group of positives); the Big-Vul
whitespace cues sit mainly in whitespace-only lines and body indentation, which the minimal R3 edits leave unchanged.
The supervisor's kit and design were not changed.

English versions of the kit's documentation are in [`../R3_docs_en/`](../R3_docs_en/). The files in `R3/` stay in
Vietnamese because `R3/MANIFEST.sha256` records their hashes.
