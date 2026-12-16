# Reading the formatting interventions on Big-Vul

The goal is to measure how sensitive one and the same model is to two small input changes. Take the weights of the `raw` control arm trained with the seed in question, switch to evaluation mode, and keep the ID set, labels, sample order and tokenization fixed. Only the text changes at scoring time. Nothing is retrained per variant.

| Input | Change to the same function |
|---|---|
| `raw` | Text kept as in the data |
| `trail` | Remove spaces and tabs at the end of eligible code lines, including the last line if the file lacks a final LF |
| `lead` | Remove spaces and tabs at the start of the **first physical line** if it contains code and is eligible. Indentation of later lines is kept |
| `both` | Apply both changes to the same original |

### Limits of the operation

`layout.py` keeps the LF or CRLF line endings and blank lines, including lines that contain only spaces and tabs. Lines with comments or preprocessor directives are kept. Whitespace inside string and character literals is kept. If there are signs of backslash line continuation, C++ raw strings, an unclear comment or quote state, or unusual line-break characters, the whole function is left unchanged. The number of functions actually edited can therefore be smaller than the number carrying the cue in the earlier CPU probe.

This is a conservative text filter, not a substitute for a C/C++ parser. Before the GPU runs, review the text differences of a fixed sample that includes both changed and unchanged functions, chosen by ID before any score is seen. `layout.audit(code)` reports why a function was skipped and how many characters were removed at each position. The two changes touch separate positions, but their effects on the model score can interact.

### How to check and interpret

1. Keep the unchanged IDs among the 20,271 test functions when reporting full-set results. For each variant, record separately the number of functions whose text changed, the number whose tokens changed after the 512 limit, and the number of positives in each group. If very few functions change tokens, a small full-set effect does not rule out model sensitivity.
2. Check the group whose input tokens are unchanged. If its logits change, re-check evaluation mode, masks, batch padding and numerical error before interpreting anything. Analyse untruncated functions separately only after checking token lengths **before truncation**, special tokens included, on every input being compared.
3. Compare each variant with `raw` within the same seed and on the same IDs. When reporting a difference, state the order of subtraction. Use the same cluster draws for both score columns. Analysis by token-change group is supplementary.
4. The `raw` versus `cx` comparison uses two separately trained models and also changes the line structure. Report it on its own row. Do not interpret that difference as the share of performance caused by the two specific cues.

To test the filter itself, run the following from the folder containing `layout.py`. The tests use synthetic data and need only Python.

```bash
python -m unittest discover -s tests -p test_layout.py -v
```
