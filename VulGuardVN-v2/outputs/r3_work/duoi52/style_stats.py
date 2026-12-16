import json, collections
O = "d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs"
F = json.load(open(O + "/vgp/data/devign/function.json", encoding="utf-8"))
def style(code):
    nl = code.count("\n")
    if nl == 0: return "one_line"
    dbl = code.count("\n\n")
    return "double" if dbl * 2 >= 0.8 * nl else "single"
tab = collections.Counter()
for f in F:
    c = f["func"]
    tab[(style(c), not c.endswith("\n"), not c.rstrip().endswith("}"), f["target"])] += 1
print("(style, missing_LF, tail_flag, label): n")
for k in sorted(tab): print(k, tab[k])
by = collections.defaultdict(lambda: [0, 0])
for f in F:
    s = style(f["func"]); by[s][0] += 1; by[s][1] += f["target"]
print({k: (v[0], v[1], round(v[1] / v[0], 3)) for k, v in by.items()})
