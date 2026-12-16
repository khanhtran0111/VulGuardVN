import json, re, collections
O = "d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs"
F = json.load(open(O + "/vgp/data/devign/function.json", encoding="utf-8"))
def feats(code):
    lines = code.split("\n")
    s = [l.strip() for l in lines]
    only_close = sum(1 for x in s if x == "}")
    close_semicolon = sum(1 for x in s if x in ("};", "});"))
    opens_eol = sum(1 for x in s if x.endswith("{"))
    tail = not code.rstrip().endswith("}")
    missing_lf = not code.endswith("\n")
    return dict(only_close=only_close, close_semi=close_semicolon, opens_eol=opens_eol,
                tail=tail, missing_lf=missing_lf, nopen=code.count("{"), nclose=code.count("}"))
tab = collections.Counter()
for f in F:
    x = feats(f["func"])
    no_close_lines = x["only_close"] == 0
    tab[(x["tail"], no_close_lines, f["target"])] += 1
print("(tail_flag, zero '}'-only lines, label): count")
for k in sorted(tab): print(k, tab[k])
# among functions with >=2 block openers at end of line, how many have zero '}'-only lines, by label
c = collections.Counter()
for f in F:
    x = feats(f["func"])
    if x["opens_eol"] >= 2:
        c[(x["only_close"] == 0, f["target"])] += 1
print("functions with >=2 lines ending in '{': (zero '}'-only lines, label)")
for k in sorted(c): print(k, c[k])
