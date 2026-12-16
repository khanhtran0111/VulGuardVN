"""How much of the split-1/split-2 top-k comes from the Devign 'no blank lines' formatting artifact? Exploratory."""
import sys, json, pandas as pd
sys.stdout.reconfigure(encoding="utf-8")
records, s1, s2, out = sys.argv[1:5]
r = pd.read_parquet(records, columns=["id", "code"])
odd = set(r[~r.code.str.contains("\n\n", regex=False)].id)
rows = []
for split, path in (("split1", s1), ("split2", s2)):
    d = pd.read_csv(path)
    d["odd"] = d.id.isin(odd)
    n, P = len(d), int(d.y.sum())
    for m in ("pf", "b7", "tfidf"):
        o = d.sort_values([f"{m}_rank"])
        for b in (5, 10):
            k = n * b // 100
            top = o.head(k)
            clean = d[~d.odd]; kc = len(clean) * b // 100
            topc = clean.sort_values(f"{m}_rank").head(kc)
            rows.append(dict(split=split, model=m, budget=b, k=k, found=int(top.y.sum()), odd_in_top=int(top.odd.sum()),
                             found_not_odd=int((top.y.astype(bool) & ~top.odd).sum()),
                             test_odd=int(d.odd.sum()), test_odd_pos=int(d[d.odd].y.sum()), positives=P,
                             clean_k=kc, clean_found=int(topc.y.sum()), clean_precision=round(topc.y.mean(), 4),
                             clean_random=round(kc * clean.y.mean(), 1)))
res = pd.DataFrame(rows)
res.to_csv(out, index=False)
print(res.to_string(index=False))
