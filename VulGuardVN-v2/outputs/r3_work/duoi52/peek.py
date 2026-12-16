import json, csv, hashlib, sys
O = "d:/Code/UET/VulGuardVN/VulGuardVN-v2/outputs"
K = O + "/advisor_kits/VulGuardVN_R3_1/R3_1/ket_qua/devign"
F = json.load(open(O + "/vgp/data/devign/function.json", encoding="utf-8"))
rows = list(csv.DictReader(open(K + "/devign_52.csv", encoding="utf-8-sig")))
def h(i): return hashlib.sha256(f"42/{i}".encode()).hexdigest()
sel = {}
for r in rows:
    key = (r["thieu_LF_cuoi"], r["cx_vuot_512"])
    sel.setdefault(key, []).append(int(r["id_trong_function_json"]))
for key in sorted(sel):
    ids = sorted(sel[key], key=h)
    print("combo missingLF,over512 =", key, "n=", len(ids), "pick", ids[:3])
    for i in ids[:3]:
        f = F[i]
        code = f["func"]
        print(f"--- id {i} {f['project']} {f['commit_id'][:12]} target={f['target']} len={len(code)} lines={code.count(chr(10))+1}")
        print("HEAD:", repr(code[:120]))
        print("TAIL:", repr(code[-260:]))
