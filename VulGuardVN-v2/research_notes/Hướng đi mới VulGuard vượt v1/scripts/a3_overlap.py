import sys, json, re, hashlib
import numpy as np, pandas as pd
sys.path.insert(0, '/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2')
from v2.common import dedup_key
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
B = '/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/'
def v1_norm(code):
    t = (code or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", "    ").replace("\x00", " ")
    t = re.sub(r"[ \t]+\n", "\n", t); t = re.sub(r"\n{3,}", "\n\n", t); return t.strip()
def prf(y, pred):
    tp = int(((pred==1)&(y==1)).sum()); fp = int(((pred==1)&(y==0)).sum()); fn = int(((pred==0)&(y==1)).sum())
    p = tp/(tp+fp) if tp+fp else 0.0; r = tp/(tp+fn) if tp+fn else 0.0
    return round(p,4), round(r,4), round(2*p*r/(p+r) if p+r else 0.0,4), tp, fp, fn
# ---------------- Devign: v1 released test vs v2 splits
fj = json.load(open('/home/khanhtg/Documents/VulGuardVN/data/devign/function.json'))
print("function.json rows:", len(fj))
v1p = pd.read_csv('/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/grace_hybrid_predictions_devign.csv', encoding='utf-8-sig')
v1p['idx'] = v1p.record_id.str.replace('devign-','').astype(int)
v1p['v2id'] = v1p.idx.map(lambda i: f"devign_{i:05d}")
rec = pd.read_parquet(B+'devign/records.parquet', columns=['id','split','label','code','code_hash'])
v1p = v1p.merge(rec[['id','split','label']].rename(columns={'id':'v2id','label':'v2label'}), on='v2id', how='left')
print("v1 test records:", len(v1p), "| positives:", int(v1p.ground_truth.sum()), "rate %.4f" % v1p.ground_truth.mean())
print("v1 test records by v2 split (by id; NaN = dropped by v2 dedup/conflict/too-long):", v1p.split.fillna('dropped').value_counts().to_dict())
v1p['key'] = v1p.idx.map(lambda i: dedup_key(v1_norm(fj[i]['func'])))
v1p['exact'] = v1p.idx.map(lambda i: v1_norm(fj[i]['func']))
tr = rec[rec.split=='train']
trkeys = set(tr.code_hash); trexact = set(tr.code.map(v1_norm))
print("v1 test functions whose exact (v1-normalized) code is in v2 train:", int(v1p.exact.isin(trexact).sum()))
print("v1 test functions whose whitespace/comment-insensitive key is in v2 train:", int(v1p.key.isin(trkeys).sum()))
print("label agreement check v1 ground_truth vs v2 label (ids present):", int((v1p.ground_truth==v1p.v2label).sum()), "/", int(v1p.v2label.notna().sum()))
# paired comparison on v1-test ∩ v2-test
sc = pd.read_parquet(B+'devign/prefilter/prefilter_scores.parquet', columns=['id','split','rep','label','p_hat_beta'])
ops = json.load(open(B+'devign/decision/operating_points.json'))
inter = v1p[v1p.split=='test']
print("v1-test ∩ v2-test:", len(inter), "positives", int(inter.ground_truth.sum()))
y = inter.ground_truth.to_numpy()
print("  v1 on intersection: P,R,F1,tp,fp,fn =", prf(y, inter.prediction.to_numpy()), " v1 calibrated-prob AUC %.4f" % roc_auc_score(y, inter.calibrated_probability))
f1s=[]; aucs=[]
for rep in '12345':
    t = sc[(sc.rep==rep)&(sc.split=='test')].set_index('id').reindex(inter.v2id)
    pr = (t.p_hat_beta.to_numpy() >= ops[rep]['f1B']['theta']).astype(int)
    r = prf(y, pr); f1s.append(r[2]); aucs.append(roc_auc_score(y, t.p_hat_beta.to_numpy()))
print("  v2 on intersection (5 reps): F1 mean %.4f (min %.4f max %.4f) AUC mean %.4f" % (np.mean(f1s), min(f1s), max(f1s), np.mean(aucs)))
print("  all-positive F1 on intersection: %.4f" % prf(y, np.ones_like(y))[2])
# ---------------- Devign: reconstruct v1 seed-42 split and measure near-dup leakage
rows=[]
for i, r in enumerate(fj):
    code = v1_norm(str(r.get('func','') or ''))
    if not code: continue
    lab = int(r['target'])
    rows.append(dict(record_id=f"devign-{i}", idx=i, label=lab, code_hash=hashlib.sha256(v1_norm(code).encode('utf-8','ignore')).hexdigest(), key=dedup_key(code)))
fr = pd.DataFrame(rows)
x = np.zeros(len(fr)); yy = fr.label.to_numpy(); g = fr.code_hash.to_numpy()
outer = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42)
trv, te = next(outer.split(x, yy, g))
assign = np.array(['']*len(fr), dtype=object); assign[te]='test'
inner_fr = fr.iloc[trv].reset_index(drop=True)
inner = StratifiedGroupKFold(n_splits=9, shuffle=True, random_state=43)
tri, vai = next(inner.split(np.zeros(len(inner_fr)), inner_fr.label.to_numpy(), inner_fr.code_hash.to_numpy()))
assign[trv[tri]]='train'; assign[trv[vai]]='val'; fr['split']=assign
rec_test = set(fr.record_id[fr.split=='test']); rel_test = set(v1p.record_id)
print("Reconstructed v1 seed-42 split sizes:", fr.split.value_counts().to_dict(), "| test ids identical to released CSV:", rec_test==rel_test, "| |intersection|", len(rec_test & rel_test))
print("v1-normalized exact duplicate groups:", int((fr.code_hash.value_counts()>1).sum()), "records in them:", int(fr.code_hash.value_counts()[lambda s:s>1].sum()))
print("comment/whitespace-insensitive dup groups:", int((fr.key.value_counts()>1).sum()), "records in them:", int(fr.key.value_counts()[lambda s:s>1].sum()))
conf = fr.groupby('key').label.nunique(); print("conflicting-label key groups:", int((conf>1).sum()))
trk = fr[fr.split=='train'].groupby('key').label.agg(lambda s: set(s))
tst = fr[fr.split=='test'].copy(); tst['in_train'] = tst.key.isin(trk.index)
tst['train_labels'] = tst.key.map(trk)
print("v1 test records with a comment/whitespace-insensitive twin in v1 train:", int(tst.in_train.sum()), "of", len(tst))
if tst.in_train.any():
    sub = tst[tst.in_train]
    same = sub.apply(lambda r: r.train_labels == {r.label}, axis=1).sum()
    print("   of which twin label(s) == test label only:", int(same), "| conflicting:", int(len(sub)-same))
# exact (v1-normalized) twins across split can't exist by construction:
print("v1 test records with exact v1-hash twin in train:", int(fr[fr.split=='test'].code_hash.isin(set(fr[fr.split=='train'].code_hash)).sum()))
within = fr[fr.split=='test'].groupby('key').label.nunique(); print("v1 test key groups with conflicting labels inside test:", int((within>1).sum()))
# ---------------- ReVeal: raw HF split (v1 setting) cross-split duplicates
parts = {}
for s, f in [('train','train'),('valid','validation'),('test','test')]:
    d = pd.read_parquet(f'/home/khanhtg/Documents/VulGuardVN/data/reveal/{f}-00000-of-00001.parquet')
    d['key'] = d.functionSource.map(lambda c: dedup_key(v1_norm(c or ''))); d['h1'] = d.functionSource.map(lambda c: hashlib.sha256(v1_norm(c or '').encode()).hexdigest()); parts[s]=d
te, trn = parts['test'], parts['train']
print("ReVeal HF test: n", len(te), "pos", int(te.label.sum()), "rate %.4f" % te.label.mean())
trl = trn.groupby('key').label.agg(lambda s: set(s)); tre = set(trn.h1)
te['twin'] = te.key.isin(trl.index); te['twin_exact'] = te.h1.isin(tre)
print("HF test records with whitespace/comment-insensitive twin in HF train:", int(te.twin.sum()), "| exact (v1-normalized) twin:", int(te.twin_exact.sum()))
sub = te[te.twin]
lab_same = sub.apply(lambda r: trl[r.key] == {r.label}, axis=1)
print("   twins: positives", int(sub.label.sum()), "| twin label agrees", int(lab_same.sum()), "| conflicting", int((~lab_same).sum()))
print("HF train internal dup groups (key):", int((trn.key.value_counts()>1).sum()), "conflicting-label key groups in train:", int((trn.groupby('key').label.nunique()>1).sum()))
print("HF train 'hash' column dup groups:", int((trn.hash.value_counts()>1).sum()))
