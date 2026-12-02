import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
B = '/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/'
def f1_at(y, pred):
    tp=((pred==1)&(y==1)).sum(); fp=((pred==1)&(y==0)).sum(); fn=((pred==0)&(y==1)).sum()
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0; return (2*p*r/(p+r) if p+r else 0), p, r
for ds in ['reveal','devign']:
    rec = pd.read_parquet(B+f'{ds}/records.parquet', columns=['id','split','subset','label'])
    ids = pd.read_parquet(B+f'{ds}/features/ids.parquet'); idpos = {i:k for k,i in enumerate(ids.id)}
    emb = np.load(B+f'{ds}/features/unixcoder.npy').astype(np.float32)
    sc = pd.read_parquet(B+f'{ds}/prefilter/prefilter_scores.parquet', columns=['id','rep','p_hat_beta'])
    ops = json.load(open(B+f'{ds}/decision/operating_points.json'))
    tr = rec[rec.split=='train']; Xtr = emb[[idpos[i] for i in tr.id]]; ytr = tr.label.to_numpy()
    def nn(q):
        S = emb[[idpos[i] for i in q]] @ Xtr.T; j = S.argmax(1); return S[np.arange(len(j)), j], ytr[j]
    bb = rec[rec.subset=='b']; te = rec[rec.split=='test']
    sb, lb = nn(bb.id); st, lt = nn(te.id); yb = bb.label.to_numpy(); yt = te.label.to_numpy()
    hi_t = st>=0.98
    rule = (hi_t & (lt==0)).astype(int)
    f,p,r = f1_at(yt, rule); print(f"== {ds}: twin-flip rule alone (nn_sim>=0.98 & nn_label==0 -> 1): flagged {rule.sum()} TP {int((rule&(yt==1)).sum())} P {p:.3f} R {r:.3f} F1 {f:.3f}")
    print(f"   B subset: nn_sim>=0.98 share {np.mean(sb>=0.98):.3f}, pos rate there {yb[sb>=0.98].mean():.3f} vs outside {yb[sb<0.98].mean():.3f}; test: share {hi_t.mean():.3f}, pos rate there {yt[hi_t].mean():.3f} vs outside {yt[~hi_t].mean():.3f}")
    lg = lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
    res=[]
    for rep in '12345':
        s = sc[sc.rep==rep].set_index('id').p_hat_beta; pb = s.reindex(bb.id).to_numpy(); pt = s.reindex(te.id).to_numpy()
        fb = lambda p, sim, lab: np.c_[lg(p), sim, (sim>=0.98)*(1-lab), (sim>=0.98)*lab]
        lr = LogisticRegression(max_iter=2000).fit(fb(pb,sb,lb), yb); zb = lr.predict_proba(fb(pb,sb,lb))[:,1]; zt = lr.predict_proba(fb(pt,st,lt))[:,1]
        grid = np.unique(np.round(zb,3)); th = max(grid, key=lambda t: f1_at(yb,(zb>=t).astype(int))[0])
        base = f1_at(yt,(pt>=ops[rep]['f1B']['theta']).astype(int))[0]
        o=np.argsort(-zt); ys=yt[o]; tp=np.cumsum(ys); k=np.arange(1,len(yt)+1); pp=tp/k; rr=tp/ys.sum(); orc=np.nanmax(np.where(pp+rr>0,2*pp*rr/(pp+rr),0))
        res.append((roc_auc_score(yt,pt), roc_auc_score(yt,zt), average_precision_score(yt,pt), average_precision_score(yt,zt), base, f1_at(yt,(zt>=th).astype(int))[0], orc))
    r = np.array(res); m = r.mean(0)
    print(f"   stack(logit p_hat + nn_sim + twin-flip terms) fit on B -> test (5 reps): AUC {m[0]:.4f}->{m[1]:.4f} AP {m[2]:.4f}->{m[3]:.4f} F1 {m[4]:.4f}->{m[5]:.4f} (per-rep F1 {np.round(r[:,5],3).tolist()}) oracleF1 {m[6]:.4f}")
