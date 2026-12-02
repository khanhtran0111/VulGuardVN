import json, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.linear_model import LogisticRegression
B = '/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/'
def f1_at(y, pred):
    tp=((pred==1)&(y==1)).sum(); fp=((pred==1)&(y==0)).sum(); fn=((pred==0)&(y==1)).sum()
    p=tp/(tp+fp) if tp+fp else 0; r=tp/(tp+fn) if tp+fn else 0; return (2*p*r/(p+r) if p+r else 0), p, r, fp/max((y==0).sum(),1)
def oracle(y, s):
    o=np.argsort(-s); ys=y[o]; tp=np.cumsum(ys); k=np.arange(1,len(y)+1); p=tp/k; r=tp/ys.sum()
    f=np.where(p+r>0,2*p*r/(p+r),0); return f.max()
def safe_auc(y,s):
    return roc_auc_score(y,s) if 0<y.sum()<len(y) else np.nan
pd.set_option('display.width',250)
for ds in ['reveal','devign']:
    rec = pd.read_parquet(B+f'{ds}/records.parquet', columns=['id','split','subset','label','project'])
    ids = pd.read_parquet(B+f'{ds}/features/ids.parquet')
    sc = pd.read_parquet(B+f'{ds}/prefilter/prefilter_scores.parquet', columns=['id','split','rep','label','p_hat_beta'])
    ops = json.load(open(B+f'{ds}/decision/operating_points.json'))
    dec = pd.read_parquet(B+f'{ds}/llm/decisions.parquet', columns=['id','reason','fallback','n_cpg_nodes'])
    joern_err = set(dec.id[dec.reason=='joern_error'])
    ms = pd.read_parquet(B+f'{ds}/retrieval/max_sim.parquet')
    test = rec[rec.split=='test'].merge(ids, on='id').merge(ms, on='id', how='left')
    test['joern'] = np.where(test.id.isin(joern_err), 'joern_error', 'joern_ok')
    test['len_bin'] = pd.cut(test.n_code_tokens, [0,128,320,512,1024,1e9], labels=['<=128','129-320','321-512','513-1024','>1024'])
    test['sim_bin'] = pd.cut(test.max_sim_to_demo_bank, [0,0.8,0.9,0.95,0.98,1.01], labels=['<0.80','0.80-0.90','0.90-0.95','0.95-0.98','>=0.98'])
    print(f"=================== {ds}: test n={len(test)} pos={int(test.label.sum())} | joern_error on test: {int((test.joern=='joern_error').sum())} | max_sim available: {int(test.max_sim_to_demo_bank.notna().sum())}")
    for col in ['len_bin','project','joern','sim_bin']:
        rows=[]
        for b, g in test.groupby(col, observed=True):
            m=[]
            for rep in '12345':
                t = sc[(sc.rep==rep)&(sc.split=='test')].set_index('id').reindex(g.id)
                y=t.label.to_numpy(); s=t.p_hat_beta.to_numpy(); pr=(s>=ops[rep]['f1B']['theta']).astype(int)
                f,p,r,fpr=f1_at(y,pr); m.append((safe_auc(y,s), f, p, r, fpr, pr.mean()))
            m=np.nanmean(np.array(m,dtype=float),axis=0)
            rows.append(dict(bucket=b, n=len(g), share=len(g)/len(test), pos=int(g.label.sum()), pos_rate=g.label.mean(), auc=m[0], f1=m[1], prec=m[2], rec=m[3], fpr=m[4], flag_rate=m[5]))
        print(f"--- by {col}"); print(pd.DataFrame(rows).round(3).to_string(index=False))
    # error share: where do FN/FP concentrate (rep-averaged counts)
    # ------------- kNN label transfer with frozen UniXcoder (train -> B/test)
    emb = np.load(B+f'{ds}/features/unixcoder.npy').astype(np.float32)
    idpos = {i:k for k,i in enumerate(ids.id)}
    tr = rec[rec.split=='train']; bb = rec[rec.subset=='b']; te = rec[rec.split=='test']
    Xtr = emb[[idpos[i] for i in tr.id]]; ytr = tr.label.to_numpy()
    def knn_scores(q_ids, ks=(1,5,10,25)):
        Q = emb[[idpos[i] for i in q_ids]]; S = Q @ Xtr.T
        top = np.argpartition(-S, 25, axis=1)[:, :25]
        topS = np.take_along_axis(S, top, 1); order = np.argsort(-topS, 1); top = np.take_along_axis(top, order, 1); topS = np.take_along_axis(topS, order, 1)
        out = {f'knn{k}': ytr[top[:, :k]].mean(1) for k in ks}; out['nn_sim'] = topS[:,0]; out['nn_lab'] = ytr[top[:,0]]
        return pd.DataFrame(out)
    kt = knn_scores(te.id); kb = knn_scores(bb.id)
    yt = te.label.to_numpy(); yb = bb.label.to_numpy()
    print("--- kNN (frozen UniXcoder, cosine, neighbours from v2 train only)")
    for k in ['knn1','knn5','knn10','knn25']:
        print(f"   {k}: test AUC {safe_auc(yt, kt[k].to_numpy()):.4f} AP {average_precision_score(yt, kt[k].to_numpy()):.4f} oracleF1 {oracle(yt, kt[k].to_numpy()+1e-6*np.random.default_rng(0).random(len(yt))):.4f}")
    hi = kt.nn_sim.to_numpy()>=0.98
    print(f"   test functions with nearest-train cosine >=0.98: {hi.sum()} ({hi.mean():.3f}); 1-NN label accuracy there {(kt.nn_lab.to_numpy()[hi]==yt[hi]).mean():.3f}; positives there {yt[hi].sum()}; 1-NN label==1 & y==1: {((kt.nn_lab.to_numpy()==1)&(yt==1)&hi).sum()}")
    # stacking p_hat (logit) + knn25 fitted on B, threshold chosen on B, evaluated on test, per rep
    res=[]
    for rep in '12345':
        sb = sc[(sc.rep==rep)].set_index('id'); pb = sb.p_hat_beta.reindex(bb.id).to_numpy(); pt = sb.p_hat_beta.reindex(te.id).to_numpy()
        lg = lambda p: np.log(np.clip(p,1e-6,1-1e-6)/(1-np.clip(p,1e-6,1-1e-6)))
        Xb = np.c_[lg(pb), kb.knn25, kb.knn5]; Xt = np.c_[lg(pt), kt.knn25, kt.knn5]
        lr = LogisticRegression(C=1.0, max_iter=1000).fit(Xb, yb); zb = lr.predict_proba(Xb)[:,1]; zt = lr.predict_proba(Xt)[:,1]
        grid = np.unique(np.round(zb,3)); best = max(grid, key=lambda th: f1_at(yb,(zb>=th).astype(int))[0])
        f_base = f1_at(yt,(pt>=ops[rep]['f1B']['theta']).astype(int))[0]
        res.append((safe_auc(yt,pt), safe_auc(yt,zt), average_precision_score(yt,pt), average_precision_score(yt,zt), f_base, f1_at(yt,(zt>=best).astype(int))[0], oracle(yt,zt)))
    r=np.array(res).mean(0)
    print(f"   stack(p_hat + kNN) fit on B: test AUC {r[0]:.4f}->{r[1]:.4f}  AP {r[2]:.4f}->{r[3]:.4f}  F1(theta on B) {r[4]:.4f}->{r[5]:.4f}  oracleF1 {r[6]:.4f}  (mean of 5 reps; B is in-sample for the stacker)")
