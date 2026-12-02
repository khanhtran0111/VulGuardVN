import pandas as pd, numpy as np, json, glob
from sklearn.metrics import roc_auc_score, average_precision_score
P = 0.5447053675612601
hits=None
print("ReVeal v1 precision as k/d with d<=2274:", hits)
B = '/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v2/v2/artifacts/'
def prf(y, pred):
    tp = int(((pred==1)&(y==1)).sum()); fp = int(((pred==1)&(y==0)).sum()); fn = int(((pred==0)&(y==1)).sum())
    p = tp/(tp+fp) if tp+fp else 0.0; r = tp/(tp+fn) if tp+fn else 0.0
    return p, r, (2*p*r/(p+r) if p+r else 0.0), tp, fp, fn
def oracle_f1(y, s):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); k = np.arange(1, len(y)+1)
    prec = tp/k; rec = tp/ys.sum(); f1 = np.where(prec+rec>0, 2*prec*rec/(prec+rec), 0)
    # only consider cut points at distinct score values
    ss = s[o]; valid = np.r_[ss[1:] != ss[:-1], True]
    f1v = np.where(valid, f1, -1); i = int(np.argmax(f1v))
    return f1v[i], prec[i], rec[i], ss[i], (i+1)/len(y)
def at_recall(y, s, target=0.5):
    o = np.argsort(-s); ys = y[o]; tp = np.cumsum(ys); k = np.arange(1, len(y)+1)
    rec = tp/ys.sum(); i = int(np.argmax(rec >= target)); prec = tp[i]/k[i]
    return prec, rec[i], 2*prec*rec[i]/(prec+rec[i]), (i+1)/len(y)
out = {}
for ds in ['devign']:
    sc = pd.read_parquet(B+f'{ds}/prefilter/prefilter_scores.parquet')
    ops = json.load(open(B+f'{ds}/decision/operating_points.json'))
    rows = []
    preds = []
    for f in sorted(glob.glob(B+f'{ds}/predictions/main_rep*.parquet')):
        d = pd.read_parquet(f)
        c = d.iloc[0]
        if c.get('cfg_alpha')==0.01 and c.get('cfg_op')=='f1B' and c.get('cfg_budget')==0.2 and c.get('cfg_router')=='learned_guard':
            preds.append(d)
    for rep in ['1','2','3','4','5']:
        t = sc[(sc.rep==rep)&(sc.split=='test')]
        y = t.label.to_numpy(); s = t.p_hat_beta.to_numpy()
        theta = ops[rep]['f1B']['theta']
        p_, r_, f_, tp, fp, fn = prf(y, (s >= theta).astype(int))
        of, op_, or_, othr, ofrac = oracle_f1(y, s)
        pr5, rr5, f5, frac5 = at_recall(y, s, 0.5)
        pm = [d for d in preds if d.cfg_rep.iloc[0]==rep]
        fin = prf(pm[0].label.to_numpy(), pm[0].pred.to_numpy()) if pm else (np.nan,)*6
        rows.append(dict(rep=rep, n=len(y), pos=int(y.sum()), pos_rate=y.mean(), auc=roc_auc_score(y,s), ap=average_precision_score(y,s),
                         theta_B=theta, f1B_on_B=ops[rep]['f1B']['objective_on_b'], P_theta=p_, R_theta=r_, F1_theta=f_, flagged_frac=(s>=theta).mean(),
                         F1_final_pred=fin[2], P_final=fin[0], R_final=fin[1],
                         oracleF1=of, oracleP=op_, oracleR=or_, oracle_thr=othr, oracle_flag_frac=ofrac,
                         P_at_R05=pr5, F1_at_R05=f5, flag_frac_R05=frac5))
    r = pd.DataFrame(rows); out[ds] = r
    pd.set_option('display.width', 250)
    print(f"===== {ds}"); print(r.round(4).to_string(index=False))
    print("MEAN:", r.drop(columns=['rep']).mean().round(4).to_dict())
    # B7
    b7 = pd.read_parquet(B+f'{ds}/baselines/b7_unixcoder_ft.parquet')
    rec = pd.read_parquet(B+f'{ds}/records.parquet', columns=['id','label'])
    b7 = b7.merge(rec, on='id')
    y = b7.label.to_numpy(); s = b7.prob.to_numpy()
    print("B7: auc %.4f ap %.4f F1(pred) %.4f oracleF1 %.4f P@R0.5 %.4f F1@R0.5 %.4f" % (roc_auc_score(y,s), average_precision_score(y,s), prf(y,b7.pred.to_numpy())[2], oracle_f1(y,s)[0], at_recall(y,s)[0], at_recall(y,s)[2]))
    print("B7 summary json:", open(B+f'{ds}/baselines/b7_summary.json').read()[:600])
    # mean-of-5-reps ensemble score (average p_hat across reps) as an upper-level check
    t = sc[(sc.split=='test')&(sc.rep.isin(['1','2','3','4','5']))].pivot_table(index='id', columns='rep', values='p_hat_beta')
    lab = sc[(sc.split=='test')&(sc.rep=='1')].set_index('id').label.reindex(t.index).to_numpy()
    sm = t.mean(axis=1).to_numpy()
    print("5-rep averaged p_hat: auc %.4f ap %.4f oracleF1 %.4f P@R0.5 %.4f F1@R0.5 %.4f" % (roc_auc_score(lab,sm), average_precision_score(lab,sm), oracle_f1(lab,sm)[0], at_recall(lab,sm)[0], at_recall(lab,sm)[2]))
    # B-set (calibration) diagnostics: positive rate of B vs test
    bb = sc[(sc.rep=='1')&(sc.subset=='b')]
    print("B subset (rep1): n %d pos %d rate %.4f | A-pool n %d" % (len(bb), bb.label.sum(), bb.label.mean(), ((sc.rep=='1')&(sc.subset=='a_pool')).sum()))
    # threshold tuned on B vs on test: F1 on test using B-optimal theta over finer grid
