import pandas as pd, numpy as np
from fractions import Fraction
df = pd.read_csv('/home/khanhtg/Documents/VulGuardVN/VulGuardVN-v1/outputs/runseed_metrics.csv')
cols = ['test_samples','accuracy','precision','recall','f1','prefilter_roc_auc','prefilter_pr_auc','llm_call_ratio']
print("== mean / SD (ddof=1) per dataset over 25 rows")
for ds, g in df.groupby('dataset'):
    print(ds, {c: (round(g[c].mean(),4), round(g[c].std(ddof=1),4)) for c in cols})
    print('   min/max', {c: (g[c].min(), g[c].max()) for c in ['test_samples','recall','f1','llm_call_ratio']})
print("== test_samples variation within the same seed (should be constant if split is seed-deterministic)")
for ds, g in df.groupby('dataset'):
    print(ds, g.groupby('seed')['test_samples'].agg(lambda s: sorted(s.tolist())).to_dict())
print("== repeated exact values (value: count) for prefilter_pr_auc / llm_call_ratio")
for ds, g in df.groupby('dataset'):
    vc = g['prefilter_pr_auc'].value_counts(); print(ds, 'pr_auc repeats', vc[vc>1].to_dict())
    vc = g['llm_call_ratio'].value_counts(); print(ds, 'llm_ratio repeats', vc[vc>1].to_dict())
    vc = g['recall'].value_counts(); print(ds, 'recall repeats', vc[vc>1].to_dict())
print("== per-seed means (average over 5 repetitions) and SD of the 5 seed means")
for ds, g in df.groupby('dataset'):
    m = g.groupby('seed')['f1'].mean(); print(ds, m.round(4).to_dict(), 'SD of seed means', round(m.std(ddof=1),4))
# ReVeal summary integer check
print("== integer confusion matrices consistent with v1 ReVeal summary (n=2274, acc=0.8491644678979772, P=0.5447053675612601, R=0.5)")
n=2274; acc=0.8491644678979772; P=0.5447053675612601; R=0.5
correct = acc*n; print('acc*n =', correct)
sols=[]
for pos in range(2, n, 2):
    tp = pos//2; tn = round(correct) - tp; fp = n - pos - tn
    if tn < 0 or fp < 0 or tp+fp==0: continue
    if abs(tp/(tp+fp) - P) < 5e-7: sols.append((pos,tp,fp,tn))
print('solutions (pos,tp,fp,tn):', sols)
print('P as fraction (denominator<=3000):', Fraction(P).limit_denominator(3000))
# with 230 positives (HF test) recall 0.5 => TP=115
print('if pos=230 -> TP=115, TP+FP would be', 115/P)
# BigVul summary check n=21709
print("== BigVul summary: P=0.335,R=0.5 -> F1", 2*0.335*0.5/(0.835), " CSV seed42 rep1 P=0.3342,R=0.5022 -> F1", 2*0.3342*0.5022/(0.3342+0.5022))
