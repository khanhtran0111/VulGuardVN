"""CPU statistics for the archived R4_TONG_HOP.zip. Never load or execute archived code."""
import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
from zipfile import ZipFile
import numpy as np

ROOT = 'R4_TONG_HOP/2_R4_CPU/'
BV_PLAN = '75f49855171542dd57aca4bbd340388cf9644a2e25898b924b7b5b7ec30e20b6'
BV_IDS = 'f45c1cbbc3f170e7ee94ca987ad4f4d051cc4324dd06c9cacfd2bebe206918fa'


def check(ok, why):
    if not ok:
        raise ValueError(why)


def digest(b):
    return hashlib.sha256(b).hexdigest()


def auc(ids, labels, scores):
    pairs = sorted((float(scores[i]), labels[i]) for i in ids)
    check(all(math.isfinite(v) and y in (0, 1) for v, y in pairs), 'invalid class or score')
    p = sum(y for _, y in pairs)
    check(0 < p < len(pairs), 'one class')
    lower_negatives = 0
    wins = 0.0
    for _, ties in itertools.groupby(pairs, key=lambda a: a[0]):
        y = [v for score, v in ties]
        pos = sum(y)
        neg = len(y)-pos
        wins += pos * (lower_negatives + neg/2)
        lower_negatives += neg
    return wins/(p*(len(pairs)-p))


class Tables:
    def __init__(self, archive):
        self.archive = archive
        self.hashes = {}

    def read(self, name):
        b = self.archive.read(ROOT+name)
        self.hashes[name] = digest(b)
        return b

    def rows(self, name):
        return list(csv.DictReader(io.StringIO(self.read(name).decode('utf-8-sig'))))

    def keyed(self, name, col='id'):
        items = self.rows(name)
        result = {r[col]: r for r in items}
        check(len(result) == len(items), 'duplicate ID in '+name)
        return result

    def scores(self, dataset, seed, job):
        if dataset == 'r3b':
            name = f'R3b/ket_qua/runs/s{seed}/'
            lock = 'R3b/locks/bigvul_r3b.lock.json'
        else:
            name = f'R3/{dataset}/R3_work/runs/{dataset}/s{seed}/{job}/'
            lock = f'R3/{dataset}/R3_work/reports/{dataset}/{dataset}.lock.json'
        done = json.loads(self.read(name+'done.json'))
        identity = done.get('identity', done)
        check(identity['seed'] == seed and identity['lock_sha256'] == digest(self.read(lock)), 'lock mismatch')
        d = self.keyed(name+'scores.csv')
        check(self.hashes[name+'scores.csv'] == done['scores_sha256'], 'scores hash mismatch')
        return d


def cue_tables(t, meta):
    pilot = t.keyed('r3_work/duoi52/source_check.csv')
    rule = t.keyed('r3_work/duoi52/source_rule.csv')
    observed = t.keyed('R4_cpu/devign_cues/filled.csv', 'idx')
    check(set(pilot) <= set(rule) == set(observed) <= set(meta), 'source IDs')
    check((len(pilot), len(observed)) == (24, 326), 'sample counts')
    for i, row in observed.items():
        if row['located'] == '1':
            check((row['observed'] == 'unchanged') == (rule[i]['equal_pre'] == 'True'), 'conflicting source status')
            check((row['file_exact'] == '1') == (rule[i]['equal_rule'] == 'True'), 'file-level match differs')
    marked_commits = {meta[i]['du_an_commit'] for i in pilot}
    linked = {i for i in observed if meta[i]['du_an_commit'] in marked_commits}
    out = []
    for method, removed in [('all',set()),('without_pilot_ids',set(pilot)),('without_pilot_commits',linked)]:
        for group, cue in [('flagged',True),('controls',False)]:
            pool = [r for i,r in observed.items() if i not in removed and r['cohort'].startswith('cue_')==cue]
            rows = [r for r in pool if r['located']=='1']
            same = [r for r in rows if r['observed']=='unchanged']
            changed = [r for r in rows if r['observed'] in ('deletion','other')]
            deleted = [r for r in changed if r['observed']=='deletion']
            check(len(same)+len(changed)==len(rows),'unrecognized observation')
            for name in ('file','function'):
                def count(suffix, sub):
                    vals = [r[name+'_'+suffix] for r in sub]
                    check(set(vals)<=set('01'),'incomplete prediction')
                    return sum(map(int,vals))
                out.append(dict(sample=method, group=group, rule=name, planned=len(pool),located=len(rows),
                           unchanged=len(same),false_delete=count('delete',same),changed=len(changed),
                           exact_changed=count('exact',changed),deletion_only=len(deleted),
                           exact_deletion_only=count('exact',deleted),other=len(changed)-len(deleted),
                           denominator_2x2=len(deleted)+len(same),pred_yes_deletion=count('delete',deleted)))
    return out


def devign(t, meta):
    y = {i:int(r['nhan']) for i,r in meta.items()}
    donors = {i for i,r in meta.items() if r['co_donor_cung_commit']=='1'}
    check((len(y),sum(y.values()),len(donors))==(2732,1255,1185),'Devign counts')
    rows = []
    report = t.rows('R3/devign/R3_work/reports/devign/summary.csv')
    for seed in (43,44):
        vals = {}
        for job in ('raw','cx_c','cx_e','flip_c','flip_e'):
            d=t.scores('devign',seed,job)
            check(set(d)==set(meta),'Devign scores IDs')
            vals[job]={i:r[job] for i,r in d.items()}
            if job=='raw':
                vals['lf']={i:r['lf'] for i,r in d.items()}
        raw=auc(meta,y,vals['raw'])
        lf=auc(meta,y,vals['lf'])
        diffs=[]
        for cohort, ids in [('donor',donors),('no_donor',set(meta)-donors)]:
            fx=lambda j:auc(ids,y,vals[j])
            dcx=fx('cx_e')-fx('cx_c')
            dflip=fx('flip_e')-fx('flip_c')
            diffs.append(dcx-dflip)
            for label,estimate in [('D',diffs[-1]),('delta_cx',dcx),('delta_flip',dflip)]:
                rec,=[r for r in report if r['aggregation']==str(seed) and r['cohort']==cohort and r['contrast']==label and r['metric']=='roc_auc']
                check(abs(float(rec['estimate'])-estimate)<1e-12,'Devign contrast mismatch')
        rows.append(dict(seed=seed,raw=raw,lf=lf,raw_minus_lf=raw-lf,D_donor=diffs[0],
                         D_no_donor=diffs[1],D_gap=diffs[0]-diffs[1]))
    rows.append(dict(seed='mean_43_44', **{k:sum(r[k] for r in rows)/2 for k in rows[0] if k!='seed'}))
    return rows


def bigvul(t, design):
    base='R4_cpu/bigvul_405/'
    audit=json.loads(t.read(base+'audit_full/audit.json'))
    a=t.rows(base+'roles_replayed.csv')
    key=lambda r:r['project']+':'+r['commit']
    keys=sorted(map(key,a))
    sampled=set(np.random.default_rng(42).choice(keys,size=len(keys)//10,replace=False))
    check(len(a)==len(set(keys))==4058 and len(sampled)==405,'Big-Vul key count')
    commits=t.rows(base+'audit_full/test_commits.csv')
    check(sampled=={key(r) for r in a if r['role']=='test'}==set(map(key,commits)),'commit mismatch')
    check(len(commits)==405 and sum(int(r['n_anchors']) for r in commits)==20271,'anchor counts')
    check(audit['expected_roles_sha256']==t.hashes[base+'roles_replayed.csv'],'roles hash mismatch')
    y=None
    if design:
        check(digest(design.read_bytes())==BV_PLAN,'use original Big-Vul R2 locked design.json')
        rows=json.loads(design.read_bytes())['rows']
        y={str(r['id']):int(r['label']) for r in rows}
        check(len(y)==len(rows)==20271 and sum(y.values())==864,'Big-Vul label mismatch')
    result=[]
    report=t.rows('R3b/ket_qua/report/summary.csv')
    for seed in (43,44):
        raw=t.scores('bigvul',seed,'raw')
        cx=t.scores('bigvul',seed,'cx')
        edits=t.scores('r3b',seed,'')
        check(len(raw)==20271 and set(raw)==set(cx)==set(edits),'Big-Vul IDs')
        check(digest(json.dumps(sorted(raw),separators=(',',':')).encode())==BV_IDS,'Big-Vul anchor digest differs')
        if y is not None:
            check(set(y)==set(raw),'label IDs')
        check(all(float(edits[i]['raw'])==float(raw[i]['raw']) for i in raw),'raw logits differ')
        short={i for i,r in raw.items() if all(int(r[k+'__length'])<=512 for k in ('raw','trail','lead','both'))}
        check(len(short)==17923,'never-truncated sample')
        for variant in ('wsline','dedent','flat'):
            more=sum(int(r[variant+'__length'])>int(r['raw__length']) for r in edits.values())
            changed=sum(int(r[variant+'__changed']) for r in edits.values())
            cut=sum(int(edits[i][variant+'__length'])>512 for i in short)
            identical=all(float(r[variant])==float(r['raw']) for r in edits.values() if r[variant+'__changed']=='0')
            entry=dict(seed=seed,edit=variant,n=len(edits),changed=changed,longer=more,never_cut_n=len(short),
                       new_overflow=cut,unchanged_token_scores_equal=identical)
            if y is not None:
                for cohort,ids in [('all',raw),('never_cut',short)]:
                    rec,=[r for r in report if r['cohort']==cohort and r['metric']=='roc_auc' and r['aggregation']==str(seed) and r['contrast']=='raw_minus_'+variant]
                    for tag, col in [('raw','left'),(variant,'right')]:
                        value=auc(ids,y,{i:r[tag] for i,r in edits.items()})
                        check(abs(value-float(rec[col]))<1e-12,'Big-Vul AUC differs')
                        entry[cohort+'_'+col]=value
            result.append(entry)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zip',type=Path,required=True)
    p.add_argument('--design',type=Path)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    check(not a.out.exists(),'Choose a fresh output directory')
    with ZipFile(a.zip) as z:
        t=Tables(z)
        meta=t.keyed('r3_work/bo_sung/ca_ba_seed/devign_test_2732_diem_va_co.csv','id_trong_function_json')
        tables=dict(cues=cue_tables(t,meta),devign=devign(t,meta),bigvul=bigvul(t,a.design))
        a.out.mkdir(exist_ok=False,parents=True)
        for stem,rows in tables.items():
            with (a.out/(stem+'.csv')).open('x',encoding='utf8',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        report=dict(inputs=t.hashes,python_numpy=np.__version__,bigvul_auc_verified=bool(a.design),
                    bigvul_405_from_archived_keys=True,source_text_rechecked=False,
                    note='No refit, no upstream retrieval. Confidence intervals not recalculated. Post hoc sensitivity.')
        (a.out/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf8')
    print('ARCHIVE_CHECK_DONE',a.out)

if __name__=='__main__':
    main()
