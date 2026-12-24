"""Local-only audit of the 326 frozen source alignments. No network, model, or code output."""
from pathlib import Path
import hashlib, json, csv, io, re, argparse, collections
from zipfile import ZipFile
from text_rules import parse_patch, reverse_apply, norm, all_definitions, spans, observe

RAW='0a3b2d561dc6280e53795886ede727d0045c016d083905ba3e9ce384a7eab246'
PIN={'source_rule.json':'3791542e12759f95f04fa4fc1ad5a47c5293e4e3b86aaf5165b58902ffc8ad17',
     'source_check.csv':'994f49494c7d9a740cae1e61679e482cd16c42db89812c3c2ffbda10bdc4bf4b',
     'cues_filled.csv':'b49aa2a9436b357b3e985765af379da347528a3cf5345929cf483237220071c1'}
RULES=('file','intersecting_hunks','within_span')
def sha(b):return hashlib.sha256(b).hexdigest()
def check(ok,why):
    if not ok:raise ValueError(why)

def load_inputs(archive,functions):
    buf=functions.read_bytes()
    check(sha(buf)==RAW,'Use original R3.1 function.json')
    fixed=json.loads(buf)
    with ZipFile(archive) as z:
        data={}
        for name,digest in PIN.items():
            b=z.read('R4_TONG_HOP/2_R4_CPU/r3_work/duoi52/'+name)
            check(sha(b)==digest,'Wrong R4 archive: '+name)
            data[name]=b.decode('utf-8-sig')
    rs={int(r['id']):r for r in json.loads(data['source_rule.json'])}
    pilot={int(r['id']) for r in csv.DictReader(io.StringIO(data['source_check.csv']))}
    old={int(r['idx']):r for r in csv.DictReader(io.StringIO(data['cues_filled.csv']))}
    check(len(rs)==326 and rs.keys()==old.keys() and len(pilot)==24 and pilot<=rs.keys(),'Incorrect cohort')
    return fixed,rs,pilot,old

def added_lines(hunks,a,b):
    file_set=set()
    hunk_set=set()
    span_set=set()
    for _,_,first,count,lines in hunks:
        intersect=first<=b and first+max(count,1)-1>=a
        cur=first
        for line in lines:
            if line.startswith('+') and line[1:].strip():
                text=line[1:].strip()
                file_set.add(text)
                if intersect:hunk_set.add(text)
                if a<=cur<=b:span_set.add(text)
            if line[0] in ' +':cur+=1
    return dict(zip(RULES,[file_set,hunk_set,span_set]))

def unique_match(header,files,post_text):
    """Only candidate counts and same-file agreement enter mapping. Do not inspect stored body or rule outputs here."""
    pre_hits=[]
    post_hits=[]
    incomplete=False
    considered=0
    for path,hunks in files.items():
        if not re.search(r'\.(c|h|cc|cpp|inc|S)$',path):continue
        considered+=1
        post=post_text(path)
        if not post:
            incomplete=True
            continue
        if any(sum(l[0] in ' -' for l in lines)!=n0 or sum(l[0] in ' +' for l in lines)!=n1
               for _,n0,_,n1,lines in hunks):
            incomplete=True
            continue
        pre=reverse_apply(post,hunks)
        if pre is None:
            incomplete=True
            continue
        pre_hits.extend((path,d) for d in all_definitions(pre,header))
        post_hits.extend((path,a,b) for a,b in spans(post,header))
    counts=dict(files=considered,pre_candidates=len(pre_hits),post_candidates=len(post_hits))
    if incomplete:return 'incomplete_cache_or_patch',counts,None
    if not considered:return 'no_eligible_files',counts,None
    if not pre_hits:return 'no_pre',counts,None
    if len(pre_hits)>1:return 'multiple_pre',counts,None
    if not post_hits:return 'no_post',counts,None
    if len(post_hits)>1:return 'multiple_post',counts,None
    if pre_hits[0][0]!=post_hits[0][0]:return 'different_files',counts,None
    return 'unique',counts,(pre_hits[0][1],files[pre_hits[0][0]],*post_hits[0][1:])

def evaluate(stored,match):
    original,hunks,a,b=match
    pre=norm(original)
    observed=observe(stored,pre)
    result=dict(observed=observed)
    for rule,drop in added_lines(hunks,a,b).items():
        predicted=[s for s in pre if s not in drop]
        result[rule+'_delete']=int(len(predicted)<len(pre))
        result[rule+'_exact']=int(predicted==stored)
    return result

def summarize(rows):
    output=[]
    for subset,exclude in [('all',None),('without_pilot','pilot'),('without_pilot_commits','pilot_commit')]:
        for group in ('cue','control'):
            pool=[r for r in rows if r['group']==group and not (exclude and r[exclude])]
            keep=[r for r in pool if r['status']=='unique']
            for rule in RULES:
                changed=[r for r in keep if r['observed']!='unchanged']
                original=[r for r in keep if r['observed']=='unchanged']
                deletion=[r for r in changed if r['observed']=='deletion']
                output.append(dict(subset=subset,group=group,rule=rule,eligible=len(pool),unique=len(keep),
                   excluded=len(pool)-len(keep),unchanged=len(original),changed=len(changed),
                   exact_of_changed=sum(r[rule+'_exact'] for r in changed),deletion_only=len(deletion),
                   other=len(changed)-len(deletion),exact_of_deletion=sum(r[rule+'_exact'] for r in deletion),
                   tp=sum(r[rule+'_delete'] for r in deletion),fn=sum(1-r[rule+'_delete'] for r in deletion),
                   fp=sum(r[rule+'_delete'] for r in original),tn=sum(1-r[rule+'_delete'] for r in original)))
    return output

def run(archive,functions,cache,out):
    check(cache.is_dir() and not out.exists(),'Provide the old cache directory and a fresh output folder')
    data,rs,pilot,old=load_inputs(archive,functions)
    used={}
    def load(key):
        check(Path(key).name==key and not any(c in key for c in ('/','\\',':')),'Invalid cache key')
        path=cache/key
        if not path.is_file():return ''
        check(path.resolve().is_relative_to(cache.resolve()),'External path')
        b=path.read_bytes()
        used[key]=sha(b)
        return b.decode('utf8','replace')
    seen={(rs[i]['project'],rs[i]['commit']) for i in pilot}
    result=[]
    for i,r in sorted(rs.items()):
        rec=data[i]
        pair=rec['project'],rec['commit_id']
        check(pair==(r['project'],r['commit']),'Commit mismatch')
        key='_'.join(pair)
        tag='cue' if old[i]['cohort'].startswith('cue_') else 'control'
        row=dict(idx=i,group=tag,pilot=int(i in pilot),pilot_commit=int(pair in seen),old_located=old[i]['located'])
        patch=load(key+'.patch')
        if not patch:
            row.update(status='missing_patch')
        else:
            def post(path):
                raw=load(key+'_'+path.replace('/','__'))
                if raw:return raw.replace('\r\n','\n').split('\n')
            text=rec['func'].split('\n')
            header=next((s for s in text if s.strip()),'')
            status,counts,match=unique_match(header,parse_patch(patch),post)
            row.update(status=status,**counts)
            if match is not None:
                row.update(evaluate(norm(text),match))
                before=old[i]
                if before['located']=='1':
                    row['agrees_old']=int(row['observed']==before['observed'] and
                     all(str(row[x+'_'+k])==before[y+'_'+k] for x,y in [('file','file'),('intersecting_hunks','function')] for k in ('exact','delete')))
        result.append(row)
    status=dict(collections.Counter(r['status'] for r in result))
    out.mkdir(parents=True)
    for name,records in [('counts',summarize(result)),('mapping',result)]:
        with (out/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
            fields=list(dict.fromkeys(k for row in records for k in row))
            w=csv.DictWriter(f,fieldnames=fields)
            w.writeheader()
            w.writerows(records)
    audit=dict(status=status,files_read=len(used),cache_digest=sha(json.dumps(used,sort_keys=True).encode()),
               conflicts=sum(1 for r in result if r.get('agrees_old')==0),
               selection='Post hoc restriction to unique pre and post mappings in the same file, without rule fit.',
               inputs=PIN)
    (out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n',encoding='utf8')
    check(status.get('unique',0)>0,'NO UNIQUE PAIRS. Check cache and status counts. Do not interpret zeros.')
    print('UNIQUE_AUDIT',status,'conflicts',audit['conflicts'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ['zip','functions','cache','out']:p.add_argument('--'+arg,required=True,type=Path)
    a=p.parse_args()
    run(a.zip,a.functions,a.cache,a.out)
