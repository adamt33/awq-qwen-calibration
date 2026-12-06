"""Protocol and statistics. This file does not import PyTorch or open an HF connection."""
import hashlib
import json
import math
import statistics as st
from pathlib import Path

MODEL = 'Qwen/Qwen2.5-3B'
REV = '3aab1f1954e9cc14eb9509a215f9e5ca08227a9b'
OLD_REV = '8faed761d45a263340a0528343f099c05c9a4323'
TOKENIZER_PROOF = '2dc9fd24fef5bc6d04a0560ee89362ba5b4ee47e171b53e4287cc6726237de6f'
SHARDS = {'model-00001-of-00002.safetensors':'f9558df91d3b89b4826e4db37439edb52f1d62a4fd602685013e7ca6b9f60f8f',
          'model-00002-of-00002.safetensors':'51410930d5cf19a998fdb17ef0c46e4d9ace72c97a975a3331395a8a500f5edb'}
SEEDS = (42, 123, 456)
ARMS = ('full20','fixed8')
ORDER = {42:ARMS, 123:ARMS[::-1], 456:ARMS}
POLICY = {'full20':'full20', 'fixed8':'uniform8'}
INDICES = {'full20':list(range(20)), 'fixed8':[0,3,5,8,11,14,16,19]}
SCOPES = ('attention_input','mlp_input','mlp_output')
PROJECTIONS = {'self_attn.'+n+'_proj' for n in ('q','k','v','o')} | {'mlp.'+n+'_proj' for n in ('gate','up','down')}
CAL_HASH = {42:'e9a00470de324250b1e59a17e5c2252e5f28b95c7e63b2627586cae1178bc55b',
            123:'44670cb1c8301878e678106c89f8caf658c1eae0a09fa00accd0f761affc12f8',
            456:'ccffba548f33de7d3ec938327fed0528ecc8c464bceb61ff23c4ac5bdeebbdd7'}
DOMS = ('wikitext','biomedical')
N = {'wikitext':299077,'biomedical':159293}
TEST_HASH = {'wikitext':'8ffcee84dd4b684ec631cb52845e18c9c181ce6fdb8b26d65a4ffdc3d35fbda3',
             'biomedical':'35bb2945b7108f5323701fccd610b533cf4f5b8f11acf0b4b4148a31b5de7d81'}
NQ = 1838
PIQA_HASH = '5cee87a205c42a5caa3c3e2cfe7668528213cf6a067b662eb69d66a9f787e056'
RAW_PIQA = {'valid.jsonl':'93503cc97c679e459b065c3d13e848282e44b2a25213985bed3e5d458abef72d',
            'valid-labels.lst':'b4192dc3a2a0363d9d60ccf79800cbbe2f32ebb17726efdde6970e0b8131bceb'}
REPS, RNG_SEED = 20000, 14203
SRC = ('run_study.py','design.py','awq_method.py','compute_io.py','score_io.py')

def ck(ok, why):
    if not ok: raise RuntimeError(why)

def sig(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def sha(path):
    with Path(path).open('rb') as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(4*1024**2),b''): h.update(chunk)
    return h.hexdigest()

def read(p):
    ck(p.is_file(),f'Missing: {p}')
    return json.loads(p.read_text(encoding='utf-8'))

def write(p, s):
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp')
    tmp.write_text(s,encoding='utf-8'); tmp.replace(p)

def put(p,v):
    write(p,json.dumps(v,indent=2,allow_nan=False)+'\n')

def freeze(p,v):
    if p.exists():
        prev=read(p)
        if prev!=v:
            changed=(sorted(k for k in set(prev)|set(v) if prev.get(k)!=v.get(k))
                     if isinstance(prev,dict) and isinstance(v,dict) else ['contents'])
            raise RuntimeError(f'Existing {p.name} differs in {changed}. Do not mix experiments or delete completed runs.')
    else: put(p,v)

def ms(values):
    vals=list(values)
    return {'mean':st.mean(vals),'sample_sd':st.stdev(vals)}

def original_protocol(comparison):
    p=comparison['protocol']; e=p['evaluation_protocol']
    ck((p['model'],p['revision'],p['source_revision'],p['tokenizer_sha'])==(MODEL,REV,OLD_REV,TOKENIZER_PROOF),
       'The earlier 3B report does not certify the expected checkpoint/tokenizer pair.')
    ck(p['seeds']==list(SEEDS) and p['group_size']==128 and p['quantized_projections']==252 and
       p['calibration_sequences']==128 and p['calibration_length']==512 and
       p['calibration_hashes']=={str(s):CAL_HASH[s] for s in SEEDS},'Prior 3B calibration protocol differs.')
    ck(e['context_length']==1024 and e['stride']==512 and e['add_special_tokens'] is False and e['text_separator']=='\n\n'
       and e['wiki_split']=='test','Prior token scoring protocol differs.')
    for d in DOMS:
        k='wiki' if d=='wikitext' else d
        ck(e[k+'_tokens_sha256']==TEST_HASH[d] and e[k+'_scored_tokens']==N[d],'Test data identity differs: '+d)
    return p

def validate_blocks(blocks,arm):
    ck(len(blocks)==36,'Expected all 36 Qwen2.5-3B blocks.')
    traces=[]
    for i,b in enumerate(blocks):
        ck(b['block']==i and set(b['scale_search'])==set(SCOPES),'Unexpected block or scale locations.')
        ck(math.isfinite(b['elapsed_seconds']) and 0<b['scale_seconds']<=b['elapsed_seconds'] and
           0<=b['scaling_relative_rms']<=.02,'Invalid block timing or scaling-equivalence check.')
        for name in SCOPES:
            z=b['scale_search'][name]; hist=z['history']
            ck([h['alpha'] for h in hist]==[i/20 for i in INDICES[arm]] and
               all(math.isfinite(h['mse']) and h['mse']>=0 for h in hist),'Wrong search grid or nonfinite loss.')
            best=min(hist,key=lambda v:(v['mse'],v['alpha']))
            ck(z['alpha']==best['alpha'] and z['selected_mse']==best['mse'],'Selected scale is not the best tested.')
            traces.append(z)
    return traces

def core_stats(rows):
    by_seed={}; stats={}
    for s in SEEDS:
        a,b=(rows[str(s)][k] for k in ARMS)
        deltas={d:100*(b['ppl'][d]/a['ppl'][d]-1) for d in DOMS}
        by_seed[str(s)]={'active_time_saved_pct':100*(1-b['active_seconds']/a['active_seconds']),
                         'fixed_minus_full_ppl_percent':deltas,
                         'passes':{d:b['ppl'][d]<=1.01*a['ppl'][d] for d in DOMS}}
    for a in ARMS:
        stats[a]={k:ms(rows[str(s)][a][k] for s in SEEDS) for k in ('scale_seconds','active_seconds')}
        stats[a].update({d:ms(rows[str(s)][a]['ppl'][d] for s in SEEDS) for d in DOMS})
    return {'mean_and_sample_sd':stats,'paired':by_seed,
            'mean_paired_active_time_saved_pct':st.mean(v['active_time_saved_pct'] for v in by_seed.values()),
            'faster_on_each_seed':all(v['active_time_saved_pct']>0 for v in by_seed.values()),
            'ppl_checks_passed':sum(sum(z['passes'].values()) for z in by_seed.values()),'ppl_checks_total':6}

def contrast(full, fixed, n_questions=NQ, reps=REPS):
    import numpy as np
    x=np.asarray(full);y=np.asarray(fixed)
    ck(x.shape==y.shape==(len(SEEDS),n_questions) and all(np.isin(a,[0,1]).all() for a in (x,y)),
       'Expected three aligned rows of binary correctness.')
    diff=y.astype(np.int8)-x.astype(np.int8)
    per_question=diff.mean(axis=0); random=np.random.default_rng(RNG_SEED); boot=np.empty(reps)
    for i in range(0,reps,128):
        n=min(128,reps-i); ix=random.integers(0,n_questions,size=(n,n_questions))
        boot[i:i+n]=100*per_question[ix].mean(axis=1)
    return {'mean_difference_pp':float(100*per_question.mean()),
            'paired_95pct_question_interval_pp':np.percentile(boot,[2.5,97.5]).tolist(),
            'by_seed':{str(s):{'wins':int((d>0).sum()),'losses':int((d<0).sum()),
                               'net_correct':int(d.sum()),'difference_pp':float(100*d.mean())}
                       for s,d in zip(SEEDS,diff)}}
