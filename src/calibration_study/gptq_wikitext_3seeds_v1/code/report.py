"""Verify source results and summarize the three fixed calibration draws. No inference."""
import json, hashlib, math, statistics, sys, os
from pathlib import Path
from itertools import product
R=Path('/content/drive/MyDrive/AWQ_Final_Project')
S=R/'calibration_study'
O=S/'gptq_wikitext_3seeds_v1'
SEEDS=(42,123,456)
METRICS=('wikitext','biomedical','acc_norm','acc')
def read(p):return json.loads(p.read_text())
def ck(ok,m):
    if not ok:raise ValueError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def directory(seed):return S/'gptq_wiki42_v1' if seed==42 else O/f'seed_{seed}'
def verify(seed):
    path=directory(seed)
    result=read(path/'comparison.json');s=result['protocol'];fp=result['fingerprint']
    ck(digest(s)==fp and s==read(path/'protocol.json') and s['seed']==seed,'Result/seed identity differs')
    ck(sha(O/'code'/('seed42.py' if seed==42 else 'repeat.py'))==s['runner_sha256'],'Worker identity differs')
    saved=read(S/'piqa_matched_seeds_v1/piqa_matched_comparison.json');mp=saved['protocol']
    ck(mp['fingerprint']==digest(mp['settings'])==s['matched'] and s['runtime']==mp['settings']['runtime'],'Runtime or comparison mismatch')
    draw=mp['settings']['wiki_checkpoints'][str(seed)]
    ck(s['calibration_hash']==draw['calibration']['tokens_sha256'] and draw['calibration']['seed']==seed,'Draw differs')
    prep=read(S/'piqa_v1/prepared.json')
    ck(s['piqa']==prep['fingerprint']==digest(prep['settings']) and digest(prep['examples'])==prep['settings']['encoded_examples_sha256'],'Question set differs')
    pred=read(path/'piqa_predictions.json'); pp=read(path/'ppl.json')
    ck(pred['complete'] and pred['mode']==f'gptq_seed{seed}' and pred['fingerprint']==pp['fingerprint']==fp and pred['runtime']==s['runtime'],'Incomplete or stale scores')
    rows=result['rows']; ref=read(S/'piqa_v1/piqa_comparison.json')
    origin=read(S/'domain_comparison_seed42.json')
    for name,dk,pk in [('FP16','FP16','fp16'),('RTN','RTN_4bit','rtn')]:
        for k in METRICS:
            want=origin['rows'][dk][k+'_perplexity'] if k in METRICS[:2] else ref['rows'][pk][k]
            ck(rows[name][k]==want,'Fixed reference changed')
    if seed==42:awqp={k:origin['rows']['AWQ_WikiText_seed42'][k+'_perplexity'] for k in METRICS[:2]}
    else:
        rec=read(S/f'repeats_v1/wikitext_seed{seed}/domain_evaluation.json')
        ck(rec['awq_fingerprint']==draw['fingerprint'] and rec['settings']['calibration']==draw['calibration'] and rec['settings']['evaluation_protocol']==s['eval_protocol'],'Wrong AWQ PPL run')
        awqp={k:rec['results'][k]['perplexity'] for k in METRICS[:2]}
    for k,prefix in [('wikitext','wiki'),('biomedical','biomedical')]:
        val=pp['results'][k]
        ck(val['scored_tokens']==s['eval_protocol'][prefix+'_scored_tokens'] and val['perplexity']==rows['GPTQ'][k] and math.isfinite(val['perplexity']) and val['perplexity']>0 and rows['AWQ'][k]==awqp[k],'PPL mismatch')
    apath=S/('piqa_v1/full_awq/predictions.json' if seed==42 else f'piqa_matched_seeds_v1/wikitext_seed{seed}/predictions.json')
    aw=read(apath)
    ck(aw['complete'] and aw['runtime']==s['runtime'] and aw['mode']==('full_awq' if seed==42 else f'awq_wikitext_seed{seed}'),'Incomplete or wrong AWQ predictions')
    exp=[v for v in saved['per_seed'] if v['calibration']=='WikiText AWQ' and v['seed']==seed]
    ck(len(exp)==1 and exp[0]['questions']==1838,'Missing matched AWQ reference')
    n=len(prep['examples']);ck(n==len(aw['predictions'])==len(pred['predictions'])==1838,'Invalid PIQA counts')
    paired={}
    for k in ('acc','acc_norm'):
        counts=[0,0,0,0]
        for x,y,q in zip(aw['predictions'],pred['predictions'],prep['examples']):
            ck(all(x[field]==y[field]==q[field] for field in ('index','question_sha256','label')),'PIQA question mismatch')
            a=x['prediction_'+k]==q['label'];b=y['prediction_'+k]==q['label']
            ck(a==x['correct_'+k] and b==y['correct_'+k],'Incorrect scoring')
            counts[2*int(a)+int(b)]+=1
        bothwrong,gonly,aonly,both=counts
        ck(abs(100*(both+aonly)/n-exp[0][k+'_percent'])<1e-8 and abs((both+aonly)/n-rows['AWQ'][k])<1e-10 and (both+gonly)/n==rows['GPTQ'][k]==pred['metrics'][k],'Accuracy mismatch')
        paired[k]=dict(both_wrong=bothwrong,GPTQ_only=gonly,AWQ_only=aonly,both_correct=both)
    return result,paired
def table(data):
    summary={};deltas={}
    for name in ('FP16','RTN','AWQ','GPTQ'):
        summary[name]={}
        for k in METRICS:
            v=[r['rows'][name][k]*(100 if k.startswith('acc') else 1) for r in data]
            if name in ('FP16','RTN'):
                ck(len(set(v))==1,'Fixed baseline changed');summary[name][k]={'fixed':v[0]}
            else:summary[name][k]={'mean':statistics.mean(v),'sample_sd':statistics.stdev(v)}
    for k in METRICS:
        v=[(r['rows']['GPTQ'][k]-r['rows']['AWQ'][k])*(100 if k.startswith('acc') else 1) for r in data]
        deltas[k]=dict(by_seed=dict(zip(map(str,SEEDS),v)),mean=statistics.mean(v),sample_sd=statistics.stdev(v))
    return summary,deltas
def main():
    data=[]; pairs={};common=None
    for seed in SEEDS:
        r,p=verify(seed);control={k:v for k,v in r['protocol'].items() if k not in ('seed','calibration_hash','runner_sha256')}
        if common is None:common=control
        ck(control==common,'A non-seed setting changed');data.append(r);pairs[str(seed)]=p
    ck(len({r['protocol']['calibration_hash'] for r in data})==3,'Duplicated calibration draw')
    summary,deltas=table(data)
    report=dict(seeds=list(SEEDS),common=common,per_seed={str(s):r for s,r in zip(SEEDS,data)},summary=summary,GPTQ_minus_AWQ=deltas,paired_questions=pairs,units='Per-seed rows store accuracy as fractions. Summary uses percent; paired differences use percentage points. SD is across three calibration draws on fixed test sets.')
    dest=O/'comparison.json'
    if dest.exists():ck(read(dest)==report,'A different final report exists; preserved.')
    else:
        tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False));tmp.replace(dest)
    print('\nCOMPLETE — matched GPTQ vs AWQ, all three seeds')
    print('Method | WikiText PPL | Biomedical PPL | PIQA normalized (%) | PIQA raw (%)')
    for name,cols in summary.items():
        print(name+' | '+' | '.join(f"{x['fixed']:.4f}" if 'fixed' in x else f"{x['mean']:.4f} ± {x['sample_sd']:.4f}" for x in cols.values()))
    print('GPTQ minus AWQ, seeds 42 / 123 / 456 (lower favors GPTQ for PPL; higher favors GPTQ for accuracy):')
    for k,v in deltas.items():print(k, ' / '.join(f'{t:+.4f}' for t in v['by_seed'].values()))
    print('Saved:',dest)
if __name__=='__main__':main()
