"""Repeat the original component ablation on the two existing WikiText draws."""
from pathlib import Path
import hashlib, importlib.util, json, math, os, statistics, sys, gc
ROOT = Path('/content/drive/MyDrive/AWQ_Final_Project')
STUDY = ROOT / 'calibration_study'
OUT = STUDY / 'component_ablation_repeats_v1'
SRC = OUT / 'code'
PACK = ROOT / 'awq_seed42/packed_storage_v1'
MATCH = STUDY / 'piqa_matched_seeds_v1/piqa_matched_comparison.json'
OLD = STUDY / 'ablation_v1/scaling_clipping_ablation.json'
MODES = ('scaling_only','clipping_only')
DOMAINS = ('wikitext','biomedical')
SEEDS = (42,123,456)
AH = '63ab2040c75dad2ffc5b4502f9aabd589f2504e79be0a35fea276a0b65654dc7'
MH = '0ff938f2183de75f9686d5112395e63825a8a5d25af4059434070b1c2b54fa41'
def ck(ok,msg):
    if not ok: raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
def mod(name,path,h):
    ck(sha(path)==h, f'Source changed: {path}')
    spec=importlib.util.spec_from_file_location(name,path)
    x=importlib.util.module_from_spec(spec); spec.loader.exec_module(x); return x
def helpers():
    a=mod('saved_ablation',SRC/'original_ablation.py',AH)
    m=mod('saved_matched',STUDY/'run_piqa_matched_seeds.py',MH)
    r=mod('saved_repeat',STUDY/'run_awq_repeats.py',a.REPEAT_SHA)
    return a,m,r
def mkdir_json(p,obj):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.json.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(p)
def immutable(p,obj):
    if p.exists(): ck(read(p)==obj,f'Existing settings differ: {p}. No results overwritten.')
    else: mkdir_json(p,obj)
def full(seed):return STUDY/f'repeats_v1/wikitext_seed{seed}'
def paths(seed,mode):return OUT/f'seed_{seed}'/mode
def load_scores(a,path,proto):
    obj=read(path); a.validate_scores(obj['results'],proto)
    ck(set(obj['results'])==set(DOMAINS),f'Missing score in {path}');return obj
def preflight():
    import torch
    a,m,r=helpers(); p=m.helper(ROOT)
    match=read(MATCH)['protocol']; s=match['settings']
    ck(p.digest(s)==match['fingerprint'],'Matched study fingerprint differs')
    m.environment(s['runtime'])
    _,_,original,base,e=r.context(ROOT)
    ck(OLD.is_file(),f'Missing completed seed-42 report: {OLD}. Stop and share this path.')
    old=read(OLD); manifest=read(ROOT/'awq_seed42/manifest.json')
    ck(old['calibration_seed']==42 and old['calibration_domain']=='wikitext' and old['model_revision']==base['model_revision']==s['model_revision'] and old['evaluation_protocol']==e,'Seed-42 baseline differs')
    ck(digest({k:v for k,v in manifest.items() if k!='fingerprint'})==manifest['fingerprint']==a.ORIGINAL_FP,'Base manifest differs')
    for mode in MODES:
        prior=old['new_runs'][mode]
        ck(prior['settings']['ablation_implementation_sha256']==AH and prior['settings']['variant']==mode and prior['settings']['calibration']==manifest['metadata']['calibration'] and prior['settings']['evaluation_protocol']==e and prior['results']==old['rows'][mode],f'Original {mode} differs')
    for row in old['rows'].values():
        a.validate_scores(row,e);ck(set(row)==set(DOMAINS),'Incomplete original row')
    prep=read(STUDY/'piqa_v1/prepared.json')['settings']
    ck(sha(PACK/'model_config.json')==prep['provenance']['model_config_sha256'],'Model config changed')
    print('Verifying original weights on Drive (one streaming read)...',flush=True)
    ck(sha(PACK/'fp16_weights.pt')==s['fp16_weights_sha256']==prep['fp16_weights_sha256'],'FP16 weight hash differs')
    info={}
    for seed in (123,456):
        source=full(seed)
        got=m.checkpoint(p,source,manifest,base,seed)
        ck(got==s['wiki_checkpoints'][str(seed)],f'Full AWQ recipes changed: {seed}')
        fd=load_scores(a,source/'domain_evaluation.json',e);cal=got['calibration']
        ck(fd['awq_fingerprint']==got['fingerprint'] and fd['settings']['evaluation_protocol']==e and fd['settings']['calibration']==cal and fd['settings']['calibration_domain']=='wikitext','Full AWQ identity differs')
        tokens=torch.load(STUDY/f'repeats_v1/data/wikitext/seed_{seed}/calibration_tokens.pt',map_location='cpu',weights_only=True)
        ck(tuple(tokens.shape)==(128,512) and r.token_hash(tokens)==cal['tokens_sha256'],'Calibration token identity differs')
        info[str(seed)]={'full':got,'full_scores':fd['results']}
    for d,folder in (('wikitext',STUDY/'repeats_v1/data/wikitext'),('biomedical',STUDY/'pubmedqa_contexts_v1')):
        t=torch.load(folder/'evaluation_tokens.pt',map_location='cpu',weights_only=True)
        prefix='wiki' if d=='wikitext' else d
        ck(tuple(t.shape)==(1,e[prefix+'_scored_tokens']+1) and r.token_hash(t)==e[prefix+'_tokens_sha256'],f'{d} evaluation tokens changed')
    ck(prep['provenance']['quantized_modules']==original['original_comparison']['rtn']['quantized_modules'] and len(prep['provenance']['quantized_modules'])==196,'Module set changed')
    protocol=dict(seeds=list(SEEDS),model=base['model'],revision=base['model_revision'],group_size=128,precision='W4A16',runtime=s['runtime'],evaluation=e,seed42_sha256=sha(OLD),original_fp16_sha256=s['fp16_weights_sha256'],helpers={'ablation':AH,'awq':a.AWQ_SHA,'recovery':a.RECOVERY_SHA,'repeats':a.REPEAT_SHA,'matched':MH},new_seeds=info,runner_sha256=sha(Path(__file__)))
    immutable(OUT/'protocol.json',protocol)
    print('Preflight passed: both calibration draws, full AWQ recipes, test streams and seed-42 results match.',flush=True)
def signature(proto,seed,mode):return digest({'protocol':proto,'seed':seed,'variant':mode})
def worker(seed,mode):
    import torch
    ck(seed in (123,456) and mode in MODES,'Unexpected run')
    a,m,r=helpers(); proto=read(OUT/'protocol.json')
    ck(sha(Path(__file__))==proto['runner_sha256'],'Runner changed')
    _,_,original,base,e=r.context(ROOT); ck(e==proto['evaluation'],'Evaluation differs')
    folder=paths(seed,mode); file=folder/'domain_evaluation.json'; fp=signature(proto,seed,mode)
    result={'fingerprint':fp,'seed':seed,'variant':mode,'results':{}}
    if file.exists():
        result=read(file);ck(result['fingerprint']==fp and result['seed']==seed and result['variant']==mode,'Saved identity differs'); a.validate_scores(result['results'],e)
        if set(result['results'])==set(DOMAINS):
            print(f'Reusing finished seed {seed}: {mode}.',flush=True);return
    m.environment(proto['runtime'])
    awq=mod('saved_awq',ROOT/'awq_seed42/awq_qwen_runner.py',a.AWQ_SHA)
    recovery=mod('saved_recovery',STUDY/'recover_awq_biomedical.py',a.RECOVERY_SHA)
    model=recovery.load_original(PACK/'model_config.json',PACK/'fp16_weights.pt',base)
    hidden=kwargs=None
    if mode=='clipping_only':
        cal=torch.load(STUDY/f'repeats_v1/data/wikitext/seed_{seed}/calibration_tokens.pt',map_location='cpu',weights_only=True)
        ck(r.token_hash(cal)==proto['new_seeds'][str(seed)]['full']['calibration']['tokens_sha256'],'Wrong draw')
        hidden,kwargs=r.capture_inputs(model,cal); del cal
        ck(tuple(hidden.shape)==(128,512,1536),'Unexpected inputs')
    summary=a.build_variant(model,mode,awq,folder,fp,full(seed),proto['new_seeds'][str(seed)]['full']['fingerprint'],hidden,kwargs,group_size=128)
    ck(summary['quantized_modules']==original['original_comparison']['rtn']['quantized_modules'],'Wrong module set')
    del hidden,kwargs; gc.collect();torch.cuda.empty_cache()
    for d,where in zip(DOMAINS,('repeats_v1/data/wikitext','pubmedqa_contexts_v1')):
        if d in result['results']:continue
        ids=torch.load(STUDY/where/'evaluation_tokens.pt',map_location='cpu',weights_only=True)
        prefix='wiki' if d=='wikitext' else d
        ck(r.token_hash(ids)==e[prefix+'_tokens_sha256'],f'{d} stream differs')
        print(f'Evaluating seed {seed} {mode} on {d}...',flush=True)
        # Same scorer; only override the original fixed Biomedical progress-bar label.
        from tqdm.auto import tqdm
        def labeled(*args,**kw):
            kw.update(desc=f'{seed} {mode} {d}',mininterval=12);return tqdm(*args,**kw)
        recovery.tqdm=labeled
        result['results'][d]=recovery.evaluate(model,ids,base['context_length'],base['stride'])
        a.validate_scores(result['results'],e);mkdir_json(file,result)
        print(f"Saved {d}: {result['results'][d]['perplexity']:.6f}",flush=True)
def report():
    a,_,_=helpers(); proto=read(OUT/'protocol.json'); ck(sha(OLD)==proto['seed42_sha256'],'Seed-42 report changed')
    old=read(OLD)['rows']; by={'42':old}
    for seed in (123,456):
        rows={k:old[k] for k in ('fp16','rtn')};rows['full_awq']=proto['new_seeds'][str(seed)]['full_scores']
        for mode in MODES:
            v=load_scores(a,paths(seed,mode)/'domain_evaluation.json',proto['evaluation'])
            ck(v['fingerprint']==signature(proto,seed,mode) and v['seed']==seed and v['variant']==mode,'Report identity differs')
            rows[mode]=v['results']
        by[str(seed)]=rows
    stats={};paired={}
    print('\nCOMPLETE — lower perplexity is better.',flush=True)
    for d in DOMAINS:
        print(f'\n{d} evaluation:'); stats[d]={}; paired[d]={}
        for k in ('fp16','rtn','scaling_only','clipping_only','full_awq'):
            vals=[by[str(s)][k][d]['perplexity'] for s in SEEDS]
            if k in ('fp16','rtn'):
                stats[d][k]={'fixed_reference':vals[0]}; print(f'  {k}: {vals[0]:.6f} (fixed reference)')
            else:
                avg,sd=statistics.mean(vals),statistics.stdev(vals);stats[d][k]=dict(mean=avg,sample_sd=sd)
                print(f'  {k}: {avg:.6f} ± {sd:.6f}')
        for seed in SEEDS:
            pp={k:v[d]['perplexity'] for k,v in by[str(seed)].items()}
            u=pp['clipping_only']-pp['scaling_only'];v=pp['scaling_only']-pp['full_awq']
            paired[d][str(seed)]=dict(clipping_only_minus_scaling_only=u,scaling_only_minus_full=v)
            print(f'  seed {seed}: clipping-only minus scaling-only = {u:+.6f}; scaling-only minus full AWQ = {v:+.6f}')
    obj=dict(protocol=proto,per_seed=by,statistics=stats,paired_ppl_differences=paired,notes='Positive differences favor scaling-only over clipping-only (first contrast) or full AWQ over scaling-only (second). SD is across calibration draws; fixed references are reused.')
    immutable(OUT/'comparison.json',obj);print('Saved:',OUT/'comparison.json',flush=True)
if __name__=='__main__':
    if sys.argv[1:]==['check']:preflight()
    elif sys.argv[1:]==['report']:report()
    elif len(sys.argv)==3:worker(int(sys.argv[1]),sys.argv[2])
    else: raise SystemExit('Expected check, report, or SEED MODE.')
