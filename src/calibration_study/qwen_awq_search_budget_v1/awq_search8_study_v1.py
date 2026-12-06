"""Matched search budgets, each measured in a fresh process and saved to its own folder."""
from pathlib import Path
import contextlib, fcntl, hashlib, importlib.util, json, math, os, platform, shutil
import statistics, subprocess, sys, time, gc
R=Path('/content/drive/MyDrive/AWQ_Final_Project')
S=R/'calibration_study'; O=S/'qwen_awq_search_budget_v1'
PACK=R/'awq_seed42/packed_storage_v1'
WIKI=S/'repeats_v1/data/wikitext'
STREAMS={'wikitext':WIKI/'evaluation_tokens.pt','biomedical':S/'pubmedqa_contexts_v1/evaluation_tokens.pt'}
SEEDS=(42,123,456); ARMS=('full20','uniform8','adaptive8')
SCOPES=('attention_input','mlp_input','mlp_output')
BUDGET=dict(zip(ARMS,(20,8,8)))
ORDER={42:ARMS,123:('uniform8','adaptive8','full20'),456:('adaptive8','full20','uniform8')}
LIMIT=1.0  # relative PPL %, observed per domain and draw; a project tolerance, not a statistical equivalence test
FILES={'awq':(R/'awq_seed42/awq_qwen_runner.py','eced0d71dd2a4110e50bad851afc320e1134887d0ca0fc6172daa4c7079028bd'),
       'repeats':(S/'run_awq_repeats.py','25499301ad4788d1ea37dae72d9565f4119ff3f410b6e2a77e0d4e7e122fbcdf'),
       'recovery':(S/'recover_awq_biomedical.py','799806e749ef97d4fc190f341103757229e08119c6d4b761f34bf2fd6d2fea5c'),
       'method':(Path(__file__).with_name('awq_search8_method_v1.py'),'f3152864f9d34763ed6806c2e504c6280f731323ef6a3e79db35589cbc4f0db1')}
PRIOR=S/'component_ablation_repeats_v1/comparison.json'
PRIOR_SHA='64edc75ae0abc825560babae8dd0a72c50436a6705aeb88749c676193eb7584e'
WEIGHT_SHA='2da879fd242fa8ea1dd459e8f7a40707ca07bb83979af9f421fb07f99fb40b74'
CONFIG_SHA='8e178cbf60758b53787e8f22037c89ab11a656e824b1276526505e1bfbe9b0f6'
CAL_SHA={42:'e9a00470de324250b1e59a17e5c2252e5f28b95c7e63b2627586cae1178bc55b',
         123:'44670cb1c8301878e678106c89f8caf658c1eae0a09fa00accd0f761affc12f8',
         456:'ccffba548f33de7d3ec938327fed0528ecc8c464bceb61ff23c4ac5bdeebbdd7'}
REV='8faed761d45a263340a0528343f099c05c9a4323'
BASE={'model':'Qwen/Qwen2.5-1.5B','model_revision':REV}
def ck(cond,msg):
    if not cond: raise RuntimeError(msg)
def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_text())
def sig(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()
def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False));tmp.replace(path)
def freeze(path,obj):
    if path.exists():ck(read(path)==obj,'Existing experiment settings or output differ: '+str(path))
    else:put(path,obj)
def verified(path,h):
    ck(path.is_file() and sha(path)==h,'Missing or changed project file: '+str(path))
def mod(key):
    path,h=FILES[key];verified(path,h)
    spec=importlib.util.spec_from_file_location('budget_'+key,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def runtime():
    import torch,transformers
    ck(torch.cuda.is_available(),'Select a Colab GPU runtime; a T4 is recommended.')
    torch.backends.cuda.matmul.allow_tf32=False;torch.manual_seed(42)
    return dict(torch=str(torch.__version__),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),
                capability=list(torch.cuda.get_device_capability(0)),transformers=transformers.__version__,
                python=platform.python_version(),dtype='float16',backend='sdpa',matmul_allow_tf32=False)
def tk(path):
    import torch
    ck(path.is_file(),'Missing saved token file: '+str(path))
    return torch.load(path,map_location='cpu',weights_only=True)
def validated_tokens(reps,which,seed,ev):
    import torch
    if which=='cal':
        t=tk(WIKI/f'seed_{seed}/calibration_tokens.pt'); h=CAL_SHA[seed]; size=(128,512)
    else:
        tag='wiki' if which=='wikitext' else which
        t=tk(STREAMS[which]);h=ev[tag+'_tokens_sha256'];size=(1,ev[tag+'_scored_tokens']+1)
    ck(t.dtype==torch.int64 and tuple(t.shape)==size and reps.token_hash(t)==h,'Token identity mismatch: '+which)
    return t
def weights():
    local=Path('/content')/('awq_search8_'+WEIGHT_SHA[:16]+'.pt');src=PACK/'fp16_weights.pt'
    if local.is_file() and sha(local)==WEIGHT_SHA:return local
    ck(src.is_file(),'Missing original FP16 weights on Drive: '+str(src))
    if shutil.disk_usage('/content').free<src.stat().st_size+1024**3:
        verified(src,WEIGHT_SHA);return src
    tmp=local.with_suffix('.part');shutil.copyfile(src,tmp);verified(tmp,WEIGHT_SHA);tmp.replace(local);return local
def protocol():
    return read(O/'protocol.json')
def prep():
    for path,h in FILES.values():verified(path,h)
    verified(PRIOR,PRIOR_SHA);verified(PACK/'model_config.json',CONFIG_SHA)
    d=read(PRIOR);ev=d['protocol']['evaluation']
    reps=mod('repeats')
    for s in SEEDS:validated_tokens(reps,'cal',s,ev)
    for name in STREAMS:validated_tokens(reps,name,0,ev)
    q=dict(version='search-budget-v1',model=BASE,quantizer='W4A16, asymmetric group 128, all 196 decoder projections',
           gpu_runtime=runtime(),prior_gpu_runtime=d['protocol']['runtime'],source_hashes={k:h for k,(_,h) in FILES.items()},
           runner_sha=sha(__file__),fp16_sha=WEIGHT_SHA,config_sha=CONFIG_SHA,prior_report_sha=PRIOR_SHA,
           seeds=list(SEEDS),calibration='separate matched WikiText training draws, 128 x 512',cal_sha={str(k):v for k,v in CAL_SHA.items()},
           evaluation=ev,order={str(k):list(v) for k,v in ORDER.items()},indices='i = 0..19, alpha = i/20',
           budgets=BUDGET,uniform_indices=[0,3,5,8,11,14,16,19],adaptive_coarse=[0,6,13,19],
           refinement='four previously untested indices closest to best coarse index; distance ties lower index; exact loss ties lower alpha',
           quality_rule='Observed PPL increase <= 1% relative to fresh full20 for EACH of 2 domains at EACH of 3 seeds. An engineering target, not proof of equivalence.',
           timing_rule='Compare synchronized active calibration wall time per paired seed. Includes input capture + feature collection, scale search, folding, equivalence check, clip search, quantization. Excludes warmup, loading, saving, replay, inter-block cleanup and evaluation.',
           scope='Calibration efficiency only; identical deployed bit width. Timing is not inference latency. Previously examined test domains; study is exploratory.')
    freeze(O/'protocol.json',q)
    for path in (Path(__file__),FILES['method'][0]):
        dest=O/'code'/path.name;dest.parent.mkdir(exist_ok=True)
        if dest.is_file():verified(dest,sha(path))
        else:shutil.copyfile(path,dest)
    print('Protocol fixed. Verifying/staging the FP16 weights before running...',flush=True)
    w=weights()
    return q,w
def tiny_check(ref,m):
    import torch
    # Same deterministic, untimed warm-up for every arm. Full search must match the original function.
    with torch.no_grad():
        layer=torch.nn.Linear(256,32,bias=False,device='cuda',dtype=torch.float16)
        original=layer.weight.clone()
        x=torch.randn(2,8,256,device='cpu',dtype=torch.float32).mul_(torch.linspace(.1,3.,256)).half()
        ref_sc,truth=ref.search_scale(layer,[layer],x,{},128,'reference sanity')
        target={round(20*r['alpha']):r['mse'] for r in truth['history']}
        ck(len(target)==20,'Reference grid differs')
        for policy in ARMS:
            m.POLICY=policy
            sc,h=m.search_scale(layer,[layer],x,{},128,'budget sanity')
            idx=[round(20*r['alpha']) for r in h['history']]
            ck(len(idx)==len(set(idx))==BUDGET[policy] and torch.equal(layer.weight,original),'Wrong candidate count or weights not restored')
            ck(all(math.isclose(r['mse'],target[i],rel_tol=2e-5,abs_tol=1e-10) for r,i in zip(h['history'],idx)),'Candidate changed numerical objective')
            if policy=='full20':ck(h['alpha']==truth['alpha'] and torch.equal(sc,ref_sc),'Full-grid parity check failed')
        torch.cuda.synchronize()
def expected_indices(policy,history):
    if policy=='full20':return list(range(20))
    if policy=='uniform8':return [0,3,5,8,11,14,16,19]
    first=[0,6,13,19];center=first[min(range(4),key=lambda i:(history[i]['mse'],first[i]))]
    return first+sorted(set(range(20))-set(first),key=lambda i:(abs(i-center),i))[:4]
def check_blocks(blocks,arm):
    ck(len(blocks)==28,'Expected 28 completed blocks');trial_count=0
    for i,b in enumerate(blocks):
        ck(b['block']==i and set(b['scale_search'])==set(SCOPES) and 0<b['scale_seconds']<=b['elapsed_seconds']
           and math.isfinite(b['elapsed_seconds']) and b['scaling_relative_rms']<=.02,'Invalid block timing, scopes or fold')
        for h in b['scale_search'].values():
            hist=h['history'];inds=[round(20*r['alpha']) for r in hist]
            ck(len(hist)==BUDGET[arm] and inds==expected_indices(arm,hist)
               and all(r['alpha']==ix/20 and math.isfinite(r['mse']) and r['mse']>=0 for ix,r in zip(inds,hist)),
               'Trial trace inconsistent with budget')
            best=min(hist,key=lambda r:(r['mse'],r['alpha']))
            ck(h['alpha']==best['alpha'] and h['selected_mse']==best['mse'],'Selected strength was not best tested')
            trial_count+=len(hist)
    return trial_count
def runfolder(seed,arm):return O/f'seed_{seed}'/arm
def check_result(res,q,seed,arm):
    ck(res['protocol_sha']==sig(q) and res['seed']==seed and res['arm']==arm,'Result identity mismatch')
    for name,sc in res['results'].items():
        tag='wiki' if name=='wikitext' else name
        ck(name in STREAMS and math.isfinite(sc['perplexity']) and sc['perplexity']>0 and
           sc['scored_tokens']==q['evaluation'][tag+'_scored_tokens'],'Bad PPL record')
def worker(seed,arm,w):
    import torch
    q=protocol();ck(q['runner_sha']==sha(__file__) and q['gpu_runtime']==runtime(),'Runtime or runner changed; do not combine timings across different settings.')
    dest=runfolder(seed,arm);dest.mkdir(parents=True,exist_ok=True)
    fp=sig(q); result=dest/'results.json'
    if result.is_file():
        res=read(result);check_result(res,q,seed,arm)
        if set(res['results'])==set(STREAMS):
            print(f'Reusing completed seed {seed}, {arm}.',flush=True);return
    m=mod('method');ref=mod('awq');reps=mod('repeats');loader=mod('recovery')
    tiny_check(ref,m);m.POLICY=arm
    from tqdm.auto import tqdm
    m.tqdm=lambda obj,**kwargs:obj
    verified(PACK/'model_config.json',CONFIG_SHA)
    model=loader.load_original(PACK/'model_config.json',w,BASE)
    ck(len(model.model.layers)==28 and sum(isinstance(x,torch.nn.Linear) for layer in model.model.layers for x in layer.modules())==196,'Unexpected model')
    cal=validated_tokens(reps,'cal',seed,q['evaluation'])
    torch.cuda.synchronize();ts=time.perf_counter()
    hidden,kwargs=reps.capture_inputs(model,cal)
    torch.cuda.synchronize();capture=time.perf_counter()-ts
    ck(tuple(hidden.shape)==(128,512,1536),'Unexpected input shape')
    capturefile=dest/'input_capture.json'
    if not capturefile.exists():put(capturefile,{'protocol_sha':fp,'seed':seed,'arm':arm,'seconds':capture})
    rec=read(capturefile)
    ck((rec['protocol_sha'],rec['seed'],rec['arm'])==(fp,seed,arm) and math.isfinite(rec['seconds']) and rec['seconds']>0,'Bad input-capture timing')
    model,summary=m.run_awq(model,hidden,kwargs,metadata={'protocol_sha':fp,'seed':seed,'arm':arm},output_dir=dest/'blocks',group_size=128)
    blocks=summary['blocks'];count=check_blocks(blocks,arm);del cal,hidden,kwargs;gc.collect();torch.cuda.empty_cache()
    scale=sum(b['scale_seconds'] for b in blocks);blocktime=sum(b['elapsed_seconds'] for b in blocks)
    details={'protocol_sha':fp,'seed':seed,'arm':arm,'recipe_fingerprint':summary['fingerprint'],'trials':count,
             'capture_seconds':rec['seconds'],'scale_seconds':scale,'active_calibration_seconds':blocktime+rec['seconds']}
    res={**details,'results':{}}
    if result.exists():
        res=read(result);ck(all(res.get(k)==v for k,v in details.items()),'Saved timing or recipe identity changed')
    for name in STREAMS:
        if name not in res['results']:
            ids=validated_tokens(reps,name,seed,q['evaluation'])
            loader.tqdm=lambda *a,**kw:tqdm(*a,**{**kw,'desc':f'{seed} {arm} {name}','mininterval':10})
            res['results'][name]=loader.evaluate(model,ids,1024,512)
            check_result(res,q,seed,arm);put(result,res);del ids
    print(f"Saved seed {seed} {arm}: {count} trials; {scale:.1f} s searching, {details['active_calibration_seconds']:.1f} s active calibration.",flush=True)
def report():
    q=protocol();verified(PRIOR,PRIOR_SHA);prior=read(PRIOR)['per_seed'];rows={}; pairs={}; diagnostics={};warnings=[]
    for seed in SEEDS:
        key=str(seed);rows[key]={};traces={}
        for arm in ARMS:
            folder=runfolder(seed,arm);res=read(folder/'results.json');check_result(res,q,seed,arm)
            ck(set(res['results'])==set(STREAMS),'A domain was not scored.')
            sm=read(folder/'blocks/awq_summary.json')
            ck(sm['complete'] and sm['fingerprint']==res['recipe_fingerprint'] and sm['metadata']=={'protocol_sha':sig(q),'seed':seed,'arm':arm},'Wrong recipe summary')
            bs=sm['blocks'];ck(check_blocks(bs,arm)==res['trials'] and math.isclose(sum(b['scale_seconds'] for b in bs),res['scale_seconds']) and
                math.isclose(sum(b['elapsed_seconds'] for b in bs)+res['capture_seconds'],res['active_calibration_seconds']),'Timing record differs')
            rows[key][arm]=res;traces[arm]=[h for b in bs for h in (b['scale_search'][n] for n in SCOPES)]
        base=rows[key]['full20'];pairs[key]={};diagnostics[key]={}
        for arm in ARMS[1:]:
            a=rows[key][arm]; timepct=100*(1-a['active_calibration_seconds']/base['active_calibration_seconds'])
            pairs[key][arm]={'active_time_saved_pct':timepct,'scale_time_saved_pct':100*(1-a['scale_seconds']/base['scale_seconds']),
                'ppl_change_pct':{d:100*(a['results'][d]['perplexity']/base['results'][d]['perplexity']-1) for d in STREAMS}}
            eq=0;err=[]
            for f,h in zip(traces['full20'],traces[arm]):
                eq+=int(f['alpha']==h['alpha']);grid={r['alpha']:r['mse'] for r in f['history']}
                for r in h['history']:
                    if not math.isclose(r['mse'],grid[r['alpha']],rel_tol=5e-4,abs_tol=1e-9):err.append(r['alpha'])
            diagnostics[key][arm]={'same_strength_as_full20':eq,'scope_count':84,'common_candidate_mse_disagreements':len(err)}
            if err:warnings.append(f'{seed}/{arm}: common trial losses differed beyond tolerance; investigate before claiming a search effect.')
        for d in STREAMS:
            old=prior[key]['full_awq'][d]['perplexity'];now=base['results'][d]['perplexity']
            if abs(now/old-1)>.001:warnings.append(f'{seed}/{d}: fresh full20 differs from historical full AWQ by more than 0.1%; investigate runtime and reproducibility.')
    stats={arm:{} for arm in ARMS}
    for arm in ARMS:
        for metric in ['scale_seconds','active_calibration_seconds',*STREAMS]:
            vals=[rows[str(s)][arm]['results'][metric]['perplexity'] if metric in STREAMS else rows[str(s)][arm][metric] for s in SEEDS]
            stats[arm][metric]={'mean':statistics.mean(vals),'sample_sd':statistics.stdev(vals)}
    outcome={}
    for arm in ARMS[1:]:
        vals=[pairs[str(s)][arm] for s in SEEDS]
        outcome[arm]={'within_1pct_on_all_six_paired_scores':all(v<=LIMIT for a in vals for v in a['ppl_change_pct'].values()),
                      'lower_active_time_on_each_seed':all(a['active_time_saved_pct']>0 for a in vals),
                      'mean_paired_time_saved_pct':statistics.mean(a['active_time_saved_pct'] for a in vals)}
    same_budget={str(s):{'adaptive_minus_uniform_ppl':{d:rows[str(s)]['adaptive8']['results'][d]['perplexity']-rows[str(s)]['uniform8']['results'][d]['perplexity'] for d in STREAMS},
                         'adaptive_minus_uniform_time_s':rows[str(s)]['adaptive8']['active_calibration_seconds']-rows[str(s)]['uniform8']['active_calibration_seconds']} for s in SEEDS}
    out={'protocol':q,'per_seed':rows,'three_seed_stats':stats,'paired_vs_full20':pairs,'adaptive_vs_uniform':same_budget,'search_diagnostics':diagnostics,'observed_targets':outcome,'audit_flags':warnings}
    freeze(O/'comparison.json',out)
    print('\nCOMPLETE — search budget, Qwen2.5-1.5B (mean ± sample SD across 3 calibration draws)')
    for arm,v in stats.items():
        print(arm,' | '.join(f"{k}: {a['mean']:.5f} ± {a['sample_sd']:.5f}" for k,a in v.items()))
    for arm,v in outcome.items():print(arm,v)
    for k,v in same_budget.items():print('Seed',k,'adaptive minus uniform:',v)
    print('Audit flags:',warnings);print('Saved:',O/'comparison.json')
def main():
    if len(sys.argv)==5 and sys.argv[1]=='worker':
        seed=int(sys.argv[2]);arm=sys.argv[3];ck(seed in SEEDS and arm in ARMS,'Unknown condition');worker(seed,arm,Path(sys.argv[4]));return
    ck(R.is_dir(),'Mount the Drive containing AWQ_Final_Project first.')
    O.mkdir(parents=True,exist_ok=True)
    with (O/'study.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another copy of this experiment is running.')
        # A completed experiment can reprint its results without a GPU.
        if (O/'comparison.json').is_file():report();return
        q,w=prep()
        for seed in SEEDS:
            for arm in ORDER[seed]:
                print(f'\nStarting {seed}: {arm}',flush=True)
                subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'worker',str(seed),arm,str(w)],check=True)
        report()
if __name__=='__main__':main()
