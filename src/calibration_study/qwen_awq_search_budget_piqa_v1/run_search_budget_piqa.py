"""Evaluate the six saved recipes from search-budget-v1. No model fitting."""
from pathlib import Path
import fcntl, hashlib, importlib.util, json, shutil, statistics, subprocess, sys
R=Path('/content/drive/MyDrive/AWQ_Final_Project')
S=R/'calibration_study'; PRE=S/'qwen_awq_search_budget_v1'; OUT=S/'qwen_awq_search_budget_piqa_v1'
PACK=R/'awq_seed42/packed_storage_v1'; SEEDS=(42,123,456); ARMS=('full20','uniform8')
METRICS=('acc_norm','acc'); N=1838; REPS=20000; RANDOM=14203
SRC=Path(__file__).resolve()
REPORT_ID='489dc26d71f242635124e8e6f3745f3fe0468fdff7c3efb83b7c2aaeb0ce6adb'
PIQA_ID='cdd8521ec74c20ceea6cca77e3600557274cfaeb00f821058c07c8413adeae40'
SCORER_SHA='487c3e5726ba0d8d33f4ced01614199ec18e2676908992afc8e13d61620fe4a8'
def ck(x,msg):
    if not x:raise RuntimeError(msg)
def read(p):
    ck(p.is_file(),'Missing saved project file: '+str(p))
    return json.loads(p.read_text())
def sha(p):
    ck(p.is_file(),'Missing saved project file: '+str(p))
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sig(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()
def imp(name,path,h):
    ck(sha(path)==h,'Project code changed: '+str(path))
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
def immutable(path,value,p):
    if path.exists():ck(read(path)==value,'Saved experiment differs: '+str(path)+'. Keep the old results; do not mix runs.')
    else:p.atomic_json(path,value)
def name(seed,arm):return f'seed_{seed}/{arm}'
def prediction_file(s,a):return OUT/name(s,a)/'predictions.json'
def common():
    rep=read(PRE/'comparison.json')
    ck(sig(rep)==REPORT_ID,'Search-budget comparison differs from the verified finished report.')
    source=rep['protocol']
    p=imp('piqa_orig',S/'run_piqa_evaluation.py',SCORER_SHA)
    data=read(S/'piqa_v1/prepared.json')
    ck(data['fingerprint']==p.digest(data['settings'])==PIQA_ID and len(data['examples'])==N and
       p.digest(data['examples'])==p.ENCODED_SHA and data['settings']['primary_metric_predeclared']=='acc_norm',
       'Original prepared PIQA settings, question order, labels or tokens differ.')
    ck(data['settings']['fp16_weights_sha256']==source['fp16_sha'] and
       data['settings']['provenance']['model_config_sha256']==source['config_sha'] and
       sha(PACK/'model_config.json')==source['config_sha'],'Checkpoint/config provenance mismatch.')
    return p,data,rep
def budget(rep):
    return imp('budget_run',PRE/'code/awq_search8_study_v1.py',rep['protocol']['runner_sha'])
def folder(seed,arm):return PRE/name(seed,arm)/'blocks'
def recipe(seed,arm,rep):
    path=folder(seed,arm); q=rep['protocol']; row=rep['per_seed'][str(seed)][arm]
    m=read(path/'manifest.json'); fp=m['fingerprint']
    ck(fp==row['recipe_fingerprint']==sig({k:v for k,v in m.items() if k!='fingerprint'}) and
       m['metadata']==dict(seed=seed,arm=arm,protocol_sha=sig(q)) and m['search_policy']==arm and
       m['implementation_sha256']==q['source_hashes']['method'] and m['group_size']==128,'Mismatched recipe: '+str(path))
    sm=read(path/'awq_summary.json')
    ck(sm['complete'] and sm['completed_blocks']==28 and all(sm.get(k)==v for k,v in m.items()),'Incomplete recipe: '+str(path))
    return {'fingerprint':fp,'block_sha256':[sha(path/f'block_{i:02d}.pt') for i in range(28)]}
def tag(q,seed,arm):
    return {'study_id':sig(q),'seed':seed,'arm':arm,'recipe':q['recipes'][name(seed,arm)]['fingerprint']}
def checked(p, data,q,seed,arm,complete):
    path=prediction_file(seed,arm)
    who=tag(q,seed,arm)
    run=read(path) if path.is_file() else {**who,'predictions':[],'complete':False}
    ck(all(run.get(k)==v for k,v in who.items()),'Prediction file belongs to another run: '+str(path))
    rows=run['predictions'];p.validate_predictions(rows,data['examples'])
    ck(run['complete']==(len(rows)==N) and (not complete or run['complete']),'Missing or inconsistent predictions: '+str(path))
    if rows:ck(p.metrics(rows)==run['metrics'],'Saved metrics differ: '+str(path))
    return run
def worker(seed,arm,w):
    p,data,rep=common(); b=budget(rep);q=read(OUT/'protocol.json')
    ck(sha(SRC)==q['runner_sha'] and b.runtime()==q['evaluation_runtime'],'Evaluation environment/runner changed.')
    ck(recipe(seed,arm,rep)==q['recipes'][name(seed,arm)],'Recipe bytes changed.')
    run=checked(p,data,q,seed,arm,False)
    if run['complete']:return
    hh=rep['protocol']['source_hashes']
    method=imp('scale_method',PRE/'code/awq_search8_method_v1.py',hh['method'])
    loader=imp('weight_loader',S/'recover_awq_biomedical.py',hh['recovery'])
    model=loader.load_original(PACK/'model_config.json',w,rep['protocol']['model'])
    names=p.restore_variant(model,'full_awq',method,folder(seed,arm),128,run['recipe'])
    ck(len(names)==196 and names==data['settings']['provenance']['quantized_modules'],'Restored different projections.')
    model.eval()
    p.evaluate_questions(model,data['examples'],run,prediction_file(seed,arm),'cuda:0',f'{arm} seed {seed}')
    checked(p,data,q,seed,arm,True)
def contrast(base,short,reps=REPS):
    import numpy as np
    # Rows are matched seeds, columns are questions. Keep a question's six predictions together.
    x=np.asarray(base,dtype=np.int8);y=np.asarray(short,dtype=np.int8)
    ck(x.shape==y.shape and x.ndim==2 and x.shape[0]==3,'Misaligned paired correctness arrays.')
    diff=y-x;n=x.shape[1]; wins=(diff>0).sum(axis=1);losses=(diff<0).sum(axis=1)
    paired=diff.mean(axis=0);rng=np.random.default_rng(RANDOM)
    boot=np.empty(reps)
    for k in range(0,reps,128):
        size=min(reps-k,128)
        idx=rng.integers(0,n,size=(size,n))
        boot[k:k+size]=paired[idx].mean(axis=1)*100
    return {'mean_difference_pp':float(100*paired.mean()),'paired_question_95pct_interval_pp':np.percentile(boot,[2.5,97.5]).tolist(),
            'by_seed':{str(s):{'wins':int(wins[i]),'losses':int(losses[i]),'net_correct':int(wins[i]-losses[i]),
                                  'difference_pp':float(100*diff[i].mean())} for i,s in enumerate(SEEDS)}}
def report(p,data,q):
    runs={(s,a):checked(p,data,q,s,a,True) for s in SEEDS for a in ARMS}
    rows={};stats={};comparisons={}
    for a in ARMS:
        rows[a]={str(s):{m:100*runs[s,a]['metrics'][m] for m in METRICS} for s in SEEDS}
        stats[a]={}
        for m in METRICS:
            vals=[rows[a][str(s)][m] for s in SEEDS]
            stats[a][m]={'mean_pct':statistics.mean(vals),'sample_sd_pp':statistics.stdev(vals)}
    for m in METRICS:
        scores=[[[int(r['correct_'+m]) for r in runs[s,a]['predictions']] for s in SEEDS] for a in ARMS]
        comparisons[m]=contrast(*scores)
    res=dict(protocol=q,accuracy_pct_by_seed=rows,three_seed_scores=stats,fixed8_minus_full20=comparisons,
             units='Accuracy in percent; differences, SDs and intervals in percentage points.',
             inference='Paired percentile bootstrap resamples questions; conditions on these three calibration draws. Crossing zero does not demonstrate equivalence.')
    immutable(OUT/'comparison.json',res,p)
    print('\nCOMPLETE — PIQA search budget, Qwen2.5-1.5B; higher accuracy is better.')
    for m in METRICS:
        print(m,' | '.join(f"{a}: {stats[a][m]['mean_pct']:.3f} ± {stats[a][m]['sample_sd_pp']:.3f}%" for a in ARMS))
        c=comparisons[m];lo,hi=c['paired_question_95pct_interval_pp']
        print(f"Fixed 8 minus full 20: {c['mean_difference_pp']:+.3f} pp, 95% question interval [{lo:+.3f}, {hi:+.3f}]")
        print('Seed wins/losses and differences:',c['by_seed'])
    print('Saved:',OUT/'comparison.json')
def main():
    ck(R.is_dir(),'Mount the Google Drive containing MyDrive/AWQ_Final_Project.')
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another copy of this evaluator is active.')
        p,data,rep=common()
        prior=OUT/'protocol.json'
        if prior.is_file():
            old=read(prior)
            ck(old['runner_sha']==sha(SRC) and old['search_report_id']==REPORT_ID and old['piqa_fingerprint']==PIQA_ID,'Different saved protocol.')
            if all(prediction_file(s,a).is_file() and checked(p,data,old,s,a,False)['complete'] for s in SEEDS for a in ARMS):
                return report(p,data,old)
        b=budget(rep);rt=b.runtime();recipes={}
        print('Checking 6 saved recipes; no calibration will be run.',flush=True)
        for s in SEEDS:
            for a in ARMS:recipes[name(s,a)]=recipe(s,a,rep)
        q=dict(version='search-budget-piqa-v1',runner_sha=sha(SRC),evaluation_runtime=rt,recipe_runtime=rep['protocol']['gpu_runtime'],
               search_report_id=REPORT_ID,piqa_fingerprint=PIQA_ID,encoded_examples_sha256=p.ENCODED_SHA,scorer_sha=SCORER_SHA,
               question_count=N,model=rep['protocol']['model'],seed_order=list(SEEDS),arms=list(ARMS),recipes=recipes,
               primary='acc_norm (normalize by original answer characters)',secondary='acc (raw)',contrast='uniform8 minus full20',
               bootstrap=dict(n=REPS,seed=RANDOM,unit='question, matched across both arms and all three seeds'),
               objective='Estimate accuracy differences. No noninferiority margin or equivalence claim.')
        immutable(prior,q,p)
        arc=OUT/'run_search_budget_piqa.py'
        if arc.exists():ck(sha(arc)==sha(SRC),'Archived script differs.')
        else:shutil.copyfile(SRC,arc)
        print('Staging original FP16 weights once (first Drive read can take a few minutes)...',flush=True);w=b.weights()
        for s in SEEDS:
            for a in ARMS:
                if checked(p,data,q,s,a,False)['complete']:
                    print(f'Reusing finished {s} {a}.',flush=True);continue
                print(f'Starting PIQA: seed {s}, {a}',flush=True)
                subprocess.run([sys.executable,'-u',str(arc),'--worker',str(s),a,str(w)],check=True)
        report(p,data,q)
if __name__=='__main__':
    if len(sys.argv)==5 and sys.argv[1]=='--worker' and int(sys.argv[2]) in SEEDS and sys.argv[3] in ARMS:
        worker(int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]))
    elif len(sys.argv)==1:main()
    else:raise SystemExit('Run without arguments.')
