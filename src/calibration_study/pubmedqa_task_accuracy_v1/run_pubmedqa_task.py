"""Fixed, zero-shot PubMedQA task comparison, restoring existing calibration recipes."""
from pathlib import Path
import gc, hashlib, importlib.util, inspect, json, math
import platform, shutil, statistics
import numpy as np

R = Path('/content/drive/MyDrive/AWQ_Final_Project')
S = R / 'calibration_study'
OUT = S / 'pubmedqa_task_accuracy_v1'
SEEDS = (42, 123, 456)
LABELS = ('yes', 'no', 'maybe')  # fixed tie order
TEMPLATE = ('Read the abstract and answer the research question with yes, no, or maybe.\n\n'
            'Abstract:\n{context}\n\nQuestion: {question}\nAnswer:')
BIO_REPORT = '5e12b9d192a277e161da9877a8a4ae3327c5a00a6c0091b005ed466bdfee047f'
MATCH_RUNNER = '0ff938f2183de75f9686d5112395e63825a8a5d25af4059434070b1c2b54fa41'
MIX_REPORTS = {42: '55d8dd6a1bc293de5f12f7d6ade7109e5f7935a2d93ce7a6f8efa0decfa6e3b8',
               123:'2e69fe240f930f5be0de10063010abdc766a5393f1cd86d40aa7ddc63a3d72ef',
               456:'017f9ae65a216176781f972484e5822533fff93dd1770f70a2e7d9721d323c24'}
SRC = {'ori_pqal.json':'8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d',
       'test_ground_truth.json':'939fe566f09017d13b1ca64d2ddfee0bc2374b366048152997669cccedc44d51'}
SEQUENCE = ['fp16','rtn'] + [f'{domain}_{seed}' for seed in SEEDS for domain in ('wiki','bio','mixed')]
CHUNK = 25
def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def sh(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def checked(p,h):
    check(Path(p).is_file() and sh(p)==h, 'Missing or changed source: '+str(p)); return read(p)
def put(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)
def frozen(path,obj):
    if path.exists():
        check(read(path)==obj, 'Protocol or saved values changed: '+str(path)+'. Do not combine runs from different settings.')
    else: put(path,obj)
def loadmod(path,h):
    check(path.is_file() and sh(path)==h, 'Invalid helper: '+str(path))
    spec=importlib.util.spec_from_file_location(path.stem,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def context_text(row):
    return '\n\n'.join(s.strip() for s in row['CONTEXTS'] if s.strip())
def make_prompt(row):
    # Explicit allowlist: no long answer, expert decision, reasoning or conclusion fields.
    c=context_text(row); q=row['QUESTION'].strip(); check(bool(c) and bool(q),'Empty question or context')
    return TEMPLATE.format(context=c,question=q)
def prepare_items(tok):
    base=S/'pubmedqa_contexts_v1'
    rows=checked(base/'source/ori_pqal.json',SRC['ori_pqal.json'])
    gold=checked(base/'source/test_ground_truth.json',SRC['test_ground_truth.json'])
    man=read(base/'document_manifest.json')
    ids=sorted(gold,key=int); pool=set(man['calibration_pmids'])
    check(len(rows)==1000 and len(ids)==500 and ids==man['evaluation_pmids'] and pool and not (pool&set(ids)),
          'Official test and existing calibration article IDs were not verified.')
    norm=lambda p: hashlib.sha256(' '.join(context_text(rows[p]).split()).casefold().encode()).hexdigest()
    check(not ({norm(p) for p in ids} & {norm(p) for p in pool}), 'A test abstract also appears in calibration.')
    check(all(norm(p)==man['normalized_context_sha256'][p] for p in pool|set(ids)), 'Context provenance differs.')
    encode=lambda s:tok.encode(s,add_special_tokens=False)
    items=[]
    for pmid in ids:
        prompt=make_prompt(rows[pmid]); prefix=encode(prompt); choices=[]
        for lab in LABELS:
            full=encode(prompt+' '+lab)
            check(len(prefix)>0 and full[:len(prefix)]==prefix and len(full)>len(prefix),'Unexpected label-token boundary')
            choices.append(full[len(prefix):])
        check(len(set(tuple(c) for c in choices))==3,'Answer tokens collided')
        items.append((pmid,prefix,choices))
    return items,{k:LABELS.index(gold[k]) for k in ids},digest(man)

def recipes(p,base,original):
    bio=checked(S/'piqa_biomedical_matched_v1/comparison.json',BIO_REPORT)['protocol']
    matched=checked(S/'piqa_matched_seeds_v1/piqa_matched_comparison.json',bio['matched_report_sha256'])['protocol']
    s=matched['settings']
    check(p.digest(s)==matched['fingerprint'] and s['model_revision']==p.REVISION and s['group_size']==128
          and s['seeds']==list(SEEDS) and s['calibration_tokens_per_model']==65536,'Invalid matched reference protocol')
    infos={}; files={f'block_{i:02d}.pt' for i in range(28)}
    for seed in SEEDS:
        a=s['wiki_checkpoints'][str(seed)]; b=bio['recipes'][str(seed)]
        mixed=checked(S/f'mixed_awq_seed{seed}/mixed_calibration_comparison.json',MIX_REPORTS[seed])
        c=mixed['calibration_checkpoint']
        wd=R/'awq_seed42' if seed==42 else S/f'repeats_v1/wikitext_seed{seed}'
        bd=S/'pubmedqa_awq_seed42' if seed==42 else S/f'repeats_v1/biomedical_seed{seed}'
        md=S/f'mixed_awq_seed{seed}/awq'
        mixcal=mixed['protocol']['settings']['calibration']
        check(mixcal['sequences_per_domain']=={'wikitext':64,'biomedical':64}
              and mixcal['source_calibrations']['wikitext']['tokens_sha256']==a['calibration']['tokens_sha256']
              and mixcal['source_calibrations']['biomedical']['tokens_sha256']==b['tokens_sha256'],'Mixed draws differ')
        for tag,folder,fp,hs,tokenhash in [
            ('wiki',wd,a['fingerprint'],a['recipe_sha256'],a['calibration']['tokens_sha256']),
            ('bio',bd,b['fingerprint'],b['blocks'],b['tokens_sha256']),
            ('mixed',md,c['awq_fingerprint'],c['recipe_sha256'],mixcal['tokens_sha256'])]:
            man=read(folder/'manifest.json'); cal=man['metadata']['calibration']
            recfp=hashlib.sha256(json.dumps({k:v for k,v in man.items() if k!='fingerprint'},sort_keys=True).encode()).hexdigest()
            check(man['fingerprint']==fp==recfp and man['metadata']['baseline']==base
                  and all(man.get(k)==v for k,v in original.items() if k not in ('fingerprint','metadata'))
                  and cal['seed']==seed and cal['total_tokens']==65536 and cal['tokens_sha256']==tokenhash,'Wrong recipe: '+str(folder))
            check(set(hs)==files and all(sh(folder/name)==h for name,h in hs.items()), 'Changed calibration blocks: '+str(folder))
            infos[f'{tag}_{seed}']={'folder':folder.relative_to(R).as_posix(),'fingerprint':fp,'blocks':hs,'calibration_tokens_sha256':tokenhash}
        print(f'Verified the three calibration sources for seed {seed}.',flush=True)
    return infos,s
def stage_weights(source,expected):
    # Copy once to disposable Colab disk when possible. All source Drive files remain read-only.
    local=Path('/content')/('pubmedqa_fp16_'+expected[:16]+'.pt')
    if local.is_file() and sh(local)==expected:return local
    if shutil.disk_usage('/content').free<source.stat().st_size+1024**3:
        check(sh(source)==expected,'FP16 weight checksum mismatch');return source
    tmp=local.with_suffix('.part');shutil.copyfile(source,tmp)
    check(sh(tmp)==expected,'FP16 weight checksum mismatch');tmp.replace(local);return local

def logitscores(model,prefix,choices,fast=True):
    import torch
    device=next(model.parameters()).device
    def forward(ids,need):
        x=torch.tensor([ids],device=device,dtype=torch.long)
        kw={'logits_to_keep':need} if fast and 'logits_to_keep' in inspect.signature(model.forward).parameters else {}
        return model(input_ids=x,use_cache=False,**kw).logits[0,-need:].float()
    with torch.inference_mode():
        if fast and all(len(s)==1 for s in choices):
            last=forward(prefix,1)[0].log_softmax(-1)
            return last[[x[0] for x in choices]].cpu().tolist()
        scores=[]
        for s in choices:
            logits=forward(prefix+s[:-1],len(s))
            labels=torch.tensor(s,device=device,dtype=torch.long)
            scores.append(-torch.nn.functional.cross_entropy(logits,labels,reduction='sum').item())
        return scores
def validate_chunk(obj,key,idx,items,identity):
    check(obj['protocol']==identity and obj['configuration']==key and obj['start']==idx,'Checkpoint protocol mismatch')
    rec=obj['predictions'];check([x['pmid'] for x in rec]==[x[0] for x in items],'Missing, reordered or duplicated predictions')
    for row in rec:
        sc=row['logp'];check(len(sc)==3 and all(math.isfinite(float(x)) for x in sc) and
                              row['label']==LABELS[int(np.argmax(sc))],'Corrupt saved answer')
    return [LABELS.index(x['label']) for x in rec]
def stats(gold,pred):
    cm=np.zeros((3,3),dtype=int);np.add.at(cm,(gold,pred),1)
    den=cm.sum(1)+cm.sum(0)
    f1=np.divide(2*np.diag(cm),den,out=np.zeros(3,dtype=float),where=den>0)
    return {'accuracy_pct':float(100*np.mean(gold==pred)),'macro_f1_pct':float(100*f1.mean()),
            'confusion_true_rows_pred_columns':cm.tolist(),'predicted_label_counts':cm.sum(0).tolist()}
def report(data,gold):
    metrics={k:stats(gold,q) for k,q in data.items()}
    means={k:{m:{'mean':statistics.mean(metrics[f'{k}_{seed}'][m] for seed in SEEDS),
                  'sample_sd':statistics.stdev(metrics[f'{k}_{seed}'][m] for seed in SEEDS)}
              for m in ('accuracy_pct','macro_f1_pct')} for k in ['wiki','bio','mixed']}
    # One paired difference per question, averaged across the SAME fixed three calibration draws.
    diffs=np.stack([(data[f'bio_{s}']==gold).astype(int)-(data[f'wiki_{s}']==gold).astype(int) for s in SEEDS])
    byq=diffs.mean(0);rng=np.random.default_rng(20261122)
    boot=np.concatenate([byq[rng.integers(len(gold),size=(100,len(gold)))].mean(1) for _ in range(100)])
    primary={'contrast':'biomedical minus WikiText calibration, accuracy in percentage points',
             'difference_pp':float(100*byq.mean()),'paired_question_bootstrap_95pct_pp':(100*np.quantile(boot,[.025,.975])).tolist(),
             'seed_effects':{str(seed):{'wins':int((d==1).sum()),'losses':int((d==-1).sum()),'difference_pp':float(100*d.mean())}
                             for seed,d in zip(SEEDS,diffs)}}
    return {'n_questions':len(gold),'label_order':list(LABELS),'gold_counts':np.bincount(gold,minlength=3).tolist(),
            'always_yes_accuracy_pct':float(100*np.mean(gold==0)),'per_run':metrics,'three_seed_summary':means,'primary':primary}

def main():
    import torch,transformers,tokenizers
    from tqdm.auto import tqdm
    check(torch.cuda.is_available(),'Select a GPU runtime (a T4 is suitable).')
    torch.manual_seed(42);torch.backends.cuda.matmul.allow_tf32=False
    runtime={'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'torch':str(torch.__version__),
             'transformers':transformers.__version__,'tokenizers':tokenizers.__version__,'python':platform.python_version(),
             'numpy':np.__version__,'attention':'sdpa','dtype':'float16','matmul_allow_tf32':False,'batch_size':1}
    print('New QA benchmark runtime:',runtime,flush=True)
    m=loadmod(S/'run_piqa_matched_seeds.py',MATCH_RUNNER);p=m.helper(R)
    _,_,comparison,original,prov=p.context(R);base=comparison['fp16'];infos,settings=recipes(p,base,original)
    packed=R/'awq_seed42/packed_storage_v1'
    print('Checking and staging the saved FP16 weights once...',flush=True)
    weights=stage_weights(packed/'fp16_weights.pt',settings['fp16_weights_sha256'])
    tok=transformers.AutoTokenizer.from_pretrained(p.MODEL,revision=p.REVISION,use_fast=True)
    items,answers,man_hash=prepare_items(tok)
    protocol={'version':'pubmedqa-task-accuracy-v1','source_revision':'1cbae8e92f72f20c8d3747cbb3bf5bc53554d997',
              'data_checksums':SRC,'document_manifest_digest':man_hash,'all_500_official_test_pmids':True,
              'model':p.MODEL,'revision':p.REVISION,'fp16_sha':settings['fp16_weights_sha256'],'config_sha':prov['model_config_sha256'],
              'restored_recipes':infos,'modules':prov['quantized_modules'],'group_size':128,'seeds':list(SEEDS),'budget':65536,
              'source_sha256':sh(Path(__file__)),'helpers':[MATCH_RUNNER,m.PIQA_SHA,p.AWQ_SHA,p.RECOVERY_SHA],
              'runtime':runtime,'historical_recipe_runtime':settings['runtime'],'zero_shot_prompt':TEMPLATE,'order':list(LABELS),
              'scoring':'sum of conditional label-token log probabilities; no length correction; first label wins exact ties',
              'max_prompt_tokens':max(len(q[1]) for q in items),'truncation':False,
              'unique_label_token_lengths':[list(x) for x in sorted({tuple(map(len,q[2])) for q in items})],
              'encoded_inputs_sha':digest(items),'official_labels_sha':digest(answers),
              'primary':'mean paired biomedical-minus-WikiText ordinary AWQ accuracy in pp',
              'secondary':'mixed AWQ, both fixed references, per-class confusion and macro F1; no test selection',
              'uncertainty':'10,000 paired question bootstrap samples, shared indices for fixed seeds 42/123/456; not a seed interval'}
    frozen(OUT/'protocol.json',protocol);identity=digest(protocol)
    own=OUT/'run_pubmedqa_task.py'
    if own.exists():check(sh(own)==sh(__file__),'Saved script differs')
    else:shutil.copyfile(__file__,own)
    print(f'Protocol fixed. {len(items)} test articles, longest prompt {protocol["max_prompt_tokens"]} tokens; no truncation.',flush=True)
    awq=p.load_module('saved_awq',R/'awq_seed42/awq_qwen_runner.py',p.AWQ_SHA)
    recovery=p.load_module('saved_restore',S/'recover_awq_biomedical.py',p.RECOVERY_SHA)
    all_predictions={}
    for key in SEQUENCE:
        model=None;pred=[]
        for start in tqdm(range(0,len(items),CHUNK),desc=key):
            batch=items[start:start+CHUNK];path=OUT/key/f'{start:04d}.json'
            if not path.exists():
                if model is None:
                    model=recovery.load_original(packed/'model_config.json',weights,base).eval()
                    rec=infos.get(key,infos['wiki_42'])
                    names=p.restore_variant(model,'full_awq' if key in infos else key,awq,R/rec['folder'],128,rec['fingerprint'])
                    check(names==([] if key=='fp16' else prov['quantized_modules']),'Unexpected quantized modules')
                    check(max(len(prefix)+max(map(len,end))-1 for _,prefix,end in items)<=model.config.max_position_embeddings,'Context exceeds model limit')
                    # Verify the fast next-token calculation on a synthetic prompt unrelated to test questions.
                    prefix=tok.encode('A blue square is blue. Answer:',add_special_tokens=False)
                    choices=[tok.encode(' '+v,add_special_tokens=False) for v in LABELS]
                    check(np.allclose(logitscores(model,prefix,choices),logitscores(model,prefix,choices,fast=False),
                                      atol=0.05,rtol=0.001),'Independent full-logit scoring check failed')
                records=[]
                for pmid,prefix,end in batch:
                    sc=logitscores(model,prefix,end)
                    check(all(math.isfinite(v) for v in sc),'Nonfinite answer score')
                    records.append({'pmid':pmid,'logp':sc,'label':LABELS[int(np.argmax(sc))]})
                put(path,{'protocol':identity,'configuration':key,'start':start,'predictions':records})
            pred.extend(validate_chunk(read(path),key,start,batch,identity))
        all_predictions[key]=np.array(pred,dtype=int)
        del model;gc.collect();torch.cuda.empty_cache()
        print(f'Complete: {key}; {len(pred)} saved answers.',flush=True)
    gold=np.array([answers[q[0]] for q in items],dtype=int)
    res=report(all_predictions,gold);res['protocol_sha256']=identity
    frozen(OUT/'comparison.json',res)
    print('\nCOMPLETE — 500-question PubMedQA accuracy (%); larger is better.')
    print(f"Always yes: {res['always_yes_accuracy_pct']:.2f} | FP16: {res['per_run']['fp16']['accuracy_pct']:.2f} | RTN: {res['per_run']['rtn']['accuracy_pct']:.2f}")
    for domain in ('wiki','bio','mixed'):
        d=res['three_seed_summary'][domain]['accuracy_pct'];print(f"{domain}: {d['mean']:.3f} ± {d['sample_sd']:.3f} (sample SD across 3 draws)")
    pr=res['primary'];lo,hi=pr['paired_question_bootstrap_95pct_pp']
    print(f"Primary: bio minus WikiText = {pr['difference_pp']:+.3f} pp; paired 95% interval [{lo:+.3f}, {hi:+.3f}]")
    print('By seed:',pr['seed_effects']);print('Saved:',OUT/'comparison.json')

if __name__=='__main__':
    import fcntl
    check(R.is_dir(),'Mount the Google Drive containing AWQ_Final_Project first.')
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/'.run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: raise RuntimeError('A second copy is running; use one notebook at a time.')
        main()
