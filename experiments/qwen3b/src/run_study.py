"""Matched 3B calibration experiment; run 'core', then 'piqa'. See README.md."""
import argparse, fcntl, gc, hashlib, io, json, math, platform, subprocess, sys, tempfile, time
from pathlib import Path
import design as d
import score_io as p

HERE=Path(__file__).resolve().parent
DEFAULT_ROOT='/content/drive/MyDrive/AWQ_Final_Project'
EXPERIMENT='qwen25_3b_search_budget_v1'
METHOD_SHA='f3152864f9d34763ed6806c2e504c6280f731323ef6a3e79db35589cbc4f0db1'

class Paths:
    def __init__(self,project):
        self.root=Path(project); self.study=self.root/'calibration_study'; self.out=self.study/EXPERIMENT
        self.wiki=self.study/'repeats_v1/data/wikitext'
        self.tests={'wikitext':self.wiki/'evaluation_tokens.pt','biomedical':self.study/'pubmedqa_contexts_v1/evaluation_tokens.pt'}
        self.prepared=self.study/'piqa_v1/prepared.json'
        self.old=self.study/'qwen25_3b_core_v1/comparison.json'
    def arm(self,s,a):return self.out/f'seed_{s}'/a

def sources():
    hashes={name:d.sha(HERE/name) for name in d.SRC}
    d.ck(hashes['awq_method.py']==METHOD_SHA,'AWQ source differs from the validated 1.5B search implementation.')
    return hashes

def runtime():
    from importlib.metadata import version
    import torch
    d.ck(torch.cuda.is_available(),'No CUDA GPU. Select a T4 GPU in Colab and rerun.')
    gpu=torch.cuda.get_device_name(0)
    d.ck('T4' in gpu,f'This protocol is for the T4. Colab assigned {gpu}.')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.manual_seed(42)
    driver=subprocess.run(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader'],
                          text=True,capture_output=True,check=True).stdout.strip().splitlines()[0]
    return {'gpu':gpu,'capability':list(torch.cuda.get_device_capability(0)),
            'gpu_memory_bytes':torch.cuda.get_device_properties(0).total_memory,
            'driver':driver,'python':platform.python_version(),'torch':str(torch.__version__),'cuda':torch.version.cuda,
            **{n:version(n) for n in ('transformers','accelerate','tokenizers','safetensors','numpy')},
            'attention':'sdpa','dtype':'float16','matmul_allow_tf32':False}

def same_runtime(q):
    r=runtime()
    bad={k:{'saved':v,'now':r.get(k)} for k,v in q['runtime'].items() if v!=r.get(k)}
    d.ck(not bad,'Runtime changed within the 3B study: '+str(bad)+'. Reconnect with the saved configuration. Do not pool different timings.')

def old_setup(P):
    return d.original_protocol(d.read(P.old))

def tokens(P,which,seed=None):
    import torch
    import compute_io as c
    if which=='cal':
        path=P.wiki/f'seed_{seed}/calibration_tokens.pt'; target=d.CAL_HASH[seed]; shape=(128,512)
    else:
        path=P.tests[which];target=d.TEST_HASH[which];shape=(1,d.N[which]+1)
    d.ck(path.is_file(),f'Missing existing project token cache: {path}')
    t=torch.load(path,map_location='cpu',weights_only=True)
    d.ck(isinstance(t,torch.Tensor) and t.dtype==torch.int64 and tuple(t.shape)==shape and c.token_hash(t)==target,
         f'{path.name}: shape, dtype or token checksum differs. Refusing to silently resample.')
    return t

def stage_snapshot():
    from huggingface_hub import snapshot_download
    names=['config.json','generation_config.json','model.safetensors.index.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt',*d.SHARDS]
    kw={'repo_id':d.MODEL,'revision':d.REV,'allow_patterns':names}
    try:
        path=Path(snapshot_download(**kw,local_files_only=True))
        cached=all((path/n).is_file() for n in names)
    except (OSError,ValueError):
        cached=False
    if not cached:
        print('Fetching the pinned original 3B checkpoint to the Colab model cache (about 6.2 GB if uncached)...',flush=True)
        path=Path(snapshot_download(**kw))
    d.ck(path.name==d.REV and all((path/n).is_file() for n in names),'Incomplete or unpinned model snapshot.')
    index=d.read(path/'model.safetensors.index.json')
    d.ck(set(index['weight_map'].values())==set(d.SHARDS),'The model weight index differs.')
    print('Verifying the two original weight shards (outside calibration timing)...',flush=True)
    for n,h in d.SHARDS.items(): d.ck(d.sha(path/n)==h,'Original weight checksum differs: '+n)
    return path,{n:(d.SHARDS[n] if n in d.SHARDS else d.sha(path/n)) for n in names}

def load_model(snapshot):
    import torch
    from transformers import AutoModelForCausalLM
    d.ck(snapshot.name==d.REV,'Incorrect local snapshot folder.')
    model=AutoModelForCausalLM.from_pretrained(str(snapshot),local_files_only=True,dtype=torch.float16,
          attn_implementation='sdpa',device_map={'':'cuda:0'},use_safetensors=True,trust_remote_code=False).eval()
    cfg=model.config; blocks=model.model.layers
    d.ck((cfg.model_type,len(blocks),cfg.hidden_size,cfg.intermediate_size)==('qwen2',36,2048,11008) and
         all({n for n,v in b.named_modules() if isinstance(v,torch.nn.Linear)}==d.PROJECTIONS for b in blocks),
         'Unexpected model or decoder projection set.')
    d.ck(all(v.device.type=='cuda' and v.dtype==torch.float16 for v in model.parameters()),'Weights must fit entirely on the T4 in FP16.')
    return model

def warmup(model,cal):
    """Same untimed warmup for both arms. Check that shared candidates use identical arithmetic."""
    import torch
    import awq_method as m
    with torch.no_grad():
        y=model(input_ids=cal[:1].to('cuda:0'),use_cache=False).logits
        d.ck(torch.isfinite(y[:,-1,:]).all().item(),'Nonfinite output from the original model.');del y
        probe=torch.nn.Linear(256,16,bias=False,device='cuda',dtype=torch.float16)
        saved=probe.weight.clone()
        x=torch.randn(2,8,256,dtype=torch.float32,device='cpu').half()
        histories={}
        for arm in d.ARMS:
            m.POLICY=d.POLICY[arm]
            _,z=m.search_scale(probe,[probe],x,{},128,'warmup')
            d.ck(torch.equal(probe.weight,saved),'Search did not restore the original probe weights.')
            d.ck([h['alpha'] for h in z['history']]==[i/20 for i in d.INDICES[arm]],'Search grid changed.')
            histories[arm]={h['alpha']:h['mse'] for h in z['history']}
        d.ck(all(math.isclose(v,histories['full20'][alpha],abs_tol=1e-10,rel_tol=2e-5)
                 for alpha,v in histories['fixed8'].items()),'Shared candidates produced different probe losses.')
    torch.cuda.synchronize()

def preflight(P,stagefile):
    import torch,compute_io as c,awq_method as m
    old=old_setup(P); hashes=sources(); rt=runtime()
    qp=P.out/'protocol.json'
    if qp.exists(): same_runtime(d.read(qp))
    for s in d.SEEDS:tokens(P,'cal',s)
    for dom in d.DOMS:tokens(P,dom)
    print('Three calibration draws and both test streams match the earlier 3B study.',flush=True)
    snapshot,files=stage_snapshot()
    q={'study':EXPERIMENT,'model':d.MODEL,'revision':d.REV,'snapshot_sha256':files,'runtime':rt,'code_sha256':hashes,
       'original_3b_protocol_id':d.sig(old),'tokenizer_equivalence_proof_from_3b_protocol':d.TOKENIZER_PROOF,
       'seeds':list(d.SEEDS),'order':{str(s):list(a) for s,a in d.ORDER.items()},'candidate_indices':d.INDICES,
       'candidate_value':'alpha = index / 20','sequences_per_draw':128,'tokens_per_sequence':512,
       'calibration':'three matched WikiText training draws; same 65,536 tokens within a pair',
       'calibration_hashes':{str(s):d.CAL_HASH[s] for s in d.SEEDS},'evaluation':old['evaluation_protocol'],
       'quantization':'simulated asymmetric group-128 W4A16; 252 decoder projections; 36 blocks, three scale locations per block',
       'clipping':'same search in both arms: 1.00 down to 0.55 by 0.05; Q/K excluded; 512 sampled tokens; row chunks of 128',
       'propagation':'original FP16 block outputs','batch_size':1,'fine_tuning':False,
       'timing':'GPU-synchronized seconds for input capture and first-time block work; per-block sum excludes model loading, warm-up, storing checkpoints, replay and evaluation. Not generation speed.',
       'ppl_target':'fixed8 perplexity <= 1.01 x its matched fresh full20 perplexity separately on each corpus at each seed; not statistical equivalence',
       'secondary_task':'PIQA: fixed minus full, length-normalized accuracy primary; raw secondary. No equivalence margin.',
       'scope':'One additional checkpoint from the same model family. Held-out corpora already studied at 1.5B; no assertion of universal generalization.'}
    prior={'torch':'2.14.1+cu130','transformers':'5.22.1','python':'3.13.16','gpu':'Tesla T4'}
    q['timed_1p5b_runtime_for_context']=prior
    q['different_runtime_fields_vs_1p5b']=[k for k,v in prior.items() if v!=rt[k]]
    if q['different_runtime_fields_vs_1p5b']:
        print('Runtime differs from the old 1.5B timed experiment in:',q['different_runtime_fields_vs_1p5b'],
              'Both 3B arms use this same runtime. Do not attribute absolute cross-study timing differences to model size alone.',flush=True)
    if not qp.exists():
        print('Checking that the installed runtime can score text and call a real 3B attention block...',flush=True)
        model=load_model(snapshot);cal=tokens(P,'cal',42)
        with torch.no_grad():
            h,kw=c.capture_inputs(model,cal[:1])
            d.ck(tuple(h.shape)==(1,512,2048) and {'attention_mask','position_embeddings'}<=kw.keys(),'Incompatible decoder call signature.')
            b=model.model.layers[0]
            d.ck(tuple(v[0] for v in m.scale_specs(b))==d.SCOPES,'Unexpected 3B scale locations.')
            h=h.to('cuda');kw=m.tree_to(kw,'cuda')
            ref=m.tensor_output(b(h,**kw))
            k={k:v for k,v in kw.items() if k not in ('position_ids','use_cache')}
            z=m.tensor_output(b.self_attn(b.input_layernorm(h),**k))
            d.ck(torch.isfinite(ref).all().item() and torch.isfinite(z).all().item(),'Nonfinite attention smoke test.')
            z=c.evaluate(model,cal[:1,:24],16,8)
            d.ck(z['scored_tokens']==23 and math.isfinite(z['perplexity']),'PPL smoke test failed.')
        del model
    d.freeze(qp,q);stagefile.write_text(str(snapshot))
    print('PREFLIGHT PASSED — pinned 3B model, T4, W4A16, three matched draws, six new runs.',flush=True)

def tag(q,s,a):
    return {'study_id':d.sig(q),'seed':s,'arm':a}

def recipe_id(P,q,s,a):
    folder=P.arm(s,a); fold=folder/'blocks'; identity=tag(q,s,a)
    manifest=d.read(fold/'manifest.json'); raw={k:v for k,v in manifest.items() if k!='fingerprint'}
    expected=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest()
    d.ck(manifest['fingerprint']==expected and manifest['metadata']==identity and manifest['group_size']==128 and
         manifest['implementation_sha256']==METHOD_SHA and manifest['search_policy']==d.POLICY[a] and
         manifest['input_shape']==[128,512,2048],'Wrong saved block manifest.')
    sm=d.read(fold/'awq_summary.json')
    d.ck(sm['complete'] is True and sm['completed_blocks']==36 and all(sm.get(k)==v for k,v in manifest.items()),'Incomplete AWQ recipe.')
    d.validate_blocks(sm['blocks'],a)
    cap=d.read(folder/'capture.json')
    d.ck(cap['identity']==identity and 0<cap['seconds']<float('inf'),'Bad input-capture timing.')
    return {'identity':identity,'recipe':expected,'block_hashes':[d.sha(fold/f'block_{i:02d}.pt') for i in range(36)],
            'capture_seconds':cap['seconds'],'scale_seconds':sum(b['scale_seconds'] for b in sm['blocks']),
            'active_seconds':cap['seconds']+sum(b['elapsed_seconds'] for b in sm['blocks']),
            'candidate_evaluations':36*len(d.SCOPES)*len(d.INDICES[a])}

def restore(model,fold,record):
    import torch,awq_method as m
    for i,b in enumerate(model.model.layers):
        f=fold/f'block_{i:02d}.pt'
        raw=f.read_bytes()
        d.ck(hashlib.sha256(raw).hexdigest()==record['block_hashes'][i],'Saved block bytes changed: '+str(f))
        z=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
        d.ck(z['fingerprint']==record['recipe'] and z['index']==i,'Wrong saved block identity.')
        m.apply_scales(b,z['scales']);m.apply_clips(b,z['clips'],128);m.quantize_block(b,128)
    return model

def core_row(P,q,s,a,complete=True):
    folder=P.arm(s,a); f=folder/'scores.json'; rec=d.read(folder/'recipe.json')
    d.ck(rec['identity']==tag(q,s,a) and len(rec['block_hashes'])==36,'Recipe identity mismatch.')
    z=d.read(f) if f.exists() else {'identity':tag(q,s,a),'recipe_id':d.sig(rec),'scores':{}}
    d.ck(z['identity']==tag(q,s,a) and z['recipe_id']==d.sig(rec) and set(z['scores'])<=set(d.DOMS),'Wrong score provenance.')
    for dom,r in z['scores'].items():
        d.ck(r['scored_tokens']==d.N[dom] and 1<=r['perplexity']<float('inf'),'Invalid saved PPL.')
    if complete: d.ck(set(z['scores'])==set(d.DOMS),'Incomplete PPL scores: '+str(f))
    return rec,z

def core_worker(P,s,a,snapshot):
    import torch,compute_io as c,awq_method as m
    q=d.read(P.out/'protocol.json');same_runtime(q);d.ck(sources()==q['code_sha256'],'Experiment code changed.')
    folder=P.arm(s,a);fold=folder/'blocks';folder.mkdir(parents=True,exist_ok=True)
    rf=folder/'recipe.json';cf=folder/'capture.json'
    if rf.is_file() and (folder/'scores.json').is_file():
        _,z=core_row(P,q,s,a,False)
        if len(z['scores'])==2: print('Already completed:',s,a,flush=True);return
    model=load_model(snapshot)
    if rf.is_file():
        rec=d.read(rf)
        d.ck(rec==recipe_id(P,q,s,a),'Saved recipe/timing changed.')
        model=restore(model,fold,rec)
    else:
        m.tqdm=lambda seq,**kw:seq
        cal=tokens(P,'cal',s);warmup(model,cal);m.POLICY=d.POLICY[a]
        already=len(list(fold.glob('block_*.pt')))
        if already:
            d.ck(cf.exists(),'Incomplete checkpoints without their original capture timing.')
            if already<36:
                resumes=folder/'calibration_resumes.json'
                events=d.read(resumes) if resumes.is_file() else []
                events.append({'completed_blocks_when_resuming':already})
                d.put(resumes,events)
        torch.cuda.synchronize();start=time.perf_counter()
        hs,kw=c.capture_inputs(model,cal)
        torch.cuda.synchronize();capture=time.perf_counter()-start
        d.ck(tuple(hs.shape)==(128,512,2048),'3B calibration input shape differs.')
        if not cf.exists():d.put(cf,{'identity':tag(q,s,a),'seconds':capture})
        d.ck(d.read(cf)['identity']==tag(q,s,a),'Wrong captured-input identity.')
        model,_=m.run_awq(model,hs,kw,metadata=tag(q,s,a),output_dir=fold,group_size=128)
        del cal,hs,kw;gc.collect();torch.cuda.empty_cache()
        rec=recipe_id(P,q,s,a);d.freeze(rf,rec)
    rec,z=core_row(P,q,s,a,False)
    for dom in d.DOMS:
        if dom in z['scores']:continue
        print(f'Scoring {s}/{a} on {dom} (outside calibration timing)...',flush=True)
        ids=tokens(P,dom);score=c.evaluate(model,ids,1024,512)
        d.ck(score['scored_tokens']==d.N[dom] and 1<=score['perplexity']<float('inf'),'Bad PPL output.')
        z['scores'][dom]=score;d.put(folder/'scores.json',z);del ids
    core_row(P,q,s,a)
    print(f"Saved {s}/{a}: {rec['candidate_evaluations']} trials, {rec['active_seconds']/60:.2f} active calibration min.",flush=True)

def core_report(P):
    q=d.read(P.out/'protocol.json')
    d.ck(q['code_sha256']==sources(),'Source code differs from the fixed protocol.')
    rows={};diagnostics={};notes=[]
    for s in d.SEEDS:
        print(f'Checking saved scores, timing logs and both 36-block recipes for seed {s}...',flush=True)
        k=str(s);rows[k]={}; traces={}
        for a in d.ARMS:
            f=P.arm(s,a);r,z=core_row(P,q,s,a)
            d.ck(recipe_id(P,q,s,a)==r,'The saved timings or block files do not match the completed recipe.')
            rows[k][a]={key:r[key] for key in ('recipe','candidate_evaluations','capture_seconds','scale_seconds','active_seconds')}
            rows[k][a]['ppl']={dom:z['scores'][dom]['perplexity'] for dom in d.DOMS}
            rows[k][a]['scored_tokens']={dom:z['scores'][dom]['scored_tokens'] for dom in d.DOMS}
            rows[k][a]['calibration_resumes']=d.read(f/'calibration_resumes.json') if (f/'calibration_resumes.json').is_file() else []
            traces[a]=d.validate_blocks(d.read(f/'blocks/awq_summary.json')['blocks'],a)
        same=wrong=0
        for x,y in zip(traces['full20'],traces['fixed8']):
            same+=x['alpha']==y['alpha']
            loss={v['alpha']:v['mse'] for v in x['history']}
            wrong+=sum(not math.isclose(v['mse'],loss[v['alpha']],rel_tol=5e-4,abs_tol=1e-9) for v in y['history'])
        diagnostics[k]={'same_scale_choices':same,'scale_locations':len(traces['full20']),'shared_candidate_mse_mismatches':wrong}
        if wrong:notes.append(f'Seed {s}: {wrong} shared-candidate reconstruction losses differ beyond the numerical check; investigate.')
    old=d.read(P.old)
    for s in d.SEEDS:
        for dom in d.DOMS:
            v=old['individual'][f'awq_{s}']['results'][dom]['perplexity']
            change=100*(rows[str(s)]['full20']['ppl'][dom]/v-1)
            if abs(change)>.1:notes.append(f'{s}/{dom}: fresh full20 PPL differs from the earlier 3B AWQ by {change:+.3f}%. This historical check is not the experimental baseline.')
    summary=d.core_stats(rows)
    out={'stage':'complete: timing and perplexity','protocol':q,'per_seed':rows,**summary,
         'scale_decision_diagnostics':diagnostics,'audit_notes':notes}
    d.freeze(P.out/'core_results.json',out)
    msg=core_text(out)
    d.write(P.out/'core_findings.md',msg);print('\nCORE COMPLETE — 3B timing and perplexity\n'+msg,flush=True)
    return out

def core_text(z):
    stats=z['mean_and_sample_sd']; saving=z['mean_paired_active_time_saved_pct']
    lines=['# Qwen2.5-3B: eight fixed scale settings versus twenty',
           'Same pretrained checkpoint, W4A16/group 128, three paired WikiText calibration draws (42, 123, 456), one T4 per run.',
           'Time is active calibration, not generation or end-to-end notebook time. Perplexity: lower is better.',
           '', '| Search | Active minutes (mean ± SD) | WikiText PPL (mean ± SD) | Biomedical PPL (mean ± SD) |',
           '|---|---:|---:|---:|']
    for a in d.ARMS:
        v=stats[a]
        def fmt(key,div=1):return f"{v[key]['mean']/div:.4f} ± {v[key]['sample_sd']/div:.4f}"
        lines.append(f"| {a} | {fmt('active_seconds',60)} | {fmt('wikitext')} | {fmt('biomedical')} |")
    lines+=['',f"Relative active-time change: fixed 8 took {abs(saving):.2f}% {'less' if saving>=0 else 'more'} time on average (paired percentage per seed).",
            f"Fixed 8 was faster on every seed: {z['faster_on_each_seed']}.",
            f"Perplexity criterion: {z['ppl_checks_passed']}/6 matched domain/seed comparisons were no more than 1% worse than fresh full 20.",
            'Per-seed changes in perplexity (fixed minus full, relative %) and active time saved (%):']
    for k,v in z['paired'].items():
        lines.append(f"- {k}: WikiText {v['fixed_minus_full_ppl_percent']['wikitext']:+.4f}%, biomedical {v['fixed_minus_full_ppl_percent']['biomedical']:+.4f}%, active time saved {v['active_time_saved_pct']:+.2f}%.")
    if z['ppl_checks_passed']==6:lines.append('The shorter search met the chosen text-quality target on this checkpoint and these draws.')
    else:lines.append('The shorter search did not meet the text-quality target in every condition; identify the failed seed/corpus comparisons above.')
    lines.append('The six comparisons reuse two test corpora; they are not six independent test sets. These results alone say nothing about PIQA accuracy.')
    resumed=[f'{s}/{a}' for s,arms in z['per_seed'].items() for a,r in arms.items() if r['calibration_resumes']]
    if resumed:lines.append('Interrupted calibration resumed for '+', '.join(resumed)+'. Active time sums saved first-pass block measurements, excluding replay.')
    if z['audit_notes']:lines+=['Audit notes — inspect before quoting a finding:',*['- '+n for n in z['audit_notes']]]
    return '\n'.join(lines)+'\n'

def examples(P,snapshot=None):
    cache=P.out/'piqa_encoded.json'
    if P.prepared.is_file():
        data=d.read(P.prepared); settings=data['settings']; rows=data['examples']
        d.ck(p.digest(settings)==data['fingerprint'] and settings['primary_metric_predeclared']=='acc_norm' and
             settings['n_questions']==d.NQ and settings['encoded_examples_sha256']==d.PIQA_HASH,
             'The original PIQA input manifest differs.')
    elif cache.is_file(): rows=d.read(cache)
    else:rows=None
    raw=P.study/'piqa_v1/source'
    if snapshot is not None and all((raw/name).is_file() for name in d.RAW_PIQA):
        from transformers import AutoTokenizer
        for n,h in d.RAW_PIQA.items():d.ck(d.sha(raw/n)==h,'PIQA raw file identity differs: '+n)
        docs=[json.loads(x) for x in (raw/'valid.jsonl').read_text().splitlines()]
        labels=[int(x) for x in (raw/'valid-labels.lst').read_text().splitlines()]
        d.ck(len(docs)==len(labels)==d.NQ,'Wrong PIQA validation split.')
        for doc,label in zip(docs,labels):doc['label']=label
        tok=AutoTokenizer.from_pretrained(str(snapshot),local_files_only=True,use_fast=True,trust_remote_code=False)
        encoded=p.encode_documents(docs,tok)
        d.ck(p.digest(encoded)==d.PIQA_HASH,'3B tokenization does not reproduce the previous PIQA examples.')
        if rows is None:rows=encoded;d.freeze(cache,rows)
    d.ck(rows is not None,'Missing PIQA inputs. Restore calibration_study/piqa_v1/prepared.json or both validated source files there under source/. Core results are already safe.')
    d.ck(len(rows)==d.NQ and p.digest(rows)==d.PIQA_HASH,'PIQA order, labels, answer lengths or tokens differ.')
    return rows

def piqa_q(P,q,snapshot):
    examples(P,snapshot);same_runtime(q)
    algo={'core_study_id':d.sig(q),'core_results_id':d.sig(d.read(P.out/'core_results.json')),
          'model':d.MODEL,'revision':d.REV,'encoded_examples_sha256':d.PIQA_HASH,'n_questions':d.NQ,
          'split':'PIQA public validation','zero_shot':True,'prompt':'Question: {goal}\nAnswer:',
          'choice':'single space followed by solution; no special tokens or sampling; score only continuation tokens',
          'primary':'acc_norm: summed log likelihood divided by original answer characters, first choice wins ties',
          'secondary':'acc: raw summed log likelihood','contrast':'fixed8 minus full20',
          'resamples':d.REPS,'bootstrap_seed':d.RNG_SEED,'unit':'same questions paired across both searches and all three seeds',
          'interpretation':'question uncertainty conditional on the three tested calibration draws; no equivalence margin',
          'runtime':q['runtime']}
    d.freeze(P.out/'piqa_protocol.json',algo)

def checked_predictions(P,q,pq,s,a,items):
    folder=P.arm(s,a);rec=d.read(folder/'recipe.json');identity={**tag(q,s,a),'piqa_study_id':d.sig(pq),'recipe_id':d.sig(rec)}
    f=folder/'piqa_predictions.json'
    z=d.read(f) if f.is_file() else {'identity':identity,'predictions':[],'complete':False}
    d.ck(z['identity']==identity,'Saved PIQA predictions belong to another run.')
    p.validate_predictions(z['predictions'],items)
    d.ck(z['complete']==(len(z['predictions'])==len(items)),'Inconsistent PIQA completion flag.')
    if z['predictions']:d.ck(p.metrics(z['predictions'])==z['metrics'],'Saved PIQA scores disagree with predictions.')
    return z

def piqa_worker(P,s,a,snapshot):
    q=d.read(P.out/'protocol.json');pq=d.read(P.out/'piqa_protocol.json');same_runtime(q)
    d.ck(sources()==q['code_sha256'] and pq['core_study_id']==d.sig(q),'Changed scoring protocol.')
    items=examples(P);folder=P.arm(s,a);z=checked_predictions(P,q,pq,s,a,items)
    if z['complete']:print('PIQA already complete:',s,a,flush=True);return
    rec,_=core_row(P,q,s,a)
    core=d.read(P.out/'core_results.json')
    d.ck(pq['core_results_id']==d.sig(core) and core['per_seed'][str(s)][a]['recipe']==rec['recipe'],
         'Wrong 3B recipe supplied for PIQA.')
    model=restore(load_model(snapshot),folder/'blocks',rec)
    p.evaluate_questions(model,items,z,folder/'piqa_predictions.json','cuda:0',f'3B {s}/{a}')
    d.ck(checked_predictions(P,q,pq,s,a,items)['complete'],'Incomplete PIQA evaluation.')

def full_report(P,core):
    q=core['protocol'];pq=d.read(P.out/'piqa_protocol.json');items=examples(P)
    d.ck(pq['core_study_id']==d.sig(q) and pq['core_results_id']==d.sig(core),'PIQA report belongs to another core experiment.')
    runs={(s,a):checked_predictions(P,q,pq,s,a,items) for s in d.SEEDS for a in d.ARMS}
    d.ck(all(z['complete'] for z in runs.values()),'Still missing PIQA predictions.')
    scores={};ds={}; rates={}
    for m in ('acc_norm','acc'):
        vals=[[[r['correct_'+m] for r in runs[s,a]['predictions']] for s in d.SEEDS] for a in d.ARMS]
        ds[m]=d.contrast(*vals)
        rates[m]={a:{str(s):100*runs[s,a]['metrics'][m] for s in d.SEEDS} for a in d.ARMS}
        scores[m]={a:d.ms(rates[m][a].values()) for a in d.ARMS}
    report={'core':core,'piqa':{'protocol':pq,'accuracy_percent':scores,'accuracy_percent_by_seed':rates,'fixed8_minus_full20':ds}}
    d.freeze(P.out/'comparison.json',report)
    lines=['','## PIQA: 1,838 validation questions, both searches, all three calibration draws',
           'Accuracy in %. Differences and question-bootstrap intervals in percentage points (fixed 8 minus full 20).']
    for m in ('acc_norm','acc'):
        lo,hi=ds[m]['paired_95pct_question_interval_pp']
        lines.append(f"- {m}: full 20 {scores[m]['full20']['mean']:.3f} ± {scores[m]['full20']['sample_sd']:.3f}%; fixed 8 {scores[m]['fixed8']['mean']:.3f} ± {scores[m]['fixed8']['sample_sd']:.3f}%; difference {ds[m]['mean_difference_pp']:+.3f} pp; paired 95% interval [{lo:+.3f}, {hi:+.3f}].")
    lo,hi=ds['acc_norm']['paired_95pct_question_interval_pp']
    lines.append('On the primary length-normalized score, '+('the interval spans zero; neither an accuracy advantage nor equivalence is established.' if lo<=0<=hi else
                 ('the interval is above zero, favoring fixed 8 on this evaluation.' if lo>0 else 'the interval is below zero, favoring full 20 on this evaluation.')))
    lines.append('The interval resamples questions with predictions kept paired across searches and seeds. It does not estimate variability across new training seeds, other tasks, or model families.')
    lines.append('These findings apply to calibration cost and test quality, not inference speed.')
    d.write(P.out/'findings.md',core_text(core)+'\n'.join(lines)+'\n')
    print('\nCOMPLETE — Qwen2.5-3B FIXED 8 vs FULL 20\n'+'\n'.join(lines),flush=True)
    print('Saved:',P.out/'comparison.json','and',P.out/'findings.md',flush=True)

def is_scored(P,s,a,task):
    f=P.arm(s,a)/('scores.json' if task=='core' else 'piqa_predictions.json')
    if not f.is_file():return False
    z=d.read(f)
    return set(z.get('scores',{}))==set(d.DOMS) if task=='core' else z.get('complete') is True

def status(P):
    for s in d.SEEDS:
        for a in d.ORDER[s]:
            f=P.arm(s,a);pred=f/'piqa_predictions.json'
            print(f"{s} {a:7s}: {len(list((f/'blocks').glob('block_*.pt'))):2d}/36 blocks | "
                  f"{len(d.read(f/'scores.json')['scores']) if (f/'scores.json').is_file() else 0}/2 PPL sets | "
                  f"{len(d.read(pred)['predictions']) if pred.is_file() else 0}/{d.NQ} PIQA",flush=True)

def archive(P):
    hashes=sources();out=P.out/'code';out.mkdir(parents=True,exist_ok=True)
    for name,h in hashes.items():
        f=out/name
        if f.is_file():d.ck(d.sha(f)==h,'Archived code differs: '+str(f))
        else:
            tmp=f.with_name(f.name+'.new');tmp.write_bytes((HERE/name).read_bytes());tmp.replace(f)

def orchestration(P,mode):
    if mode=='status':status(P);return
    d.ck(P.root.is_dir() and P.study.is_dir(),'Mount the Drive containing MyDrive/AWQ_Final_Project. No study folder found.')
    P.out.mkdir(exist_ok=True)
    complete=lambda t:all(is_scored(P,s,a,t) for s in d.SEEDS for a in d.ARMS)
    with (P.out/'study.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This study is already running. Use one Colab notebook at a time.')
        archive(P)
        if mode=='report':
            if not complete('core'):status(P);print('Core is incomplete. No final core result.',flush=True);return
            core=core_report(P)
            if complete('piqa'):full_report(P,core)
            else:print('PIQA is incomplete; use core_results.json only for time and perplexity.',flush=True)
            return
        if mode=='piqa':d.ck(complete('core') and (P.out/'core_results.json').is_file(),'Finish the core cell first.')
        if complete(mode):
            core=core_report(P)
            if mode=='piqa':full_report(P,core)
            return
        def child(stage,*args):
            subprocess.run([sys.executable,'-u',str(HERE/'run_study.py'),stage,'--project',str(P.root),*map(str,args)],check=True)
        with tempfile.TemporaryDirectory(prefix='qwen3b_study_') as tmp:
            stagefile=Path(tmp)/'snapshot.txt';child('_preflight','--stagefile',stagefile);snapshot=stagefile.read_text()
            if mode=='piqa':child('_piqa_inputs','--snapshot',snapshot)
            for s in d.SEEDS:
                start=time.perf_counter()
                fresh_pair=all(not is_scored(P,s,a,mode) for a in d.ORDER[s])
                for a in d.ORDER[s]:
                    if is_scored(P,s,a,mode):
                        print('Reusing',mode,s,a,flush=True);continue
                    print(f'\nStarting {mode}: seed {s}, {a}',flush=True)
                    child('_'+mode,'--seed',s,'--arm',a,'--snapshot',snapshot)
                if fresh_pair:
                    print(f'Both searches finished for seed {s} ({mode}): {(time.perf_counter()-start)/60:.1f} min in this session. '
                          'This includes model loading and evaluation; use the report for calibration timing.',flush=True)
        core=core_report(P)
        if mode=='piqa':full_report(P,core)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('core','piqa','report','status','_preflight','_piqa_inputs','_core','_piqa'))
    parser.add_argument('--project',default=DEFAULT_ROOT);parser.add_argument('--snapshot',type=Path)
    parser.add_argument('--stagefile',type=Path);parser.add_argument('--seed',type=int,choices=d.SEEDS)
    parser.add_argument('--arm',choices=d.ARMS)
    args=parser.parse_args();P=Paths(args.project)
    if args.stage=='_preflight':preflight(P,args.stagefile)
    elif args.stage=='_piqa_inputs':piqa_q(P,d.read(P.out/'protocol.json'),args.snapshot)
    elif args.stage=='_core':core_worker(P,args.seed,args.arm,args.snapshot)
    elif args.stage=='_piqa':piqa_worker(P,args.seed,args.arm,args.snapshot)
    else:orchestration(P,args.stage)

if __name__=='__main__':main()
