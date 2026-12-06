"""Seed-42 matched GPTQ, independent implementation of Frantar et al. (ICLR 2023).
https://arxiv.org/abs/2210.17323 . This is a controlled quality baseline, not an official checkpoint.
Blockwise error compensation (Algorithm 1); static contiguous RTN grids for this project.
"""
from pathlib import Path
import importlib.util, json, hashlib, sys, math, os, fcntl, gc
import torch
R=Path('/content/drive/MyDrive/AWQ_Final_Project')
S=R/'calibration_study'
SEED=int(sys.argv[1]); assert SEED in (123,456)
OUT=S/'gptq_wikitext_3seeds_v1'/f'seed_{SEED}'
PACK=R/'awq_seed42/packed_storage_v1'
GROUP=128
STREAMS={'self_attn.q_proj':['self_attn.q_proj','self_attn.k_proj','self_attn.v_proj'],
         'self_attn.o_proj':['self_attn.o_proj'],'mlp.gate_proj':['mlp.gate_proj','mlp.up_proj'],
         'mlp.down_proj':['mlp.down_proj']}
def ck(x,m):
    if not x:raise RuntimeError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text())
def mod(n,p,h):
    ck(sha(p)==h,f'Changed helper: {p}')
    sp=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def immutable(p,v,save):
    if p.exists():ck(read(p)==v,f'Existing file differs: {p}')
    else:save(p,v)
def grid(w,g):
    groups=w.reshape(w.shape[0],-1,g);lo=groups.amin(-1);hi=groups.amax(-1)
    step=(hi-lo).clamp_min(1e-5)/15
    return step,(-torch.round(lo/step)).clamp(0,15)
def factor(h):
    ck(torch.isfinite(h).all().item(),'Nonfinite calibration Hessian')
    dead=h.diagonal()==0
    h.diagonal().masked_fill_(dead,1)
    h.diagonal().add_(0.01*h.diagonal().mean())
    return torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(h)),upper=True),dead
def quant(w,u,dead,g=128,bs=128):
    w=w.float().clone();w[:,dead]=0
    rows,n=w.shape;ck(n%g==0 and n%2==0,'Unexpected input width')
    step,zero=grid(w,g); codes=torch.empty_like(w,dtype=torch.uint8)
    for first in range(0,n,bs):
        end=min(n,first+bs);tile=w[:,first:end].clone()
        errors=torch.empty_like(tile)
        for i in range(first,end):
            j=i-first;col=tile[:,j];sc=step[:,i//g];z=zero[:,i//g]
            code=(torch.round(col/sc)+z).clamp_(0,15)
            err=(col-(code-z)*sc)/u[i,i]
            codes[:,i]=code.to(torch.uint8);errors[:,j]=err
            if i+1<end: tile[:,j+1:].addr_(err,u[i,i+1:end],alpha=-1)
        if end<n:w[:,end:].addmm_(errors,u[first:end,end:],alpha=-1)
    return {'codes':(codes[:,::2]|(codes[:,1::2]<<4)).contiguous().cpu(),
            'step':step.cpu(),'zero':zero.to(torch.uint8).cpu()}
def decode(obj,g,device,dtype):
    p=obj['codes'].to(device)
    c=torch.stack((p&15,p>>4),dim=-1).reshape(p.shape[0],-1,g)
    w=(c.float()-obj['zero'].to(device).unsqueeze(-1))*obj['step'].to(device).unsqueeze(-1)
    return w.flatten(1).to(dtype)
def smoke(awq):
    # Independent slow oracle uses a new linear solve on each remaining suffix,
    # rather than the triangular factor or blocked update used by the implementation.
    gen=torch.Generator().manual_seed(71)
    w=torch.randn(11,16,generator=gen)
    identity=torch.eye(16)
    u,dead=factor(identity.clone())
    ck(torch.equal(decode(quant(w,u,dead,4,3),4,'cpu',w.dtype),awq.quantize_weight(w,4)),'Diagonal-H RTN check failed')
    x=torch.randn(96,16,generator=gen);x[:,1:]+=0.8*x[:,:1]
    h=x.T@x/96
    u,dead=factor(h.clone())
    fast=decode(quant(w,u,dead,4,5),4,'cpu',w.dtype)
    hh=h.double()+torch.eye(16,dtype=torch.double)*(0.01*h.diagonal().mean().item())
    v=w.double().clone();sc,z=grid(w,4);expected=w.clone()
    for i in range(16):
        ss=sc[:,i//4].double();zz=z[:,i//4].double()
        q=((torch.round(v[:,i]/ss)+zz).clamp(0,15)-zz)*ss;expected[:,i]=q.float()
        if i+1<16:
            ratio=torch.linalg.solve(hh[i+1:,i+1:],hh[i+1:,i])
            v[:,i+1:]+=(v[:,i]-q)[:,None]*ratio
    ck(torch.allclose(fast,expected,atol=2e-6,rtol=0),'Correlated-input error-compensation check failed')
    ck(not torch.equal(fast,awq.quantize_weight(w,4)),'Toy example did not exercise compensation')
def collect(block,hidden,kwargs,awq,need):
    handles=[];grams={};seen={};outs=[]
    kw=awq.tree_to(kwargs,'cuda:0')
    def hook(name):
        def add(module,args):
            x=args[0].detach().reshape(-1,args[0].shape[-1]).float()
            if name not in grams:grams[name]=x.new_zeros((x.shape[1],x.shape[1]));seen[name]=0
            grams[name].addmm_(x.T,x);seen[name]+=x.shape[0]
        return add
    try:
        if need:
            for name in STREAMS:handles.append(block.get_submodule(name).register_forward_pre_hook(hook(name)))
        for s in hidden.split(1):
            y=awq.tensor_output(block(s.to('cuda:0'),**kw))
            ck(torch.isfinite(y).all().item(),'Nonfinite block output')
            outs.append(y.cpu())
    finally:
        for handle in handles:handle.remove()
    for name in grams:
        ck(seen[name]==65536,'Wrong number of calibration tokens');grams[name].div_(seen[name])
    return torch.cat(outs),grams
def run():
    m=mod('matched',S/'run_piqa_matched_seeds.py','0ff938f2183de75f9686d5112395e63825a8a5d25af4059434070b1c2b54fa41')
    repeats=mod('repeat',S/'run_awq_repeats.py','25499301ad4788d1ea37dae72d9565f4119ff3f410b6e2a77e0d4e7e122fbcdf')
    p=m.helper(R); _,_,orig,base,ev=repeats.context(R)
    matched=read(S/'piqa_matched_seeds_v1/piqa_matched_comparison.json')['protocol']
    st=matched['settings'];ck(p.digest(st)==matched['fingerprint'],'Matched protocol changed')
    m.environment(st['runtime'])
    awq=mod('awq',R/'awq_seed42/awq_qwen_runner.py',p.AWQ_SHA)
    loader=mod('loader',S/'recover_awq_biomedical.py',p.RECOVERY_SHA)
    smoke(awq); print('PASS: diagonal RTN and correlated dense-solve checks.',flush=True)
    data=read(S/'piqa_v1/prepared.json'); piqa=read(S/'piqa_v1/piqa_comparison.json')
    ck(data['fingerprint']==p.digest(data['settings'])==st['piqa_reference_fingerprint']==piqa['fingerprint'] and len(data['examples'])==1838 and p.digest(data['examples'])==p.ENCODED_SHA,'PIQA protocol differs')
    tk=lambda path:torch.load(path,map_location='cpu',weights_only=True)
    wiki=S/'repeats_v1/data/wikitext';cal=tk(wiki/f'seed_{SEED}/calibration_tokens.pt')
    ch=repeats.token_hash(cal); ck(cal.shape==(128,512) and ch==read(wiki/f'seed_{SEED}/calibration_manifest.json')['tokens_sha256']==st['wiki_checkpoints'][str(SEED)]['calibration']['tokens_sha256'],'Calibration draw mismatch')
    streams={'wikitext':tk(wiki/'evaluation_tokens.pt'),'biomedical':tk(S/'pubmedqa_contexts_v1/evaluation_tokens.pt')}
    for name,t in streams.items():
        k='wiki' if name=='wikitext' else name
        ck(t.shape==(1,ev[k+'_scored_tokens']+1) and repeats.token_hash(t)==ev[k+'_tokens_sha256'],'Test tokens differ: '+name)
    ck(base['model_revision']==p.REVISION and base['model_revision']==st['model_revision'],'Model revision mismatch')
    print('Verifying saved FP16 weights...',flush=True)
    ck(sha(PACK/'fp16_weights.pt')==st['fp16_weights_sha256'] and sha(PACK/'model_config.json')==data['settings']['provenance']['model_config_sha256'],'Model files differ')
    settings=dict(method='independent GPTQ: natural column order, static per-row contiguous affine grids from FP16 weights, 1% mean diagonal damping, blocksize 128, FP16 propagated block outputs, loss Hessian proportional to X.T@X; fake quantization in FP16 for scoring',group_size=128,bits=4,seed=SEED,calibration_hash=ch,model=base['model'],revision=base['model_revision'],runtime=st['runtime'],eval_protocol=ev,matched=matched['fingerprint'],piqa=data['fingerprint'],runner_sha256=sha(Path(__file__)),awq_sha=p.AWQ_SHA,loader_sha=p.RECOVERY_SHA,weight_sha256=st['fp16_weights_sha256'])
    fp=p.digest(settings);immutable(OUT/'protocol.json',settings,p.atomic_json)
    final=OUT/'comparison.json'
    if final.exists():
        result=read(final);ck(result['fingerprint']==fp,'Result mismatch');show(result);return
    model=loader.load_original(PACK/'model_config.json',PACK/'fp16_weights.pt',base)
    expected=data['settings']['provenance']['quantized_modules']
    names=[f'model.layers.{i}.{n}' for i,b in enumerate(model.model.layers) for n,layer in b.named_modules() if isinstance(layer,torch.nn.Linear)]
    ck(names==expected and len(names)==196,'Module list differs')
    hidden,kwargs=repeats.capture_inputs(model,cal)
    for i,block in enumerate(model.model.layers):
        path=OUT/f'block_{i:02d}.pt';print(f'Block {i+1}/28: '+('restore' if path.exists() else 'quantize'),flush=True)
        fresh=not path.exists()
        hidden,hh=collect(block,hidden,kwargs,awq,fresh)
        if fresh:
            encoded={}
            for stream,targets in STREAMS.items():
                u,dead=factor(hh.pop(stream))
                for n in targets:encoded[n]=quant(block.get_submodule(n).weight,u,dead)
                del u,dead
            payload=dict(fingerprint=fp,index=i,weights=encoded)
            tmp=path.with_suffix('.tmp'); torch.save(payload,tmp);tmp.replace(path)
        else:payload=tk(path)
        ck(payload['fingerprint']==fp and payload['index']==i and set(payload['weights'])=={n for v in STREAMS.values() for n in v},'Saved block differs')
        for n,obj in payload['weights'].items():
            w=block.get_submodule(n).weight
            v=decode(obj,GROUP,w.device,w.dtype);ck(v.shape==w.shape and torch.isfinite(v).all().item(),'Invalid restored weights');w.copy_(v)
        del v,payload,hh
        if fresh:del encoded
    del hidden,kwargs;gc.collect();torch.cuda.empty_cache()
    scpath=OUT/'ppl.json'
    scores=read(scpath) if scpath.exists() else dict(fingerprint=fp,results={})
    ck(scores['fingerprint']==fp,'Saved PPL fingerprint differs')
    for d,t in streams.items():
        if d not in scores['results']:
            print('Scoring '+d+' perplexity...',flush=True)
            scores['results'][d]=loader.evaluate(model,t,base['context_length'],base['stride'])
            p.atomic_json(scpath,scores)
        ck(scores['results'][d]['scored_tokens']==t.numel()-1 and math.isfinite(scores['results'][d]['perplexity']),'Invalid PPL')
    path=OUT/'piqa_predictions.json'
    run=read(path) if path.exists() else dict(fingerprint=fp,runtime=st['runtime'],mode=f'gptq_seed{SEED}',complete=False,predictions=[])
    ck(run['fingerprint']==fp,'PIQA checkpoint changed')
    m.validate_run(p,run,data,st['runtime'],complete=False)
    if not run['complete']:p.evaluate_questions(model,data['examples'],run,path,'cuda:0',f'GPTQ seed {SEED}')
    m.validate_run(p,run,data,st['runtime'])
    rows={}
    for k,old,pk in [('FP16','FP16','fp16'),('RTN','RTN_4bit','rtn')]:
        rows[k]={**{d:orig['rows'][old][d+'_perplexity'] for d in streams},**{k2:piqa['rows'][pk][k2] for k2 in ('acc','acc_norm')}}
    full=read(S/f'repeats_v1/wikitext_seed{SEED}/domain_evaluation.json')
    info=st['wiki_checkpoints'][str(SEED)]
    ck(full['awq_fingerprint']==info['fingerprint'] and full['settings']['calibration']==info['calibration'] and info['calibration']['seed']==SEED and full['settings']['evaluation_protocol']==ev,'AWQ calibration or evaluation differs')
    saved=read(S/'piqa_matched_seeds_v1/piqa_matched_comparison.json')['per_seed']
    refs=[v for v in saved if v['calibration']=='WikiText AWQ' and v['seed']==SEED]
    ck(len(refs)==1 and refs[0]['questions']==1838,'Missing same-seed AWQ accuracy')
    rows['AWQ']={**{d:full['results'][d]['perplexity'] for d in streams},**{k:refs[0][k+'_percent']/100 for k in ('acc','acc_norm')}}
    rows['GPTQ']={**{d:v['perplexity'] for d,v in scores['results'].items()},**{k:run['metrics'][k] for k in ('acc','acc_norm')}}
    result=dict(fingerprint=fp,protocol=settings,rows=rows,calibration=f'one WikiText draw; seed {SEED}, 128x512 tokens',accuracy_units='fraction in JSON, percent in printed table')
    p.atomic_json(final,result);show(result)
def show(result):
    print(f'Finished GPTQ seed {SEED}')
    print('Method | WikiText PPL | Biomedical PPL | PIQA raw accuracy | PIQA normalized accuracy')
    for k,v in result['rows'].items():
        print(f"{k:5s} | {v['wikitext']:.6f} | {v['biomedical']:.6f} | {v['acc']:.3%} | {v['acc_norm']:.3%}")
    print('Saved:',OUT/'comparison.json')
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'.run.lock').open('a') as lock,torch.inference_mode():
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);run()
