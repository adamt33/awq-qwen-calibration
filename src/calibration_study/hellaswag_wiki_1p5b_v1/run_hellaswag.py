from pathlib import Path
import hashlib, json, sys, importlib.util, statistics, math, re, gc
import torch, numpy as np
from datasets import load_dataset
from huggingface_hub import dataset_info
from transformers import AutoTokenizer
from tqdm.auto import tqdm
R=Path('/content/drive/MyDrive/AWQ_Final_Project')
S=R/'calibration_study'; O=S/'hellaswag_wiki_1p5b_v1'
def ck(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def read(p): return json.loads(p.read_text())
def put(p,v):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(v,allow_nan=False));t.replace(p)
def frozen(p,v):
    if p.exists(): ck(read(p)==v,'Saved settings differ: '+str(p))
    else: put(p,v)
def load(path):
    spec=importlib.util.spec_from_file_location(path.stem,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
mp=S/'run_piqa_matched_seeds.py'
ck(sha(mp)=='0ff938f2183de75f9686d5112395e63825a8a5d25af4059434070b1c2b54fa41','Matched runner changed')
m=load(mp); p=m.helper(R)
_,_,original,manifest,prov=p.context(R)
base=original['fp16']; saved=p.read(S/'piqa_matched_seeds_v1/piqa_matched_comparison.json')['protocol']
s=saved['settings'];ck(p.digest(s)==saved['fingerprint'],'Bad matched PIQA fingerprint')
m.environment(s['runtime'])
pack=R/'awq_seed42/packed_storage_v1';weights=pack/'fp16_weights.pt'
print('Checking FP16 weights and AWQ recipes...',flush=True)
ck(sha(weights)==s['fp16_weights_sha256'],'FP16 weights differ')
seeds=(42,123,456)
for seed in seeds:
    folder=R/'awq_seed42' if seed==42 else S/f'repeats_v1/wikitext_seed{seed}'
    ck(m.checkpoint(p,folder,manifest,base,seed)==s['wiki_checkpoints'][str(seed)],'Changed checkpoint')
proj=p.read(S/'piqa_v1/prepared.json')['settings']['provenance']
ck(proj==prov,'Model provenance differs')
pp=O/'protocol.json';repo='Rowan/hellaswag'
rev=read(pp)['revision'] if pp.exists() else dataset_info(repo).sha
ck(re.fullmatch('[0-9a-f]{40}',rev),'Dataset revision missing')
data=load_dataset(repo,split='validation',revision=rev)
ck(len(data)==10042,'Expected all 10,042 labeled validation items')
tok=AutoTokenizer.from_pretrained(p.MODEL,revision=p.REVISION,use_fast=True)
def clean(t):
    return re.sub(r'\[.*?\]','',t.strip().replace(' [title]','. ')).replace('  ',' ')
def ids(t):return tok.encode(t,add_special_tokens=False)
items=[]
for d in tqdm(data,desc='Preparing identical questions'):
    prompt=clean(d['activity_label']+': '+d['ctx_a']+' '+d['ctx_b'].capitalize()).rstrip()
    context=ids(prompt); ends=[clean(e) for e in d['endings']]; choices=[];label=int(d['label'])
    ck(len(ends)==4 and 0<=label<4 and len(context)>0,'Invalid item')
    for e in ends:
        full=ids(prompt+' '+e)
        ck(len(e)>0 and full[:len(context)]==context and len(full)>len(context),'Unexpected tokenization boundary')
        choices.append(full)
    items.append([len(context),choices,[len(e) for e in ends],label])
protocol=dict(version=1,model=p.MODEL,model_revision=p.REVISION,dataset=repo,revision=rev,split='validation',n=len(items),seeds=list(seeds),zero_shot=True,group_size=128,calibration='WikiText',primary='accuracy after dividing continuation log likelihood by cleaned ending character count (no separator)',secondary='raw accuracy',saved_model_protocol=saved['fingerprint'],runtime=s['runtime'],encoded_sha=p.digest(items),script=sha(Path(__file__)))
frozen(pp,protocol); identity=p.digest(protocol)
awq=p.load_module('hs_awq',R/'awq_seed42/awq_qwen_runner.py',p.AWQ_SHA)
recovery=p.load_module('hs_load',S/'recover_awq_biomedical.py',p.RECOVERY_SHA)
@torch.inference_mode()
def evaluate(model,item):
    ctx,choices,lengths,label=item
    n=max(map(len,choices))-1
    x=torch.full((4,n),tok.eos_token_id,dtype=torch.long,device='cuda')
    mask=torch.zeros_like(x)
    for j,v in enumerate(choices):
        k=len(v)-1;x[j,:k]=torch.tensor(v[:-1],device='cuda');mask[j,:k]=1
    logits=model(input_ids=x,attention_mask=mask,use_cache=False).logits
    scores=[]
    for j,v in enumerate(choices):
        z=logits[j,ctx-1:len(v)-1].float()
        targets=torch.tensor(v[ctx:],device='cuda')
        scores.append(-torch.nn.functional.cross_entropy(z,targets,reduction='sum').item())
    ck(all(math.isfinite(x) for x in scores),'Nonfinite answer score')
    return scores
rows={};chunk=100
for key in ('fp16','rtn','awq_42','awq_123','awq_456'):
    folder=O/key;folder.mkdir(exist_ok=True);model=None;ans=[]
    for start in tqdm(range(0,len(items),chunk),desc=key):
        stop=min(len(items),start+chunk);path=folder/f'{start:05d}.json'
        if not path.exists():
            if model is None:
                model=recovery.load_original(pack/'model_config.json',weights,base).eval()
                info=s['wiki_checkpoints'][key.split('_')[1]] if key.startswith('awq') else s['wiki_checkpoints']['42']
                names=p.restore_variant(model,'full_awq' if key.startswith('awq') else key,awq,Path(info['directory']),128,info['fingerprint'])
                ck(names==([] if key=='fp16' else prov['quantized_modules']),'Quantized layers differ')
            preds=[evaluate(model,v) for v in items[start:stop]]
            put(path,dict(protocol=identity,key=key,start=start,scores=preds))
        block=read(path);preds=block['scores']
        ck((block['protocol'],block['key'],block['start'],len(preds))==(identity,key,start,stop-start),'Partial output mismatch')
        for item,sc in zip(items[start:stop],preds):
            ck(len(sc)==4 and all(math.isfinite(v) for v in sc),'Bad scores')
            norm=[v/l for v,l in zip(sc,item[2])]
            ans.append([int(np.argmax(norm)==item[3]),int(np.argmax(sc)==item[3])])
    rows[key]=np.asarray(ans,dtype=np.int8)
    del model;gc.collect();torch.cuda.empty_cache()
metrics={k:dict(zip(('normalized_pct','raw_pct'),(v.mean(0)*100).tolist())) for k,v in rows.items()}
# Resample questions, preserving the pairing across all five runs and three fixed seeds.
ds=np.stack([rows['awq_'+str(s0)]-rows['rtn'] for s0 in seeds])
means=ds.mean(0);rng=np.random.default_rng(20261116);bootstrap=[]
for _ in range(200):
    ix=rng.integers(0,len(items),size=(50,len(items)))
    bootstrap.extend(100*means[ix].mean(1))
ci=np.quantile(bootstrap,[.025,.975],axis=0).T.tolist()
awqs=[metrics['awq_'+str(v)] for v in seeds]
result=dict(protocol=protocol,percent=metrics,awq_mean_sd={k:[statistics.mean(q[k] for q in awqs),statistics.stdev(q[k] for q in awqs)] for k in awqs[0]},awq_minus_rtn_pp=(100*means.mean(0)).tolist(),paired_question_95pct_intervals=ci,metric_order=['normalized','raw'],win_loss_by_seed_norm={str(sd):[int((d[:,0]==1).sum()),int((d[:,0]==-1).sum())] for sd,d in zip(seeds,ds)})
put(O/'comparison.json',result)
print('COMPLETE — HellaSwag, Qwen2.5-1.5B')
for k,v in result.items():
    if k!='protocol':print(k,':',v)
print('Saved:',O/'comparison.json')
