"""Qwen2.5-3B base: FP16/RTN/WikiText-calibrated AWQ. Separate processes, immutable protocol."""
from pathlib import Path
import json, hashlib, importlib.util, sys, math, gc, statistics, re
ROOT=Path('/content/drive/MyDrive/AWQ_Final_Project')
S=ROOT/'calibration_study'; OUT=S/'qwen25_3b_core_v1'; SRC=OUT/'code'
WIKI=S/'repeats_v1/data/wikitext'; BIO=S/'pubmedqa_contexts_v1'
ID='Qwen/Qwen2.5-3B'; OLD='Qwen/Qwen2.5-1.5B'; OLD_REV='8faed761d45a263340a0528343f099c05c9a4323'
SEEDS=[42,123,456]; DOMS=['wikitext','biomedical']; N=dict(wikitext=299077,biomedical=159293)
SLOTS=['fp16','rtn']+[f'awq_{s}' for s in SEEDS]
SOURCE={'awq':(ROOT/'awq_seed42/awq_qwen_runner.py','eced0d71dd2a4110e50bad851afc320e1134887d0ca0fc6172daa4c7079028bd'),
        'draws':(S/'run_awq_repeats.py','25499301ad4788d1ea37dae72d9565f4119ff3f410b6e2a77e0d4e7e122fbcdf'),
        'ppl':(S/'recover_awq_biomedical.py','799806e749ef97d4fc190f341103757229e08119c6d4b761f34bf2fd6d2fea5c')}
def ck(test,msg):
    if not test: raise RuntimeError(msg)
def read(p):return json.loads(p.read_text())
def put(p,v):
    t=p.with_suffix('.tmp'); t.write_text(json.dumps(v,indent=2,allow_nan=False)); t.replace(p)
def preserve(p,v):
    if p.exists(): ck(read(p)==v,f'Saved protocol mismatch: {p}')
    else: put(p,v)
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def check_code():
    for k,(p,h) in SOURCE.items():ck(sha(p)==h,f'Changed {k} helper: {p}')
    # Process owns a fresh unpublished copy of the model. Avoid a second 6+ GB GPU model.
    raw=SOURCE['awq'][0].read_text(); old='model_awq = copy.deepcopy(model_fp16).eval()'; new='model_awq = model_fp16.eval()'
    ck(raw.count(old)==1,'AWQ allocation site differs')
    p=SRC/'awq_single_model.py'; s=raw.replace(old,new)
    if p.exists():ck(p.read_text()==s,'AWQ runner mismatch')
    else: p.write_text(s)
def runtime():
    import torch,transformers
    torch.backends.cuda.matmul.allow_tf32=False
    v=dict(python=sys.version.split()[0],torch=str(torch.__version__),transformers=transformers.__version__,gpu=torch.cuda.get_device_name(0),attention='sdpa',dtype='float16',matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32)
    ck(v==dict(python='3.13.16',torch='2.11.0+cu130',transformers='5.21.0',gpu='Tesla T4',attention='sdpa',dtype='float16',matmul_allow_tf32=False),'Runtime mismatch: '+str(v))
    return v
def get_inputs():
    import torch
    draws=load('cal_helpers',SOURCE['draws'][0]); _,_,original,base,ev=draws.context(ROOT)
    ck(base['model_revision']==OLD_REV,'Wrong 1.5B source checkpoint')
    prepared=read(WIKI/'prepared.json');draws.validate_cached_data(WIKI,prepared,original,ev)
    tests={d:torch.load(path/'evaluation_tokens.pt',weights_only=True,map_location='cpu') for d,path in zip(DOMS,(WIKI,BIO))}
    for d,t in tests.items():
        k='wiki' if d=='wikitext' else d
        ck(tuple(t.shape)==(1,N[d]+1) and draws.token_hash(t)==ev[k+'_tokens_sha256'] and ev[k+'_scored_tokens']==N[d],'Wrong '+d+' tokens')
    return draws,prepared,tests,ev
def preflight():
    from transformers import AutoTokenizer,AutoConfig
    from huggingface_hub import model_info
    check_code(); env=runtime(); draws,prepared,tests,ev=get_inputs()
    path=OUT/'protocol.json'
    rev=read(path)['revision'] if path.exists() else model_info(ID).sha
    ck(re.fullmatch(r'[0-9a-f]{40}',rev),'Missing exact checkpoint revision')
    # Compare the complete tokenization pipeline, not just vocab size or probe strings.
    def tok(repo,revision):
        t=AutoTokenizer.from_pretrained(repo,revision=revision,use_fast=True)
        return digest(json.loads(t.backend_tokenizer.to_str()))
    a=tok(OLD,OLD_REV); b=tok(ID,rev)
    ck(a==b,'Different tokenizer pipelines. Stop before using the 1.5B token caches.')
    c=AutoConfig.from_pretrained(ID,revision=rev)
    ck((c.model_type,c.num_hidden_layers,c.hidden_size,c.intermediate_size)==('qwen2',36,2048,11008),'Unexpected 3B configuration')
    settings=dict(model=ID,revision=rev,seeds=SEEDS,runtime=env,tokenizer_sha=a,source_model=OLD,source_revision=OLD_REV,evaluation_protocol=ev,calibration_hashes={str(s):prepared['calibrations'][str(s)]['tokens_sha256'] for s in SEEDS},context=1024,stride=512,group_size=128,quantized_projections=252,calibration_domain='WikiText',calibration_sequences=128,calibration_length=512,primary='AWQ minus RTN WikiText perplexity (negative favors AWQ)',secondary='AWQ minus RTN biomedical-context perplexity',code={k:h for k,(_,h) in SOURCE.items()},derived_awq=sha(SRC/'awq_single_model.py'),runner=sha(Path(__file__)))
    preserve(path,settings)
    print('Verified matching tokenizers, calibration draws and test streams. Revision:',rev,flush=True)
def scores(slot,p):
    path=OUT/slot/'scores.json'
    result=read(path) if path.exists() else {'protocol':digest(p),'slot':slot,'results':{}}
    ck(result['protocol']==digest(p) and result['slot']==slot,'Score provenance mismatch')
    ck(set(result['results'])<=set(DOMS),'Unexpected test')
    for d,r in result['results'].items():
        ck(r['scored_tokens']==N[d] and math.isfinite(r['perplexity']) and r['perplexity']>=1,'Invalid '+d+' score')
    return result
def worker(slot):
    import torch
    from transformers import AutoModelForCausalLM
    p=read(OUT/'protocol.json');check_code();ck(runtime()==p['runtime'] and slot in SLOTS,'Run identity differs')
    folder=OUT/slot;folder.mkdir(exist_ok=True)
    r=scores(slot,p)
    if len(r['results'])==2: print('Reusing verified',slot);return
    draws,prepared,tests,ev=get_inputs()
    awq=load('core_awq',SRC/'awq_single_model.py');ppl=load('eval_helper',SOURCE['ppl'][0])
    print('Loading fresh',ID,slot,flush=True)
    model=AutoModelForCausalLM.from_pretrained(ID,revision=p['revision'],dtype=torch.float16,attn_implementation='sdpa',device_map={'':'cuda:0'},use_safetensors=True).eval()
    blocks=model.model.layers
    expected={'self_attn.'+x+'_proj' for x in ('q','k','v','o')}|{'mlp.'+x+'_proj' for x in ('gate','up','down')}
    ck(len(blocks)==36 and all({n for n,v in block.named_modules() if isinstance(v,torch.nn.Linear)}==expected for block in blocks),'Projection set differs')
    ck(all(v.device.type=='cuda' and v.dtype==torch.float16 for v in model.parameters()),'Incorrect weights placement or precision')
    if slot=='rtn':
        for block in blocks:awq.quantize_block(block,128)
    elif slot!='fp16':
        seed=int(slot.split('_')[1]);cal=torch.load(WIKI/f'seed_{seed}/calibration_tokens.pt',weights_only=True,map_location='cpu')
        ck(draws.token_hash(cal)==p['calibration_hashes'][str(seed)],'Wrong seed input')
        hidden,kw=draws.capture_inputs(model,cal)
        ck(tuple(hidden.shape)==(128,512,2048),'Captured shape differs')
        model,summary=awq.run_awq(model,hidden,kw,metadata={'seed':seed,'protocol':digest(p)},output_dir=folder,group_size=128)
        ck(summary['complete'] and summary['completed_blocks']==36,'Incomplete AWQ run')
        del hidden,kw,cal;gc.collect();torch.cuda.empty_cache()
    for d,t in tests.items():
        if d in r['results']:continue
        print('Evaluating',slot,'on',d,flush=True)
        z=ppl.evaluate(model,t,1024,512)
        z['representation']='FP16' if slot=='fp16' else 'simulated W4A16 weights stored as FP16'
        ck(z['scored_tokens']==N[d] and math.isfinite(z['perplexity']) and z['perplexity']>=1,'Bad scores')
        r['results'][d]=z;put(folder/'scores.json',r)
        print('Saved',slot,d,z['perplexity'],flush=True)
def summarize(p,rows):
    out={}
    for d in DOMS:
        get=lambda k:rows[k]['results'][d]['perplexity']
        v=[get(f'awq_{s}') for s in SEEDS]
        out[d]={'FP16':get('fp16'),'RTN':get('rtn'),'AWQ_mean':statistics.mean(v),'AWQ_sample_SD':statistics.stdev(v),'AWQ_minus_RTN':{str(s):a-get('rtn') for s,a in zip(SEEDS,v)}}
    return {'protocol':p,'individual':rows,'summary':out}
def report():
    p=read(OUT/'protocol.json');rows={s:scores(s,p) for s in SLOTS}
    ck(all(set(r['results'])==set(DOMS) for r in rows.values()),'Incomplete results')
    result=summarize(p,rows);where=OUT/'comparison.json';put(where,result)
    print('COMPLETE — Qwen2.5-3B; lower perplexity is better.')
    for d,z in result['summary'].items():
        print(f"{d}: FP16 {z['FP16']:.5f} | RTN {z['RTN']:.5f} | AWQ {z['AWQ_mean']:.5f} ± {z['AWQ_sample_SD']:.5f}; paired AWQ − RTN:", {s:round(v,6) for s,v in z['AWQ_minus_RTN'].items()})
    print('Saved:',where)
if __name__=='__main__':
    stage=sys.argv[1]
    if stage=='preflight':preflight()
    elif stage=='report':report()
    else:worker(stage)
