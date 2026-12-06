"""Three-seed AWQ domain study. Run this file in a fresh Python process.

The parent starts one child per stage so GPU models cannot accumulate across
runs. Existing seed-42 results are read only. New blocks and evaluations are
checkpointed to Drive; matching completed work is skipped on restart.
The original AWQ algorithm source is imported unchanged and hash-checked.
"""
from pathlib import Path
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import random
import statistics
import subprocess
import sys
import time

AWQ_SHA = 'eced0d71dd2a4110e50bad851afc320e1134887d0ca0fc6172daa4c7079028bd'
RECOVERY_SHA = '799806e749ef97d4fc190f341103757229e08119c6d4b761f34bf2fd6d2fea5c'
SEEDS = (42, 123, 456)
DOMAINS = ('wikitext', 'biomedical')


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def token_hash(tokens):
    return hashlib.sha256(tokens.detach().cpu().contiguous().numpy().astype('<i8', copy=False).tobytes()).hexdigest()


def load_module(name, path, digest):
    require(sha(path) == digest, f'Helper source changed: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def context(root):
    root = Path(root)
    study = root / 'calibration_study'
    original = read(study / 'domain_comparison_seed42.json')
    base = original['original_comparison']['fp16']
    protocol = original['biomedical_calibrated_awq']['evaluation_protocol']
    require(base['model'] == 'Qwen/Qwen2.5-1.5B', 'Unexpected model.')
    require(base['context_length'] == 1024 and base['stride'] == 512, 'Unexpected evaluation protocol.')
    require(sha(root / 'awq_seed42/awq_qwen_runner.py') == AWQ_SHA, 'AWQ source differs.')
    require(sha(study / 'recover_awq_biomedical.py') == RECOVERY_SHA, 'Recovery helper differs.')
    return root, study, original, base, protocol


def save_tensor(path, tokens):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        old = torch.load(path, map_location='cpu', weights_only=True)
        require(old.shape == tokens.shape and token_hash(old) == token_hash(tokens), f'Token cache differs: {path}')
        return
    tmp = path.with_name(path.name + '.tmp')
    torch.save(tokens, tmp)
    tmp.replace(path)


def sample_blocks(pool, seed, samples=128, length=512):
    import torch
    count = pool.numel() // length
    indices = random.Random(seed).sample(range(count), samples)
    return torch.stack([pool[0, i*length:(i+1)*length] for i in indices]).contiguous(), indices


def validate_cached_data(directory, report, original, protocol):
    import torch
    cal42 = original['original_comparison']['awq']['calibration']
    require(report['reference_seed42_calibration'] == cal42, 'Original calibration metadata changed.')
    require(report['test_tokens_sha256'] == protocol['wiki_tokens_sha256'], 'Test reference changed.')
    test = torch.load(directory / 'evaluation_tokens.pt', map_location='cpu', weights_only=True)
    require(token_hash(test) == protocol['wiki_tokens_sha256'] and test.numel()-1 == 299077,
            'Cached WikiText test tokens differ.')
    for seed in SEEDS:
        meta = read(directory / f'seed_{seed}/calibration_manifest.json')
        ids = torch.load(directory / f'seed_{seed}/calibration_tokens.pt', map_location='cpu', weights_only=True)
        require(meta == report['calibrations'][str(seed)], 'Calibration manifest changed.')
        require(tuple(ids.shape) == (128,512) and token_hash(ids) == meta['tokens_sha256'],
                'Cached calibration tokens differ.')


def prepare(root):
    root, study, original, base, protocol = context(root)
    directory = study / 'repeats_v1/data/wikitext'
    report_path = directory / 'prepared.json'
    if report_path.exists():
        validate_cached_data(directory, read(report_path), original, protocol)
        print('Reusing verified WikiText calibration and test tokens.', flush=True)
        return
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer
    cal42 = original['original_comparison']['awq']['calibration']
    print('Preparing pinned WikiText data on CPU; no model is loaded here.', flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base['model'], revision=base['model_revision'])
    dataset = load_dataset(base['dataset'], base['dataset_config'], revision=base['dataset_revision'])
    def encode(split):
        text = base['text_separator'].join(dataset[split]['text'])
        return tokenizer(text, add_special_tokens=False, truncation=False,
                         return_tensors='pt', verbose=False)['input_ids'].cpu().long().contiguous()
    test = encode('test')
    require(token_hash(test) == protocol['wiki_tokens_sha256'] and test.numel()-1 == base['scored_tokens'],
            'WikiText test reconstruction differs from seed 42. No GPU runs started.')
    pool = encode('train')
    replay, indices42 = sample_blocks(pool, 42)
    require(indices42 == cal42['block_indices'] and token_hash(replay) == cal42['tokens_sha256'],
            'WikiText calibration reconstruction differs from seed 42. No GPU runs started.')
    save_tensor(directory / 'evaluation_tokens.pt', test)
    pool_sha = token_hash(pool)
    manifests = {}
    for seed in SEEDS:
        tokens, indices = sample_blocks(pool, seed)
        manifest = copy.deepcopy(cal42)
        manifest.update(seed=seed, block_indices=indices, tokens_sha256=token_hash(tokens),
                        pool_tokens_sha256=pool_sha, pool_full_blocks=pool.numel()//512)
        target = directory / f'seed_{seed}'
        save_tensor(target / 'calibration_tokens.pt', tokens)
        if (target / 'calibration_manifest.json').exists():
            require(read(target / 'calibration_manifest.json') == manifest, 'Calibration metadata differs.')
        atomic_json(target / 'calibration_manifest.json', manifest)
        manifests[str(seed)] = manifest
    overlap = {f'{a}_vs_{b}': len(set(manifests[str(a)]['block_indices']) & set(manifests[str(b)]['block_indices']))
               for i,a in enumerate(SEEDS) for b in SEEDS[i+1:]}
    report = {'reference_seed42_calibration': cal42, 'test_tokens_sha256': token_hash(test),
              'calibration_pool_tokens_sha256': pool_sha, 'calibrations': manifests,
              'sampled_block_overlap_counts': overlap,
              'note': 'Seeds share one training pool and can share sampled blocks.'}
    atomic_json(report_path, report)
    validate_cached_data(directory, report, original, protocol)
    print('WikiText preparation verified against the original seed-42 token hashes.', flush=True)


def capture_inputs(model, token_ids):
    import torch
    from tqdm.auto import tqdm
    class Captured(Exception):
        pass
    def cpu_tree(value):
        if isinstance(value,torch.Tensor): return value.detach().cpu()
        if isinstance(value,dict): return {k:cpu_tree(v) for k,v in value.items()}
        if isinstance(value,(tuple,list)): return type(value)(cpu_tree(v) for v in value)
        if value is None or isinstance(value,(bool,int,float,str)): return value
        raise TypeError(f'Unexpected captured argument: {type(value)}')
    def same(a,b):
        if type(a) is not type(b): return False
        if isinstance(a,torch.Tensor): return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
        if isinstance(a,dict): return a.keys()==b.keys() and all(same(a[k],b[k]) for k in a)
        if isinstance(a,(tuple,list)): return len(a)==len(b) and all(same(x,y) for x,y in zip(a,b))
        return a==b
    captured, shared = [], None
    device = next(model.parameters()).device
    def hook(module,args,kwargs):
        nonlocal shared
        kwargs = dict(kwargs)
        if len(args)==1: hidden=args[0]
        elif not args and 'hidden_states' in kwargs: hidden=kwargs.pop('hidden_states')
        else: raise RuntimeError('Unexpected decoder call layout.')
        cpu_kwargs = cpu_tree(kwargs)
        if shared is None: shared=cpu_kwargs
        else: require(same(shared,cpu_kwargs), 'Calibration masks/positions differ between blocks.')
        captured.append(hidden.detach().cpu())
        raise Captured()
    handle=model.model.layers[0].register_forward_pre_hook(hook,with_kwargs=True)
    try:
        with torch.no_grad():
            for row in tqdm(token_ids.split(1),desc='Collecting calibration inputs'):
                before=len(captured)
                try: model(input_ids=row.to(device),use_cache=False)
                except Captured: pass
                require(len(captured)==before+1, 'Capture failed.')
    finally:
        handle.remove()
    inputs=torch.cat(captured,dim=0)
    require(torch.isfinite(inputs).all().item(), 'Non-finite calibration inputs.')
    return inputs, shared


def worker(root, domain, seed):
    import gc
    import torch
    import transformers
    root, study, original, base, protocol = context(root)
    require(domain in DOMAINS and seed in (123,456), 'Unexpected new run.')
    environment = original['original_comparison']['environment']
    require(torch.cuda.is_available(), 'Enable a GPU runtime.')
    require(str(torch.__version__)==environment['torch'], 'PyTorch differs from the seed-42 environment.')
    require(transformers.__version__==environment['transformers'], 'Transformers differs from the seed-42 environment.')
    require(torch.cuda.get_device_name(0)==original['biomedical_baselines']['metadata']['gpu'],
            'Use a Tesla T4 runtime to keep the GPU consistent with seed 42.')
    bio_dir = study / 'pubmedqa_contexts_v1'
    wiki_dir = study / 'repeats_v1/data/wikitext'
    data_dir = wiki_dir if domain=='wikitext' else bio_dir
    calibration_manifest = read(data_dir / f'seed_{seed}/calibration_manifest.json')
    calibration = torch.load(data_dir / f'seed_{seed}/calibration_tokens.pt', map_location='cpu', weights_only=True)
    require(tuple(calibration.shape)==(128,512) and token_hash(calibration)==calibration_manifest['tokens_sha256'],
            'Calibration token identity differs.')
    require(calibration_manifest['seed']==seed and calibration_manifest['samples']==128 and
            calibration_manifest['sequence_length']==512 and calibration_manifest['total_tokens']==65536,
            'Calibration budget differs.')
    bio_summary = read(bio_dir / 'biomedical_data_summary.json')
    require(bio_summary['checks']['shared_pmids']==0 and bio_summary['checks']['shared_normalized_exact_contexts']==0,
            'Biomedical calibration/test overlap detected.')
    if domain=='biomedical':
        require(calibration_manifest==bio_summary['calibrations'][str(seed)], 'Biomedical manifest changed.')
    else:
        require(calibration_manifest==read(wiki_dir / 'prepared.json')['calibrations'][str(seed)], 'WikiText manifest changed.')
    wiki_ids=torch.load(wiki_dir / 'evaluation_tokens.pt',map_location='cpu',weights_only=True)
    bio_ids=torch.load(bio_dir / 'evaluation_tokens.pt',map_location='cpu',weights_only=True)
    for name,ids in [('wiki',wiki_ids),('biomedical',bio_ids)]:
        require(token_hash(ids)==protocol[name+'_tokens_sha256'] and ids.numel()-1==protocol[name+'_scored_tokens'],
                f'{name} evaluation tokens differ.')
    output=study / f'repeats_v1/{domain}_seed{seed}'
    output.mkdir(parents=True,exist_ok=True)
    settings={'model':base['model'],'model_revision':base['model_revision'],'calibration_domain':domain,
              'calibration':calibration_manifest,'evaluation_protocol':protocol,
              'awq_implementation_sha256':AWQ_SHA,'loader_implementation_sha256':RECOVERY_SHA,
              'orchestration_sha256':sha(__file__), 'torch':str(torch.__version__),
              'transformers':transformers.__version__,'gpu':torch.cuda.get_device_name(0),
              'group_size':128,'precision':'W4A16','representation':'simulated_4bit_weights_stored_as_fp16',
              'method':'AWQ reimplementation: scaling and clipping'}
    result_path=output / 'domain_evaluation.json'
    result={'settings':settings,'results':{}}
    if result_path.exists():
        result=read(result_path)
        require(result['settings']==settings, 'Saved repeat settings differ; no results overwritten.')
        for name,entry in result['results'].items():
            expected=protocol['wiki_scored_tokens' if name=='wikitext' else 'biomedical_scored_tokens']
            require(entry['scored_tokens']==expected and math.isfinite(entry['perplexity']), 'Invalid cached score.')
        if all(name in result['results'] for name in DOMAINS):
            print(f'Reusing completed {domain} seed {seed}.',flush=True)
            return
    print(f'\nSTART: {domain} calibration, seed {seed}',flush=True)
    recovery=load_module('repeat_recovery',study/'recover_awq_biomedical.py',RECOVERY_SHA)
    awq=load_module('repeat_awq',root/'awq_seed42/awq_qwen_runner.py',AWQ_SHA)
    packed=root/'awq_seed42/packed_storage_v1'
    weights=packed/'fp16_weights.pt'
    require(weights.stat().st_size==read(packed/'packed_comparison.json')['packed_storage']['fp16']['file_bytes'],
            'Saved original weight file size differs.')
    torch.backends.cuda.matmul.allow_tf32=False
    started=time.perf_counter()
    source=recovery.load_original(packed/'model_config.json',weights,base)
    inputs,kwargs=capture_inputs(source,calibration)
    require(tuple(inputs.shape)==(128,512,1536), 'Captured input shape differs.')
    model,summary=awq.run_awq(source,inputs,kwargs,
        metadata={'baseline':copy.deepcopy(base),'calibration':calibration_manifest},
        output_dir=str(output),group_size=128)
    del inputs,kwargs,source
    gc.collect(); torch.cuda.empty_cache()
    if 'awq_fingerprint' in result:
        require(result['awq_fingerprint']==summary['fingerprint'],'Checkpoint fingerprint changed.')
    result['awq_fingerprint']=summary['fingerprint']
    atomic_json(result_path,result)
    for evaluation_domain,ids in [('wikitext',wiki_ids),('biomedical',bio_ids)]:
        if evaluation_domain in result['results']:
            print(f'Reusing saved {evaluation_domain} evaluation.',flush=True)
            continue
        print(f'Evaluating {domain}-calibrated AWQ on {evaluation_domain}...',flush=True)
        result['results'][evaluation_domain]=recovery.evaluate(model,ids,base['context_length'],base['stride'])
        atomic_json(result_path,result)
        print(f"Saved {evaluation_domain}: {result['results'][evaluation_domain]['perplexity']:.6f}",flush=True)
    result['elapsed_seconds_this_invocation']=time.perf_counter()-started
    atomic_json(result_path,result)
    print(f'FINISHED: {domain} seed {seed}. Child process will release its model.',flush=True)


def summarize(root):
    root,study,original,base,protocol=context(root)
    runs=[]
    for domain,label in [('wikitext','AWQ_WikiText_seed42'),('biomedical','AWQ_PubMedQA_seed42')]:
        runs.append({'calibration_domain':domain,'seed':42,**original['rows'][label]})
    evidence={}
    for seed in (123,456):
        for domain in DOMAINS:
            data=read(study/f'repeats_v1/{domain}_seed{seed}/domain_evaluation.json')
            settings=data['settings']
            require(settings['evaluation_protocol']==protocol and settings['awq_implementation_sha256']==AWQ_SHA,
                    'Repeat protocol/source mismatch.')
            require(settings['calibration_domain']==domain and settings['calibration']['seed']==seed,
                    'Repeat label mismatch.')
            row={'calibration_domain':domain,'seed':seed}
            for corpus in DOMAINS:
                result=data['results'][corpus]
                expected=protocol['wiki_scored_tokens' if corpus=='wikitext' else 'biomedical_scored_tokens']
                require(result['scored_tokens']==expected and math.isfinite(result['perplexity']), 'Invalid repeat score.')
                row[corpus+'_perplexity']=result['perplexity']
            runs.append(row)
            evidence[f'{domain}_seed{seed}']=data
    stats={}
    for domain in DOMAINS:
        stats[domain]={}
        for corpus in DOMAINS:
            values=[r[corpus+'_perplexity'] for r in runs if r['calibration_domain']==domain]
            require(len(values)==3,'Expected exactly three calibration draws.')
            mean=statistics.mean(values)
            stats[domain][corpus]={'mean':mean,'sample_std':statistics.stdev(values),
                                  'min':min(values),'max':max(values),'n':3,
                                  'mean_increase_over_fp16_percent':100*(mean/original['rows']['FP16'][corpus+'_perplexity']-1)}
    wiki_prep=read(study/'repeats_v1/data/wikitext/prepared.json')
    bio_prep=read(study/'pubmedqa_contexts_v1/biomedical_data_summary.json')
    summary={'model':base['model'],'model_revision':base['model_revision'],
             'seeds':list(SEEDS),'runs':runs,'statistics':stats,
             'baselines':{k:original['rows'][k] for k in ('FP16','RTN_4bit')},
             'calibration_samples':128,'calibration_sequence_length':512,'calibration_tokens':65536,
             'sampled_block_overlap_counts':{'wikitext':wiki_prep['sampled_block_overlap_counts'],
                                            'biomedical':bio_prep['sampled_block_overlap_counts']},
             'seed42_evidence':original,'repeat_evidence':evidence,
             'limitations':['Three calibration draws per source; descriptive variability, not proof of significance.',
                            'Draws share a calibration pool and may share blocks.',
                            'Compare models within a test corpus, not raw perplexities across corpora.',
                            'Biomedical results measure abstract-context perplexity, not medical QA accuracy.',
                            'These evaluations use simulated 4-bit weights in FP16; packed memory measurements are separate.']}
    path=study/'domain_comparison_3seeds.json'
    atomic_json(path,summary)
    print('\nALL FOUR NEW RUNS COMPLETED.',flush=True)
    print(json.dumps({'runs':runs,'statistics':stats},indent=2),flush=True)
    print('Saved: '+str(path),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='/content/drive/MyDrive/AWQ_Final_Project')
    parser.add_argument('--stage',choices=('all','prepare','worker','summarize'),default='all')
    parser.add_argument('--domain',choices=DOMAINS)
    parser.add_argument('--seed',type=int,choices=(123,456))
    args=parser.parse_args()
    if args.stage=='prepare': return prepare(args.project)
    if args.stage=='worker': return worker(args.project,args.domain,args.seed)
    if args.stage=='summarize': return summarize(args.project)
    context(args.project)
    command=[sys.executable,'-u',str(Path(__file__).resolve()),'--project',args.project]
    subprocess.run(command+['--stage','prepare'],check=True)
    for seed in (123,456):
        for domain in DOMAINS:
            subprocess.run(command+['--stage','worker','--domain',domain,'--seed',str(seed)],check=True)
    summarize(args.project)


if __name__=='__main__':
    main()
