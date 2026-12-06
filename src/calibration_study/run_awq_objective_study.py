"""Controlled AWQ scale-objective study, v1. Starts with the saved mixed seed 42.

Ordinary pooled AWQ is READ from completed checkpoints. Two new variants use
exactly the same calibration inputs and candidate scales: mean normalized MSE
and maximum normalized MSE across the two calibration domains. Clipping,
grouping, quantization, FP16 propagation, and evaluation helpers are unchanged.
No result from evaluation is used to choose a scale or hyperparameter.

Each GPU stage runs in its own process. Recipes save after each decoder block;
PIQA predictions save every 50 questions. Rerun the same command to resume.
New results: calibration_study/scale-objective-v1/seed_<seed>/.
This evaluates simulated W4A16 quality, NOT packed-memory or speed benefits.

Reference: MIT Han Lab llm-awq, revision
d6e797a42b9ef7778de8ee2352116e0f48a78d61. The project's existing adaptations
(FP32 arithmetic, batch-one search, Qwen2 call conventions) are preserved.
The new search follows the original search implementation with a changed
selection criterion. It is not an official-library run or a novelty claim.

Algorithm portions adapted from MIT Han Lab llm-awq (MIT License):
Copyright (c) 2023 MIT HAN Lab
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time

VERSION = 'scale-objective-v1'
AWQ_SHA = 'eced0d71dd2a4110e50bad851afc320e1134887d0ca0fc6172daa4c7079028bd'
PIQA_SHA = '487c3e5726ba0d8d33f4ced01614199ec18e2676908992afc8e13d61620fe4a8'
REPEAT_SHA = '25499301ad4788d1ea37dae72d9565f4119ff3f410b6e2a77e0d4e7e122fbcdf'
RECOVERY_SHA = '799806e749ef97d4fc190f341103757229e08119c6d4b761f34bf2fd6d2fea5c'
DOMAINS = ('wikitext', 'biomedical')
OBJECTIVES = ('normalized_mean', 'normalized_max')
ENERGY_FLOOR = 1e-12


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8*1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def load_module(name, path, expected):
    require(sha(path) == expected, f'Saved helper changed: {path}. Existing results were not modified.')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_objective(mse, energy, objective, pooled_mse=None):
    require(len(mse) == len(energy) == 2, 'Expected exactly two domains.')
    require(all(math.isfinite(x) and x >= 0 for x in (*mse, *energy)), 'Invalid error or energy.')
    normalized = [m/max(e, ENERGY_FLOOR) for m,e in zip(mse,energy)]
    if objective == 'pooled':
        require(pooled_mse is not None and math.isfinite(pooled_mse), 'Pooled MSE is missing.')
        value = pooled_mse
    elif objective == 'normalized_mean':
        value = sum(normalized)/2
    elif objective == 'normalized_max':
        value = max(normalized)
    else:
        raise ValueError('Unknown scale objective: '+str(objective))
    require(math.isfinite(value), 'Non-finite scale objective.')
    return value, normalized


def make_search(awq, domain_ids, objective):
    """Keep candidate generation/reconstruction identical to the pinned core.

    Row labels follow captured sequence order; never inferred from activations.
    Normalizers are FP16-reference output energies, fixed across candidates.
    Equal-domain average is intentional, not token-weighted loss normalization.
    """
    import torch
    from tqdm.auto import tqdm
    require(objective in ('pooled',)+OBJECTIVES, 'Unknown objective.')
    domain_ids = tuple(domain_ids)
    require(set(domain_ids) == {0,1}, 'Both calibration domains must be represented.')

    @torch.no_grad()
    def search(module, linears, inputs, kwargs, group_size, label):
        require(len(domain_ids) == len(inputs), 'Activation/domain row alignment differs.')
        device = next(module.parameters()).device
        kwargs = awq.tree_to(kwargs, device)
        originals = [layer.weight.detach().clone() for layer in linears]
        magnitude = torch.zeros(inputs.shape[-1], device=device, dtype=torch.float32)
        references, token_count = [], 0
        energy_sum, counts = [0.0,0.0], [0,0]
        for i,sample in enumerate(inputs.split(1)):
            x = sample.to(device)
            magnitude.add_(x.float().abs().sum((0,1)))
            token_count += x.shape[0]*x.shape[1]
            y = awq.tensor_output(module(x, **kwargs))
            require(torch.isfinite(y).all().item(), 'Non-finite reference output.')
            domain = domain_ids[i]
            energy_sum[domain] += y.float().square().sum().item()
            counts[domain] += y.numel()
            references.append(y.detach().cpu())
        magnitude.div_(token_count)
        energy = [v/n for v,n in zip(energy_sum,counts)]
        best_loss, best_scale, chosen = math.inf, None, None
        history = []
        try:
            for alpha in tqdm(awq.SCALE_GRID, desc=label+' '+objective, leave=False):
                scales = magnitude.pow(alpha).clamp(min=1e-4)
                scales /= (scales.max()*scales.min()).sqrt()
                scales = scales.to(originals[0].dtype)
                require(torch.isfinite(scales).all().item() and (scales>0).all().item(), 'Invalid scale.')
                for layer,original in zip(linears,originals):
                    scaled = (original.float()*scales.float()).to(original.dtype)
                    q = awq.quantize_weight(scaled, group_size)
                    layer.weight.copy_((q.float()/scales.float()).to(original.dtype))
                errors, pooled_sum, elements = [0.0,0.0], 0.0, 0
                for i,(sample,expected) in enumerate(zip(inputs.split(1),references)):
                    actual = awq.tensor_output(module(sample.to(device), **kwargs))
                    delta = actual.float()-expected.to(device).float()
                    error = delta.square().sum().item()
                    errors[domain_ids[i]] += error
                    pooled_sum += error  # Preserve the old summation order for the pooled control.
                    elements += delta.numel()
                mse = [v/n for v,n in zip(errors,counts)]
                raw = pooled_sum/elements
                loss, normalized = score_objective(mse,energy,objective,raw)
                row = {'alpha':alpha,'mse':raw,'domain_mse':dict(zip(DOMAINS,mse)),
                       'domain_normalized_mse':dict(zip(DOMAINS,normalized)), 'objective_value':loss}
                history.append(row)
                if loss < best_loss:  # Same deterministic first-candidate tie break as the old core.
                    best_loss, best_scale, chosen = loss, scales.detach().cpu().clone(), row
        finally:
            for layer,original in zip(linears,originals):
                layer.weight.copy_(original)
        require(chosen is not None and best_loss <= history[0]['objective_value'], 'Scale selection failed.')
        return best_scale, {'alpha':chosen['alpha'],'rtn_mse':history[0]['mse'],
            'selected_mse':chosen['mse'], 'objective':objective, 'energy_floor':ENERGY_FLOOR,
            'domain_reference_energy':dict(zip(DOMAINS,energy)), 'domain_output_elements':dict(zip(DOMAINS,counts)),
            'rtn_objective':history[0]['objective_value'], 'selected_objective':best_loss,
            'selected_domain_mse':chosen['domain_mse'], 'selected_domain_normalized_mse':chosen['domain_normalized_mse'],
            'history':history}
    return search


def context(root, seed):
    root = Path(root)
    study = root/'calibration_study'
    p = load_module('objective_piqa',study/'run_piqa_evaluation.py',PIQA_SHA)
    repeats = load_module('objective_repeats',study/'run_awq_repeats.py',REPEAT_SHA)
    _,_,original,base,evaluation = repeats.context(root)
    _,_,comparison,old_manifest,provenance = p.context(root)
    require(base == comparison['fp16'], 'FP16 baseline references differ.')
    baseline_dir = study/f'mixed_awq_seed{seed}'
    report = read(baseline_dir/'mixed_calibration_comparison.json')
    protocol = report['protocol']
    s = protocol['settings']
    require(protocol['fingerprint'] == p.digest(s) and read(baseline_dir/'protocol.json') == protocol,
            'Saved mixed-baseline protocol is inconsistent.')
    require(s['calibration']['seed'] == seed and s['model_revision'] == base['model_revision'] and
            s['awq_source_sha256'] == AWQ_SHA and s['recovery_source_sha256'] == RECOVERY_SHA and
            s['piqa_source_sha256'] == PIQA_SHA and s['repeat_source_sha256'] == REPEAT_SHA and
            s['evaluation_protocol'] == evaluation and s['group_size'] == 128 and
            s['original_checkpoint_provenance'] == provenance and
            s['scale_grid'] == old_manifest['scale_grid'] and s['clip_grid'] == old_manifest['clip_grid'],
            'Mixed baseline differs from the required matched settings.')
    data = read(study/'piqa_v1/prepared.json')
    require(data['fingerprint'] == p.digest(data['settings']) == s['piqa_reference_fingerprint'] and
            p.digest(data['examples']) == data['settings']['encoded_examples_sha256'] == p.ENCODED_SHA and
            len(data['examples']) == 1838, 'PIQA reference inputs differ.')
    task = read(baseline_dir/'piqa_predictions.json')
    p.validate_predictions(task['predictions'],data['examples'])
    require(task['complete'] and len(task['predictions']) == 1838 and
            task['fingerprint'] == protocol['fingerprint'] and
            task['metrics'] == p.metrics(task['predictions']) == report['mixed_piqa_metrics'] and
            task['runtime'] == s['runtime'], 'Saved ordinary AWQ PIQA results differ.')
    ppl = read(baseline_dir/'domain_evaluation.json')
    require(ppl == report['mixed_domain_evaluation'] and ppl['fingerprint'] == protocol['fingerprint'] and
            ppl['awq_fingerprint'] == task['awq_fingerprint'] == report['calibration_checkpoint']['awq_fingerprint'] and
            report['rows'][f'awq_mixed_seed{seed}']['piqa'] == task['metrics'], 'Mixed baseline result references differ.')
    for domain in DOMAINS:
        prefix = 'wiki' if domain == 'wikitext' else domain
        require(ppl['results'][domain]['scored_tokens'] == evaluation[prefix+'_scored_tokens'] and
                ppl['results'][domain]['perplexity'] == report['rows'][f'awq_mixed_seed{seed}'][domain+'_perplexity'],
                'Mixed baseline perplexity or token count differs.')
    return dict(root=root,study=study,p=p,repeats=repeats,original=original,base=base,evaluation=evaluation,
                provenance=provenance,baseline_dir=baseline_dir,baseline=report,piqa=data,
                baseline_predictions=task,out=study/VERSION/f'seed_{seed}',seed=seed)


def validate_recipes(folder, expected=None):
    """Read only: hashes are checked against baseline or completed-run evidence."""
    folder = Path(folder)
    manifest, summary = read(folder/'manifest.json'), read(folder/'awq_summary.json')
    fields = {k:v for k,v in manifest.items() if k != 'fingerprint'}
    fp = hashlib.sha256(json.dumps(fields,sort_keys=True).encode()).hexdigest()
    require(manifest['fingerprint'] == fp and all(summary.get(k)==v for k,v in manifest.items()) and
            summary['complete'] and summary['completed_blocks'] == 28 and len(summary['blocks']) == 28,
            'Incomplete or inconsistent AWQ checkpoint: '+str(folder))
    hashes = {f'block_{i:02d}.pt':sha(folder/f'block_{i:02d}.pt') for i in range(28)}
    if expected is not None:
        require(expected['awq_fingerprint'] == fp and expected['recipe_sha256'] == hashes,
                'Saved recipe files differ from the completed result.')
    require(manifest['implementation_sha256'] == AWQ_SHA and manifest['group_size'] == 128 and
            manifest['input_shape'] == [128,512,1536], 'AWQ core or calibration shape changed.')
    return manifest,summary,hashes


def load_core(c):
    return load_module('objective_awq_core',c['root']/'awq_seed42/awq_qwen_runner.py',AWQ_SHA)


def prepare(root, seed):
    import torch
    c = context(root,seed)
    s = c['baseline']['protocol']['settings']
    cal = s['calibration']
    mixed = torch.load(c['baseline_dir']/'calibration_tokens.pt',map_location='cpu',weights_only=True)
    require(tuple(mixed.shape) == (128,512) and mixed.dtype == torch.int64 and
            c['repeats'].token_hash(mixed) == cal['tokens_sha256'] and
            cal['total_tokens'] == 65536 and cal['sequences_per_domain'] == dict.fromkeys(DOMAINS,64),
            'Mixed calibration inputs differ.')
    labels = [DOMAINS.index(row['domain']) for row in cal['sequence_order']]
    require(labels == [i%2 for i in range(128)], 'Expected alternating WikiText/biomedical rows.')
    directories = [c['study']/'repeats_v1/data/wikitext',c['study']/'pubmedqa_contexts_v1']
    for d,directory in enumerate(directories):
        source = torch.load(directory/f'seed_{seed}/calibration_tokens.pt',map_location='cpu',weights_only=True)
        require(torch.equal(mixed[d::2],source[:64]), 'Domain labels do not match the original calibration rows.')
        require(c['repeats'].token_hash(source) == cal['source_calibrations'][DOMAINS[d]]['tokens_sha256'],
                'Source calibration hash changed.')
        ids = torch.load(directory/'evaluation_tokens.pt',map_location='cpu',weights_only=True)
        prefix = ('wiki','biomedical')[d]
        require(c['repeats'].token_hash(ids) == c['evaluation'][prefix+'_tokens_sha256'] and
                ids.numel()-1 == c['evaluation'][prefix+'_scored_tokens'], 'Evaluation token hash/count changed.')
    bio = read(directories[1]/'biomedical_data_summary.json')
    require(bio['checks']['shared_pmids'] == bio['checks']['shared_normalized_exact_contexts'] == 0,
            'Biomedical calibration/evaluation overlap detected.')
    baseline_manifest,_,_ = validate_recipes(c['baseline_dir']/'awq',c['baseline']['calibration_checkpoint'])
    require(baseline_manifest['metadata']['calibration'] == cal, 'Baseline checkpoint calibration differs.')
    print('Verifying original FP16 weights on Drive. The parent prints a heartbeat while this read runs.',flush=True)
    weights_hash = sha(c['root']/'awq_seed42/packed_storage_v1/fp16_weights.pt')
    require(weights_hash == s['original_fp16_weights_sha256'] == c['piqa']['settings']['fp16_weights_sha256'],
            'Original FP16 weights changed.')
    settings = {'version':VERSION,'seed':seed,'script_sha256':sha(__file__),
        'baseline_protocol_fingerprint':c['baseline']['protocol']['fingerprint'],
        'baseline_report_sha256':sha(c['baseline_dir']/'mixed_calibration_comparison.json'),
        'baseline_awq_fingerprint':baseline_manifest['fingerprint'],
        'fp16_weights_sha256':weights_hash,'model':c['base']['model'],'model_revision':c['base']['model_revision'],
        'awq_source_sha256':AWQ_SHA,'recovery_source_sha256':RECOVERY_SHA,'piqa_source_sha256':PIQA_SHA,
        'repeat_source_sha256':REPEAT_SHA,'calibration':cal,'domain_ids':labels,
        'objectives':list(OBJECTIVES),'normalization':'domain MSE / max(domain reference-output mean square, 1e-12)',
        'energy_floor':ENERGY_FLOOR,'scale_candidates':'same pooled absolute-activation means and alpha grid as baseline',
        'clipping':'unchanged pooled partial-output per-group search; its chosen thresholds may change after scaling',
        'group_size':128,'scale_grid':s['scale_grid'],'clip_grid':s['clip_grid'],
        'evaluation_protocol':c['evaluation'],'piqa_reference_fingerprint':c['piqa']['fingerprint'],
        'runtime':s['runtime'],'precision':'W4A16','representation':'simulated_4bit_weights_stored_as_fp16',
        'primary_quality_summary':'max across domains of log(PPL_variant/PPL_FP16), with both domain values reported',
        'interpretation':'exploratory extension; existing evaluation sets were previously inspected; no test-based tuning'}
    protocol = {'fingerprint':digest(settings),'settings':settings}
    path = c['out']/'protocol.json'
    if path.exists():
        require(read(path) == protocol, 'Protocol changed. Existing experiment results were not overwritten.')
    c['out'].mkdir(parents=True,exist_ok=True)
    save(path,protocol)
    destination = c['out']/Path(__file__).name
    if destination.resolve() != Path(__file__).resolve():
        if destination.exists(): require(sha(destination)==sha(__file__),'Saved experiment source differs.')
        else: shutil.copy2(__file__,destination)
    print(f'PREPARED seed {seed}: ordinary mixed AWQ will be reused; two new objectives, identical 65,536 tokens.',flush=True)


def load_protocol(root,seed):
    c = context(root,seed)
    protocol = read(c['out']/'protocol.json')
    s = protocol['settings']
    require(protocol['fingerprint'] == digest(s) and s['script_sha256'] == sha(__file__) and
            s['baseline_report_sha256'] == sha(c['baseline_dir']/'mixed_calibration_comparison.json') and
            s['calibration'] == c['baseline']['protocol']['settings']['calibration'] and
            s['runtime'] == c['baseline']['protocol']['settings']['runtime'], 'Study protocol or saved reference changed.')
    return c,protocol


def environment(settings,minimum_gib):
    import torch
    import transformers
    require(torch.cuda.is_available(),'Enable a Tesla T4 GPU runtime, then rerun the same cell.')
    actual = {'torch':str(torch.__version__),'transformers':transformers.__version__,
        'gpu':torch.cuda.get_device_name(0),'attention':'sdpa','dtype':'float16',
        'matmul_allow_tf32':False,'python':sys.version.split()[0]}
    require(actual == settings['runtime'],f'Runtime changed. Current: {actual}; expected: {settings["runtime"]}. Report this message; do not bypass it.')
    free,_ = torch.cuda.mem_get_info()
    require(free >= minimum_gib*1024**3,
            f'Need {minimum_gib} GiB free GPU memory. Restart the Colab session, remount Drive, and run only this study.')
    torch.manual_seed(42)  # Calibration-draw seed is distinct from execution RNG.
    torch.backends.cuda.matmul.allow_tf32 = False


def load_model(c):
    recovery = load_module('objective_recovery',c['study']/'recover_awq_biomedical.py',RECOVERY_SHA)
    packed = c['root']/'awq_seed42/packed_storage_v1'
    model = recovery.load_original(packed/'model_config.json',packed/'fp16_weights.pt',c['base'])
    require(len(model.model.layers)==28,'This study version targets the original 1.5B checkpoint only.')
    return model,recovery


def calibration_tokens(c,protocol):
    import torch
    tokens = torch.load(c['baseline_dir']/'calibration_tokens.pt',map_location='cpu',weights_only=True)
    require(tuple(tokens.shape)==(128,512) and c['repeats'].token_hash(tokens)==protocol['settings']['calibration']['tokens_sha256'],
            'Mixed calibration tokens changed.')
    return tokens


def primitive_checks(awq, device='cpu'):
    """Independent small numerical checks, not an end-to-end GPU experiment."""
    import numpy as np
    import torch
    torch.manual_seed(1234)
    records = {}
    a = np.array([[-2,-1,-.5,0,.25,.5,1,3], [0]*8, [2]*8, [-2]*8],dtype=np.float32)
    expected = np.empty_like(a)
    for i,row in enumerate(a):
        lo,hi = row.min(),row.max()
        delta = np.maximum(hi-lo,np.float32(1e-5))/np.float32(15)
        zero = np.clip(-np.rint(lo/delta),0,15)
        expected[i] = (np.clip(np.rint(row/delta)+zero,0,15)-zero)*delta
    actual = awq.quantize_weight(torch.tensor(a,device=device),8).cpu().numpy()
    require(np.allclose(actual,expected,rtol=2e-6,atol=1e-7),'Independent quantizer arithmetic check failed.')
    records['quantizer_signed_zero_constant_groups'] = True
    # Small INT4 nibble round trip: validates encoding arithmetic, not the project's full packed backend.
    codes = torch.arange(16,dtype=torch.uint8,device=device)
    packed = codes[0::2] | (codes[1::2] << 4)
    decoded = torch.stack((packed & 15,packed >> 4),dim=1).flatten()
    require(torch.equal(codes,decoded),'INT4 nibble round trip failed.')
    records['int4_code_round_trip'] = True
    layer = torch.nn.Linear(8,5,bias=True,device=device).eval()
    x = torch.randn(4,7,8,device=device)
    original = layer.weight.detach().clone()
    old_s,old_log = awq.search_scale(layer,[layer],x,{},8,'toy original')
    search = make_search(awq,[0,1,0,1],'pooled')
    new_s,new_log = search(layer,[layer],x,{},8,'toy pooled')
    require(torch.equal(old_s,new_s) and old_log['alpha']==new_log['alpha'] and
            all(a['mse']==b['mse'] for a,b in zip(old_log['history'],new_log['history'])) and
            torch.equal(original,layer.weight), 'New search does not reproduce the original pooled search.')
    records['pooled_search_parity_and_weight_restoration'] = True
    # Normalization and minimax are distinct, testable selection rules.
    candidates = [[1.0,4.0],[3.0,3.0]]
    mean = [score_objective(v,[1,1],'normalized_mean')[0] for v in candidates]
    worst = [score_objective(v,[1,1],'normalized_max')[0] for v in candidates]
    require(mean[0]<mean[1] and worst[0]>worst[1], 'Mean/max control does not isolate the intended change.')
    _,normalized = score_objective([2,8],[4,16],'normalized_mean')
    require(normalized==[0.5,0.5] and score_objective([0,0],[0,0],'normalized_max')[0]==0,
            'Output-energy normalization is incorrect.')
    records['objective_direction_normalization_and_zero_energy'] = True
    # Equivalent folding through a preceding affine projection, with bias.
    block = torch.nn.Module()
    block.up = torch.nn.Linear(6,8,bias=True,device=device)
    block.down = torch.nn.Linear(8,3,bias=True,device=device)
    z = torch.randn(3,5,6,device=device)
    with torch.no_grad():
        y = block.down(block.up(z)).clone()
        scales = torch.linspace(.4,2.0,8,device=device)
        awq.apply_scales(block,[{'previous':'up','layers':['down'],'feature':'down','scales':scales}])
        error = (block.down(block.up(z))-y).abs().max().item()
    require(error < 2e-6,'FP32 affine scale-folding check failed.')
    records['affine_fold_max_absolute_error'] = error
    return records


def evaluator_checks(p,recovery,device):
    """Independent token-shift/window/normalization checks on a known toy LM.
    This is not a full lm-evaluation-harness parity run.
    """
    import torch
    from types import SimpleNamespace
    class ToyLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dummy = torch.nn.Parameter(torch.zeros(1,device=device))
        def forward(self,input_ids,labels=None,use_cache=False):
            v = torch.arange(17,device=input_ids.device,dtype=torch.float32)
            logits = -.1*(v[None,None,:]-(input_ids[:,:,None]+3)%17).square()
            loss = None if labels is None else torch.nn.functional.cross_entropy(
                logits[:,:-1,:].reshape(-1,17),labels[:,1:].reshape(-1),ignore_index=-100)
            return SimpleNamespace(logits=logits,loss=loss)
    model = ToyLM().eval()
    ids = ((torch.arange(47)*7)%17).reshape(1,-1).long()
    with torch.no_grad():
        logits = model(ids.to(device)).logits[0,:-1,:].double()
        targets = ids[0,1:].to(device)
        expected_nll = -(logits.log_softmax(-1).gather(1,targets[:,None])).mean().item()
    for length,stride in ((16,7),(20,10),(13,1)):
        row = recovery.evaluate(model,ids,length,stride)
        require(row['scored_tokens']==46 and abs(math.log(row['perplexity'])-expected_nll)<2e-6,
                'Sliding-window evaluator token accounting or loss differs.')
    choice = {'input_ids':ids[0,:11].tolist(),'context_tokens':4,'completion_tokens':7,'characters':20}
    observed = p.score_choice(model,choice,device)
    expected = -float((-logits[3:10].log_softmax(-1).gather(1,ids[0,4:11].to(device)[:,None])).sum())
    require(abs(observed-expected)<2e-5,'PIQA continuation-token mask differs.')
    example={'index':0,'question_sha256':'toy','label':1,'choices':[
        {'characters':1,'completion_tokens':1},{'characters':4,'completion_tokens':2}]}
    pred=p.prediction(example,[-2.0,-3.0])
    require(pred['prediction_acc']==0 and pred['prediction_acc_norm']==1,
            'PIQA raw/character-normalized decision differs.')
    return {'sliding_window_token_accounting':True,'continuation_shift_and_mask':True,
            'character_normalization':True,'scope':'independent numerical checks; not official harness execution'}


def audit(root,seed):
    import torch
    c,protocol=load_protocol(root,seed)
    path=c['out']/'validation.json'
    if path.exists():
        prior=read(path)
        require(prior['fingerprint']==protocol['fingerprint'] and prior['passed'],'Validation identity differs.')
        print('Reusing successful validation for this exact script, baseline and protocol.',flush=True)
        return
    environment(protocol['settings'],5)
    awq=load_core(c)
    records=primitive_checks(awq,'cuda:0')
    model,recovery=load_model(c)
    records['evaluator_checks']=evaluator_checks(c['p'],recovery,'cuda:0')
    inputs,kwargs=c['repeats'].capture_inputs(model,calibration_tokens(c,protocol))
    block=model.model.layers[0]
    expected,features=awq.collect_features(block,inputs,kwargs)
    recipe=torch.load(c['baseline_dir']/'awq/block_00.pt',map_location='cpu',weights_only=True)
    require(recipe['fingerprint']==protocol['settings']['baseline_awq_fingerprint'] and recipe['index']==0,
            'Baseline first-block recipe identity differs.')
    checks={}
    for label,previous,names,feature,scope in awq.scale_specs(block):
        kw={k:v for k,v in kwargs.items() if k not in ('position_ids','use_cache')} if scope=='self_attn' else {}
        module=block.get_submodule(scope)
        layers=[block.get_submodule(n) for n in names]
        print('Validating original versus pooled-control scale search: '+label,flush=True)
        old_s,old_log=awq.search_scale(module,layers,features[feature],kw,128,label+' original')
        new_s,new_log=make_search(awq,protocol['settings']['domain_ids'],'pooled')(
            module,layers,features[feature],kw,128,label+' control')
        errors=[abs(a['mse']-b['mse']) for a,b in zip(old_log['history'],new_log['history'])]
        require(torch.equal(old_s,new_s) and old_log['alpha']==new_log['alpha'] and max(errors)==0,
                'Pooled-control parity failed. New objective runs have not started.')
        entry=next(e for e in recipe['scales'] if e['previous']==previous and e['layers']==names)
        require(torch.equal(old_s,entry['scales']) and old_log['alpha']==recipe['summary']['scale_search'][label]['alpha'],
                'Original first-block scale choices no longer reproduce the saved mixed baseline.')
        checks[label]={'alpha':old_log['alpha'],'maximum_candidate_mse_difference':max(errors),
                       'saved_scale_tensor_matches':True}
    awq.apply_scales(block,recipe['scales'])
    relative_rms=awq.equivalence_error(block,inputs,expected,kwargs)
    records.update(first_block_all_search_scopes=checks,first_block_scaling_relative_rms=relative_rms)
    records['limitations']=['First-block search parity is not an exhaustive original-library equivalence test.',
        'Fold check uses four spread-out calibration examples; every new block also records its fold error.',
        'Full optimized packed-backend and official-harness validation remain separate project tasks.']
    save(path,{'fingerprint':protocol['fingerprint'],'passed':True,'checks':records})
    print('VALIDATION PASSED. First-block scale choices match saved ordinary AWQ.',flush=True)
    print(f'FP16 scale-fold relative RMS error: {relative_rms:.8g}',flush=True)


def completed_checkpoint(c,protocol,objective):
    folder=c['out']/objective/'awq'
    proof_path=c['out']/objective/'calibration_complete.json'
    old=read(proof_path) if proof_path.exists() else None
    manifest,summary,hashes=validate_recipes(folder,old)
    require(manifest['metadata']=={'baseline':c['base'],'calibration':protocol['settings']['calibration'],
            'study_protocol_fingerprint':protocol['fingerprint'],'scale_objective':objective,
            'extension_sha256':sha(__file__)} and manifest['version']==VERSION+'-'+objective,
            'Extension checkpoint objective or provenance differs.')
    require(manifest['scale_grid']==protocol['settings']['scale_grid'] and
            manifest['clip_grid']==protocol['settings']['clip_grid'] and
            manifest['torch']==protocol['settings']['runtime']['torch'] and
            manifest['gpu']==protocol['settings']['runtime']['gpu'],'Extension numerical settings changed.')
    for block in summary['blocks']:
        for record in block['scale_search'].values():
            require(record['objective']==objective and record['selected_objective']<=record['rtn_objective'] and
                    len(record['history'])==20,'Invalid objective-search record.')
    info={'study_fingerprint':protocol['fingerprint'],'awq_fingerprint':manifest['fingerprint'],
        'recipe_sha256':hashes,'sum_block_calibration_seconds':sum(b['elapsed_seconds'] for b in summary['blocks']),
        'maximum_scaling_relative_rms':max(b['scaling_relative_rms'] for b in summary['blocks']),
        'timing_scope':'feature collection/search/checks/quantization; excludes loading and input capture'}
    if old is not None: require(old==info,'Completed extension checkpoint changed.')
    else: save(proof_path,info)
    return info


def calibrate(root,seed,objective):
    import torch
    c,protocol=load_protocol(root,seed)
    validation=read(c['out']/'validation.json')
    require(validation['fingerprint']==protocol['fingerprint'] and validation['passed'],'Validation must pass first.')
    if (c['out']/objective/'awq/awq_summary.json').exists():
        completed_checkpoint(c,protocol,objective)
        print('Reusing completed '+objective+' calibration.',flush=True)
        return
    environment(protocol['settings'],10)
    model,_=load_model(c)
    inputs,kwargs=c['repeats'].capture_inputs(model,calibration_tokens(c,protocol))
    awq=load_core(c)
    awq.VERSION=VERSION+'-'+objective
    awq.search_scale=make_search(awq,protocol['settings']['domain_ids'],objective)
    print('Starting '+objective+'. Saving after every decoder block.',flush=True)
    quantized,_=awq.run_awq(model,inputs,kwargs,
        metadata={'baseline':c['base'],'calibration':protocol['settings']['calibration'],
                  'study_protocol_fingerprint':protocol['fingerprint'],'scale_objective':objective,
                  'extension_sha256':sha(__file__)},output_dir=str(c['out']/objective/'awq'),group_size=128)
    del quantized,model,inputs,kwargs
    gc.collect();torch.cuda.empty_cache()
    completed_checkpoint(c,protocol,objective)


def restore(c,protocol,objective):
    info=completed_checkpoint(c,protocol,objective)
    environment(protocol['settings'],5)
    model,recovery=load_model(c)
    names=c['p'].restore_variant(model,'full_awq',load_core(c),c['out']/objective/'awq',fingerprint=info['awq_fingerprint'])
    require(names==c['provenance']['quantized_modules'],'Quantized module coverage changed.')
    return model,recovery,info


def evaluate_ppl(root,seed,objective):
    import torch
    from tqdm.auto import tqdm
    c,protocol=load_protocol(root,seed)
    info=completed_checkpoint(c,protocol,objective)
    path=c['out']/objective/'domain_evaluation.json'
    result={'fingerprint':protocol['fingerprint'],'objective':objective,'awq_fingerprint':info['awq_fingerprint'],'results':{}}
    if path.exists():
        saved=read(path)
        require(all(saved[k]==result[k] for k in result if k!='results') and set(saved['results'])<=set(DOMAINS),
                'Saved perplexity identity changed.')
        for domain,row in saved['results'].items():
            prefix='wiki' if domain=='wikitext' else domain
            require(row['scored_tokens']==c['evaluation'][prefix+'_scored_tokens'] and
                    math.isfinite(row['perplexity']) and row['perplexity']>0,'Invalid saved perplexity.')
        result=saved
    if set(result['results'])==set(DOMAINS):
        print('Reusing both perplexities for '+objective,flush=True);return
    model,recovery,_=restore(c,protocol,objective)
    for domain,directory in zip(DOMAINS,[c['study']/'repeats_v1/data/wikitext',c['study']/'pubmedqa_contexts_v1']):
        if domain in result['results']: continue
        tokens=torch.load(directory/'evaluation_tokens.pt',map_location='cpu',weights_only=True)
        prefix='wiki' if domain=='wikitext' else domain
        require(c['repeats'].token_hash(tokens)==c['evaluation'][prefix+'_tokens_sha256'],'Evaluation tokens changed.')
        def progress(*args,**kwargs):
            kwargs.update(desc=objective+' '+domain,mininterval=10)
            return tqdm(*args,**kwargs)
        recovery.tqdm=progress
        row=recovery.evaluate(model,tokens,c['base']['context_length'],c['base']['stride'])
        require(row['scored_tokens']==c['evaluation'][prefix+'_scored_tokens'],'Scored-token count changed.')
        result['results'][domain]=row
        save(path,result)
        print(f"Saved {objective} {domain}: perplexity={row['perplexity']:.6f}",flush=True)


def evaluate_piqa(root,seed,objective):
    c,protocol=load_protocol(root,seed)
    info=completed_checkpoint(c,protocol,objective)
    path=c['out']/objective/'piqa_predictions.json'
    result={'fingerprint':protocol['fingerprint'],'objective':objective,
        'piqa_reference_fingerprint':c['piqa']['fingerprint'],'awq_fingerprint':info['awq_fingerprint'],
        'runtime':protocol['settings']['runtime'],'complete':False,'predictions':[]}
    if path.exists():
        saved=read(path)
        require(all(saved[k]==result[k] for k in result if k not in ('complete','predictions')),'Saved PIQA identity differs.')
        c['p'].validate_predictions(saved['predictions'],c['piqa']['examples'])
        require(saved['complete']==(len(saved['predictions'])==1838),'Saved PIQA completion flag differs.')
        result=saved
        if saved['complete']:
            require(saved['metrics']==c['p'].metrics(saved['predictions']),'PIQA counts differ.')
            print('Reusing complete PIQA for '+objective,flush=True);return
    model,_,_=restore(c,protocol,objective)
    c['p'].evaluate_questions(model,c['piqa']['examples'],result,path,'cuda:0',objective)


def report(root,seed):
    c,protocol=load_protocol(root,seed)
    base_rows=c['baseline']['rows']
    rows={'fp16':dict(base_rows['fp16']),'rtn':dict(base_rows['rtn']),
          'ordinary_awq':dict(base_rows[f'awq_mixed_seed{seed}'])}
    all_predictions={'ordinary_awq':c['baseline_predictions']['predictions']}
    diagnostics={}
    baseline_summary=read(c['baseline_dir']/'awq/awq_summary.json')
    for objective in OBJECTIVES:
        info=completed_checkpoint(c,protocol,objective)
        ppl=read(c['out']/objective/'domain_evaluation.json')
        task=read(c['out']/objective/'piqa_predictions.json')
        require(ppl['fingerprint']==task['fingerprint']==protocol['fingerprint'] and
                ppl['objective']==task['objective']==objective and
                ppl['awq_fingerprint']==task['awq_fingerprint']==info['awq_fingerprint'] and
                task['piqa_reference_fingerprint']==c['piqa']['fingerprint'] and
                task['runtime']==protocol['settings']['runtime'] and set(ppl['results'])==set(DOMAINS),
                'Incomplete or inconsistent final evaluation.')
        for domain in DOMAINS:
            prefix='wiki' if domain=='wikitext' else domain
            row=ppl['results'][domain]
            require(row['scored_tokens']==c['evaluation'][prefix+'_scored_tokens'] and
                    math.isfinite(row['perplexity']) and row['perplexity']>0,'Final perplexity count/value differs.')
        c['p'].validate_predictions(task['predictions'],c['piqa']['examples'])
        require(task['complete'] and len(task['predictions'])==1838 and task['metrics']==c['p'].metrics(task['predictions']),
                'PIQA evaluation is incomplete.')
        rows[objective]={d+'_perplexity':ppl['results'][d]['perplexity'] for d in DOMAINS}
        rows[objective]['piqa']=task['metrics']
        all_predictions[objective]=task['predictions']
        summary=read(c['out']/objective/'awq/awq_summary.json')
        changes=[]
        for before,after in zip(baseline_summary['blocks'],summary['blocks']):
            require(before['block']==after['block'],'Block order differs.')
            for scope,log in after['scale_search'].items():
                original_alpha=before['scale_search'][scope]['alpha']
                changes.append({'block':after['block'],'scope':scope,'ordinary_alpha':original_alpha,
                    'extension_alpha':log['alpha'],'changed':original_alpha!=log['alpha'],
                    'selected_domain_normalized_mse':log['selected_domain_normalized_mse']})
        diagnostics[objective]={**info,'changed_scale_choices':sum(x['changed'] for x in changes),
                                'total_scale_choices':len(changes),'per_scope':changes}
    for name,row in rows.items():
        excess={d:math.log(row[d+'_perplexity']/rows['fp16'][d+'_perplexity']) for d in DOMAINS}
        row['excess_nll_over_fp16']=excess
        row['worst_domain_excess_nll']=max(excess.values())
        row['mean_domain_excess_nll']=sum(excess.values())/2
    paired={f'{b}_vs_{a}':c['p'].paired_changes(all_predictions[a],all_predictions[b]) for a,b in (
        ('ordinary_awq','normalized_mean'),('ordinary_awq','normalized_max'),('normalized_mean','normalized_max'))}
    result={'protocol':protocol,'rows':rows,'paired_piqa_changes':paired,'diagnostics':diagnostics,
        'validation':read(c['out']/'validation.json'),
        'limitations':['One calibration draw in this report; repeat seeds 123 and 456 before consistency claims.',
            'Previously examined evaluation sets; this is an exploratory method extension, not untouched confirmation.',
            'Only the scale-selection criterion changes. Clipping procedure is fixed but its fitted thresholds can change.',
            'Normalized reconstruction error is a local proxy, not a guarantee of perplexity or task improvement.',
            'Biomedical perplexity evaluates text prediction, not medical question-answer accuracy.',
            'Independent PIQA scorer follows the pinned harness conventions; full harness execution remains separate.',
            'Quality simulation only; no new packed-storage, optimized inference-speed or deployment-memory measurement.',
            'Related robust quantization exists; this experiment does not establish research novelty.']}
    destination=c['out']/'objective_comparison.json'
    save(destination,result)
    print('\nCOMPLETE: scale-objective comparison. Lower PPL/excess NLL and higher PIQA are better.',flush=True)
    for name,row in rows.items():
        print(f"{name:17s} WikiText={row['wikitext_perplexity']:.6f}  Biomedical={row['biomedical_perplexity']:.6f}  "
              f"PIQA norm={row['piqa']['acc_norm']:.2%}  raw={row['piqa']['acc']:.2%}  worst excess NLL={row['worst_domain_excess_nll']:.6f}",flush=True)
    print('Saved: '+str(destination),flush=True)


def run_child(command,label):
    import queue
    import threading
    messages=queue.Queue()
    started=time.perf_counter()
    process=subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1,start_new_session=True)
    def reader():
        try:
            for line in process.stdout: messages.put(line)
        finally: messages.put(None)
    thread=threading.Thread(target=reader,daemon=True);thread.start()
    try:
        while True:
            try: line=messages.get(timeout=30)
            except queue.Empty:
                print(f'[{label}] Still running; {(time.perf_counter()-started)/60:.1f} minutes elapsed.',flush=True)
                continue
            if line is None: break
            print(line,end='',flush=True)
        code=process.wait()
        require(code==0,f'{label} stopped (exit {code}). Saved progress remains; share the error above.')
    finally:
        if process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid,signal.SIGKILL);process.wait()
        thread.join(timeout=5)
        process.stdout.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project',default='/content/drive/MyDrive/AWQ_Final_Project')
    parser.add_argument('--seed',type=int,choices=(42,123,456),default=42)
    parser.add_argument('--stage',choices=('all','prepare','audit','calibrate','ppl','piqa','report','self-test'),default='all')
    parser.add_argument('--objective',choices=OBJECTIVES)
    parser.add_argument('--awq-source',help='Pinned core path for the small CPU self-test only.')
    args=parser.parse_args()
    if args.stage=='self-test':
        require(args.awq_source is not None,'Supply --awq-source for a CPU self-test.')
        print(json.dumps(primitive_checks(load_module('test_awq',Path(args.awq_source),AWQ_SHA)),indent=2));return
    if args.stage in ('calibrate','ppl','piqa'):
        require(args.objective in OBJECTIVES,'Select --objective normalized_mean or normalized_max.')
        {'calibrate':calibrate,'ppl':evaluate_ppl,'piqa':evaluate_piqa}[args.stage](args.project,args.seed,args.objective)
    elif args.stage!='all':
        {'prepare':prepare,'audit':audit,'report':report}[args.stage](args.project,args.seed)
    else:
        import fcntl
        out=Path(args.project)/'calibration_study'/VERSION/f'seed_{args.seed}'
        out.mkdir(parents=True,exist_ok=True)
        def stop(signum,frame): raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM,stop)
        with (out/'.run.lock').open('a') as lock:
            try: fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError: raise RuntimeError('This study seed is already running. Do not launch a second copy.')
            stages=[('prepare',None),('audit',None)]
            stages += [(stage,obj) for obj in OBJECTIVES for stage in ('calibrate','ppl','piqa')]
            stages += [('report',None)]
            for stage,objective in stages:
                command=[sys.executable,'-u',str(Path(__file__).resolve()),'--project',args.project,
                         '--seed',str(args.seed),'--stage',stage]
                if objective: command += ['--objective',objective]
                label=f'seed {args.seed}: {stage}'+(' '+objective if objective else '')
                print('\n=== '+label+' ===',flush=True)
                run_child(command,label)


if __name__=='__main__':
    main()
