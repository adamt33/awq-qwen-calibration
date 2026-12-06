"""PIQA for the three saved PubMedQA-only AWQ recipes. No recalibration."""
from pathlib import Path
import hashlib, importlib.util, json, statistics, sys, subprocess, fcntl

ROOT = Path('/content/drive/MyDrive/AWQ_Final_Project')
STUDY = ROOT/'calibration_study'
OUT = STUDY/'piqa_biomedical_matched_v1'
MATCH = STUDY/'piqa_matched_seeds_v1'/'piqa_matched_comparison.json'
SEEDS = (42, 123, 456)
MHASH = '0ff938f2183de75f9686d5112395e63825a8a5d25af4059434070b1c2b54fa41'

def check(ok, msg):
    if not ok: raise RuntimeError(msg)

def read(path):
    return json.loads(path.read_text())

def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def helpers():
    path = STUDY/'run_piqa_matched_seeds.py'
    check(path.is_file() and sha(path)==MHASH, f'Missing or changed original matched runner: {path}')
    spec = importlib.util.spec_from_file_location('matched', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m, m.helper(ROOT)

def paths(seed):
    return STUDY/('pubmedqa_awq_seed42' if seed==42 else f'repeats_v1/biomedical_seed{seed}')

def references(p):
    report = read(MATCH)
    settings = report['protocol']['settings']
    check(p.digest(settings)==report['protocol']['fingerprint'], 'Matched comparison protocol changed')
    data = read(STUDY/'piqa_v1/prepared.json')
    check(p.digest(data['settings'])==data['fingerprint']==settings['piqa_reference_fingerprint']
          and p.digest(data['examples'])==p.ENCODED_SHA and len(data['examples'])==1838,
          'PIQA examples, order or protocol changed')
    check(settings['original_primary_metric']=='acc_norm' and settings['model_revision']==p.REVISION
          and settings['seeds']==list(SEEDS) and settings['group_size']==128
          and settings['calibration_tokens_per_model']==65536,'Expected original matched study')
    return report, settings, data

def audit(p, settings, data):
    _,_,comparison,original,prov = p.context(ROOT)
    check(data['settings']['provenance']==prov,'Original checkpoint or module list changed')
    weights = ROOT/'awq_seed42/packed_storage_v1/fp16_weights.pt'
    print('Checking original FP16 weights on Drive (this can take a few minutes)...',flush=True)
    check(sha(weights)==settings['fp16_weights_sha256']==data['settings']['fp16_weights_sha256'],
          'Original FP16 weight hash differs')
    runs = {}
    for seed in SEEDS:
        folder = paths(seed)
        manifest, summary = read(folder/'manifest.json'), read(folder/'awq_summary.json')
        fp=manifest['fingerprint']
        check(hashlib.sha256(json.dumps({k:v for k,v in manifest.items() if k!='fingerprint'},
                                       sort_keys=True).encode()).hexdigest()==fp,'Bad manifest fingerprint')
        check(all(summary.get(k)==v for k,v in manifest.items()) and summary['complete']
              and summary['completed_blocks']==28,'Incomplete or mismatched summary')
        check(all(manifest.get(k)==v for k,v in original.items() if k not in ('fingerprint','metadata')),
              f'AWQ settings differ for biomedical seed {seed}')
        cal=manifest['metadata']['calibration']
        source=read(STUDY/f'pubmedqa_contexts_v1/seed_{seed}/calibration_manifest.json')
        check(cal==source and cal['seed']==seed and cal['samples']==128 and cal['sequence_length']==512
              and cal['total_tokens']==65536 and cal['tokenizer_revision']==p.REVISION
              and manifest['metadata']['baseline']==comparison['fp16'],f'Calibration identity differs for seed {seed}')
        mixed=read(STUDY/f'mixed_awq_seed{seed}/mixed_calibration_comparison.json')['protocol']
        check(p.digest(mixed['settings'])==mixed['fingerprint'] and
              mixed['settings']['calibration']['source_calibrations']['biomedical']['tokens_sha256']==cal['tokens_sha256'],
              f'Biomedical draw does not match the source used for the seed {seed} mixture')
        prior=read(folder/'domain_evaluation.json')
        check(prior['awq_fingerprint']==fp,f'PPL and PIQA recipe fingerprints differ for seed {seed}')
        runs[str(seed)]={'fingerprint':fp,'tokens_sha256':cal['tokens_sha256'],
                         'blocks':{f'block_{i:02d}.pt':sha(folder/f'block_{i:02d}.pt') for i in range(28)}}
        print(f'Validated biomedical seed {seed}.',flush=True)
    return {'recipes':runs,'matched_report_sha256':sha(MATCH),'script_sha256':sha(Path(__file__)),
            'piqa_fingerprint':data['fingerprint'],'runtime':settings['runtime']}

def identity(p, protocol, seed):
    return {'mode':f'awq_biomedical_seed{seed}','fingerprint':p.digest(protocol),
            'awq_fingerprint':protocol['recipes'][str(seed)]['fingerprint'],
            'piqa_reference_fingerprint':protocol['piqa_fingerprint'],'runtime':protocol['runtime']}

def worker(seed):
    m,p=helpers()
    _,settings,data=references(p)
    protocol=read(OUT/'protocol.json')
    check(protocol['matched_report_sha256']==sha(MATCH) and protocol['script_sha256']==sha(Path(__file__)),
          'Run inputs changed')
    tag=identity(p,protocol,seed)
    target=OUT/f'seed_{seed}/predictions.json'
    run={**tag,'predictions':[],'complete':False}
    if target.is_file():
        run=read(target)
        check(all(run.get(k)==v for k,v in tag.items()),'Partial output identity mismatch')
        m.validate_run(p,run,data,settings['runtime'],complete=False)
        if run['complete']:
            print(f'Seed {seed}: reusing completed predictions.',flush=True)
            return
    m.environment(settings['runtime'])
    awq=p.load_module('bio_awq', ROOT/'awq_seed42/awq_qwen_runner.py',p.AWQ_SHA)
    loader=p.load_module('bio_loader',STUDY/'recover_awq_biomedical.py',p.RECOVERY_SHA)
    packed=ROOT/'awq_seed42/packed_storage_v1'
    base=read(ROOT/'awq_seed42/quality_comparison.json')['fp16']
    model=loader.load_original(packed/'model_config.json',packed/'fp16_weights.pt',base)
    modules=p.restore_variant(model,'full_awq',awq,paths(seed),group_size=128,fingerprint=tag['awq_fingerprint'])
    check(modules==data['settings']['provenance']['quantized_modules'],'Restored module names differ')
    model.eval()
    p.evaluate_questions(model,data['examples'],run,target,'cuda:0',f'Biomedical seed {seed}')
    m.validate_run(p,read(target),data,settings['runtime'])

def report_results(m,p,matched,settings,data,protocol):
    rows=list(matched['per_seed'])
    for seed in SEEDS:
        run=read(OUT/f'seed_{seed}/predictions.json')
        check(all(run.get(k)==v for k,v in identity(p,protocol,seed).items()),'Final result identity mismatch')
        m.validate_run(p,run,data,settings['runtime'])
        rows.append({'calibration':'Biomedical AWQ','seed':seed,'questions':1838,
                     **{k+'_percent':100*run['metrics'][k] for k in ('acc','acc_norm')}})
    stats={}
    for name in ('WikiText AWQ','Mixed 50/50 AWQ','Biomedical AWQ'):
        group=[r for r in rows if r['calibration']==name]
        check(sorted(r['seed'] for r in group)==list(SEEDS) and all(r['questions']==1838 for r in group),
              f'Missing, duplicate or mismatched rows for {name}')
        stats[name]={}
        for key in ('acc_norm_percent','acc_percent'):
            values=[r[key] for r in group]
            stats[name][key]={'mean_percent':statistics.mean(values),'sample_sd_pp':statistics.stdev(values)}
    result={'protocol':protocol,'per_seed':rows,'statistics':stats,'baselines':matched['baselines'],
            'primary':'acc_norm','presentation_metric':'acc','n_questions_per_run':1838}
    p.atomic_json(OUT/'comparison.json',result)
    print('\nCOMPLETE — mean accuracy (%) ± sample SD (percentage points)',flush=True)
    for name,metrics in stats.items():
        print(name, ' | '.join(f'{key}: {v["mean_percent"]:.3f} ± {v["sample_sd_pp"]:.3f}' for key,v in metrics.items()))
    print('Saved:',OUT/'comparison.json')

def main():
    m,p=helpers()
    matched,settings,data=references(p)
    m.environment(settings['runtime'])
    OUT.mkdir(exist_ok=True)
    with (OUT/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        protocol=audit(p,settings,data)
        dest=OUT/'protocol.json'
        if dest.exists(): check(read(dest)==protocol,'Saved protocol differs; nothing overwritten.')
        else: p.atomic_json(dest,protocol)
        source=OUT/'run_biomedical_piqa.py'
        if source.exists(): check(sha(source)==protocol['script_sha256'],'Archived runner differs')
        else: source.write_bytes(Path(__file__).read_bytes())
        for seed in SEEDS:
            m.run_child([sys.executable,'-u',str(source),'--worker',str(seed)],f'PIQA biomedical {seed}')
        report_results(m,p,matched,settings,data,protocol)
if __name__=='__main__':
    if len(sys.argv)==3 and sys.argv[1]=='--worker' and int(sys.argv[2]) in SEEDS: worker(int(sys.argv[2]))
    elif len(sys.argv)==1: main()
    else: raise SystemExit('Run without arguments.')
