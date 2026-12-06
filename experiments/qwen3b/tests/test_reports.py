"""End-to-end reporting fixture only: no model, GPU measurements, or real run files."""
import contextlib, hashlib, io, json, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import design as d
import run_study as st
import score_io as pi

class ReportTests(unittest.TestCase):
    def test_complete_reports_are_reproducible_and_a_changed_recipe_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp,contextlib.redirect_stdout(io.StringIO()):
            paths=st.Paths(tmp);q={'study':'synthetic test only','code_sha256':st.sources()}
            d.put(paths.out/'protocol.json',q); old={'individual':{}}
            for s in d.SEEDS:
                old['individual'][f'awq_{s}']={'results':{dom:{'perplexity':v} for dom,v in zip(d.DOMS,(7.,5.))}}
                for a in d.ARMS:
                    folder=paths.arm(s,a);bdir=folder/'blocks';tag=st.tag(q,s,a)
                    blank={'metadata':tag,'group_size':128,'implementation_sha256':st.METHOD_SHA,
                           'search_policy':d.POLICY[a],'input_shape':[128,512,2048]}
                    fp=hashlib.sha256(json.dumps(blank,sort_keys=True).encode()).hexdigest()
                    man={**blank,'fingerprint':fp};d.put(bdir/'manifest.json',man)
                    hist=[{'alpha':x/20,'mse':x*.001} for x in d.INDICES[a]]
                    l={'history':hist,'alpha':0.,'selected_mse':0.}
                    blocks=[]
                    for i in range(36):
                        (bdir/f'block_{i:02d}.pt').write_bytes((fp+str(i)).encode())
                        blocks.append({'block':i,'scale_search':{k:l for k in d.SCOPES},'scale_seconds':1.,
                                       'elapsed_seconds':3. if a=='full20' else 2.,'scaling_relative_rms':.001})
                    d.put(bdir/'awq_summary.json',{**man,'complete':True,'completed_blocks':36,'blocks':blocks})
                    d.put(folder/'capture.json',{'identity':tag,'seconds':.5})
                    rec=st.recipe_id(paths,q,s,a);d.put(folder/'recipe.json',rec)
                    d.put(folder/'scores.json',{'identity':tag,'recipe_id':d.sig(rec),
                        'scores':{dom:{'perplexity':v,'scored_tokens':d.N[dom]} for dom,v in zip(d.DOMS,(7.,5.))}})
            d.put(paths.old,old)
            core=st.core_report(paths)
            self.assertEqual(core['ppl_checks_passed'],6);self.assertEqual(core['audit_notes'],[])
            self.assertTrue((paths.out/'core_findings.md').is_file())
            self.assertFalse((paths.out/'comparison.json').exists())
            pq={'core_study_id':d.sig(q),'core_results_id':d.sig(core)};d.put(paths.out/'piqa_protocol.json',pq)
            items=[{'index':i,'question_sha256':str(i),'label':0,
                    'choices':[{'characters':2,'completion_tokens':1}]*2} for i in range(d.NQ)]
            for s in d.SEEDS:
                for a in d.ARMS:
                    folder=paths.arm(s,a);rec=d.read(folder/'recipe.json')
                    tag={**st.tag(q,s,a),'piqa_study_id':d.sig(pq),'recipe_id':d.sig(rec)}
                    rr=[pi.prediction(item,[-.1,-2.] if a=='full20' or item['index']!=0 else [-2.,-.1]) for item in items]
                    pi.atomic_json(folder/'piqa_predictions.json',{'identity':tag,'complete':True,'predictions':rr,'metrics':pi.metrics(rr)})
            with mock.patch.object(st,'examples',return_value=items):
                st.full_report(paths,core)
                first=(paths.out/'comparison.json').read_bytes()
                st.orchestration(paths,'report')
            self.assertEqual(first,(paths.out/'comparison.json').read_bytes())
            contrasts=d.read(paths.out/'comparison.json')['piqa']['fixed8_minus_full20']
            self.assertAlmostEqual(contrasts['acc_norm']['mean_difference_pp'],-100/d.NQ)
            self.assertEqual(contrasts['acc_norm']['by_seed']['42']['net_correct'],-1)
            (paths.arm(42,'fixed8')/'blocks/block_05.pt').write_bytes(b'different')
            with self.assertRaisesRegex(RuntimeError,'saved timings or block files'):
                st.core_report(paths)
