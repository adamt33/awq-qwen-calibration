"""CPU tests with temporary, synthetic inputs; no experimental measurement is produced."""
import contextlib, io, json, statistics, sys, tempfile, unittest
from pathlib import Path
from unittest import mock
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import design as d
import run_study as study
import score_io as score

class StudyTests(unittest.TestCase):
    def test_target_is_per_corpus_and_seed_and_time_is_paired(self):
        rows={}
        for s,t,keep in zip(d.SEEDS,[100.,200.,800.],[.7,.5,.6]):
            rows[str(s)]={'full20':{'ppl':{'wikitext':10.,'biomedical':5.},'active_seconds':t,'scale_seconds':t*.8},
                          'fixed8':{'ppl':{'wikitext':10.0,'biomedical':5.},'active_seconds':t*keep,'scale_seconds':t*.3}}
        rows['42']['fixed8']['ppl']['wikitext']=10.1   # exact 1% boundary
        rows['456']['fixed8']['ppl']['biomedical']=5.054
        z=d.core_stats(rows)
        self.assertTrue(z['paired']['42']['passes']['wikitext'])
        self.assertFalse(z['paired']['456']['passes']['biomedical'])
        self.assertEqual(z['ppl_checks_passed'],5)
        self.assertAlmostEqual(z['mean_paired_active_time_saved_pct'],40.)
        self.assertAlmostEqual(z['mean_and_sample_sd']['full20']['active_seconds']['sample_sd'],statistics.stdev([100.,200.,800.]))

    def test_bootstrap_pairs_the_same_question_across_seeds_and_has_correct_sign(self):
        full=[[0,1],[1,0],[1,0]]; fixed=[[1,0],[0,1],[1,0]]
        z=d.contrast(full,fixed,n_questions=2,reps=1000)
        self.assertEqual(z['paired_95pct_question_interval_pp'],[0.,0.])
        self.assertEqual(z['by_seed']['42']['wins'],1)
        y=d.contrast([[0,0]]*3,[[1,1]]*3,n_questions=2,reps=100)
        self.assertEqual(y['mean_difference_pp'],100.)
        self.assertEqual(y['paired_95pct_question_interval_pp'],[100.,100.])

    def test_incorrect_scale_budget_is_rejected(self):
        def hist():
            hs=[{'alpha':j/20,'mse':(j-5)**2/100} for j in d.INDICES['fixed8']]
            return {'history':hs,'alpha':.25,'selected_mse':0.}
        blocks=[{'block':i,'scale_seconds':1.,'elapsed_seconds':2.,'scaling_relative_rms':.001,
                 'scale_search':{k:hist() for k in d.SCOPES}} for i in range(36)]
        self.assertEqual(len(d.validate_blocks(blocks,'fixed8')),108)
        blocks[8]['scale_search']['mlp_input']['history'].pop()
        with self.assertRaises(RuntimeError):d.validate_blocks(blocks,'fixed8')

    def test_piqa_resume_and_corruption_detection(self):
        items=[{'index':i,'question_sha256':str(i),'label':i%2,
                'choices':[{'characters':3,'completion_tokens':1,'j':j,'i':i} for j in range(2)]}
               for i in range(53)]
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            path=Path(t)/'predictions.json'; fresh={'predictions':[],'complete':False}
            def broken(model,c,dev):
                if c['i']==50:raise RuntimeError('simulated disconnect')
                return float(-2+c['j'])
            with mock.patch.object(score,'score_choice',side_effect=broken):
                with self.assertRaisesRegex(RuntimeError,'disconnect'):score.evaluate_questions(None,items,fresh,path,'unused','test')
            z=d.read(path);self.assertEqual(len(z['predictions']),50);self.assertFalse(z['complete'])
            def resumed(model,c,dev):
                self.assertGreaterEqual(c['i'],50)
                return float(-2+c['j'])
            with mock.patch.object(score,'score_choice',side_effect=resumed):score.evaluate_questions(None,items,z,path,'unused','test')
            z=d.read(path);self.assertTrue(z['complete']);self.assertEqual(z['metrics']['n_questions'],53)
            score.validate_predictions(z['predictions'],items)
            z['predictions'][0]['label']=1
            with self.assertRaises(RuntimeError):score.validate_predictions(z['predictions'],items)

    def test_report_refuses_a_single_seed_and_does_not_overwrite_a_protocol(self):
        with tempfile.TemporaryDirectory() as t,contextlib.redirect_stdout(io.StringIO()):
            P=study.Paths(t);P.study.mkdir();f=P.arm(42,'full20')
            d.put(f/'scores.json',{'scores':{'wikitext':{},'biomedical':{}}})
            study.orchestration(P,'report')
            self.assertFalse((P.out/'core_results.json').exists())
            self.assertFalse((P.out/'comparison.json').exists())
            path=P.out/'protocol.json';d.freeze(path,{'seeds':[42,123,456]})
            with self.assertRaises(RuntimeError):d.freeze(path,{'seeds':[42]})
            self.assertEqual(d.read(path),{'seeds':[42,123,456]})

if __name__=='__main__':unittest.main()
