"""Small checks of data integrity, queue scope and protection of held-out results."""
import argparse
import contextlib
import hashlib
import io
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import benchmark
import setup_data


class ReleaseChecks(unittest.TestCase):
    def test_bad_download_preserves_existing_file(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'participants.csv';p.write_bytes(b'original')
            with self.assertRaises(ValueError):
                setup_data.store_verified(p,b'corrupt',hashlib.sha256(b'original').hexdigest())
            self.assertEqual(p.read_bytes(),b'original')

    def test_zip_does_not_extract_unrequested_files(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'download.zip'
            with zipfile.ZipFile(p,'w') as z:
                z.writestr('../unwanted.py','do not run')
                z.writestr('release/data/participants.csv','verified content')
            self.assertEqual(setup_data.import_file(p,'participants.csv'),b'verified content')
            self.assertEqual(sorted(x.name for x in Path(d).iterdir()),['download.zip'])
            with zipfile.ZipFile(p,'a') as z:z.writestr('other/data/participants.csv','different')
            with self.assertRaises(ValueError):setup_data.import_file(p,'participants.csv')

    def make_plan(self,run,**changes):
        options=dict(run=run,mode='factorial',methods='all',core_models=','.join(benchmark.CORE_MODELS),
                     analyses='A0894',outcomes=None,non_speech=False,checkpoint=None,device='cpu',one_fold=False,smoke=False)
        options.update(changes)
        with contextlib.redirect_stdout(io.StringIO()):benchmark.plan(argparse.Namespace(**options))
        return json.loads((run/'plan.json').read_text())

    def test_factorial_covers_extended_methods_without_starting_training(self):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run';plan=self.make_plan(run)
            self.assertEqual({t['method'] for t in plan['tasks']},set(benchmark.METHODS))
            with benchmark.connect(run) as db:
                self.assertEqual(db.execute('SELECT COUNT(*) FROM jobs').fetchone()[0],75)
                self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE status='pending'").fetchone()[0],75)
            self.assertFalse(list((run/'folds').iterdir()))
            with patch.object(benchmark,'code_hashes',return_value={}):
                with self.assertRaises(ValueError):benchmark.verify_plan(run)

    def test_excluded_language_inputs_stay_unavailable(self):
        design=benchmark.load_settings(ROOT)
        aid=next(a for a,s in design['analyses'].items() if s['method']=='core' and not s['can_refit'])
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run';self.make_plan(run,analyses=aid,methods='core')
            with benchmark.connect(run) as db:
                self.assertEqual(db.execute("SELECT COUNT(*) FROM jobs WHERE status='unavailable'").fetchone()[0],15)

    def test_paper_keeps_recorded_neural_and_ensemble_followups(self):
        with tempfile.TemporaryDirectory() as d:
            plan=self.make_plan(Path(d)/'run',mode='paper',methods='tabnet,tabpfn,ensemble',analyses=None)
            expected=json.loads((ROOT/'analysis/extensions.json').read_text())['entries']
            self.assertEqual({t['extension'] for t in plan['tasks']},{e['id'] for e in expected})

    @unittest.skipUnless((ROOT/'data/participants.csv').exists() and importlib.util.find_spec('pandas'),'data and scientific packages not installed')
    def test_final_report_requires_all_folds_and_checks_artifact_integrity(self):
        import pandas as pd
        from multimodal_metrics import classification_metrics
        people=pd.read_csv(ROOT/'data/participants.csv',usecols=['participant_id']).participant_id[:30].tolist()
        with tempfile.TemporaryDirectory() as d:
            run=Path(d)/'run';self.make_plan(run,methods='core')
            with benchmark.connect(run) as db:jobs=[dict(j) for j in db.execute('SELECT * FROM jobs ORDER BY repeat,fold')]
            for j in jobs:
                rows=list(range(j['fold']*6,(j['fold']+1)*6))
                truth=[i%2 for i in rows]
                guesses=[1-y if i%5==0 else y for i,y in zip(rows,truth)]
                probability=[.8 if y else .2 for y in guesses]
                record=dict(repeat=j['repeat'],fold=j['fold'],participant_ids=[people[i] for i in rows],
                            truth=truth,outputs={'linear':dict(prediction=guesses,probability=probability)},
                            metrics={'linear':classification_metrics(truth,probability,threshold=.5,probabilities=probability)},selection=[])
                sha=benchmark.write_artifact(run/'folds'/(j['id']+'.json.gz'),record)
                with benchmark.connect(run) as db:db.execute("UPDATE jobs SET status='completed',artifact_sha256=? WHERE id=?",(sha,j['id']))
            with benchmark.connect(run) as db:db.execute("UPDATE jobs SET status='pending' WHERE id=?",(jobs[-1]['id'],))
            with contextlib.redirect_stdout(io.StringIO()):benchmark.report(argparse.Namespace(run=run))
            partial=pd.read_csv(run/'model_results.csv')
            self.assertEqual(partial.status.tolist(),['partial'])
            self.assertNotIn('balanced_accuracy',partial.columns)
            with benchmark.connect(run) as db:db.execute("UPDATE jobs SET status='completed' WHERE id=?",(jobs[-1]['id'],))
            with contextlib.redirect_stdout(io.StringIO()):benchmark.report(argparse.Namespace(run=run))
            result=pd.read_csv(run/'model_results.csv').iloc[0]
            self.assertEqual(result.status,'complete')
            self.assertAlmostEqual(result.balanced_accuracy,.8)
            self.assertAlmostEqual(result.accuracy,.8)
            self.assertEqual(result.n,30)
            (run/'folds'/(jobs[0]['id']+'.json.gz')).write_bytes(b'damaged')
            with self.assertRaises(ValueError):benchmark.report(argparse.Namespace(run=run))

    @unittest.skipUnless((ROOT/'data/splits.json.gz').exists(),'separately shared data not installed')
    def test_participants_never_overlap_across_training_and_test(self):
        design=benchmark.load_settings(ROOT,with_splits=True)
        for cohort in design['cohorts'].values():
            people=cohort['participants']
            self.assertEqual(len(people),len(set(people)))
            counts={r:[] for r in range(3)}
            for fold in cohort['folds']:
                train,test=set(fold['train']),set(fold['test'])
                self.assertFalse(train & test)
                self.assertEqual(train | test,set(range(len(people))))
                counts[fold['repeat']].extend(fold['test'])
            for rows in counts.values():self.assertEqual(sorted(rows),list(range(len(people))))


if __name__=='__main__':unittest.main()
