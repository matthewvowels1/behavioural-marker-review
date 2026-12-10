"""Plan, run and resume the recorded benchmark or a wider factorial exploration."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime,timezone
import gzip
import hashlib
import html
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import socket
import sqlite3
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'analysis'))
from shared_data import load_settings,verify_data

METHODS=('core','wider','tabnet','tabpfn','ensemble')
CORE_MODELS=('linear','svm','extra_trees','xgboost','catboost')


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def default(value):
    if hasattr(value,'tolist'):return value.tolist()
    raise TypeError(type(value).__name__)


def atomic_json(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+f'.{os.getpid()}.partial')
    temporary.write_text(json.dumps(data,default=default,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def connect(run):
    db=sqlite3.connect(run/'queue.sqlite',timeout=60)
    db.row_factory=sqlite3.Row
    return db


def selected_methods(value):
    methods=list(METHODS) if value=='all' else value.split(',')
    if not methods or any(m not in METHODS for m in methods):raise ValueError('Unknown method: '+value)
    return list(dict.fromkeys(methods))


def code_hashes():
    files=[*ROOT.glob('*.py'),*ROOT.glob('requirements*.txt'),ROOT/'data_manifest.json',
           * (ROOT/'analysis').glob('*.py'),* (ROOT/'analysis').glob('*.json')]
    return {str(p.relative_to(ROOT)):digest(p) for p in sorted(files)}


def plan(args):
    if args.run.exists():raise ValueError('Use a new run folder; resume an existing plan with work.')
    design=load_settings(ROOT);extensions=json.loads((ROOT/'analysis/extensions.json').read_text())
    methods=selected_methods(args.methods)
    core_models=args.core_models.split(',')
    if not core_models or any(m not in CORE_MODELS for m in core_models):raise ValueError('Unknown core model type')
    if 'ensemble' in methods and set(core_models)!=set(CORE_MODELS):
        raise ValueError('Ensembles require all five base model types; plan them in a separate queue if needed.')
    requested=set(args.analyses.split(',')) if args.analyses else None
    outcomes=set(args.outcomes.split(',')) if args.outcomes else None
    if requested and not requested<=design['analyses'].keys():raise ValueError('Unknown analysis ID')
    checkpoint=digest(args.checkpoint) if args.checkpoint else next(e['checkpoint_sha256'] for e in extensions['entries'] if e['method']=='tabpfn')
    original_checkpoint=next(e['checkpoint_sha256'] for e in extensions['entries'] if e['method']=='tabpfn')
    if args.mode=='paper' and checkpoint!=original_checkpoint:
        raise ValueError('Paper mode requires the recorded TabPFN checkpoint; use factorial mode for a different one.')
    tasks=[];seen=set()
    def eligible(aid,s):
        return (not requested or aid in requested) and (not outcomes or s['outcome'] in outcomes) and (
            not args.non_speech or not any(b in s['blocks'] for b in ['acoustic','linguistic']))
    def add(aid,method,extension=None):
        s=design['analyses'][aid]
        if not eligible(aid,s):return
        tasks.append(dict(analysis_id=aid,method=method,extension=extension,
            outcome=s['outcome'],predictors=s['blocks'] or 'demographics',speech=s['speech'],
            context=s['context'],cohort=s['cohort'],can_refit=s['can_refit']))
    if args.mode=='paper':
        for aid,s in design['analyses'].items():
            if not s.get('extension_only') and s['method'] in methods:add(aid,s['method'])
        for e in extensions['entries']:
            if e['method'] in methods:add(e['analysis_id'],e['method'],e['id'])
    else:
        for aid,s in design['analyses'].items():
            if not eligible(aid,s) or s['method']!='core' or s.get('extension_only'):continue
            key=json.dumps([s[k] for k in ['outcome','blocks','speech','context','cohort','numeric','categorical']])
            if key in seen:continue
            seen.add(key)
            for method in methods:
                if s['context']=='dummy' and method!='core':continue
                add(aid,method)
    if not tasks:raise ValueError('No analyses match these filters')
    args.run.mkdir(parents=True);(args.run/'folds').mkdir();(args.run/'checkpoints').mkdir()
    for i,t in enumerate(tasks):t['task_id']=f'Q{i+1:05d}'
    configuration=dict(schema=1,mode=args.mode,methods=methods,tasks=tasks,core_models=core_models,
        device=args.device,checkpoint_sha256=checkpoint,
        checkpoint_path=str(args.checkpoint.resolve()) if args.checkpoint else None,
        one_fold=args.one_fold or args.smoke,smoke=args.smoke,expected_full_folds=15,
        created_utc=datetime.now(timezone.utc).isoformat(),code_hashes=code_hashes(),
        interpretation='Recorded primary analyses and selected follow-ups' if args.mode=='paper' else
        'New factorial extension across the registered primary outcome/input/cohort combinations; not a claim that all these extensions appeared in the paper.')
    atomic_json(args.run/'plan.json',configuration)
    with connect(args.run) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE jobs (id TEXT PRIMARY KEY, task_id TEXT, method TEXT, repeat INTEGER, fold INTEGER, status TEXT, owner INTEGER, host TEXT, error TEXT, artifact_sha256 TEXT, seconds REAL)')
        db.execute('CREATE TABLE environments (method TEXT PRIMARY KEY, versions TEXT)')
        records=[]
        for t in tasks:
            for r,f in [(0,0)] if configuration['one_fold'] else [(r,f) for r in range(3) for f in range(5)]:
                records.append((f"{t['task_id']}_r{r}f{f}",t['task_id'],t['method'],r,f,
                                'pending' if t['can_refit'] else 'unavailable',
                                None,None,None if t['can_refit'] else 'Excluded transcript embeddings are required',None,None))
        db.executemany('INSERT INTO jobs VALUES (?,?,?,?,?,?,?,?,?,?,?)',records)
    update_progress(args.run)
    print(json.dumps(dict(run=str(args.run),mode=args.mode,analysis_method_pairs=len(tasks),outer_fold_jobs=len(records),
         runnable_pairs=sum(t['can_refit'] for t in tasks),unavailable_pairs=sum(not t['can_refit'] for t in tasks),
         training_started=False,smoke=configuration['smoke']),indent=2))


def verify_plan(run):
    config=json.loads((run/'plan.json').read_text())
    if config['code_hashes']!=code_hashes():raise ValueError('Code/settings changed since planning. Use a new run folder to avoid mixing results.')
    return config


def update_progress(run):
    with connect(run) as db:
        counts={r['status']:r['n'] for r in db.execute('SELECT status,COUNT(*) n FROM jobs GROUP BY status')}
        methods=[dict(r) for r in db.execute('SELECT method,status,COUNT(*) n FROM jobs GROUP BY method,status')]
    result=dict(updated_utc=datetime.now(timezone.utc).isoformat(),fold_jobs=counts,methods=methods)
    atomic_json(run/'progress.json',result)
    return result


def event(run,kind,**fields):
    record=dict(utc=datetime.now(timezone.utc).isoformat(),event=kind,**fields)
    with (run/'events.jsonl').open('a') as f:f.write(json.dumps(record,default=default,allow_nan=False)+'\n')


def environment(method):
    packages=['numpy','scipy','pandas','scikit-learn','threadpoolctl']
    if method in ['core','wider','ensemble']:packages+=['xgboost','catboost']
    if method in ['tabnet','tabpfn']:packages+=['torch','pytorch-tabnet' if method=='tabnet' else 'tabpfn']
    return {p:importlib.metadata.version(p) for p in packages}


def candidates(task,design,extensions,config,checkpoint):
    method=task['method'];spec=design['analyses'][task['analysis_id']]
    if task['extension']:
        entry=next(e for e in extensions['entries'] if e['id']==task['extension'])
        grid=[dict(c) for c in extensions['grids'][entry['grid']]]
    elif method=='core':grid=[dict(c) for c in design['candidates']]
    elif method=='wider':
        from multimodal_followup import search_candidates
        grid=spec['candidates'] or search_candidates(design['candidates'])
    elif method in ['tabnet','tabpfn']:
        from multimodal_neural_models import candidates as neural_candidates
        grid=neural_candidates(method,device=config['device'],model_path=checkpoint)
    else:grid=[dict(c) for c in design['candidates']]
    if method in ['core','wider']:grid=[c for c in grid if c['family'] in config['core_models']]
    if method in ['tabnet','tabpfn']:
        # All shared inputs are tabular. PCA alternatives for withheld text are
        # inapplicable, exactly as in the original non-text neural runner.
        grid=[{**c,'device':config['device']} for c in grid if c.get('pca_components')==32]
        if method=='tabpfn':grid=[{**c,'model_path':str(checkpoint)} for c in grid]
    if config['smoke']:
        reduced={}
        for c in grid:
            if c['family'] in reduced:continue
            c=dict(c)
            if c['family']=='tabnet':c['epochs']=2
            if c['family']=='extra_trees':c['n_estimators']=16
            if c['family']=='xgboost':c['n_estimators']=16
            if c['family']=='catboost':c['iterations']=16
            reduced[c['family']]=c
        grid=list(reduced.values())
    return grid


def write_artifact(path,result):
    temporary=path.with_name(path.name+f'.{os.getpid()}.partial')
    with gzip.open(temporary,'wt') as f:json.dump(result,f,default=default,allow_nan=False)
    temporary.replace(path)
    return digest(path)


def worker(args):
    config=verify_plan(args.run);verify_data(ROOT,training=True)
    methods=selected_methods(args.methods)
    checkpoint=args.checkpoint or (Path(config['checkpoint_path']) if config['checkpoint_path'] else None)
    if checkpoint and digest(checkpoint)!=config['checkpoint_sha256']:raise ValueError('TabPFN checkpoint differs from the plan')
    available=[];method_versions={}
    for method in methods:
        try:
            versions=environment(method)
            if method=='tabpfn' and not checkpoint:raise ValueError('A licensed local TabPFN checkpoint is required: pass --checkpoint PATH')
            with connect(args.run) as db:
                old=db.execute('SELECT versions FROM environments WHERE method=?',(method,)).fetchone()
                encoded=json.dumps(versions,sort_keys=True)
                if old and old['versions']!=encoded:raise ValueError('Dependency versions changed for '+method+'; use a new run')
                db.execute('INSERT OR IGNORE INTO environments VALUES (?,?)',(method,encoded))
            available.append(method)
            method_versions[method]=versions
        except (importlib.metadata.PackageNotFoundError,ValueError) as exc:
            with connect(args.run) as db:db.execute("UPDATE jobs SET status='blocked',error=? WHERE method=? AND status='pending'",(str(exc),method))
            event(args.run,'method_blocked',method=method,reason=str(exc))
            print('Blocked',method,':',exc,flush=True)
    if not available:update_progress(args.run);return
    import numpy as np
    import pandas as pd
    from threadpoolctl import threadpool_limits
    from multimodal_modeling import nested_fold
    from multimodal_followup import wider_fold
    from multimodal_ensemble import ensemble_fold
    design=load_settings(ROOT,with_splits=True)
    extensions=json.loads((ROOT/'analysis/extensions.json').read_text())
    people=pd.read_csv(ROOT/'data/participants.csv',float_precision='round_trip').set_index('participant_id')
    tasks={t['task_id']:t for t in config['tasks']};done=0;failed=0;host=socket.gethostname()
    marks=','.join('?' for _ in available)
    while args.max_jobs is None or done<args.max_jobs:
        if (args.run/'PAUSE').exists():break
        with connect(args.run) as db:
            db.execute('BEGIN IMMEDIATE')
            job=db.execute(f"SELECT * FROM jobs WHERE status='pending' AND method IN ({marks}) ORDER BY repeat,fold,task_id LIMIT 1",available).fetchone()
            if job is None:break
            db.execute("UPDATE jobs SET status='running',owner=?,host=?,error=NULL WHERE id=?",(os.getpid(),host,job['id']))
        task=tasks[job['task_id']];spec=design['analyses'][task['analysis_id']];start=time.monotonic()
        event(args.run,'outer_fold_started',job=job['id'],method=task['method'],analysis=task['analysis_id'])
        print('Running',job['id'],task['analysis_id'],task['method'],flush=True)
        try:
            cohort=design['cohorts'][spec['cohort']]
            fold=next(f for f in cohort['folds'] if (f['repeat'],f['fold'])==(job['repeat'],job['fold']))
            data=people.loc[cohort['participants']]
            numeric=data[spec['numeric']].to_numpy(float)
            categorical=data[spec['categorical']].fillna('Missing').to_numpy(str)
            y=data[spec['outcome']].to_numpy(float);groups=data.index.to_numpy(str)
            if not np.isfinite(y).all() or not np.isin(y,[0,1]).all():raise ValueError('Expected observed or explicitly branched binary labels')
            search=candidates(task,design,extensions,config,checkpoint)
            settings={**design['settings'],'stack_folds':3}
            if config['smoke']:settings.update(inner_folds=2,crossfit_folds=2,stack_folds=2)
            def progress(*values):event(args.run,'training_only_inner_progress',job=job['id'],values=values)
            def saved_stage(name,execute):
                file=args.run/'checkpoints'/f"{job['id']}_{name}.json.gz"
                sha=file.with_suffix('.sha256')
                if file.exists():
                    if not sha.exists() or digest(file)!=sha.read_text().strip():raise ValueError('Ensemble checkpoint damaged')
                    with gzip.open(file,'rt') as f:return json.load(f)
                result=execute();hashed=write_artifact(file,result);sha.write_text(hashed+'\n');return result
            with threadpool_limits(limits=1):
                values=(numeric,categorical,[],y,groups,np.array(fold['train']),np.array(fold['test']),search,settings,fold['seed'])
                if task['method']=='ensemble':result=ensemble_fold(*values,progress=progress,checkpoint=saved_stage)
                else:
                    procedure=nested_fold if task['method']=='core' else wider_fold
                    extra={}
                    if task['method'] in ['tabnet','tabpfn']:
                        from multimodal_neural_models import POLICY
                        extra['search_policy']=POLICY
                    result=procedure(*values,progress=progress,context=spec['context'],**extra)
            if spec['context']!='dummy':
                expected={c['family'] for c in search}
                if not expected<=result['outputs'].keys():
                    raise RuntimeError('A configured model type failed; inspect inner-selection failures before retrying.')
            record=dict(job=job['id'],task=task['task_id'],analysis=task['analysis_id'],method=task['method'],
                repeat=job['repeat'],fold=job['fold'],seed=fold['seed'],participant_ids=groups[fold['test']],
                truth=y[fold['test']],smoke_only=config['smoke'],dependencies=method_versions[task['method']],
                checkpoint_sha256=config['checkpoint_sha256'] if task['method']=='tabpfn' else None,**result)
            hashed=write_artifact(args.run/'folds'/(job['id']+'.json.gz'),record)
            with connect(args.run) as db:db.execute("UPDATE jobs SET status='completed',artifact_sha256=?,seconds=? WHERE id=?",(hashed,time.monotonic()-start,job['id']))
            event(args.run,'outer_fold_completed',job=job['id'],seconds=time.monotonic()-start)
            print('Completed',job['id'],flush=True)
        except KeyboardInterrupt:
            with connect(args.run) as db:db.execute("UPDATE jobs SET status='pending',error='Interrupted; will resume' WHERE id=?",(job['id'],))
            raise
        except Exception as exc:
            failed+=1
            message=type(exc).__name__+': '+str(exc)
            with connect(args.run) as db:db.execute("UPDATE jobs SET status='failed',error=?,seconds=? WHERE id=?",(message,time.monotonic()-start,job['id']))
            event(args.run,'outer_fold_failed',job=job['id'],reason=message)
            print('Failed',job['id'],message,flush=True)
        finally:update_progress(args.run)
        done+=1
    return failed


def work(args):
    verify_plan(args.run)
    with connect(args.run) as db:
        # Recover only dead workers on this machine; leave live workers alone.
        for row in db.execute("SELECT id,owner,host FROM jobs WHERE status='running'").fetchall():
            if row['host']!=socket.gethostname():continue
            try:os.kill(row['owner'],0)
            except ProcessLookupError:db.execute("UPDATE jobs SET status='pending',error='Recovered interrupted worker' WHERE id=?",(row['id'],))
        if args.retry_failed:
            methods=selected_methods(args.methods);marks=','.join('?' for _ in methods)
            db.execute(f"UPDATE jobs SET status='pending',error=NULL WHERE status IN ('failed','blocked') AND method IN ({marks})",methods)
    if args.workers==1:
        if worker(args):raise RuntimeError('One or more folds failed; inspect events.jsonl and use --retry-failed after fixing the cause.')
    else:
        command=[sys.executable,str(Path(__file__).resolve()),'work','--run',str(args.run),'--methods',args.methods,'--workers','1']
        if args.max_jobs is not None:command+=['--max-jobs',str(args.max_jobs)]
        if args.checkpoint:command+=['--checkpoint',str(args.checkpoint)]
        processes=[subprocess.Popen(command) for _ in range(args.workers)]
        try:
            codes=[p.wait() for p in processes]
            if any(codes):raise RuntimeError('A worker exited unsuccessfully; inspect events.jsonl')
        finally:
            for p in processes:
                if p.poll() is None:p.terminate()
    print(json.dumps(update_progress(args.run),indent=2))


def report(args):
    import numpy as np
    import pandas as pd
    from reproduce import prediction_statistics
    from multimodal_metrics import classification_metrics
    config=verify_plan(args.run);verify_data(ROOT)
    people=pd.read_csv(ROOT/'data/participants.csv',usecols=['participant_id'])
    tasks={t['task_id']:t for t in config['tasks']};summaries=[];inner=[]
    with connect(args.run) as db:jobs=[dict(j) for j in db.execute('SELECT * FROM jobs ORDER BY task_id,repeat,fold')]
    groups=defaultdict(list)
    for j in jobs:groups[j['task_id']].append(j)
    for key,group in groups.items():
        records=defaultdict(list);fold_metrics=defaultdict(list)
        complete=len(group)==15 and all(j['status']=='completed' for j in group) and not config['smoke']
        for job in group:
            if job['status']!='completed':continue
            path=args.run/'folds'/(job['id']+'.json.gz')
            if digest(path)!=job['artifact_sha256']:raise ValueError('Fold artifact hash mismatch: '+job['id'])
            with gzip.open(path,'rt') as f:r=json.load(f)
            for model,o in r['outputs'].items():
                for i,pid in enumerate(r['participant_ids']):
                    records[model].append(dict(participant_id=pid,repeat=r['repeat'],fold=r['fold'],truth=r['truth'][i],prediction=o['prediction'][i],probability=o['probability'][i]))
                fold_metrics[model].append(r['metrics'][model])
            selections=r['selection']
            if tasks[key]['method']=='ensemble':selections=[s for part in selections for s in part['selection']]
            for s in selections:inner.append(dict(task=key,job=job['id'],candidate=s['candidate']['id'],stage='inner training-data selection',mean_balanced_accuracy=s['score'],failures='; '.join(s['failures'])))
        task=tasks[key]
        for model,rows in records.items():
            s={**{k:task[k] for k in ['analysis_id','method','outcome','predictors','speech','context']},'model':model,
               'completed_folds':sum(j['status']=='completed' for j in group),'status':'complete' if complete else 'smoke_only' if config['smoke'] else 'partial',
               'evaluation':'outer held-out test; winner-selection uncertainty excluded'}
            if complete:
                frame=pd.DataFrame(rows);s.update(prediction_statistics(frame,people.participant_id,bootstrap=True))
                per_repeat=[classification_metrics(g.truth,g.prediction,threshold=.5,probabilities=g.probability) for _,g in frame.groupby('repeat')]
                s['accuracy']=float(np.mean([np.mean(g.truth.to_numpy()==g.prediction.to_numpy()) for _,g in frame.groupby('repeat')]))
                for metric in ['precision','f1','mcc']:
                    values=[m.get(metric) for m in per_repeat if m.get(metric) is not None]
                    s[metric]=float(np.mean(values)) if values else None
                for metric in ['roc_auc','average_precision']:
                    values=[m.get(metric) for m in fold_metrics[model] if m.get(metric) is not None]
                    s[metric]=float(np.mean(values)) if values else None
            summaries.append(s)
    summary=pd.DataFrame(summaries);summary.to_csv(args.run/'model_results.csv',index=False)
    pd.DataFrame(inner).to_csv(args.run/'inner_selection.csv',index=False)
    progress=update_progress(args.run)
    body='<html><meta charset="utf-8"><title>Benchmark progress</title><style>body{font:16px system-ui;margin:2em}table{border-collapse:collapse;font-size:13px}td,th{padding:8px;border:1px solid #ddd}</style><h1>Benchmark progress</h1>'
    body+='<p>'+html.escape(config['interpretation'])+'</p><pre>'+html.escape(json.dumps(progress['fold_jobs'],indent=2))+'</pre>'
    body+='<p>Final estimates use all 15 held-out test folds. Partial or smoke runs have no final score. Intervals bootstrap people with saved predictions and do not repeat model selection. Inner tuning scores are separate in inner_selection.csv.</p>'
    body+=summary.to_html(index=False,float_format=lambda v:f'{v:.4f}') if len(summary) else '<p>No completed fold results yet.</p>'
    (args.run/'dashboard.html').write_text(body+'</html>')
    print('Wrote',args.run/'dashboard.html')


def main():
    parser=argparse.ArgumentParser(description=__doc__);sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('plan',help='Write the complete queue without training anything')
    p.add_argument('--mode',choices=['paper','factorial'],default='paper')
    p.add_argument('--run',type=Path,required=True);p.add_argument('--methods',default='all')
    p.add_argument('--analyses',help='Comma-separated analysis IDs');p.add_argument('--outcomes',help='Comma-separated outcome IDs')
    p.add_argument('--non-speech',action='store_true');p.add_argument('--core-models',default=','.join(CORE_MODELS))
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu');p.add_argument('--checkpoint',type=Path)
    p.add_argument('--one-fold',action='store_true',help='Incomplete evaluation for testing the installation')
    p.add_argument('--smoke',action='store_true',help='One short test fold with reduced settings; never a scientific result')
    p=sub.add_parser('work',help='Run pending folds; safely resume completed folds')
    p.add_argument('--run',type=Path,required=True);p.add_argument('--methods',default='all')
    p.add_argument('--workers',type=int,default=1);p.add_argument('--max-jobs',type=int,help='Maximum folds per worker this invocation')
    p.add_argument('--checkpoint',type=Path);p.add_argument('--retry-failed',action='store_true')
    p=sub.add_parser('report',help='Write held-out summaries and separate inner-selection diagnostics')
    p.add_argument('--run',type=Path,required=True)
    args=parser.parse_args();args.run=args.run.resolve()
    if getattr(args,'workers',1)<1:parser.error('--workers must be positive')
    if getattr(args,'max_jobs',None) is not None and args.max_jobs<1:parser.error('--max-jobs must be positive')
    {'plan':plan,'work':work,'report':report}[args.action](args)


if __name__=='__main__':
    try:main()
    except (ValueError,RuntimeError,OSError) as e:raise SystemExit(str(e))
