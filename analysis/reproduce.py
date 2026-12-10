"""Small public entry point; original training methods are in adjacent modules."""
import csv
from datetime import datetime,timezone
import hashlib
import html
import itertools
import json
from pathlib import Path
import re
import textwrap

import numpy as np
import pandas as pd

LABELS={'gad7_ge10_branch':'Anxiety · GAD-7','hamd6_ge7_branch':'Depression · HAM-D6',
        'asrs6_ge14':'ADHD · ASRS-6','cape_mean_ge1_47':'Psychotic experiences · CAPE-P15',
        'altman_ge6':'Mania · ASRM','ocir_ge21':'OCD · OCI-R','isi_ge15':'Insomnia · ISI',
        'minispin_ge6':'Social anxiety · Mini-SPIN'}
COLORS={'Ours':'#0072B2','EMU':'#E69F00','UCLA CNP':'#009E73','NHANES':'#CC79A7','LEMON':'#56B4E9','Kintsugi':'#D55E00'}
MARKERS={'Ours':'o','EMU':'s','UCLA CNP':'^','NHANES':'D','LEMON':'v','Kintsugi':'P'}


def read(path):return json.loads(path.read_text())


def verify_files(root):
    from shared_data import verify_data
    verify_data(root)


def alpha(x):
    k=x.shape[-1]
    return k/(k-1)*(1-np.var(x,axis=-2,ddof=1).sum(axis=-1)/np.var(x.sum(axis=-1),axis=-1,ddof=1))


def check_outcomes(people,definitions):
    for spec in definitions['items']:
        values=people[spec['items']].to_numpy(float)
        score=np.sum(values,axis=1)
        if spec['id']=='cape15':score/=15
        if not np.allclose(score,people[spec['total']],equal_nan=True,atol=1e-10,rtol=0):
            raise ValueError('Questionnaire item/total disagreement: '+spec['id'])
    thresholds={'gad7_ge10_branch':('gad7_total',10),'hamd6_ge7_branch':('hamd6_total',7),
        'asrs6_ge14':('asrs6_total',14),'cape_mean_ge1_47':('cape_frequency_mean',1.47),
        'altman_ge6':('altman_total',6),'ocir_ge21':('ocir_total',21),
        'isi_ge15':('isi_total',15),'minispin_ge6':('minispin_total',6)}
    for target,(total,threshold) in thresholds.items():
        actual=people[total];expected=actual.ge(threshold).astype(float).where(actual.notna())
        if target.endswith('_branch'):
            instrument=target.split('_')[0]
            negative=people[instrument+'_response_status'].eq('skipped_by_branch')
            if people.loc[negative,total].notna().any():raise ValueError('Skipped scale has an observed total')
            expected.loc[negative]=0
        if not np.allclose(expected,people[target],equal_nan=True,atol=0,rtol=0):
            raise ValueError('Threshold/branching disagreement: '+target)


def reliability(people,definitions):
    result=[]
    for i,spec in enumerate(definitions['items']):
        x=people[spec['items']].dropna().to_numpy(float)
        rng=np.random.default_rng(20261208+i);boot=[]
        for _ in range(40):boot.extend(alpha(x[rng.integers(0,len(x),(50,len(x)))]))
        lo,hi=np.quantile(boot,[.025,.975])
        result.append(dict(instrument=spec['label'],complete_item_n=len(x),alpha=float(alpha(x)),ci_low=lo,ci_high=hi))
    return pd.DataFrame(result)


def prediction_statistics(group,participant_order,bootstrap=False):
    if group.duplicated(['participant_id','repeat']).any():raise ValueError('Repeated test participant within repeat')
    membership=set(group.participant_id)
    ids=[p for p in participant_order if p in membership]
    repeats=sorted(group.repeat.unique());ys=[];ps=[]
    for repeat in repeats:
        r=group[group.repeat.eq(repeat)].set_index('participant_id')
        if set(r.index)!=set(ids):raise ValueError('Incomplete test repeat')
        ys.append(r.loc[ids,'truth'].to_numpy(float));ps.append(r.loc[ids,'prediction'].to_numpy(float))
    if not all(np.array_equal(ys[0],y) for y in ys):raise ValueError('Outcome changes between repeats')
    y=ys[0];pred=np.array(ps)
    if not np.isin(y,[0,1]).all() or not np.isin(pred,[0,1]).all():raise ValueError('Nonbinary labels')
    sensitivity=(pred[:,y==1]==1).mean(axis=1);specificity=(pred[:,y==0]==0).mean(axis=1)
    result=dict(n=len(y),positive=int((y==1).sum()),negative=int((y==0).sum()),repeats=len(repeats),
        balanced_accuracy=float(((sensitivity+specificity)/2).mean()),
        sensitivity=float(sensitivity.mean()),specificity=float(specificity.mean()))
    if bootstrap:
        ix=np.random.default_rng(20261018).integers(0,len(y),(1000,len(y)))
        truth=y[ix];values=[]
        for p in pred:
            guesses=p[ix]
            values.append(np.mean([((guesses==v)&(truth==v)).sum(axis=1)/(truth==v).sum(axis=1) for v in [0,1]],axis=0))
        result['ci_low'],result['ci_high']=np.quantile(np.mean(values,axis=0),[.025,.975])
    return result


def plot_results(points,out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':9,'svg.fonttype':'none'})
    headline=points[points.display.eq('headline')].copy()
    fig,ax=plt.subplots(figsize=(9,5))
    for i,r in enumerate(headline.to_dict('records')):
        ax.errorbar(r['estimate'],i,xerr=[[r['estimate']-r['ci_low']],[r['ci_high']-r['estimate']]],fmt='o',color=COLORS['Ours'],capsize=3)
    block_names={'acoustic':'Acoustics','linguistic':'Language','wcst':'WCST','trailmaking':'Trail Making','ai_faces':'AI emotion recognition','faces':'Photographic faces'}
    display=[]
    for r in headline.to_dict('records'):
        predictors=' + '.join(block_names.get(b,b) for b in r['blocks'].split('+'))
        if r['context']=='biomarkers_plus_demographics':predictors+=' + demographics'
        prompt='' if r['speech'] in ['none',''] else ' · '+r['speech']+' speech'
        display.append(LABELS[r['target']]+'\n'+predictors+prompt+' · '+r['model'])
    ax.set(yticks=range(len(headline)),yticklabels=display,xlim=(.45,.8),xlabel='Balanced accuracy on held-out participants',title='Best observed speech/task predictions in our sample')
    ax.axvline(.5,color='#777777',ls='--',lw=1);ax.invert_yaxis();ax.grid(axis='x',alpha=.15)
    fig.tight_layout();fig.savefig(out/'headline_results.svg');plt.close(fig)
    h=points[points.display.eq('heatmap')].copy()
    matrix=h.pivot(index='heatmap_row',columns='outcome_column',values='estimate').reindex(columns=list(LABELS))
    labels=h.groupby('heatmap_row').row_label.first()
    expanded={'D4':'demographics','A':'Acoustics','L':'Language','AI':'AI emotion recognition','TMT':'Trail Making'}
    labels=['\n'.join(textwrap.wrap(re.sub(r'\b(D4|AI|TMT|A|L)\b',lambda m:expanded[m.group()],labels.loc[i]),65)) for i in matrix.index]
    fig,ax=plt.subplots(figsize=(16,max(6,len(matrix)*.43)))
    im=ax.imshow(np.ma.masked_invalid(matrix.to_numpy(float)),aspect='auto',cmap='cividis',vmin=.5,vmax=.8)
    outcome_labels=[LABELS[c]+(' / PHQ-9*' if c=='hamd6_ge7_branch' else ' / STAI*' if c=='gad7_ge10_branch' else '') for c in matrix.columns]
    ax.set(yticks=range(len(matrix)),yticklabels=labels,xticks=range(len(matrix.columns)),xticklabels=outcome_labels,title='Predictor combinations across datasets · held-out balanced accuracy\n*External scales can differ; exact outcomes and thresholds are in figure_points.csv')
    plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
    for i in range(len(matrix)):
        for j in range(len(matrix.columns)):
            v=matrix.iloc[i,j]
            if pd.notna(v):ax.text(j,i,f'{v:.2f}',ha='center',va='center',fontsize=7,color='white' if v<.65 else 'black')
    fig.colorbar(im,ax=ax,fraction=.025);fig.tight_layout();fig.savefig(out/'cross_dataset_heatmap.svg');plt.close(fig)
    comp=points[points.display.eq('comparison')].copy()
    # Consecutive pairs correspond to the comparison registry; share a row, with fixed small offsets.
    fig,ax=plt.subplots(figsize=(16,15));rowlabels=[]
    for i in range(0,len(comp),2):
        pair=comp.iloc[i:i+2];row=i//2
        outcomes=' / '.join(dict.fromkeys(pair.label.fillna('').str.replace(' · prescreen negatives included','',regex=False)))
        details=[r['dataset']+': '+str(r['predictors']) for r in pair.to_dict('records')]
        rowlabels.append('\n'.join(textwrap.fill(s,90) for s in [outcomes,*details]))
        for j,r in enumerate(pair.to_dict('records')):
            color=COLORS.get(r['dataset'],'#777777');marker=MARKERS.get(r['dataset'],'o')
            ax.errorbar(r['estimate'],row+(j-.5)*.13,xerr=[[r['estimate']-r['ci_low']],[r['ci_high']-r['estimate']]],fmt=marker,color=color,alpha=.8,markersize=4,capsize=2,label=r['dataset'])
    ax.set(yticks=range(len(rowlabels)),yticklabels=rowlabels,xlim=(.3,.9),xlabel='Balanced accuracy',title='Comparable analyses\nOur dataset and other datasets')
    ax.tick_params(axis='y',labelsize=7)
    ax.invert_yaxis();ax.axvline(.5,color='#777777',ls='--',lw=1)
    handles,labels=ax.get_legend_handles_labels();unique=dict(zip(labels,handles));ax.legend(unique.values(),unique.keys(),loc='lower right',fontsize=8)
    fig.tight_layout();fig.savefig(out/'dataset_comparisons.svg');plt.close(fig)


def report(root,out):
    verify_files(root);out.mkdir(parents=True,exist_ok=True)
    people=pd.read_csv(root/'data/participants.csv',float_precision='round_trip')
    if people.participant_id.duplicated().any():raise ValueError('Duplicate participant')
    definitions=read(root/'analysis/outcome_definitions.json');check_outcomes(people,definitions)
    rel=reliability(people,definitions)
    expected=pd.read_csv(root/'data/expected_reliability.csv')
    for col in ['complete_item_n','alpha','ci_low','ci_high']:
        if not np.allclose(rel[col],expected[col],rtol=0,atol=1e-10):raise ValueError('Reliability differs: '+col)
    rel.to_csv(out/'questionnaire_reliability.csv',index=False)
    archived=pd.read_csv(root/'data/paper_tables.csv',keep_default_na=False)
    def table(name):
        d=archived[archived.table.eq(name)]
        return d.pivot(index='row',columns='column',values='value').sort_index().reset_index(drop=True)
    missing=[];pairs=[]
    for target in LABELS:
        y=people[target]
        missing.append(dict(outcome=target,label=LABELS[target],n_total=len(y),available=int(y.notna().sum()),
            positive=int(y.eq(1).sum()),negative=int(y.eq(0).sum()),unavailable=int(y.isna().sum())))
    pd.DataFrame(missing).to_csv(out/'outcome_counts.csv',index=False)
    observed=people[list(LABELS)].copy()
    observed['gad7_ge10_branch']=people['gad7_ge10_observed'];observed['hamd6_ge7_branch']=people['hamd6_ge7_observed']
    for view,frame in [('primary_screening_policy',people[list(LABELS)]),('observed_only_pairwise',observed),('observed_only_common_cohort',observed.dropna())]:
        for a,b in itertools.combinations(LABELS,2):
            pair=frame[[a,b]].dropna();x=pair[a];y=pair[b]
            pairs.append(dict(view=view,outcome_a=a,outcome_b=b,n=len(pair),both_positive=int((x.eq(1)&y.eq(1)).sum()),
                a_only=int((x.eq(1)&y.eq(0)).sum()),b_only=int((x.eq(0)&y.eq(1)).sum()),
                both_negative=int((x.eq(0)&y.eq(0)).sum()),phi=float(pair.corr().iloc[0,1])))
    saved_pairs=table('cooccurrence_pairs')
    for r in pairs:
        match=saved_pairs[saved_pairs.view.eq(r['view'])&saved_pairs.target_a.eq(r['outcome_a'])&saved_pairs.target_b.eq(r['outcome_b'])]
        assert len(match)==1
        for col in ['n','both_positive','a_only','b_only','both_negative','phi']:
            if not np.isclose(r[col],float(match.iloc[0][col]),rtol=0,atol=1e-10):raise ValueError('Co-occurrence differs')
    pd.DataFrame(pairs).to_csv(out/'cooccurrence.csv',index=False)
    # Supplementary descriptive PTSD-item/OCD associations: never create a diagnosis.
    from scipy.stats import spearmanr
    ptsd=people[[f'ptsd_subset_item_{i:02d}' for i in range(1,7)]].sum(axis=1,min_count=6)
    score_cols=['gad7_total','hamd6_total','asrs6_total','cape_frequency_mean','altman_total','ocir_total','isi_total','minispin_total']
    scores=people[score_cols].copy();scores['ptsd_subset']=ptsd
    associations=[]
    for view,frame in [('pairwise',scores),('common',scores.dropna())]:
        for a,b in itertools.combinations(scores.columns,2):
            if 'ptsd_subset' not in [a,b] and 'ocir_total' not in [a,b]:continue
            z=frame[[a,b]].dropna()
            associations.append(dict(view=view,score_a=a,score_b=b,n=len(z),spearman_r=float(spearmanr(z[a],z[b]).statistic)))
    pd.DataFrame(associations).to_csv(out/'ptsd_ocd_associations.csv',index=False)
    refs=table('reference_audit')
    for c in ['sensitivity','specificity','balanced_accuracy']:refs[c]=pd.to_numeric(refs[c],errors='raise')
    calculated=(refs.sensitivity+refs.specificity)/2
    if not np.allclose(calculated,refs.balanced_accuracy,rtol=0,atol=1e-10):raise ValueError('Clinical reference arithmetic differs')
    refs.to_csv(out/'clinical_references.csv',index=False)
    points=pd.read_csv(root/'data/figure_points.csv',float_precision='round_trip')
    predictions=pd.read_csv(root/'data/test_predictions.csv',float_precision='round_trip')
    if not set(predictions.participant_id)<=set(people.participant_id):raise ValueError('Prediction without participant')
    results=[];checks=0
    for key,group in predictions.groupby('prediction_set',sort=False):
        linked=points[points.prediction_set.eq(key)]
        stat=prediction_statistics(group,people.participant_id,bootstrap=linked.display.eq('headline').any())
        for _,r in linked.iterrows():
            if not np.isclose(stat['balanced_accuracy'],r.estimate,atol=1e-9,rtol=0):raise ValueError('Saved prediction/estimate disagreement: '+key)
            if stat['n']!=int(r.n):raise ValueError('Prediction count disagrees: '+key)
            if r.display=='headline':
                for col in ['ci_low','ci_high']:
                    if not np.isclose(stat[col],r[col],atol=1e-9,rtol=0):raise ValueError('Headline interval disagrees: '+key)
            checks+=1
        results.append(dict(prediction_set=key,**stat))
    pd.DataFrame(results).to_csv(out/'recomputed_performance.csv',index=False)
    plot_results(points,out)
    audit=dict(participants=len(people),outcome_items_and_branching_verified=True,reliability_verified=True,
        local_displayed_estimates_verified=checks,local_prediction_sets=len(results),
        primary_intervals_verified=8,cooccurrence_pairs_verified=len(pairs),clinical_reference_calculations_verified=len(refs),
        note='External rows and unbundled protocols are archived aggregate results, not new refits.',
        generated_utc=datetime.now(timezone.utc).isoformat())
    (out/'validation.json').write_text(json.dumps(audit,indent=2)+'\n')
    headline=points[points.display.eq('headline')][['label','predictors','model','n','estimate','ci_low','ci_high']]
    comparison=points[points.display.eq('comparison')][['dataset','label','predictors','model','n','estimate','ci_low','ci_high','verification']]
    body='''<!doctype html><meta charset="utf-8"><title>Blinded research results</title>
<style>body{font:16px system-ui;margin:2em auto;max-width:1100px;padding:0 1em;line-height:1.5}img{max-width:100%}table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccc;padding:6px;text-align:left}nav a{margin-right:1em}</style>
<h1>Blinded research results</h1><nav><a href="#counts">Participants</a><a href="#best">Best results</a><a href="#heatmap">Heatmap</a><a href="#external">Other datasets</a><a href="#reliability">Reliability</a><a href="#overlap">Co-occurrence</a><a href="#references">Clinical references</a></nav>
<p>Results concern questionnaire cutoffs, not verified diagnoses. Model scores are from held-out participants. Selecting the best among many evaluations may overestimate future performance. Intervals resample participants with their saved test predictions; they do not repeat model selection or correct for multiple comparisons.</p>
<p>This command recomputes statistics from shared data and saved test predictions; it does not train models. Retraining is a separate option. Audio, transcripts and embeddings are absent. Other datasets' participant records are obtained from their original sources.</p>'''
    body+='<h2 id="counts">Participant counts and missingness</h2>'+pd.DataFrame(missing).to_html(index=False)
    body+='<h2 id="best">Best observed results</h2><img src="headline_results.svg">'+headline.to_html(index=False,float_format=lambda v:f'{v:.3f}')
    body+='<h2 id="heatmap">Predictor combinations</h2><p>Blank cells mean no available comparison. The best score per cell may use a different model. Dataset and predictor labels are explicit; inspect figure_points.csv for the model, sample and outcome definition.</p><img src="cross_dataset_heatmap.svg">'
    body+='<h2 id="external">Comparable analyses in other datasets</h2><p>These use different participants and sometimes different tasks, questionnaires or eligibility rules. External estimates are archived results from our analyses of those datasets, including calculations from released Kintsugi scores; they are not new external refits by this command.</p><img src="dataset_comparisons.svg">'+comparison.to_html(index=False,float_format=lambda v:f'{v:.3f}')
    body+='<h2 id="reliability">Questionnaire item consistency</h2><p>Complete observed item sets only; no pseudo-zero items for skipped instruments. This is internal consistency, not test–retest reliability.</p>'+rel.to_html(index=False,float_format=lambda v:f'{v:.3f}')
    body+='<h2 id="overlap">Co-occurrence of positive questionnaire screens</h2><p>Each pair uses participants with both outcomes available. These associations do not establish false positives or diagnostic comorbidity. All three missing-data approaches are in cooccurrence.csv. Descriptive PTSD-item/OCD correlations are in ptsd_ocd_associations.csv; the six PTSD items are an unvalidated subset, not a diagnosis.</p>'+pd.DataFrame(pairs).query('view == "primary_screening_policy"').to_html(index=False,float_format=lambda v:f'{v:.3f}')
    body+='<h2 id="references">Questionnaires against clinical reference assessments</h2><p>Balanced accuracy is calculated as (sensitivity + specificity) / 2. These are contextual comparisons across different studies, populations and sometimes instrument versions; they are not a direct diagnostic comparison with our models. Source, sample and applicability notes are retained below.</p>'+refs.to_html(index=False,float_format=lambda v:f'{v:.3f}')
    body+='<p>Full archived table cells: <a href="../data/paper_tables.csv">paper_tables.csv</a>. Verification: <a href="validation.json">validation.json</a>.</p>'
    (out/'report.html').write_text(body)
    print(json.dumps(audit,indent=2));print('Open '+str(out/'report.html'))


def refit(root,args):
    from shared_data import verify_data,load_settings
    if not args.list:
        verify_data(root,training=True)
    design=load_settings(root,with_splits=not args.list);analyses=design['analyses']
    if args.list:
        for key,spec in analyses.items():
            non_speech=not any(b in spec['blocks'] for b in ['acoustic','linguistic'])
            if spec['can_refit'] and spec['context']!='dummy' and (not args.non_speech or non_speech):
                print(key,spec['outcome'],spec['blocks'] or 'demographics',spec['speech'],spec['context'],spec['method'])
        return
    if args.refit not in analyses:raise ValueError('Unknown analysis ID; use --list')
    spec=analyses[args.refit]
    if not spec['can_refit']:raise ValueError('This analysis requires transcript embeddings, which are intentionally excluded.')
    from threadpoolctl import threadpool_limits
    from multimodal_modeling import nested_fold
    from multimodal_followup import wider_fold
    people=pd.read_csv(root/'data/participants.csv',float_precision='round_trip').set_index('participant_id')
    plan=design['cohorts'][spec['cohort']];d=people.loc[plan['participants']]
    numeric=d[spec['numeric']].to_numpy(float);categorical=d[spec['categorical']].fillna('Missing').to_numpy(str)
    y=d[spec['outcome']].to_numpy(float);groups=d.index.to_numpy(str)
    candidates=spec['candidates'] or design['candidates']
    if args.model!='all':candidates=[c for c in candidates if c['family']==args.model]
    procedure=wider_fold if spec['method']=='wider' else nested_fold
    folder=args.output.resolve()/('refit_'+args.refit+'_'+args.model);folder.mkdir(parents=True,exist_ok=True)
    records=[];selected=[]
    for fold in plan['folds'][:1] if args.one_fold else plan['folds']:
        key=f"repeat_{fold['repeat']}_fold_{fold['fold']}"
        print('Training',args.refit,key,flush=True)
        with threadpool_limits(limits=1):
            result=procedure(numeric,categorical,[],y,groups,np.array(fold['train']),np.array(fold['test']),
                candidates,design['settings'],fold['seed'],context=spec['context'])
        for model,o in result['outputs'].items():
            for i,row in enumerate(fold['test']):
                records.append(dict(analysis_id=args.refit,model=model,participant_id=groups[row],repeat=fold['repeat'],fold=fold['fold'],truth=y[row],prediction=int(o['prediction'][i]),probability=float(o['probability'][i]),threshold=o['threshold']))
            selected.append(dict(repeat=fold['repeat'],fold=fold['fold'],model=model,candidate=o.get('selected_candidate','')))
        pd.DataFrame(records).to_csv(folder/'test_predictions.csv',index=False)
        pd.DataFrame(selected).to_csv(folder/'selected_models.csv',index=False)
    stats=[]
    if not args.one_fold:
        for model,g in pd.DataFrame(records).groupby('model'):
            stats.append(dict(model=model,**prediction_statistics(g,people.index,bootstrap=True)))
        pd.DataFrame(stats).to_csv(folder/'performance.csv',index=False)
    (folder/'run.json').write_text(json.dumps(dict(analysis=args.refit,model=args.model,complete=not args.one_fold,
        folds=len(plan['folds'][:1] if args.one_fold else plan['folds']),evaluation='outer held-out test',
        participant_grouping=True,preprocessing='training participants only',seed_source='shared original fold plan'),indent=2))
    print('Saved',folder,'(one-fold check only)' if args.one_fold else '(complete repeated evaluation)')
