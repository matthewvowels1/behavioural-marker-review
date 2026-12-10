"""Explicit feature allowlists and outcome definitions for independent public cohorts."""
from pathlib import Path
import numpy as np
import pandas as pd


def numeric(frame):
    return frame.apply(pd.to_numeric, errors='coerce').replace([np.inf, -np.inf], np.nan)


def phq_sum(frame):
    # SAS IBM floating-point zero is decoded by pandas 1.5 as ~5.4e-79.
    values = numeric(frame)
    if not np.isclose(values.to_numpy(), values.round().to_numpy(), atol=1e-8, equal_nan=True).all():
        raise ValueError('Non-integer PHQ response')
    return values.round().where(values.round().isin([0, 1, 2, 3])).sum(axis=1, min_count=9)


def binary(score, cutoff):
    return pd.Series(np.where(score.notna(), (score >= cutoff).astype(float), np.nan), index=score.index)


def indexed(path, key, **kwargs):
    frame = pd.read_csv(path, **kwargs)
    frame[key] = frame[key].astype(str)
    if not frame[key].is_unique or frame[key].isna().any():
        raise ValueError(f'Duplicate/missing linkage key: {path}')
    return frame.set_index(key)


def load_cohorts(source):
    source = Path(source)
    cohorts = []
    def add(name, frame, features, demo_num, demo_cat, targets, note, text=None):
        frame = frame.sort_index().copy()
        if not frame.index.is_unique:
            raise ValueError('Nonunique participant rows')
        frame.index = name.split('_')[0] + ':' + frame.index.astype(str)
        frame.index.name = 'participant_id'
        for c in features + demo_num + [t['column'] for t in targets]:
            frame[c] = pd.to_numeric(frame[c], errors='coerce').replace([np.inf, -np.inf], np.nan)
        for c in demo_cat:
            frame[c] = frame[c].fillna('missing').astype(str)
        columns = list(dict.fromkeys(features + demo_num + demo_cat + [t['column'] for t in targets] + ([text] if text else [])))
        if set(features + demo_num + demo_cat) & {t['column'] for t in targets}:
            raise ValueError('Target appears in predictor allowlist')
        cohorts.append(dict(id=name, data=frame[columns], features=features, demo_num=demo_num,
                            demo_cat=demo_cat, targets=targets, note=note, text=text))

    def target(column, label, task='binary', definition=''):
        return dict(column=column, label=label, task=task, definition=definition)

    # EMU: author-cleaned acoustic prompts paired BEFORE target filtering.
    emu = source/'emu/EMU_data'
    demo = indexed(emu/'demographicsEMU.csv', 'id')
    tables = []
    targets = []
    for prompt in ['structured', 'unstructured']:
        d = indexed(emu/f'audio_features/open_smile_features_{prompt}_cleaned_gender_phq_gad.csv', 'id')
        for col in ['gad', 'phq']:
            common = d.index.intersection(demo.index)
            if not np.array_equal(d.loc[common,col], demo.loc[common,col]):
                raise ValueError('EMU outcome disagreement between releases')
        tables.append(d.drop(columns=['gender','q9','phq','gad']).add_prefix(prompt+'__'))
    paired = tables[0].join(tables[1], how='inner').join(demo, how='inner')
    for score, label in [('gad', 'Anxiety · GAD-7 ≥10'), ('phq', 'Depression · PHQ-9 ≥10')]:
        paired[score+'_ge10'] = binary(paired[score],10)
        demo[score+'_ge10'] = binary(demo[score],10)
        targets.append(target(score+'_ge10',label,definition=f'Complete released {score} total >=10; no missing-score imputation'))
        targets.append({**target(score,label.replace(' ≥10',' severity'),'regression','Released complete total; same participants and outer splits as >=10 classification'),
                        'paired_with':score+'_ge10'})
    features = list(tables[0])+list(tables[1])
    add('emu_acoustic_both',paired,features,[],['age','gender','education'],targets,
        'Both author-cleaned scripted and unscripted openSMILE vectors concatenated; paired cohort. No PCA. 1582 acoustic columns per prompt. Questionnaire items/totals excluded from predictors.')
    transcripts = indexed(emu/'text_features/transcripts_audio_open.csv','ID',encoding='cp1252')
    language = transcripts.join(demo,how='inner')
    language = language[language.Content.fillna('').str.strip().ne('')]
    add('emu_language',language,[],[],['age','gender','education'],targets,
        'Released unscripted transcripts; training-fold TF-IDF unigrams/bigrams, max 1000 terms, min_df=2. Symptom disclosure is not masked in this initial representation.',text='Content')

    cnp = source/'cnp'
    participants = indexed(cnp/'participants.tsv','participant_id',sep='\t')
    tasks = []
    for name in ['colortrails','taskswitch','stopsignal','stroop','dkefs']:
        d = indexed(cnp/f'phenotype/{name}.tsv','participant_id',sep='\t')
        cols = [c for c in d if c != 'trialcount']
        tasks.append(numeric(d[cols]).add_prefix(name+'__'))
    frame = participants[['age','gender']].join(pd.concat(tasks,axis=1))
    asrs = indexed(cnp/'phenotype/asrs.tsv','participant_id',sep='\t')
    a = numeric(asrs[['finaldetail','organize','remappointment','aviodstart','fidget','overactive']])
    if not a.isin([0,1,2,3,4]).all().all():
        raise ValueError('ASRS invalid item')
    score = a.sum(axis=1,min_count=6)
    count = a.iloc[:,:3].ge(2).sum(axis=1)+a.iloc[:,3:].ge(3).sum(axis=1)
    if not np.array_equal(score,asrs.asrs_score) or not np.array_equal(count,asrs.asrs_exclusionscore):
        raise ValueError('ASRS released sums disagree with items')
    frame['asrs_ge14'] = binary(score,14)
    frame['asrs_total'] = score
    frame['asrs_who4'] = binary(count,4)
    h = indexed(cnp/'phenotype/hamilton.tsv','participant_id',sep='\t')
    cols = [f'hamilton{i}' for i in [1,2,7,8,10,13]]
    h = numeric(h[cols])
    for col in cols:
        if not h[col].dropna().between(0,2 if col=='hamilton13' else 4).all():
            raise ValueError('Hamilton item outside range')
    frame['hamd6'] = h.sum(axis=1,min_count=6)
    frame['hamd6_ge7'] = binary(frame.hamd6,7)
    targets = [target('asrs_ge14','ADHD · ASRS-6 sum ≥14',definition='Six 0–4 items summed; cohort-study threshold sensitivity'),
               target('asrs_who4','ADHD · ASRS v1.1 ≥4 shaded responses',definition='Items 1–3 >=2; items 4–6 >=3; at least four positive'),
               target('hamd6_ge7','Depression · clinician HAM-D6 ≥7',definition='Sum Hamilton items 1,2,7,8,10,13 only when all six observed; severity threshold, not a diagnosis'),
               {**target('hamd6','Depression · clinician HAM-D6 severity','regression','Same six-item sum; observed only'),'paired_with':'hamd6_ge7'},
               {**target('asrs_total','ADHD · ASRS-6 severity','regression','Sum of six observed 0–4 responses'),'paired_with':'asrs_ge14'}]
    features = [c for t in tasks for c in t]
    available = frame[features].notna().any(axis=1)
    add('cnp_cognition',frame.loc[available],features,['age'],['gender'],targets,
        'Color Trails + task switching + stop-signal + Stroop + verbal fluency summaries. Age/sex demographic baseline. Diagnoses, ASRS and Hamilton items never predictors. Hamilton controls remain missing.')

    extra = source/'additional_cognitive'
    tables = []
    cognitive = ['CFDCST1','CFDCST2','CFDCST3','CFDCSR','CFDCIT1','CFDCIT2','CFDCIT3','CFDCIR','CFDAST','CFDDS']
    for suffix in ['G','H']:
        d = {}
        for name in ['CFQ','DPQ','DEMO']:
            x = pd.read_sas(extra/f'nhanes/{name}_{suffix}.xpt')
            if not x.SEQN.is_unique:
                raise ValueError('Duplicate NHANES SEQN')
            d[name] = x.set_index('SEQN')
        x = d['CFQ'].join(d['DPQ'],how='left').join(d['DEMO'],how='left')
        x['phq9'] = phq_sum(x[[f'DPQ{i:03d}' for i in range(10,100,10)]])
        x['phq9_ge10'] = binary(x.phq9,10)
        # Integer scoring variables: round SAS zero representation, but do not alter weights.
        for col in cognitive:
            vals = pd.to_numeric(x[col],errors='coerce')
            if not np.isclose(vals,vals.round(),atol=1e-8,equal_nan=True).all():
                raise ValueError('Unexpected noninteger cognitive score')
            x[col] = vals.round()
        for col, valid in [('RIAGENDR',[1,2]),('DMDEDUC2',[1,2,3,4,5]),('RIDRETH3',[1,2,3,4,6,7])]:
            x[col] = x[col].where(x[col].isin(valid))
        # Keep all cognitive domains observed: same cohort across demographics and biomarker contexts.
        x = x.loc[x.RIDAGEYR.ge(60) & x[cognitive].notna().all(axis=1)].copy()
        x.index = x.index.astype(int).astype(str)
        tables.append(x)
    frame = pd.concat(tables)
    add('nhanes_cognition',frame,cognitive,['RIDAGEYR'],['RIAGENDR','DMDEDUC2','RIDRETH3'],
        [target('phq9_ge10','Depression · PHQ-9 ≥10',definition='All nine DPQ items 0–3; 7/9 and missing excluded'),
         {**target('phq9','Depression · PHQ-9 severity','regression','Complete nine-item sum'),'paired_with':'phq9_ge10'}],
        '2011–2014, age 60+, complete cognitive domains. CERAD recall/intrusions, fluency and digit-symbol scores. Unweighted prediction benchmark of examined sample, not US-population estimates. Survey design and MEC weights remain in immutable source files.')

    lemon = extra/'lemon'
    meta = indexed(lemon/'META_File_IDs_Age_Gender_Education_Drug_Smoke_SKID_LEMON.csv','ID')
    selections = {
        'TMT/TMT.csv':['TMT_1','TMT_3','TMT_5','TMT_7'],
        'TAP_Alertness/TAP-Alertness.csv':[f'TAP_A_{i}' for i in [1,2,3,4,5,6,8,10,11,13,15]],
        'TAP_Incompatibility/TAP-Incompatibility.csv':[f'TAP_I_{i}' for i in [1,2,4,6,8,9,11,13,15,16,18,20]],
        'TAP_Working_Memory/TAP-Working%20Memory.csv':[f'TAP_WM_{i}' for i in [1,2,4,6,7,9]],
        'RWT/RWT.csv':[f'RWT_{i}' for i in [1,3,4,5,6,7,8,10,11,13,15,16,17,18,19,20,22,23]]}
    tables = [numeric(indexed(lemon/'Cognitive_Test_Battery_LEMON'/file,'ID')[cols]) for file,cols in selections.items()]
    frame = meta[['Age','Gender_ 1=female_2=male','Education','Hamilton_Scale']].join(pd.concat(tables,axis=1))
    frame['Education'] = frame.Education.replace({'Gymansium':'Gymnasium'})
    frame['Education'] = frame.Education.where(frame.Education.isin(['Gymnasium','Realschule','Hauptschule','none (Hauptschule not finished)']))
    stai = indexed(lemon/'Emotion_and_Personality_Test_Battery_LEMON/STAI_G_X2.csv','ID')
    frame = frame.join(stai)
    frame['stai_trait_ge44'] = binary(pd.to_numeric(frame.STAI_Trait_Anxiety,errors='coerce'),44)
    frame['TMT_B_minus_A'] = frame.TMT_5-frame.TMT_1
    frame['TMT_B_over_A'] = frame.TMT_5/frame.TMT_1.where(frame.TMT_1.gt(0))
    features = [c for t in tables for c in t]+['TMT_B_minus_A','TMT_B_over_A']
    # Require observed task data, not questionnaire-only rows; missing remaining predictors imputed within training.
    frame = frame.loc[frame[features].notna().any(axis=1)]
    add('lemon_cognition',frame,features,[],['Age','Gender_ 1=female_2=male','Education'],
        [target('stai_trait_ge44','Anxiety · STAI trait ≥44 (screening sensitivity)',definition='Published STAI-T threshold; not state-anxiety >=40; German X2 transportability and diagnostic specificity uncertain'),
         {**target('STAI_Trait_Anxiety','Anxiety · STAI trait severity','regression','Released trait anxiety total'),'paired_with':'stai_trait_ge44'},
         target('Hamilton_Scale','Depression · LEMON Hamilton total','regression','Released Hamilton total; item/version mapping not established, not labelled HAM-D6')],
        'TMT A/B times/errors and contrast + alertness, interference, working-memory and fluency summaries. Age is a five-year category. Clinical/diagnosis fields and assessment comments excluded. STAI-T >=44 is a literature-based screening sensitivity, not confirmed diagnosis. Hamilton classification withheld: scale version unresolved and provisional >=8 yields only 11 positives.')
    return cohorts
