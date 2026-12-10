"""Shared candidate menu and fold-local transforms for the matched supplement."""
import warnings
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import chi2, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_squared_error, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler, OneHotEncoder
from sklearn.svm import SVC, SVR


CLASSIFIERS=['linear','svm','linear_svm','random_forest','extra_trees','xgboost','catboost','knn','naive_bayes']
REGRESSORS=['linear','svm','random_forest','extra_trees','xgboost','catboost','knn']


def candidates(task, context):
    models=CLASSIFIERS if task=='binary' else REGRESSORS
    representations=[('standard_all',0)]
    if context!='demographics_only':
        representations += [('minmax_pca',k) for k in [1,2,4,8,16]]
        representations += [('standard_pca',k) for k in [2,8,16]]
        representations += [('chi2' if task=='binary' else 'f_regression',k) for k in [2,4,8]]
        representations += [('extra_select',k) for k in [4,8]]
    menu=[dict(id=f'{model}_{kind}_{k}',model=model,transform=kind,k=k,C=1.) for kind,k in representations for model in models]
    for model in ['linear','svm']:
        for strength in [.1,10.]:
            for kind,k in [('standard_all',0)]+([('minmax_pca',4),('standard_pca',8)] if context!='demographics_only' else []):
                menu.append(dict(id=f'{model}_{kind}_{k}_C{strength}',model=model,transform=kind,k=k,C=strength))
    return menu


def estimator(c,task,seed):
    binary=task=='binary';name=c['model'];strength=c.get('C',1.)
    if name=='linear':return LogisticRegression(C=strength,max_iter=3000,random_state=seed) if binary else Ridge(alpha=1/strength)
    if name in ['svm','linear_svm']:
        return SVC(C=strength,kernel='linear' if name=='linear_svm' else 'rbf',gamma='scale',random_state=seed) if binary else SVR(C=strength)
    if name=='random_forest':return (RandomForestClassifier if binary else RandomForestRegressor)(n_estimators=100,random_state=seed,n_jobs=1)
    if name=='extra_trees':return (ExtraTreesClassifier if binary else ExtraTreesRegressor)(n_estimators=100,random_state=seed,n_jobs=1)
    if name=='knn':return (KNeighborsClassifier if binary else KNeighborsRegressor)(n_neighbors=3)
    if name=='naive_bayes':return GaussianNB()
    if name=='xgboost':
        from xgboost import XGBClassifier,XGBRegressor
        return (XGBClassifier if binary else XGBRegressor)(n_estimators=100,max_depth=6,learning_rate=.3,n_jobs=1,random_state=seed,verbosity=0,
                                                          **({'eval_metric':'logloss','use_label_encoder':False} if binary else {}))
    if name=='catboost':
        from catboost import CatBoostClassifier,CatBoostRegressor
        return (CatBoostClassifier if binary else CatBoostRegressor)(iterations=100,depth=6,learning_rate=.1,verbose=False,thread_count=1,random_seed=seed,allow_writing_files=False)
    raise ValueError(name)


def transform(x,age,gender,y,train,test,c,context,seed,paper=False,task='binary',paper_gender=True):
    """Every imputer, scale, projection and selector sees training rows only."""
    train,test=np.asarray(train),np.asarray(test)
    if set(train)&set(test):raise ValueError('Preprocessing overlap')
    parts_a=[];parts_b=[];kind=c['transform'];k=c['k']
    if context!='demographics_only':
        source=x
        if paper and paper_gender:
            # The published audio code includes binary gender in feature selection.
            source=np.column_stack([x,np.where(gender=='Woman',1.,np.where(gender=='Man',0.,np.nan))])
        usable=np.flatnonzero(np.isfinite(source[train]).any(axis=0))
        if not len(usable):raise ValueError('No usable predictors')
        imputer=SimpleImputer(strategy='constant',fill_value=0) if paper else SimpleImputer(strategy='median')
        a=imputer.fit_transform(source[np.ix_(train,usable)]);b=imputer.transform(source[np.ix_(test,usable)])
        scaler=StandardScaler() if kind.startswith('standard') else MinMaxScaler()
        a=scaler.fit_transform(a);b=scaler.transform(b)
        variable=np.ptp(a,axis=0)>1e-12
        if not variable.any():
            a=np.zeros((len(train),1));b=np.zeros((len(test),1))
        else:a,b=a[:,variable],b[:,variable]
        if kind.endswith('_pca'):
            pca=PCA(n_components=min(k,len(train)-1,a.shape[1]),svd_solver='full')
            a=pca.fit_transform(a);b=pca.transform(b)
            rank=pca.singular_values_>max(len(train),len(usable))*np.finfo(float).eps*max(pca.singular_values_[0],1e-12)
            a,b=a[:,rank],b[:,rank]
        elif kind in ['chi2','f_regression','extra_select']:
            if kind=='chi2':importance=chi2(np.maximum(a,0),y[train])[0]
            elif kind=='f_regression':importance=f_regression(a,y[train])[0]
            else:
                cls=ExtraTreesClassifier if task=='binary' else ExtraTreesRegressor
                model=cls(n_estimators=100,random_state=seed,n_jobs=1).fit(a,y[train]);importance=model.feature_importances_
            order=np.argsort(-np.nan_to_num(importance,nan=-np.inf),kind='stable')[:min(k,a.shape[1])]
            a,b=a[:,order],b[:,order]
        if not a.shape[1]:a,b=np.zeros((len(train),1)),np.zeros((len(test),1))
        parts_a.append(a);parts_b.append(b)
    if context!='biomarkers_only' and not paper:
        if np.isfinite(age[train]).any():
            impute=SimpleImputer(strategy='median');a=impute.fit_transform(age[train,None]);b=impute.transform(age[test,None])
            scale=StandardScaler();parts_a.append(scale.fit_transform(a));parts_b.append(scale.transform(b))
        encoder=OneHotEncoder(handle_unknown='ignore',sparse_output=False)
        parts_a.append(encoder.fit_transform(gender[train,None]));parts_b.append(encoder.transform(gender[test,None]))
    if not parts_a:raise ValueError('No remaining predictor dimensions')
    a,b=np.column_stack(parts_a),np.column_stack(parts_b)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite transform')
    return a,b


def fit_predict(a,b,y,c,task,seed,bounds=None):
    if task=='binary':
        # Deterministic random oversampling confined to this training partition.
        rng=np.random.default_rng(seed);classes=[np.flatnonzero(y==v) for v in [0,1]]
        size=max(map(len,classes));ix=np.concatenate([np.r_[z,rng.choice(z,size-len(z),replace=True)] for z in classes])
        a,y=a[ix],y[ix]
    if not np.ptp(a,axis=0).any():
        from sklearn.dummy import DummyClassifier, DummyRegressor
        model=DummyClassifier(strategy='prior') if task=='binary' else DummyRegressor(strategy='mean')
    else:model=estimator(c,task,seed)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always');model.fit(a,y)
        pred=model.predict(b)
        score=model.decision_function(b) if hasattr(model,'decision_function') else model.predict_proba(b)[:,1] if task=='binary' else pred
    if task=='regression' and bounds is not None:pred=np.clip(pred,*bounds);score=pred
    if not np.isfinite(pred).all() or not np.isfinite(score).all():raise ValueError('Nonfinite predictions')
    return dict(prediction=pred.tolist(),score=score.tolist(),warnings=sorted({str(w.message) for w in caught}))


def evaluate(payload,spec,fold,menu):
    x,age,gender,y=(payload[k] for k in ['x','age','gender','y'])
    train,test=np.array(fold['train']),np.array(fold['test']);seed=fold['seed'];task=spec['task'];context=spec['context']
    inner=list(StratifiedKFold(4,shuffle=True,random_state=seed).split(train,payload['stratify'][train]))
    cache={};selection=[]
    for c in menu:
        values=[];fvalues=[]
        for i,(a,b) in enumerate(inner):
            key=(c['transform'],c['k'],i)
            if key not in cache:cache[key]=transform(x,age,gender,y,train[a],train[b],c,context,seed+i,task=task)
            aa,bb=cache[key];out=fit_predict(aa,bb,y[train[a]],c,task,seed+i,spec.get('bounds'))
            if task=='binary':
                values.append(balanced_accuracy_score(y[train[b]],out['prediction']))
                fvalues.append(f1_score(y[train[b]],out['prediction'],zero_division=0))
            else:values.append(-mean_squared_error(y[train[b]],out['prediction']))
        selection.append(dict(candidate=c,inner_score=float(np.mean(values)),inner_f1=float(np.mean(fvalues)) if fvalues else None))
    def winner(rows,key):return max(rows,key=lambda r:(r[key],r['candidate']['id']))['candidate']
    winners={name:winner([r for r in selection if r['candidate']['model']==name],'inner_score') for name in sorted({c['model'] for c in menu})}
    winners['selected']=winner(selection,'inner_score')
    if task=='binary':winners['selected_f1']=winner(selection,'inner_f1')
    outputs={};fitted={}
    for name,c in winners.items():
        if c['id'] not in fitted:
            a,b=transform(x,age,gender,y,train,test,c,context,seed,task=task)
            fitted[c['id']]=fit_predict(a,b,y[train],c,task,seed,spec.get('bounds'))
        outputs[name]={**fitted[c['id']],'candidate':c}
    return dict(outputs=outputs,selection=selection,train=train.tolist(),test=test.tolist(),truth=y[test].tolist(),
                inner_partitions=[dict(train=train[a].tolist(),validation=train[b].tolist()) for a,b in inner])


def paper_evaluate(payload,spec):
    from sklearn.model_selection import LeaveOneOut
    x,age,gender,y=(payload[k] for k in ['x','age','gender','y'])
    predictions=np.empty(len(y));scores=np.empty(len(y));c=spec['paper_candidate']
    for i,(a,b) in enumerate(LeaveOneOut().split(y)):
        aa,bb=transform(x,age,gender,y,a,b,c,'biomarkers_plus_demographics',481998864,paper=True,paper_gender=spec['modality']=='acoustic')
        out=fit_predict(aa,bb,y[a],c,'binary',481998864)
        predictions[b]=out['prediction'];scores[b]=out['score']
    return dict(outputs={'published_configuration':dict(prediction=predictions.tolist(),score=scores.tolist(),candidate=c)},
                truth=y.tolist(),test=list(range(len(y))),evaluation='paper_informed_LOOCV',
                note='Published winning configuration fixed in advance of this rerun; selected originally on this same dataset. Modern dependency versions and explicit sampling seeds differ. Not unbiased nested validation.')
