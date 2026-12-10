"""Fixed EMU configurations with training-partition-only preprocessing."""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, chi2, f_regression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler

from harmonized_comparison_models import fit_predict


def gender_matrix(gender):
    """Preserve nonbinary/undisclosed records with an explicit extra indicator.

    Known Man/Woman values follow the source's 0/1 coding. Other categories
    remain unavailable for that binary contrast; they are not recoded as men.
    The binary contrast is zero-imputed with a separate unavailable flag.
    """
    gender=np.asarray(gender)
    known=np.isin(gender,['Man','Woman'])
    return np.column_stack([np.where(known,(gender=='Woman').astype(float),np.nan),(~known).astype(float)])


def transform(payload,spec,train,test):
    train,test=np.asarray(train,int),np.asarray(test,int)
    if set(train)&set(test):raise ValueError('Train/test overlap')
    x=payload['x'];names=list(spec['columns'])
    if spec['context']=='demographics_only':x=np.empty((len(x),0));names=[]
    if spec['context'] in ('biomarkers_plus_demographics','demographics_only'):
        x=np.column_stack([x,gender_matrix(payload['gender'])]);names+=['gender_Woman_vs_Man','gender_binary_contrast_unavailable']
    if not x.shape[1]:raise ValueError('Empty predictors')
    imputer=SimpleImputer(strategy='constant',fill_value=0,keep_empty_features=True)
    a=imputer.fit_transform(x[train]);b=imputer.transform(x[test])
    scale=MinMaxScaler();a=scale.fit_transform(a);b=scale.transform(b)
    c=spec['candidate'];kind=c['transform'];k=c['k'];trace={}
    if kind=='minmax_pca':
        reduction=PCA(n_components=min(k,a.shape[1],len(train)-1),svd_solver='full')
        a=reduction.fit_transform(a);b=reduction.transform(b)
        trace['explained_variance_ratio']=np.nan_to_num(reduction.explained_variance_ratio_).tolist()
    elif kind in ('chi2','f_regression'):
        # Any tiny negative rounding noise is removed from training values only.
        reduction=SelectKBest(chi2 if kind=='chi2' else f_regression,k=min(k,a.shape[1]))
        reduction.fit(np.maximum(a,0) if kind=='chi2' else a,payload['y'][train])
        a=reduction.transform(a);b=reduction.transform(b)
        trace['selected_features']=[names[i] for i in reduction.get_support(indices=True)]
    elif kind=='all':trace['selected_features']=names
    else:raise ValueError('Unknown transform '+kind)
    if not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('Nonfinite transformed data')
    return a,b,trace


def evaluate(payload,spec,train,test,seed):
    if spec.get('engine')=='harmonized':
        from harmonized_comparison_models import transform as harmonized_transform
        a,b=harmonized_transform(payload['x'],payload['age'],payload['gender'],payload['y'],train,test,
                                spec['candidate'],spec['context'],seed,task=spec['task'])
        result=fit_predict(a,b,payload['y'][train],spec['candidate'],spec['task'],seed,spec.get('bounds'))
        return dict(**result,train=list(map(int,train)),test=list(map(int,test)),truth=payload['y'][test].tolist(),
                    trace=dict(engine='harmonized',candidate=spec['candidate'],training_only=True))
    a,b,trace=transform(payload,spec,train,test)
    if spec['task']=='regression' and spec['candidate']['model']=='linear_svm':
        # Explicit linear kernel: the old shared regression fallback uses RBF.
        from sklearn.svm import SVR
        import warnings
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model=SVR(C=spec['candidate'].get('C',1.),kernel='linear').fit(a,payload['y'][train])
            pred=model.predict(b)
        if spec.get('bounds') is not None:pred=np.clip(pred,*spec['bounds'])
        result=dict(prediction=pred.tolist(),score=pred.tolist(),warnings=sorted({str(w.message) for w in caught}))
    else:result=fit_predict(a,b,payload['y'][train],spec['candidate'],spec['task'],seed,spec.get('bounds'))
    return dict(**result,trace=trace,train=list(map(int,train)),test=list(map(int,test)),truth=payload['y'][test].tolist())
