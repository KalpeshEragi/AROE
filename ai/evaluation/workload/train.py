"""Train on CASTILLO; split by connected prompt IDs/text to prevent leakage."""
import argparse, hashlib, json, platform, re, time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REVISION='fb93f412e6bed3f3b834f0ded23e0865c286ed6c'
NUM=['input_size','temp','top_p','top_k','characters','words','lines','digits','question_marks','requested_number','code','explain','summarize','list','brief']

def features(df):
    x=df[['prompt_text','model','input_size','temp','top_p','top_k']].copy()
    texts=x.prompt_text.fillna('')
    x['characters']=texts.str.len(); x['words']=texts.str.split().str.len()
    x['lines']=texts.str.count('\n')+1; x['digits']=texts.str.count(r'\d'); x['question_marks']=texts.str.count(r'\?')
    x['requested_number']=texts.str.extract(r'(?i)\b(?:give|list|write|provide|generate)\s+(\d+)')[0].astype(float).fillna(0).clip(upper=1000)
    for col,pat in [('code',r'(?i)\b(code|python|function|program)\b'),('explain',r'(?i)\b(explain|describe|why|how)\b'),('summarize',r'(?i)\b(summary|summarize|summarise)\b'),('list',r'(?i)\b(list|steps|points)\b'),('brief',r'(?i)\b(brief|short|concise|one sentence)\b')]:
        x[col]=texts.str.contains(pat).astype(int)
    x[NUM]=x[NUM].fillna(0)
    return x

def metrics(y,p):
    p=np.maximum(1,p); rel=np.abs(p-y)/np.maximum(y,1)
    return {'mae_tokens':float(mean_absolute_error(y,p)), 'rmse_tokens':float(mean_squared_error(y,p)**.5),'r2':float(r2_score(y,p)),'median_relative_error':float(np.median(rel)),'within_20_percent':float(np.mean(rel<=.2)),'underestimated_over_20_percent':float(np.mean(p<.8*y))}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data-dir',required=True); ap.add_argument('--out',default='results'); args=ap.parse_args()
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    rows=[]; provenance={}
    for split in ['train','validate','test']:
        p=Path(args.data_dir)/f'{split}.json'; raw=p.read_bytes(); data=json.loads(raw)
        if isinstance(data,dict): raise ValueError('Expected JSON list')
        provenance[split]={'rows':len(data),'sha256':hashlib.sha256(raw).hexdigest()}
        keep=['sample_id','prompt_id','prompt_text','model','input_size','temp','top_p','top_k','output_mean','output_sizes','dataset']
        rows.extend({k:r.get(k) for k in keep} for r in data)
        del raw,data
    df=pd.DataFrame(rows); del rows
    before=len(df); df=df.drop_duplicates('sample_id').reset_index(drop=True)
    valid=df.output_mean.notna() & np.isfinite(df.output_mean) & (df.output_mean>0) & df.prompt_text.notna()
    rejected=int((~valid).sum()); df=df[valid].reset_index(drop=True)
    # Union identical normalized text with prompt IDs across models and files.
    parent={}
    def find(a):
        parent.setdefault(a,a)
        if parent[a]!=a: parent[a]=find(parent[a])
        return parent[a]
    keys=[]
    for row in df.itertuples():
        a='id:'+str(row.prompt_id); b='text:'+hashlib.sha256(' '.join(row.prompt_text.split()).casefold().encode()).hexdigest()
        parent[find(a)]=find(b); keys.append(a)
    groups=np.array([find(a) for a in keys])
    trainval,test=next(GroupShuffleSplit(n_splits=1,test_size=.15,random_state=42).split(df,groups=groups))
    tr,va=next(GroupShuffleSplit(n_splits=1,test_size=.15/.85,random_state=43).split(df.iloc[trainval],groups=groups[trainval]))
    train,val=trainval[tr],trainval[va]
    assert not (set(groups[train]) & set(groups[val]) or set(groups[train]) & set(groups[test]) or set(groups[val]) & set(groups[test]))
    X=features(df); y=df.output_mean.to_numpy(float)
    report={'dataset':'danfperam/castillo','revision':REVISION,'configuration':'sanitized','source_files':provenance,'duplicate_rows_removed':before-len(df)-rejected,'invalid_rows_removed':rejected,'rows':len(df),'unique_prompt_ids':int(df.prompt_id.nunique()),'prompt_groups':len(set(groups)),'models':sorted(df.model.unique().tolist()),'split':{n:{'rows':len(idx),'groups':len(set(groups[idx]))} for n,idx in [('train',train),('validation',val),('test',test)]},'seed':[42,43],'target':'output_mean (mean of retained generations, not an individual response)','versions':{'python':platform.python_version(),'sklearn':sklearn.__version__},'validation':{}}
    print(json.dumps({k:report[k] for k in ['rows','unique_prompt_ids','prompt_groups','split']}),flush=True)
    assignments=np.full(len(df),'test',dtype=object); assignments[train]='train'; assignments[val]='validation'
    pd.DataFrame({'sample_id':df.sample_id,'prompt_id':df.prompt_id,'group':groups,'split':assignments}).to_csv(out/'splits.csv',index=False)
    median=float(np.median(y[train])); bymodel=df.iloc[train].groupby('model').output_mean.median().to_dict()
    def base(idx,kind): return np.full(len(idx),median) if kind=='global_median' else df.iloc[idx].model.map(bymodel).fillna(median).to_numpy()
    for name in ['global_median','model_median']: report['validation'][name]=metrics(y[val],base(val,name))
    fitted={}
    for alpha in [1.,10.,100.]:
        name=f'ridge_{alpha:g}'; start=time.perf_counter()
        prep=ColumnTransformer([('text',TfidfVectorizer(max_features=18000,ngram_range=(1,2),min_df=3,sublinear_tf=True),'prompt_text'),('model',OneHotEncoder(handle_unknown='ignore'),['model']),('num',StandardScaler(),NUM)])
        model=Pipeline([('features',prep),('regressor',Ridge(alpha=alpha,solver='lsqr'))])
        model.fit(X.iloc[train],y[train]); p=model.predict(X.iloc[val]); result=metrics(y[val],p)
        result['fit_and_validation_seconds']=time.perf_counter()-start; report['validation'][name]=result; fitted[name]=model
        print(name,json.dumps(result),flush=True)
    for leaves,l2 in [(15,10.),(31,10.),(31,100.)]:
        name=f'hgb_{leaves}_{l2:g}'; start=time.perf_counter()
        prep=ColumnTransformer([('model',OneHotEncoder(handle_unknown='ignore',sparse_output=False),['model']),('num','passthrough',NUM)])
        model=Pipeline([('features',prep),('regressor',HistGradientBoostingRegressor(max_iter=200,max_leaf_nodes=leaves,l2_regularization=l2,min_samples_leaf=30,learning_rate=.08,early_stopping=False,random_state=42))])
        model.fit(X.iloc[train],y[train]); result=metrics(y[val],model.predict(X.iloc[val])); result['fit_and_validation_seconds']=time.perf_counter()-start
        report['validation'][name]=result; fitted[name]=model; print(name,json.dumps(result),flush=True)
    winner=min(fitted,key=lambda n:report['validation'][n]['mae_tokens']); model=fitted[winner]
    # Freeze model choice before looking at the held-out test results.
    report['selected_model']=winner; report['selection_metric']='validation MAE'; report['test']={n:metrics(y[test],base(test,n)) for n in ['global_median','model_median']}
    start=time.perf_counter(); pred=np.maximum(1,model.predict(X.iloc[test])); elapsed=time.perf_counter()-start
    report['test'][winner]=metrics(y[test],pred); report['test'][winner]['batch_prediction_ms_per_row']=elapsed/len(test)*1000
    lat=[]
    for i in test[:100]:
        start=time.perf_counter(); model.predict(X.iloc[[i]]); lat.append((time.perf_counter()-start)*1000)
    report['single_row_latency_ms']={'median':float(np.median(lat)),'p95':float(np.quantile(lat,.95))}
    report['test_by_model']={m:metrics(y[test][df.iloc[test].model.to_numpy()==m],pred[df.iloc[test].model.to_numpy()==m]) for m in sorted(df.model.unique()) if (df.iloc[test].model==m).any()}
    report['test_by_length']={}
    for name,lo,hi in [('short',0,128),('medium',128,512),('long',512,float('inf'))]:
        mask=(y[test]>=lo)&(y[test]<hi)
        if mask.any(): report['test_by_length'][name]={'rows':int(mask.sum()),**metrics(y[test][mask],pred[mask])}
    observed=[]; repeated=[]
    for idx,p in zip(test,pred):
        sizes=df.iloc[idx].output_sizes or []
        observed.extend(sizes); repeated.extend([p]*len(sizes))
    report['individual_generation_test']=metrics(np.array(observed),np.array(repeated))
    joblib.dump(model,out/'model.joblib',compress=3)
    (out/'metrics.json').write_text(json.dumps(report,indent=2))
    pd.DataFrame({'sample_id':df.iloc[test].sample_id,'model':df.iloc[test].model,'actual_mean_tokens':y[test],'predicted_tokens':pred}).to_csv(out/'test_predictions.csv',index=False)
    print('FINAL',json.dumps({'selected':winner,'test':report['test'],'latency':report['single_row_latency_ms']}),flush=True)
if __name__=='__main__': main()
