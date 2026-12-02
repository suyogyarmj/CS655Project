import sys,json
from pathlib import Path
import pandas as pd,numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,log_loss,roc_curve
from xgboost import XGBClassifier
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out=Path(__file__).parent;(out/'figures').mkdir(exist_ok=True)
d=pd.read_csv(sys.argv[1],low_memory=False);d['created']=pd.to_datetime(d.created_date);d['closed']=pd.to_datetime(d.closed_date);d['hours']=(d.closed-d.created).dt.total_seconds()/3600
a=d.loc[d.status.eq('Closed') & d.hours.notna() & d.hours.ge(0)].sort_values(['created','unique_key']).copy();a['y']=(a.hours<=48).astype(int)
cat=['complaint_type','descriptor','descriptor_2','borough','location_type','open_data_channel_type','incident_zip','weekday'];num=['hour','weekend'];a['weekday']=a.created.dt.dayofweek.astype(str);a['hour']=a.created.dt.hour;a['weekend']=(a.created.dt.dayofweek>=5).astype(int)
for c in cat:a[c]=a[c].fillna('Missing').astype(str)
n=len(a);i=int(.7*n);j=int(.85*n);X=a[cat+num];y=a.y.to_numpy();prep=ColumnTransformer([('cat',OneHotEncoder(handle_unknown='ignore',min_frequency=10),cat),('num',StandardScaler(),num)])
xt=prep.fit_transform(X.iloc[:i]);xv=prep.transform(X.iloc[i:j]);xs=prep.transform(X.iloc[j:]);print('shape',xt.shape,flush=True)
models={'Majority baseline':DummyClassifier(strategy='prior'),'Logistic regression':LogisticRegression(C=1,max_iter=1000,random_state=42),'Random forest':RandomForestClassifier(n_estimators=100,max_depth=16,min_samples_leaf=5,n_jobs=4,random_state=42),'XGBoost':XGBClassifier(n_estimators=150,max_depth=4,learning_rate=.08,subsample=.8,colsample_bytree=.8,reg_lambda=1,n_jobs=4,random_state=42,eval_metric='logloss'),'MLP':MLPClassifier(hidden_layer_sizes=(32,),alpha=.001,batch_size=256,learning_rate_init=.001,max_iter=35,random_state=42)}
metrics=[];curves=[]
for name,m in models.items():
 m.fit(xt,y[:i]);print(name,flush=True)
 for split,z,yy in [('train',xt,y[:i]),('validation',xv,y[i:j]),('test',xs,y[j:])]:
  p=m.predict_proba(z)[:,1];pred=(p>=.5).astype(int);tn,fp,fn,tp=confusion_matrix(yy,pred,labels=[0,1]).ravel();metrics.append(dict(model=name,split=split,accuracy=accuracy_score(yy,pred),precision=precision_score(yy,pred,zero_division=0),recall=recall_score(yy,pred,zero_division=0),f1=f1_score(yy,pred,zero_division=0),auc=roc_auc_score(yy,p),logloss=log_loss(yy,p),tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp)))
  if split=='test':curves.append((name,*roc_curve(yy,p)[:2]))
 pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
s=dict(raw=len(d),columns=44,closed=int(d.status.eq('Closed').sum()),missing=int(d.hours.isna().sum()),negative=int(d.hours.lt(0).sum()),usable=n,excluded=len(d)-n,features=xt.shape[1],raw_predictors=len(cat+num),train=i,validation=j-i,test=n-j,positive=int(y.sum()),negative_class=int(n-y.sum()),train_positive=int(y[:i].sum()),validation_positive=int(y[i:j].sum()),test_positive=int(y[j:].sum()),start=str(a.created.min()),end=str(a.created.max()),train_end=str(a.created.iloc[i-1]),validation_end=str(a.created.iloc[j-1]),test_start=str(a.created.iloc[j]),median=float(a.hours.median()),q1=float(a.hours.quantile(.25)),q3=float(a.hours.quantile(.75)),zero=int(a.hours.eq(0).sum()),top_types=a.complaint_type.value_counts().head(8).to_dict());(out/'summary.json').write_text(json.dumps(s,indent=2));print(s,flush=True)
plt.figure(figsize=(7,4));plt.hist(a.hours.clip(upper=240),bins=40);plt.axvline(48,linestyle='--',label='48-hour threshold');plt.xlabel('Closure hours (above 240 capped for display)');plt.ylabel('Requests');plt.legend();plt.tight_layout();plt.savefig(out/'figures/duration.png',dpi=160);plt.close()
plt.figure(figsize=(6,4));
for name,fpr,tpr in curves:plt.plot(fpr,tpr,label=name)
plt.xlabel('False positive rate');plt.ylabel('True positive rate');plt.legend(fontsize=8);plt.tight_layout();plt.savefig(out/'figures/roc.png',dpi=160);plt.close()
