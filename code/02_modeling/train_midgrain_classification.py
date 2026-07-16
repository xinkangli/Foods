"""
Mid-grain (Group2) and fine-grain (Group3) classification.
Metrics: accuracy, f1_macro, SE, SP, AUC + std across 5 folds.
"""
import numpy as np
import csv
import os
import warnings
warnings.filterwarnings('ignore')
from scipy import sparse
from collections import Counter
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (f1_score, accuracy_score, recall_score,
                              roc_auc_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_N=5000; TOP_KNOWN=500; TOP_DARK=4500; MIN_CLASS=20; EPOCHS=60; BATCH=256; LR=1e-3
NON_FOOD_LIBS = {'TOP 8 Psoriasis feature - Unknown FeatureID=4262',
                 'TOP19 Psoriasis feature - Unknown FeatureID=3668'}

def full_metrics(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average='macro',    zero_division=0)
    se  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    cm  = confusion_matrix(y_true, y_pred)
    sp_list = []
    for i in range(len(cm)):
        tn = cm.sum() - cm[i,:].sum() - cm[:,i].sum() + cm[i,i]
        fp = cm[:,i].sum() - cm[i,i]
        sp_list.append(tn/(tn+fp+1e-9))
    sp  = float(np.mean(sp_list))
    auc = np.nan
    if y_prob is not None:
        try:
            nc = y_prob.shape[1]
            auc = roc_auc_score(y_true, y_prob[:,1] if nc==2 else y_prob,
                                multi_class='ovr' if nc>2 else 'raise', average='macro')
        except Exception: pass
    return acc, f1m, se, sp, auc

print("Loading data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()
labels=[]
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f,delimiter='\t'): labels.append(row)
nutr={}; TARGETS=['energy_kcal','protein_g','fat_g','carb_g']
with open(f"{DATA}/sample_nutrition_labels_extended.tsv") as f:
    for row in csv.DictReader(f,delimiter='\t'):
        fn=row['filename']; vals={}
        for t in TARGETS:
            try: v=float(row[t]); vals[t]=v if not np.isnan(v) else np.nan
            except: vals[t]=np.nan
        nutr[fn]=vals
freq_mask=np.load(f"{DATA}/feature_freq_mask.npy")
all_features=[]
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f,delimiter='\t'): all_features.append(row)
features=[all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known=np.array([f['library_id'] not in ('N/A','','nan') and
                   f['library_id'] not in NON_FOOD_LIBS for f in features],dtype=bool)
freq=np.asarray(mat_full.sum(axis=0)).ravel()
top_idx=np.argsort(freq)[::-1][:TOP_N]
known_cols=np.where(is_known)[0]; dark_cols=np.where(~is_known)[0]
top_known_idx=known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx=dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]

g1_raw=[r['sample_type_group1'].strip() for r in labels]
g2_raw=[r.get('sample_type_group2','').strip() for r in labels]
g3_raw=[r.get('sample_type_group3','').strip() for r in labels]
bad={'','not entered','not collected','not provided'}
g1_keep={k for k,v in Counter(v for v in g1_raw if v not in bad).items() if v>=MIN_CLASS}

def get_valid_for_group(label_list):
    keep={k for k,v in Counter(v for v in label_list if v not in bad).items() if v>=MIN_CLASS}
    valid=[i for i,row in enumerate(labels)
           if g1_raw[i] in g1_keep and label_list[i] in keep
           and (fn:=row.get('filename','')) in nutr
           and not all(np.isnan(nutr[fn].get(t,np.nan)) for t in TARGETS)]
    return valid, keep

valid_g2,g2_keep=get_valid_for_group(g2_raw)
valid_g3,g3_keep=get_valid_for_group(g3_raw)
print(f"  Group2 valid: {len(valid_g2)}, classes: {sorted(g2_keep)}")
print(f"  Group3 valid: {len(valid_g3)}, classes: {sorted(g3_keep)}")

def build_arrays(valid_idx):
    X=mat_full[:,top_idx].toarray().astype(np.float32)[valid_idx]
    Xk=mat_full[:,top_known_idx].toarray().astype(np.float32)[valid_idx]
    Xd=mat_full[:,top_dark_idx].toarray().astype(np.float32)[valid_idx]
    fnames=[labels[i].get('filename','') for i in valid_idx]
    Y_nutr=np.full((len(valid_idx),len(TARGETS)),np.nan,dtype=np.float32)
    for j,fn in enumerate(fnames):
        if fn in nutr:
            for k,t in enumerate(TARGETS): Y_nutr[j,k]=nutr[fn].get(t,np.nan)
    return X,Xk,Xd,Y_nutr

class MLP(nn.Module):
    def __init__(self,in_dim,n_cls):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(in_dim,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(0.3),
                               nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),
                               nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
        self.hcls=nn.Linear(128,n_cls); self.hreg=nn.Linear(128,len(TARGETS))
    def forward(self,x): h=self.enc(x); return self.hcls(h),self.hreg(h)

class FDN_CA(nn.Module):
    def __init__(self,nk,nd,nc):
        super().__init__()
        self.enc_k=nn.Sequential(nn.Linear(nk,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
        self.enc_d=nn.Sequential(nn.Linear(nd,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(0.3),nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
        d=128; self.scale=d**-0.5
        self.q_kn=nn.Linear(d,d,bias=False); self.k_dk=nn.Linear(d,d,bias=False); self.v_dk=nn.Linear(d,d,bias=False)
        self.q_dk=nn.Linear(d,d,bias=False); self.k_kn=nn.Linear(d,d,bias=False); self.v_kn=nn.Linear(d,d,bias=False)
        self.norm_kn=nn.LayerNorm(d); self.norm_dk=nn.LayerNorm(d)
        self.fusion=nn.Sequential(nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
        self.hcls=nn.Linear(128,nc); self.hreg=nn.Linear(128,len(TARGETS))
    def forward(self,xk,xd):
        hk=self.enc_k(xk).unsqueeze(1); hd=self.enc_d(xd).unsqueeze(1)
        q=self.q_kn(hk);k=self.k_dk(hd);v=self.v_dk(hd)
        hk2=self.norm_kn((hk+torch.bmm(torch.softmax(torch.bmm(q,k.transpose(1,2))*self.scale,dim=-1),v)).squeeze(1))
        q=self.q_dk(hd);k=self.k_kn(hk);v=self.v_kn(hk)
        hd2=self.norm_dk((hd+torch.bmm(torch.softmax(torch.bmm(q,k.transpose(1,2))*self.scale,dim=-1),v)).squeeze(1))
        h=self.fusion(torch.cat([hk2,hd2],dim=1))
        return self.hcls(h),self.hreg(h)

def run_experiment(group_name,valid_idx,y_labels):
    print(f"\n{'='*60}\nGroup: {group_name}  n={len(valid_idx)}  classes={len(set(y_labels))}")
    le=LabelEncoder(); y=le.fit_transform(y_labels)
    cw=compute_class_weight('balanced',classes=le.classes_,y=y_labels)
    weight=torch.tensor(cw,dtype=torch.float32)
    X,Xk,Xd,Y_nutr=build_arrays(valid_idx)
    kf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    results=[]

    def collect(name,accs,f1s,ses,sps,aucs):
        results.append({'group':group_name,'model':name,
                        'f1_macro':np.mean(f1s),   'f1_std':np.std(f1s),
                        'accuracy':np.mean(accs),  'acc_std':np.std(accs),
                        'SE':np.mean(ses),          'SE_std':np.std(ses),
                        'SP':np.mean(sps),          'SP_std':np.std(sps),
                        'AUC':np.nanmean(aucs),     'AUC_std':np.nanstd(aucs),
                        'n_classes':len(le.classes_),'n_samples':len(valid_idx)})
        print(f"    F1={np.mean(f1s):.4f} SE={np.mean(ses):.4f} SP={np.mean(sps):.4f} AUC={np.nanmean(aucs):.4f}")

    # RF
    print("  RF...")
    accs,f1s,ses,sps,aucs=[],[],[],[],[]
    for tr,val in kf.split(X,y):
        clf=RandomForestClassifier(n_estimators=200,class_weight='balanced',n_jobs=-1,random_state=42)
        clf.fit(X[tr],y[tr])
        pred=clf.predict(X[val]); prob=clf.predict_proba(X[val])
        a,f,se,sp,au=full_metrics(y[val],pred,prob)
        accs.append(a);f1s.append(f);ses.append(se);sps.append(sp);aucs.append(au)
    collect('RF',accs,f1s,ses,sps,aucs)

    # XGBoost
    print("  XGBoost...")
    accs,f1s,ses,sps,aucs=[],[],[],[],[]
    for tr,val in kf.split(X,y):
        sw=np.array([cw[yy] for yy in y[tr]])
        clf=xgb.XGBClassifier(n_estimators=200,max_depth=6,learning_rate=0.1,subsample=0.8,
                               colsample_bytree=0.5,use_label_encoder=False,eval_metric='mlogloss',
                               n_jobs=-1,random_state=42)
        clf.fit(X[tr],y[tr],sample_weight=sw)
        pred=clf.predict(X[val]); prob=clf.predict_proba(X[val])
        a,f,se,sp,au=full_metrics(y[val],pred,prob)
        accs.append(a);f1s.append(f);ses.append(se);sps.append(sp);aucs.append(au)
    collect('XGBoost',accs,f1s,ses,sps,aucs)

    # MLP
    print("  MLP...")
    accs,f1s,ses,sps,aucs=[],[],[],[],[]
    for tr,val in kf.split(X,y):
        sc=StandardScaler(); Xtr=sc.fit_transform(X[tr]); Xval=sc.transform(X[val])
        nm=np.nanmean(Y_nutr[tr],axis=0); ns=np.nanstd(Y_nutr[tr],axis=0)+1e-8
        Yn_tr=(Y_nutr[tr]-nm)/ns; msk_tr=~np.isnan(Y_nutr[tr])
        xt=torch.tensor(Xtr,dtype=torch.float32); xv=torch.tensor(Xval,dtype=torch.float32)
        ds=TensorDataset(xt,torch.tensor(y[tr],dtype=torch.long),
                         torch.tensor(np.nan_to_num(Yn_tr,nan=0.0),dtype=torch.float32),
                         torch.tensor(msk_tr,dtype=torch.float32))
        loader=DataLoader(ds,batch_size=BATCH,shuffle=True)
        model=MLP(X.shape[1],len(le.classes_))
        opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
        ce=nn.CrossEntropyLoss(weight=weight); mse_fn=nn.MSELoss(reduction='none')
        for _ in range(EPOCHS):
            model.train()
            for xb,yb,ynb,mb in loader:
                opt.zero_grad(); oc,oreg=model(xb)
                (ce(oc,yb)+0.5*(mse_fn(oreg,ynb)*mb).sum()/(mb.sum()+1e-8)).backward(); opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            logits,_=model(xv); prob=torch.softmax(logits,dim=1).numpy()
        pred=logits.argmax(1).numpy()
        a,f,se,sp,au=full_metrics(y[val],pred,prob)
        accs.append(a);f1s.append(f);ses.append(se);sps.append(sp);aucs.append(au)
    collect('MLP',accs,f1s,ses,sps,aucs)

    # FoodDarkNet CA
    print("  FoodDarkNet CA...")
    accs,f1s,ses,sps,aucs=[],[],[],[],[]
    for tr,val in kf.split(Xk,y):
        sk=StandardScaler(); Xktr=sk.fit_transform(Xk[tr]); Xkval=sk.transform(Xk[val])
        sd=StandardScaler(); Xdtr=sd.fit_transform(Xd[tr]); Xdval=sd.transform(Xd[val])
        nm=np.nanmean(Y_nutr[tr],axis=0); ns=np.nanstd(Y_nutr[tr],axis=0)+1e-8
        Yn_tr=(Y_nutr[tr]-nm)/ns; msk_tr=~np.isnan(Y_nutr[tr])
        xkt=torch.tensor(Xktr,dtype=torch.float32); xkv=torch.tensor(Xkval,dtype=torch.float32)
        xdt=torch.tensor(Xdtr,dtype=torch.float32); xdv=torch.tensor(Xdval,dtype=torch.float32)
        ds=TensorDataset(xkt,xdt,torch.tensor(y[tr],dtype=torch.long),
                         torch.tensor(np.nan_to_num(Yn_tr,nan=0.0),dtype=torch.float32),
                         torch.tensor(msk_tr,dtype=torch.float32))
        loader=DataLoader(ds,batch_size=BATCH,shuffle=True)
        model=FDN_CA(TOP_KNOWN,TOP_DARK,len(le.classes_))
        opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
        ce=nn.CrossEntropyLoss(weight=weight); mse_fn=nn.MSELoss(reduction='none')
        for _ in range(EPOCHS):
            model.train()
            for xkb,xdb,yb,ynb,mb in loader:
                opt.zero_grad(); oc,oreg=model(xkb,xdb)
                (ce(oc,yb)+0.5*(mse_fn(oreg,ynb)*mb).sum()/(mb.sum()+1e-8)).backward(); opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            logits,_=model(xkv,xdv); prob=torch.softmax(logits,dim=1).numpy()
        pred=logits.argmax(1).numpy()
        a,f,se,sp,au=full_metrics(y[val],pred,prob)
        accs.append(a);f1s.append(f);ses.append(se);sps.append(sp);aucs.append(au)
    collect('FoodDarkNet_CA',accs,f1s,ses,sps,aucs)
    return results

all_results=[]
g2_labels=[g2_raw[i] for i in valid_g2]
all_results.extend(run_experiment('Group2',valid_g2,g2_labels))
g3_labels=[g3_raw[i] for i in valid_g3]
all_results.extend(run_experiment('Group3',valid_g3,g3_labels))

out_path=f"{OUT}/midgrain_classification_results.tsv"
fields=['group','model','f1_macro','f1_std','accuracy','acc_std',
        'SE','SE_std','SP','SP_std','AUC','AUC_std','n_classes','n_samples']
with open(out_path,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields,delimiter='\t')
    w.writeheader()
    for r in all_results:
        w.writerow({k:f"{v:.4f}" if isinstance(v,float) else v for k,v in r.items()})
print(f"\nSaved: {out_path}")
