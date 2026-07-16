"""
Statistical tests + full metrics (AUC/SE/SP) across 5 CV folds.
"""
import numpy as np
import csv
import os
import warnings
warnings.filterwarnings('ignore')
from scipy import sparse, stats
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                              roc_auc_score, confusion_matrix, r2_score)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb
from collections import Counter

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_N=5000; TOP_KNOWN=500; TOP_DARK=4500; MIN_CLASS=20; EPOCHS=60; BATCH=256; LR=1e-3
NON_FOOD_LIBS={'TOP 8 Psoriasis feature - Unknown FeatureID=4262',
               'TOP19 Psoriasis feature - Unknown FeatureID=3668'}

def full_metrics(y_true, y_pred, y_prob=None):
    f1  = f1_score(y_true, y_pred, average='macro', zero_division=0)
    se  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    cm  = confusion_matrix(y_true, y_pred)
    sp_list=[]
    for i in range(len(cm)):
        tn=cm.sum()-cm[i,:].sum()-cm[:,i].sum()+cm[i,i]
        fp=cm[:,i].sum()-cm[i,i]
        sp_list.append(tn/(tn+fp+1e-9))
    sp=float(np.mean(sp_list))
    auc=np.nan
    if y_prob is not None:
        try:
            nc=y_prob.shape[1]
            auc=roc_auc_score(y_true, y_prob[:,1] if nc==2 else y_prob,
                              multi_class='ovr' if nc>2 else 'raise', average='macro')
        except Exception: pass
    return f1, se, sp, auc

print("Loading data...")
mat_full=sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()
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
dark_500_idx=dark_cols[np.argsort(freq[dark_cols])[::-1][:500]]

g1_raw=[r['sample_type_group1'].strip() for r in labels]
fe_raw=[r['fermented'].strip() for r in labels]
bad={'','not entered','not collected','not provided'}
g1_keep={k for k,v in Counter(v for v in g1_raw if v not in bad).items() if v>=MIN_CLASS}
valid=[i for i,row in enumerate(labels)
       if g1_raw[i] in g1_keep and fe_raw[i] not in bad
       and (fn:=row.get('filename','')) in nutr
       and not all(np.isnan(nutr[fn].get(t,np.nan)) for t in TARGETS)]
print(f"  Valid: {len(valid)}")

X=mat_full[:,top_idx].toarray().astype(np.float32)[valid]
Xk=mat_full[:,top_known_idx].toarray().astype(np.float32)[valid]
Xd=mat_full[:,top_dark_idx].toarray().astype(np.float32)[valid]
Xd5=mat_full[:,dark_500_idx].toarray().astype(np.float32)[valid]
Xk5=mat_full[:,top_known_idx[:500]].toarray().astype(np.float32)[valid]

g1_vals=[g1_raw[i] for i in valid]
le_g1=LabelEncoder(); y_g1=le_g1.fit_transform(g1_vals)
cw_g1=compute_class_weight('balanced',classes=le_g1.classes_,y=g1_vals)
weight_g1=torch.tensor(cw_g1,dtype=torch.float32)
fnames=[labels[i].get('filename','') for i in valid]
Y_nutr=np.full((len(valid),len(TARGETS)),np.nan,dtype=np.float32)
for j,fn in enumerate(fnames):
    if fn in nutr:
        for k,t in enumerate(TARGETS): Y_nutr[j,k]=nutr[fn].get(t,np.nan)

kf=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)

# fold_scores stores f1 per fold; fold_full stores (f1,se,sp,auc) per fold
fold_scores={}
fold_full={}  # {name: [(f1,se,sp,auc), ...]}

# RF
print("\nRF..."); rf_f1s=[]; rf_full=[]
for tr,val in kf.split(X,y_g1):
    clf=RandomForestClassifier(n_estimators=200,class_weight='balanced',n_jobs=-1,random_state=42)
    clf.fit(X[tr],y_g1[tr])
    pred=clf.predict(X[val]); prob=clf.predict_proba(X[val])
    m=full_metrics(y_g1[val],pred,prob); rf_f1s.append(m[0]); rf_full.append(m)
fold_scores['RF']=rf_f1s; fold_full['RF']=rf_full
print(f"  F1={np.mean(rf_f1s):.4f} SE={np.mean([m[1] for m in rf_full]):.4f} SP={np.mean([m[2] for m in rf_full]):.4f} AUC={np.nanmean([m[3] for m in rf_full]):.4f}")

# XGBoost
print("XGBoost..."); xgb_f1s=[]; xgb_full=[]
for tr,val in kf.split(X,y_g1):
    sw=np.array([cw_g1[y] for y in y_g1[tr]])
    clf=xgb.XGBClassifier(n_estimators=200,max_depth=6,learning_rate=0.1,subsample=0.8,
                           colsample_bytree=0.5,use_label_encoder=False,eval_metric='mlogloss',
                           n_jobs=-1,random_state=42)
    clf.fit(X[tr],y_g1[tr],sample_weight=sw)
    pred=clf.predict(X[val]); prob=clf.predict_proba(X[val])
    m=full_metrics(y_g1[val],pred,prob); xgb_f1s.append(m[0]); xgb_full.append(m)
fold_scores['XGBoost']=xgb_f1s; fold_full['XGBoost']=xgb_full
print(f"  F1={np.mean(xgb_f1s):.4f} SE={np.mean([m[1] for m in xgb_full]):.4f} SP={np.mean([m[2] for m in xgb_full]):.4f} AUC={np.nanmean([m[3] for m in xgb_full]):.4f}")

class MLP(nn.Module):
    def __init__(self,in_dim,n_cls,n_reg=4):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(in_dim,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(0.3),
                               nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),
                               nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
        self.hcls=nn.Linear(128,n_cls); self.hreg=nn.Linear(128,n_reg)
    def forward(self,x): h=self.enc(x); return self.hcls(h),self.hreg(h)

def run_mlp(name,Xmat):
    print(f"MLP {name}..."); f1s=[]; full=[]
    for tr,val in kf.split(Xmat,y_g1):
        nm=np.nanmean(Y_nutr[tr],axis=0); ns=np.nanstd(Y_nutr[tr],axis=0)+1e-8
        Yn_tr=(Y_nutr[tr]-nm)/ns; mask_tr=~np.isnan(Y_nutr[tr])
        sc=StandardScaler(); Xtr=sc.fit_transform(Xmat[tr]); Xval=sc.transform(Xmat[val])
        xt=torch.tensor(Xtr,dtype=torch.float32); xv=torch.tensor(Xval,dtype=torch.float32)
        ds=TensorDataset(xt,torch.tensor(y_g1[tr],dtype=torch.long),
                         torch.tensor(np.nan_to_num(Yn_tr,nan=0.0),dtype=torch.float32),
                         torch.tensor(mask_tr,dtype=torch.float32))
        loader=DataLoader(ds,batch_size=BATCH,shuffle=True)
        model=MLP(Xmat.shape[1],len(le_g1.classes_))
        opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
        sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
        ce=nn.CrossEntropyLoss(weight=weight_g1); mse_fn=nn.MSELoss(reduction='none')
        for _ in range(EPOCHS):
            model.train()
            for xb,yb,ynb,mb in loader:
                opt.zero_grad(); oc,oreg=model(xb)
                (ce(oc,yb)+0.5*(mse_fn(oreg,ynb)*mb).sum()/(mb.sum()+1e-8)).backward(); opt.step()
            sch.step()
        model.eval()
        with torch.no_grad():
            logits,_=model(xv); prob=torch.softmax(logits,dim=1).numpy()
        m=full_metrics(y_g1[val],logits.argmax(1).numpy(),prob)
        f1s.append(m[0]); full.append(m)
    fold_scores[name]=f1s; fold_full[name]=full
    print(f"  F1={np.mean(f1s):.4f} SE={np.mean([m[1] for m in full]):.4f} SP={np.mean([m[2] for m in full]):.4f} AUC={np.nanmean([m[3] for m in full]):.4f}")

run_mlp('MLP_all5000', X)
run_mlp('MLP_known500', Xk5)
run_mlp('MLP_dark500',  Xd5)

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
        self.hcls=nn.Linear(128,nc); self.hreg=nn.Linear(128,4)
    def forward(self,xk,xd):
        hk=self.enc_k(xk).unsqueeze(1); hd=self.enc_d(xd).unsqueeze(1)
        q=self.q_kn(hk);k=self.k_dk(hd);v=self.v_dk(hd)
        hk2=self.norm_kn((hk+torch.bmm(torch.softmax(torch.bmm(q,k.transpose(1,2))*self.scale,dim=-1),v)).squeeze(1))
        q=self.q_dk(hd);k=self.k_kn(hk);v=self.v_kn(hk)
        hd2=self.norm_dk((hd+torch.bmm(torch.softmax(torch.bmm(q,k.transpose(1,2))*self.scale,dim=-1),v)).squeeze(1))
        return self.hcls(self.fusion(torch.cat([hk2,hd2],dim=1))),self.fusion(torch.cat([hk2,hd2],dim=1))

print("FoodDarkNet CA..."); fdn_f1s=[]; fdn_full=[]
for tr,val in kf.split(Xk,y_g1):
    sk=StandardScaler(); Xktr=sk.fit_transform(Xk[tr]); Xkval=sk.transform(Xk[val])
    sd=StandardScaler(); Xdtr=sd.fit_transform(Xd[tr]); Xdval=sd.transform(Xd[val])
    nm=np.nanmean(Y_nutr[tr],axis=0); ns=np.nanstd(Y_nutr[tr],axis=0)+1e-8
    Yn_tr=(Y_nutr[tr]-nm)/ns; mask_tr=~np.isnan(Y_nutr[tr])
    xkt=torch.tensor(Xktr,dtype=torch.float32); xkv=torch.tensor(Xkval,dtype=torch.float32)
    xdt=torch.tensor(Xdtr,dtype=torch.float32); xdv=torch.tensor(Xdval,dtype=torch.float32)
    ds=TensorDataset(xkt,xdt,torch.tensor(y_g1[tr],dtype=torch.long),
                     torch.tensor(np.nan_to_num(Yn_tr,nan=0.0),dtype=torch.float32),
                     torch.tensor(mask_tr,dtype=torch.float32))
    loader=DataLoader(ds,batch_size=BATCH,shuffle=True)
    model=FDN_CA(TOP_KNOWN,TOP_DARK,len(le_g1.classes_))
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    ce=nn.CrossEntropyLoss(weight=weight_g1); mse_fn=nn.MSELoss(reduction='none')
    for _ in range(EPOCHS):
        model.train()
        for xkb,xdb,yb,ynb,mb in loader:
            opt.zero_grad(); oc,h=model(xkb,xdb)
            (ce(oc,yb)).backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        logits,_=model(xkv,xdv); prob=torch.softmax(logits,dim=1).numpy()
    m=full_metrics(y_g1[val],logits.argmax(1).numpy(),prob)
    fdn_f1s.append(m[0]); fdn_full.append(m)
fold_scores['FoodDarkNet_CA']=fdn_f1s; fold_full['FoodDarkNet_CA']=fdn_full
print(f"  F1={np.mean(fdn_f1s):.4f} SE={np.mean([m[1] for m in fdn_full]):.4f} SP={np.mean([m[2] for m in fdn_full]):.4f} AUC={np.nanmean([m[3] for m in fdn_full]):.4f}")

# Statistical tests
test_pairs=[
    ('XGBoost','RF','XGBoost vs RF'),
    ('MLP_all5000','RF','MLP vs RF'),
    ('FoodDarkNet_CA','RF','FoodDarkNet_CA vs RF'),
    ('FoodDarkNet_CA','MLP_all5000','FoodDarkNet_CA vs MLP'),
    ('XGBoost','MLP_all5000','XGBoost vs MLP'),
    ('MLP_dark500','MLP_known500','dark-500 MLP vs known-500 MLP (equal feat)'),
]
results=[]
for a_name,b_name,label in test_pairs:
    a=np.array(fold_scores[a_name]); b=np.array(fold_scores[b_name])
    diff=np.mean(a)-np.mean(b)
    t,p_t=stats.ttest_rel(a,b)
    try: _,p_w=stats.wilcoxon(a,b)
    except: p_w=1.0
    sig='***' if min(p_t,p_w)<0.001 else ('**' if min(p_t,p_w)<0.01 else ('*' if min(p_t,p_w)<0.05 else 'ns'))
    fa=fold_full[a_name]; fb=fold_full[b_name]
    results.append({
        'comparison':label,'model_a':a_name,'model_b':b_name,
        'mean_a':np.mean(a),'mean_b':np.mean(b),'diff':diff,
        't_stat':t,'p_paired_t':p_t,'p_wilcoxon':p_w,'significance':sig,
        'SE_a':np.mean([m[1] for m in fa]),'SE_b':np.mean([m[1] for m in fb]),
        'SP_a':np.mean([m[2] for m in fa]),'SP_b':np.mean([m[2] for m in fb]),
        'AUC_a':np.nanmean([m[3] for m in fa]),'AUC_b':np.nanmean([m[3] for m in fb]),
        'folds_a':str(list(np.round(a,4))),'folds_b':str(list(np.round(b,4))),
    })

out_path=f"{OUT}/statistical_tests.tsv"
with open(out_path,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(results[0].keys()),delimiter='\t')
    w.writeheader()
    for r in results:
        w.writerow({k:f"{v:.4f}" if isinstance(v,float) else v for k,v in r.items()})
print(f"\nSaved: {out_path}")

# Per-model summary
print("\n=== Per-model summary ===")
for name in fold_scores:
    f1s=fold_scores[name]; fm=fold_full[name]
    print(f"  {name:<25} F1={np.mean(f1s):.4f}±{np.std(f1s):.4f} "
          f"SE={np.mean([m[1] for m in fm]):.4f} SP={np.mean([m[2] for m in fm]):.4f} "
          f"AUC={np.nanmean([m[3] for m in fm]):.4f}")
