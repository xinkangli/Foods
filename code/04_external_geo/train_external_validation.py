"""
External validation: geographic split.
Metrics: accuracy, f1_macro, SE, SP, AUC
"""
import numpy as np
import csv
import os
import warnings
warnings.filterwarnings('ignore')
from collections import Counter
from scipy import sparse
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (accuracy_score, f1_score, recall_score,
                              roc_auc_score, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_N=5000; TOP_KNOWN=500; TOP_DARK=4500; MIN_CLASS=10; EPOCHS=80; BATCH=256; LR=1e-3

def full_metrics(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average='macro', zero_division=0)
    se  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    cm  = confusion_matrix(y_true, y_pred)
    sp_list = []
    for i in range(len(cm)):
        tn = cm.sum()-cm[i,:].sum()-cm[:,i].sum()+cm[i,i]
        fp = cm[:,i].sum()-cm[i,i]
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
meta = {}
with open(f"{DATA}/gfop_foodomics_multiproject_metadata.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'): meta[row['filename']] = row
labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'): labels.append(row)
freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'): all_features.append(row)
features = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known = np.array([f['library_id'] not in ('N/A','','nan') for f in features], dtype=bool)

freq = np.asarray(mat_full.sum(axis=0)).ravel()
top_idx       = np.argsort(freq)[::-1][:TOP_N]
known_cols    = np.where(is_known)[0]; dark_cols = np.where(~is_known)[0]
top_known_idx = known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx  = dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]

X_all  = mat_full[:,top_idx].toarray().astype(np.float32)
Xk_all = mat_full[:,top_known_idx].toarray().astype(np.float32)
Xd_all = mat_full[:,top_dark_idx].toarray().astype(np.float32)

bad_g1 = {'','not entered','not collected','not provided'}
all_g1   = [r['sample_type_group1'].strip() for r in labels]
all_fe   = [r['fermented'].strip() for r in labels]
all_fn   = [r.get('filename','') for r in labels]
all_ctry = [meta.get(fn,{}).get('origin_country','').strip() for fn in all_fn]

def build_split(test_countries, min_train=MIN_CLASS, min_test=5):
    test_set = set(test_countries)
    train_cands=[i for i,c in enumerate(all_ctry)
                 if c not in test_set and all_g1[i] not in bad_g1 and all_fe[i] not in bad_g1]
    test_cands =[i for i,c in enumerate(all_ctry)
                 if c in test_set and all_g1[i] not in bad_g1]
    tr_valid={k for k,v in Counter(all_g1[i] for i in train_cands).items() if v>=min_train}
    te_valid={k for k,v in Counter(all_g1[i] for i in test_cands).items()  if v>=min_test}
    shared=tr_valid & te_valid
    return ([i for i in train_cands if all_g1[i] in shared],
            [i for i in test_cands  if all_g1[i] in shared],
            sorted(shared))

results = []

def run_split(split_name, test_countries):
    tr_idx, te_idx, shared = build_split(test_countries)
    print(f"\n{'='*60}\nSplit: {split_name}  train={len(tr_idx)} test={len(te_idx)}")
    if len(te_idx) < 10: print("  SKIP"); return
    le=LabelEncoder(); le.fit(shared)
    y_tr=le.transform([all_g1[i] for i in tr_idx])
    y_te=le.transform([all_g1[i] for i in te_idx])
    cw=compute_class_weight('balanced',classes=le.classes_,y=[all_g1[i] for i in tr_idx])
    wt=torch.tensor(cw,dtype=torch.float32)
    X_tr=X_all[tr_idx]; X_te=X_all[te_idx]
    Xk_tr=Xk_all[tr_idx]; Xk_te=Xk_all[te_idx]
    Xd_tr=Xd_all[tr_idx]; Xd_te=Xd_all[te_idx]

    def record(model_name, pred, prob=None):
        a,f,se,sp,au = full_metrics(y_te, pred, prob)
        print(f"  {model_name:<16} acc={a:.4f} f1={f:.4f} SE={se:.4f} SP={sp:.4f} AUC={au:.4f}")
        results.append({'split':split_name,'model':model_name,
                        'accuracy':a,'f1_macro':f,'SE':se,'SP':sp,'AUC':au,
                        'n_train':len(tr_idx),'n_test':len(te_idx),'classes':str(shared)})

    # RF
    rf=RandomForestClassifier(n_estimators=300,class_weight='balanced',n_jobs=-1,random_state=42)
    rf.fit(X_tr,y_tr)
    record('RF', rf.predict(X_te), rf.predict_proba(X_te))

    # XGBoost
    sw=np.array([cw[y] for y in y_tr])
    xbc=xgb.XGBClassifier(n_estimators=300,max_depth=6,learning_rate=0.05,subsample=0.8,
                           colsample_bytree=0.5,use_label_encoder=False,eval_metric='mlogloss',
                           n_jobs=-1,random_state=42)
    xbc.fit(X_tr,y_tr,sample_weight=sw)
    record('XGBoost', xbc.predict(X_te), xbc.predict_proba(X_te))

    # MLP
    class MLP(nn.Module):
        def __init__(self,in_dim,n_cls):
            super().__init__()
            self.net=nn.Sequential(nn.Linear(in_dim,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(0.3),
                                   nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),
                                   nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU(),nn.Linear(128,n_cls))
        def forward(self,x): return self.net(x)

    sc=StandardScaler(); Xtr_s=sc.fit_transform(X_tr); Xte_s=sc.transform(X_te)
    xt=torch.tensor(Xtr_s,dtype=torch.float32); xv=torch.tensor(Xte_s,dtype=torch.float32)
    loader=DataLoader(TensorDataset(xt,torch.tensor(y_tr,dtype=torch.long)),batch_size=BATCH,shuffle=True)
    model=MLP(TOP_N,len(shared))
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=1e-4)
    sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=EPOCHS)
    ce=nn.CrossEntropyLoss(weight=wt)
    for _ in range(EPOCHS):
        model.train()
        for xb,yb in loader: opt.zero_grad(); ce(model(xb),yb).backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad(): logits=model(xv); prob=torch.softmax(logits,dim=1).numpy()
    record('MLP', logits.argmax(1).numpy(), prob)

    # FoodDarkNet
    class FoodDarkNet(nn.Module):
        def __init__(self,n_kn,n_dk,n_cls):
            super().__init__()
            self.enc_k=nn.Sequential(nn.Linear(n_kn,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
            self.enc_d=nn.Sequential(nn.Linear(n_dk,512),nn.BatchNorm1d(512),nn.ReLU(),nn.Dropout(0.3),nn.Linear(512,256),nn.BatchNorm1d(256),nn.ReLU(),nn.Dropout(0.3),nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
            self.fuse=nn.Sequential(nn.Linear(256,128),nn.BatchNorm1d(128),nn.ReLU())
            self.head=nn.Linear(128,n_cls)
        def forward(self,xk,xd): return self.head(self.fuse(torch.cat([self.enc_k(xk),self.enc_d(xd)],dim=1)))

    sk=StandardScaler(); Xktr=sk.fit_transform(Xk_tr); Xkte=sk.transform(Xk_te)
    sd=StandardScaler(); Xdtr=sd.fit_transform(Xd_tr); Xdte=sd.transform(Xd_te)
    xkt=torch.tensor(Xktr,dtype=torch.float32); xkv=torch.tensor(Xkte,dtype=torch.float32)
    xdt=torch.tensor(Xdtr,dtype=torch.float32); xdv=torch.tensor(Xdte,dtype=torch.float32)
    loader2=DataLoader(TensorDataset(xkt,xdt,torch.tensor(y_tr,dtype=torch.long)),batch_size=BATCH,shuffle=True)
    dn=FoodDarkNet(TOP_KNOWN,TOP_DARK,len(shared))
    opt2=torch.optim.Adam(dn.parameters(),lr=LR,weight_decay=1e-4)
    sch2=torch.optim.lr_scheduler.CosineAnnealingLR(opt2,T_max=EPOCHS)
    for _ in range(EPOCHS):
        dn.train()
        for xkb,xdb,yb in loader2: opt2.zero_grad(); ce(dn(xkb,xdb),yb).backward(); opt2.step()
        sch2.step()
    dn.eval()
    with torch.no_grad(): logits=dn(xkv,xdv); prob=torch.softmax(logits,dim=1).numpy()
    record('FoodDarkNet', logits.argmax(1).numpy(), prob)

run_split("Italy_holdout",  ["Italy"])
run_split("China_holdout",  ["China"])
run_split("NonUSA_holdout", ["Italy","Mexico","China","Venezuela","Germany",
                              "Canada","France","Korea","Spain","southeast asia",
                              "India","Turkey","Malawi","Thailand","Chile","England"])

out_path=f"{OUT}/external_validation_results.tsv"
fields=['split','model','accuracy','f1_macro','SE','SP','AUC','n_train','n_test','classes']
with open(out_path,'w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=fields,delimiter='\t')
    w.writeheader()
    for r in results:
        w.writerow({k:f"{v:.4f}" if isinstance(v,float) else v for k,v in r.items()})
print(f"\nSaved: {out_path}")
