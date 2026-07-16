"""
LOSO validation + AUC / SE / SP metrics.
"""
import numpy as np
import pandas as pd
import csv
import os
from collections import Counter
from scipy import sparse
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (f1_score, accuracy_score, recall_score,
                              roc_auc_score, confusion_matrix)
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

DATA    = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT     = "/DATA/lxk/lxkzero/claude/food/results"
DATAOUT = "/DATA/lxk/lxkzero/claude/food/new/data/loso"
os.makedirs(OUT, exist_ok=True)

TOP_N=5000; MIN_CLASS=5; MIN_STUDY_SIZE=50
NON_FOOD_LIBS={'TOP 8 Psoriasis feature - Unknown FeatureID=4262',
               'TOP19 Psoriasis feature - Unknown FeatureID=3668'}

def full_metrics(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average='macro', zero_division=0)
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
    return acc, f1m, se, sp, auc

print("Loading data...")
mat_full=sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()
labels=[]
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f,delimiter='\t'): labels.append(row)
meta={}
with open(f"{DATA}/gfop_foodomics_multiproject_metadata.txt") as f:
    for row in csv.DictReader(f,delimiter='\t'): meta[row['filename']]=row
freq_mask=np.load(f"{DATA}/feature_freq_mask.npy")
all_features=[]
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f,delimiter='\t'): all_features.append(row)
features=[all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known=np.array([f['library_id'] not in ('N/A','','nan') and f['library_id'] not in NON_FOOD_LIBS
                   for f in features],dtype=bool)

freq=np.asarray(mat_full.sum(axis=0)).ravel()
top5000_idx=np.argsort(freq)[::-1][:TOP_N]
known_cols=np.where(is_known)[0]; dark_cols=np.where(~is_known)[0]
def top_cols(cols,n): return cols[np.argsort(freq[cols])[::-1][:n]]
known500_idx=top_cols(known_cols,500); dark500_idx=top_cols(dark_cols,500)

all_fn   =[r.get('filename','') for r in labels]
all_g1   =[r['sample_type_group1'].strip() for r in labels]
all_fe   =[r['fermented'].strip() for r in labels]
all_study=[meta.get(fn,{}).get('title','').strip() for fn in all_fn]
bad={'','not entered','not collected','not provided'}

valid_mask=[all_g1[i] not in bad and all_fe[i] not in bad for i in range(len(labels))]
valid_idx=[i for i,v in enumerate(valid_mask) if v]
print(f"  Valid: {len(valid_idx)}")

study_counts=Counter(all_study[i] for i in valid_idx)
print("\n  Study distribution:")
for s,n in sorted(study_counts.items(),key=lambda x:-x[1]):
    print(f"    {n:4d}  {s!r}  {'← leave-out' if n>=MIN_STUDY_SIZE else '(skip)'}")

print("\nExtracting matrices...")
X_all =mat_full[:,top5000_idx].toarray().astype(np.float32)
Xk_all=mat_full[:,known500_idx].toarray().astype(np.float32)
Xd_all=mat_full[:,dark500_idx].toarray().astype(np.float32)

def col_names(idx_arr):
    names=[]
    for i in idx_arr:
        f=features[i]; mz=float(f.get('parent_mass',f.get('mz',0)))
        lid=f.get('library_id','N/A')[:40]; t='known' if is_known[i] else 'dark'
        names.append(f"{t}_mz{mz:.4f}_{lid}")
    return names
col5000=col_names(top5000_idx)

def save_xl(df,path):
    os.makedirs(os.path.dirname(path),exist_ok=True); df.to_excel(path)
    print(f"    Saved: {path}  {df.shape}")

results=[]
for test_study in [s for s,n in study_counts.items() if n>=MIN_STUDY_SIZE]:
    print(f"\n{'='*60}\nLeave out: {test_study!r}")
    tr_idx=[i for i in valid_idx if all_study[i]!=test_study]
    te_idx=[i for i in valid_idx if all_study[i]==test_study]
    tr_counts=Counter(all_g1[i] for i in tr_idx)
    te_counts=Counter(all_g1[i] for i in te_idx)
    shared=({k for k,v in tr_counts.items() if v>=20} &
            {k for k,v in te_counts.items() if v>=MIN_CLASS})
    tr_idx=[i for i in tr_idx if all_g1[i] in shared]
    te_idx=[i for i in te_idx if all_g1[i] in shared]
    print(f"  Train: {len(tr_idx)}, Test: {len(te_idx)}, Classes: {sorted(shared)}")
    if len(te_idx)<10: print("  SKIP"); continue

    le=LabelEncoder(); le.fit(sorted(shared))
    y_tr=le.transform([all_g1[i] for i in tr_idx])
    y_te=le.transform([all_g1[i] for i in te_idx])

    def run_xgb(Xtr,Xte):
        cw=compute_class_weight('balanced',classes=le.classes_,y=[all_g1[i] for i in tr_idx])
        sw=np.array([cw[y] for y in y_tr])
        clf=xgb.XGBClassifier(n_estimators=300,max_depth=6,learning_rate=0.1,
                               subsample=0.8,colsample_bytree=0.8,
                               use_label_encoder=False,eval_metric='mlogloss',
                               random_state=42,n_jobs=-1)
        clf.fit(Xtr,y_tr,sample_weight=sw)
        pred=clf.predict(Xte); prob=clf.predict_proba(Xte)
        return full_metrics(y_te,pred,prob)

    a5,f5,se5,sp5,au5=run_xgb(X_all[tr_idx],X_all[te_idx])
    ak,fk,sek,spk,auk=run_xgb(Xk_all[tr_idx],Xk_all[te_idx])
    ad,fd,sed,spd,aud=run_xgb(Xd_all[tr_idx],Xd_all[te_idx])
    print(f"  top5000 : F1={f5:.4f} SE={se5:.4f} SP={sp5:.4f} AUC={au5:.4f}")
    print(f"  known500: F1={fk:.4f} SE={sek:.4f} SP={spk:.4f} AUC={auk:.4f}")
    print(f"  dark500 : F1={fd:.4f} SE={sed:.4f} SP={spd:.4f} AUC={aud:.4f}")

    results.append({
        'test_study':test_study,'n_train':len(tr_idx),'n_test':len(te_idx),
        'n_classes':len(shared),'classes':'/'.join(sorted(shared)),
        'f1_top5000':round(f5,4),'acc_top5000':round(a5,4),
        'SE_top5000':round(se5,4),'SP_top5000':round(sp5,4),'AUC_top5000':round(au5,4),
        'f1_known500':round(fk,4),'acc_known500':round(ak,4),
        'SE_known500':round(sek,4),'SP_known500':round(spk,4),'AUC_known500':round(auk,4),
        'f1_dark500':round(fd,4),'acc_dark500':round(ad,4),
        'SE_dark500':round(sed,4),'SP_dark500':round(spd,4),'AUC_dark500':round(aud,4),
        'dark_vs_known_pp':round((fd-fk)*100,2),
    })

    slug=test_study.replace(' ','_').replace('/','_')[:40]
    tr_fns=[all_fn[i] for i in tr_idx]; te_fns=[all_fn[i] for i in te_idx]
    save_xl(pd.DataFrame(X_all[tr_idx],index=tr_fns,columns=col5000),f"{DATAOUT}/{slug}/X_train.xlsx")
    save_xl(pd.DataFrame(X_all[te_idx],index=te_fns,columns=col5000),f"{DATAOUT}/{slug}/X_test.xlsx")
    save_xl(pd.DataFrame({'filename':tr_fns,'group1':[all_g1[i] for i in tr_idx],'study':[all_study[i] for i in tr_idx]}).set_index('filename'),f"{DATAOUT}/{slug}/y_train.xlsx")
    save_xl(pd.DataFrame({'filename':te_fns,'group1':[all_g1[i] for i in te_idx],'study':[all_study[i] for i in te_idx]}).set_index('filename'),f"{DATAOUT}/{slug}/y_test.xlsx")

df_res=pd.DataFrame(results)
out_tsv=f"{OUT}/loso_results.tsv"
df_res.to_csv(out_tsv,sep='\t',index=False)
print(f"\nSaved: {out_tsv}")
print(df_res.to_string(index=False))
