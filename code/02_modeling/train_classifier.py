"""
Food category classification baseline — with AUC / SE / SP.
Models: Random Forest (5-fold CV)
Metrics: accuracy, f1_macro, f1_weighted, SE, SP, AUC
"""
import numpy as np
import csv
import os
from scipy import sparse
from collections import Counter
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (f1_score, accuracy_score, recall_score,
                              roc_auc_score, confusion_matrix)
from sklearn.preprocessing import LabelEncoder
import warnings
warnings.filterwarnings('ignore')

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

def full_metrics(y_true, y_pred, y_prob=None):
    acc = accuracy_score(y_true, y_pred)
    f1m = f1_score(y_true, y_pred, average='macro',    zero_division=0)
    f1w = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    se  = recall_score(y_true, y_pred, average='macro', zero_division=0)
    cm  = confusion_matrix(y_true, y_pred)
    sp_list = []
    for i in range(len(cm)):
        tn = cm.sum() - cm[i,:].sum() - cm[:,i].sum() + cm[i,i]
        fp = cm[:,i].sum() - cm[i,i]
        sp_list.append(tn / (tn + fp + 1e-9))
    sp = float(np.mean(sp_list))
    auc = np.nan
    if y_prob is not None:
        try:
            nc = y_prob.shape[1]
            auc = roc_auc_score(y_true, y_prob[:,1] if nc==2 else y_prob,
                                multi_class='ovr' if nc>2 else 'raise',
                                average='macro')
        except Exception:
            pass
    return acc, f1m, f1w, se, sp, auc

print("Loading data...")
mat = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz")
print(f"  Matrix: {mat.shape}")

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        labels.append(row)

assert len(labels) == mat.shape[0]

def run_task(task_name, label_col, min_samples=30, n_estimators=200):
    print(f"\n{'='*60}\nTask: {task_name}")
    raw_labels = [r[label_col].strip() for r in labels]
    counts = Counter(raw_labels)
    valid_classes = {k for k,v in counts.items()
                     if v>=min_samples and k not in ('','not entered','not collected','not provided')}
    keep_idx = [i for i,l in enumerate(raw_labels) if l in valid_classes]
    y_raw = [raw_labels[i] for i in keep_idx]
    X = mat[keep_idx, :]
    if len(valid_classes) < 2:
        print("  Skipping: fewer than 2 classes"); return None

    le = LabelEncoder()
    y  = le.fit_transform(y_raw)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rf = RandomForestClassifier(n_estimators=n_estimators, max_features='sqrt',
                                n_jobs=-1, random_state=42, class_weight='balanced')

    accs,f1ms,f1ws,ses,sps,aucs = [],[],[],[],[],[]
    for tr,val in cv.split(X,y):
        rf.fit(X[tr],y[tr])
        pred  = rf.predict(X[val])
        prob  = rf.predict_proba(X[val])
        a,f,fw,se,sp,au = full_metrics(y[val],pred,prob)
        accs.append(a); f1ms.append(f); f1ws.append(fw)
        ses.append(se); sps.append(sp); aucs.append(au)

    print(f"  acc={np.mean(accs):.4f}  f1={np.mean(f1ms):.4f}  "
          f"SE={np.mean(ses):.4f}  SP={np.mean(sps):.4f}  "
          f"AUC={np.nanmean(aucs):.4f}")

    # Full fit for confusion matrix
    rf.fit(X, y)
    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt, seaborn as sns
        from sklearn.metrics import confusion_matrix as cm_fn
        cm = cm_fn(y, rf.predict(X))
        fig,ax = plt.subplots(figsize=(max(6,len(valid_classes)),max(5,len(valid_classes)-1)))
        sns.heatmap(cm,annot=True,fmt='d',xticklabels=le.classes_,
                    yticklabels=le.classes_,cmap='Blues',ax=ax)
        ax.set_xlabel('Predicted'); ax.set_ylabel('True')
        ax.set_title(f'{task_name} - Confusion Matrix')
        plt.tight_layout()
        fig.savefig(f"{OUT}/cm_{task_name.lower().replace(' ','_')}.png",dpi=120)
        plt.close()
    except Exception as e:
        print(f"  CM skipped: {e}")

    return {
        'task':task_name,'n_samples':len(keep_idx),'n_classes':len(valid_classes),
        'train_acc':accuracy_score(y,rf.predict(X)),
        'test_acc':np.mean(accs),       'test_acc_std':np.std(accs),
        'f1_macro':np.mean(f1ms),       'f1_macro_std':np.std(f1ms),
        'f1_weighted':np.mean(f1ws),
        'SE':np.mean(ses),              'SE_std':np.std(ses),
        'SP':np.mean(sps),              'SP_std':np.std(sps),
        'AUC':np.nanmean(aucs),         'AUC_std':np.nanstd(aucs),
    }

results = []
for tname, lcol in [("Group1_broad","sample_type_group1"),
                    ("Group2_mid",  "sample_type_group2"),
                    ("Fermented_binary","fermented"),
                    ("Group3_fine", "sample_type_group3")]:
    r = run_task(tname, lcol)
    if r: results.append(r)

fields = ['task','n_samples','n_classes','train_acc',
          'test_acc','test_acc_std','f1_macro','f1_macro_std','f1_weighted',
          'SE','SE_std','SP','SP_std','AUC','AUC_std']
out_path = f"{OUT}/classification_results.tsv"
with open(out_path,'w',newline='') as f:
    w = csv.DictWriter(f, fieldnames=fields, delimiter='\t')
    w.writeheader()
    for r in results:
        w.writerow({k:f"{v:.4f}" if isinstance(v,float) else v for k,v in r.items()})
print(f"\nSaved: {out_path}")
