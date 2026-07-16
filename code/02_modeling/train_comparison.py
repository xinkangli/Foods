"""
9 comparison models for FoodDarkNet project.
All use 5-fold StratifiedKFold CV on Group1 + Fermented classification
and 5-fold KFold CV on 4-nutrient regression.
Saves results/comparison_results.tsv
"""

import numpy as np
import csv
import os
import warnings
warnings.filterwarnings('ignore')

from collections import Counter
from scipy import sparse
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, Ridge
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

DATA    = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT     = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_N    = 5000
TARGETS  = ['energy_kcal','protein_g','fat_g','carb_g']
MIN_CLASS = 20
EPOCHS    = 60
BATCH     = 256
LR        = 1e-3

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()
pca50    = np.load(f"{DATA}/pca_embedding_50.npy").astype(np.float32)  # (3533,50)

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'): labels.append(row)

nutr = {}
with open(f"{DATA}/sample_nutrition_labels_extended.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        fn = row['filename']
        vals = {}
        for t in TARGETS:
            try: v = float(row[t]); vals[t] = v if not np.isnan(v) else np.nan
            except: vals[t] = np.nan
        nutr[fn] = vals

freq    = np.asarray(mat_full.sum(axis=0)).ravel()
top_idx = np.argsort(freq)[::-1][:TOP_N]
X_full  = mat_full[:, top_idx].toarray().astype(np.float32)

g1_raw  = [r['sample_type_group1'].strip() for r in labels]
fe_raw  = [r['fermented'].strip() for r in labels]
bad     = {'','not entered','not collected','not provided'}
g1_keep = {k for k,v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}

valid = [i for i, row in enumerate(labels)
         if g1_raw[i] in g1_keep and fe_raw[i] not in bad
         and (fn := row.get('filename','')) in nutr
         and not all(np.isnan(nutr[fn].get(t, np.nan)) for t in TARGETS)]

print(f"  Valid samples: {len(valid)}")

X        = X_full[valid]
X_pca    = pca50[valid]
g1_vals  = [g1_raw[i] for i in valid]
fe_vals  = [fe_raw[i] for i in valid]
fnames   = [labels[i].get('filename','') for i in valid]
le_g1    = LabelEncoder(); y_g1 = le_g1.fit_transform(g1_vals)
le_fe    = LabelEncoder(); y_fe = le_fe.fit_transform(fe_vals)
cw_g1    = compute_class_weight('balanced', classes=le_g1.classes_, y=g1_vals)
cw_fe    = compute_class_weight('balanced', classes=le_fe.classes_, y=fe_vals)
weight_g1 = torch.tensor(cw_g1, dtype=torch.float32)
weight_fe = torch.tensor(cw_fe, dtype=torch.float32)

Y_nutr = np.full((len(valid), len(TARGETS)), np.nan, dtype=np.float32)
for j, fn in enumerate(fnames):
    if fn in nutr:
        for k, t in enumerate(TARGETS): Y_nutr[j,k] = nutr[fn].get(t, np.nan)

# ── Helpers ────────────────────────────────────────────────────────────────────
def cls_metrics(y_true, y_pred):
    return accuracy_score(y_true, y_pred), f1_score(y_true, y_pred, average='macro', zero_division=0)

def reg_metrics(y_true, y_pred):
    r2s, rmses = [], []
    for k in range(len(TARGETS)):
        mask = ~np.isnan(y_true[:,k])
        if mask.sum() > 10:
            r2s.append(r2_score(y_true[mask,k], y_pred[mask,k]))
            rmses.append(np.sqrt(mean_squared_error(y_true[mask,k], y_pred[mask,k])))
        else: r2s.append(np.nan); rmses.append(np.nan)
    return r2s, rmses

results = []   # list of dicts

def save_result(model_name, task, metric, vals):
    v = [x for x in vals if not (isinstance(x, float) and np.isnan(x))]
    results.append({'model': model_name, 'task': task, 'metric': metric,
                    'mean': np.mean(v), 'std': np.std(v), 'n': len(valid)})

kf_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kf_reg   = KFold(n_splits=5, shuffle=True, random_state=42)

# ─────────────────────────────────────────────────────────────────────────────
# M1: XGBoost Classifier
# ─────────────────────────────────────────────────────────────────────────────
print("\nM1: XGBoost Classifier...")
g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
for tr, val in kf_strat.split(X, y_g1):
    clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.5,
                              use_label_encoder=False, eval_metric='mlogloss',
                              n_jobs=-1, random_state=42)
    sw = np.array([cw_g1[y] for y in y_g1[tr]])
    clf.fit(X[tr], y_g1[tr], sample_weight=sw)
    a, f = cls_metrics(y_g1[val], clf.predict(X[val]))
    g1_accs.append(a); g1_f1s.append(f)
for tr, val in kf_strat.split(X, y_fe):
    clf = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.5,
                              use_label_encoder=False, eval_metric='mlogloss',
                              n_jobs=-1, random_state=42)
    sw = np.array([cw_fe[y] for y in y_fe[tr]])
    clf.fit(X[tr], y_fe[tr], sample_weight=sw)
    a, f = cls_metrics(y_fe[val], clf.predict(X[val]))
    fe_accs.append(a); fe_f1s.append(f)
save_result('M1_XGBoost_Clf','Group1','accuracy', g1_accs)
save_result('M1_XGBoost_Clf','Group1','f1_macro', g1_f1s)
save_result('M1_XGBoost_Clf','Fermented','accuracy', fe_accs)
save_result('M1_XGBoost_Clf','Fermented','f1_macro', fe_f1s)
print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}  Fe acc={np.mean(fe_accs):.4f}")

# XGBoost regression (independent per target)
xgb_r2s = [[] for _ in TARGETS]
for k, t in enumerate(TARGETS):
    mask_samp = ~np.isnan(Y_nutr[:,k])
    Xk = X[mask_samp]; yk = Y_nutr[mask_samp, k]
    for tr, val in kf_reg.split(Xk):
        reg = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.5,
                                n_jobs=-1, random_state=42)
        reg.fit(Xk[tr], yk[tr])
        xgb_r2s[k].append(r2_score(yk[val], reg.predict(Xk[val])))
    save_result('M1_XGBoost_Clf', t, 'r2', xgb_r2s[k])
    print(f"  {t} R²={np.mean(xgb_r2s[k]):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# M2: Extra Trees
# ─────────────────────────────────────────────────────────────────────────────
print("\nM2: Extra Trees Classifier...")
g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
for tr, val in kf_strat.split(X, y_g1):
    clf = ExtraTreesClassifier(n_estimators=200, max_features='sqrt',
                                class_weight='balanced', n_jobs=-1, random_state=42)
    clf.fit(X[tr], y_g1[tr])
    a, f = cls_metrics(y_g1[val], clf.predict(X[val]))
    g1_accs.append(a); g1_f1s.append(f)
for tr, val in kf_strat.split(X, y_fe):
    clf = ExtraTreesClassifier(n_estimators=200, max_features='sqrt',
                                class_weight='balanced', n_jobs=-1, random_state=42)
    clf.fit(X[tr], y_fe[tr])
    a, f = cls_metrics(y_fe[val], clf.predict(X[val]))
    fe_accs.append(a); fe_f1s.append(f)
save_result('M2_ExtraTrees','Group1','accuracy', g1_accs)
save_result('M2_ExtraTrees','Group1','f1_macro', g1_f1s)
save_result('M2_ExtraTrees','Fermented','accuracy', fe_accs)
save_result('M2_ExtraTrees','Fermented','f1_macro', fe_f1s)
print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# M3: SVM on PCA50
# ─────────────────────────────────────────────────────────────────────────────
print("\nM3: SVM on PCA50...")
g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
for tr, val in kf_strat.split(X_pca, y_g1):
    sc = StandardScaler(); Xtr = sc.fit_transform(X_pca[tr]); Xval = sc.transform(X_pca[val])
    clf = SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', random_state=42)
    clf.fit(Xtr, y_g1[tr])
    a, f = cls_metrics(y_g1[val], clf.predict(Xval))
    g1_accs.append(a); g1_f1s.append(f)
for tr, val in kf_strat.split(X_pca, y_fe):
    sc = StandardScaler(); Xtr = sc.fit_transform(X_pca[tr]); Xval = sc.transform(X_pca[val])
    clf = SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced', random_state=42)
    clf.fit(Xtr, y_fe[tr])
    a, f = cls_metrics(y_fe[val], clf.predict(Xval))
    fe_accs.append(a); fe_f1s.append(f)
save_result('M3_SVM_PCA50','Group1','accuracy', g1_accs)
save_result('M3_SVM_PCA50','Group1','f1_macro', g1_f1s)
save_result('M3_SVM_PCA50','Fermented','accuracy', fe_accs)
save_result('M3_SVM_PCA50','Fermented','f1_macro', fe_f1s)
print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}")

# SVM regression on PCA50
svm_r2s = [[] for _ in TARGETS]
for k, t in enumerate(TARGETS):
    mask_samp = ~np.isnan(Y_nutr[:,k])
    Xk = X_pca[mask_samp]; yk = Y_nutr[mask_samp, k]
    for tr, val in kf_reg.split(Xk):
        sc = StandardScaler(); Xtr = sc.fit_transform(Xk[tr]); Xval = sc.transform(Xk[val])
        from sklearn.svm import SVR
        reg = SVR(kernel='rbf', C=10, gamma='scale')
        reg.fit(Xtr, yk[tr])
        svm_r2s[k].append(r2_score(yk[val], reg.predict(Xval)))
    save_result('M3_SVM_PCA50', t, 'r2', svm_r2s[k])
    print(f"  {t} R²={np.mean(svm_r2s[k]):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# M4: Logistic Regression (classification) + Ridge (regression)
# ─────────────────────────────────────────────────────────────────────────────
print("\nM4: Logistic Regression + Ridge...")
g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
for tr, val in kf_strat.split(X_pca, y_g1):
    sc = StandardScaler(); Xtr = sc.fit_transform(X_pca[tr]); Xval = sc.transform(X_pca[val])
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42)
    clf.fit(Xtr, y_g1[tr])
    a, f = cls_metrics(y_g1[val], clf.predict(Xval))
    g1_accs.append(a); g1_f1s.append(f)
for tr, val in kf_strat.split(X_pca, y_fe):
    sc = StandardScaler(); Xtr = sc.fit_transform(X_pca[tr]); Xval = sc.transform(X_pca[val])
    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42)
    clf.fit(Xtr, y_fe[tr])
    a, f = cls_metrics(y_fe[val], clf.predict(Xval))
    fe_accs.append(a); fe_f1s.append(f)
save_result('M4_Logistic_Ridge','Group1','accuracy', g1_accs)
save_result('M4_Logistic_Ridge','Group1','f1_macro', g1_f1s)
save_result('M4_Logistic_Ridge','Fermented','accuracy', fe_accs)
save_result('M4_Logistic_Ridge','Fermented','f1_macro', fe_f1s)
print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}")

ridge_r2s = [[] for _ in TARGETS]
for k, t in enumerate(TARGETS):
    mask_samp = ~np.isnan(Y_nutr[:,k])
    Xk = X_pca[mask_samp]; yk = Y_nutr[mask_samp, k]
    for tr, val in kf_reg.split(Xk):
        sc = StandardScaler(); Xtr = sc.fit_transform(Xk[tr]); Xval = sc.transform(Xk[val])
        reg = Ridge(alpha=1.0)
        reg.fit(Xtr, yk[tr])
        ridge_r2s[k].append(r2_score(yk[val], reg.predict(Xval)))
    save_result('M4_Logistic_Ridge', t, 'r2', ridge_r2s[k])
    print(f"  {t} R²={np.mean(ridge_r2s[k]):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# M5: Single-task MLP (ablation: no multi-task)
# ─────────────────────────────────────────────────────────────────────────────
print("\nM5: Single-task MLP (ablation)...")

class SingleMLP(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),   nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),   nn.BatchNorm1d(128), nn.ReLU(),
            nn.Linear(128, out_dim)
        )
    def forward(self, x): return self.net(x)

def train_single_cls(X_tr, y_tr, X_val, y_val, n_cls, cw):
    sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    ds = TensorDataset(xt, yt)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = SingleMLP(TOP_N, n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce  = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); ce(model(xb), yb).backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad(): pred = model(xv).argmax(1).numpy()
    return cls_metrics(y_val, pred)

def train_single_reg(X_tr, y_tr, X_val, y_val):
    sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
    nm = y_tr.mean(); ns = y_tr.std() + 1e-8
    yt = torch.tensor((y_tr-nm)/ns, dtype=torch.float32).unsqueeze(1)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32)
    ds = TensorDataset(xt, yt)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = SingleMLP(TOP_N, 1)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    mse = nn.MSELoss()
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); mse(model(xb), yb).backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad(): pred = model(xv).numpy().ravel() * ns + nm
    return r2_score(y_val, pred)

g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
for tr, val in kf_strat.split(X, y_g1):
    a, f = train_single_cls(X[tr], y_g1[tr], X[val], y_g1[val], len(le_g1.classes_), cw_g1)
    g1_accs.append(a); g1_f1s.append(f)
    print(f"  G1 fold acc={a:.3f} f1={f:.3f}")
for tr, val in kf_strat.split(X, y_fe):
    a, f = train_single_cls(X[tr], y_fe[tr], X[val], y_fe[val], len(le_fe.classes_), cw_fe)
    fe_accs.append(a); fe_f1s.append(f)
save_result('M5_SingleTask_MLP','Group1','accuracy', g1_accs)
save_result('M5_SingleTask_MLP','Group1','f1_macro', g1_f1s)
save_result('M5_SingleTask_MLP','Fermented','accuracy', fe_accs)
save_result('M5_SingleTask_MLP','Fermented','f1_macro', fe_f1s)

for k, t in enumerate(TARGETS):
    mask_samp = ~np.isnan(Y_nutr[:,k])
    Xk = X[mask_samp]; yk = Y_nutr[mask_samp, k]
    r2s = []
    for tr, val in kf_reg.split(Xk):
        r2s.append(train_single_reg(Xk[tr], yk[tr], Xk[val], yk[val]))
    save_result('M5_SingleTask_MLP', t, 'r2', r2s)
    print(f"  {t} R²={np.mean(r2s):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# M6: PCA50 + RF
# ─────────────────────────────────────────────────────────────────────────────
print("\nM6: PCA50 + RF...")
g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
for tr, val in kf_strat.split(X_pca, y_g1):
    clf = RandomForestClassifier(n_estimators=200, max_features='sqrt',
                                  class_weight='balanced', n_jobs=-1, random_state=42)
    clf.fit(X_pca[tr], y_g1[tr])
    a, f = cls_metrics(y_g1[val], clf.predict(X_pca[val]))
    g1_accs.append(a); g1_f1s.append(f)
for tr, val in kf_strat.split(X_pca, y_fe):
    clf = RandomForestClassifier(n_estimators=200, max_features='sqrt',
                                  class_weight='balanced', n_jobs=-1, random_state=42)
    clf.fit(X_pca[tr], y_fe[tr])
    a, f = cls_metrics(y_fe[val], clf.predict(X_pca[val]))
    fe_accs.append(a); fe_f1s.append(f)
save_result('M6_PCA50_RF','Group1','accuracy', g1_accs)
save_result('M6_PCA50_RF','Group1','f1_macro', g1_f1s)
save_result('M6_PCA50_RF','Fermented','accuracy', fe_accs)
save_result('M6_PCA50_RF','Fermented','f1_macro', fe_f1s)
print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}")

from sklearn.ensemble import RandomForestRegressor
pca_r2s = [[] for _ in TARGETS]
for k, t in enumerate(TARGETS):
    mask_samp = ~np.isnan(Y_nutr[:,k])
    Xk = X_pca[mask_samp]; yk = Y_nutr[mask_samp, k]
    for tr, val in kf_reg.split(Xk):
        reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
        reg.fit(Xk[tr], yk[tr])
        pca_r2s[k].append(r2_score(yk[val], reg.predict(Xk[val])))
    save_result('M6_PCA50_RF', t, 'r2', pca_r2s[k])
    print(f"  {t} R²={np.mean(pca_r2s[k]):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# M7: FoodDarkNet + ResBlock encoder
# ─────────────────────────────────────────────────────────────────────────────
print("\nM7: FoodDarkNet + ResBlock...")

class ResBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.BatchNorm1d(dim), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(dim, dim), nn.BatchNorm1d(dim),
        )
        self.act = nn.ReLU()
    def forward(self, x): return self.act(x + self.net(x))

class DarkNetRes(nn.Module):
    def __init__(self, n_known, n_dark, n_g1, n_fe, n_reg):
        super().__init__()
        self.enc_known = nn.Sequential(
            nn.Linear(n_known, 256), nn.BatchNorm1d(256), nn.ReLU(),
            ResBlock(256), nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.enc_dark = nn.Sequential(
            nn.Linear(n_dark, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            ResBlock(512), nn.Linear(512, 256), nn.BatchNorm1d(256), nn.ReLU(),
            ResBlock(256), nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            ResBlock(256), nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head_g1  = nn.Linear(128, n_g1)
        self.head_fe  = nn.Linear(128, n_fe)
        self.head_reg = nn.Linear(128, n_reg)

    def forward(self, xk, xd):
        h = self.fusion(torch.cat([self.enc_known(xk), self.enc_dark(xd)], dim=1))
        return self.head_g1(h), self.head_fe(h), self.head_reg(h)

freq_mask    = np.load(f"{DATA}/feature_freq_mask.npy")
all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'): all_features.append(row)
features  = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known  = np.array([f['library_id'] not in ('N/A','','nan') for f in features], dtype=bool)

TOP_KNOWN, TOP_DARK = 500, 4500
known_cols    = np.where(is_known)[0]
dark_cols     = np.where(~is_known)[0]
top_known_idx = known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx  = dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]
Xk_all = mat_full[:, top_known_idx].toarray().astype(np.float32)[valid]
Xd_all = mat_full[:, top_dark_idx].toarray().astype(np.float32)[valid]

def train_res_fold(Xk_tr, Xd_tr, yg1_tr, yfe_tr, Yn_tr, mask_tr,
                   Xk_val, Xd_val, yg1_val, yfe_val, Y_nutr_val, nm, ns):
    sk = StandardScaler(); Xk_tr = sk.fit_transform(Xk_tr); Xk_val = sk.transform(Xk_val)
    sd = StandardScaler(); Xd_tr = sd.fit_transform(Xd_tr); Xd_val = sd.transform(Xd_val)
    xkt = torch.tensor(Xk_tr, dtype=torch.float32); xkv = torch.tensor(Xk_val, dtype=torch.float32)
    xdt = torch.tensor(Xd_tr, dtype=torch.float32); xdv = torch.tensor(Xd_val, dtype=torch.float32)
    ynt = torch.tensor(np.nan_to_num(Yn_tr, nan=0.0), dtype=torch.float32)
    msk = torch.tensor(mask_tr, dtype=torch.float32)
    ds = TensorDataset(xkt, xdt,
                       torch.tensor(yg1_tr, dtype=torch.long),
                       torch.tensor(yfe_tr, dtype=torch.long), ynt, msk)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = DarkNetRes(TOP_KNOWN, TOP_DARK, len(le_g1.classes_), len(le_fe.classes_), len(TARGETS))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce_g1 = nn.CrossEntropyLoss(weight=weight_g1)
    ce_fe = nn.CrossEntropyLoss(weight=weight_fe)
    mse_fn = nn.MSELoss(reduction='none')
    for _ in range(EPOCHS):
        model.train()
        for xkb, xdb, yg1b, yfeb, ynb, mb in loader:
            opt.zero_grad()
            og1, ofe, oreg = model(xkb, xdb)
            l = ce_g1(og1,yg1b)+ce_fe(ofe,yfeb)+0.5*(mse_fn(oreg,ynb)*mb).sum()/(mb.sum()+1e-8)
            l.backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad(): og1v, ofev, oregv = model(xkv, xdv)
    pg1 = og1v.argmax(1).numpy(); pfe = ofev.argmax(1).numpy()
    preg = oregv.numpy() * ns + nm
    a_g1, f_g1 = cls_metrics(yg1_val, pg1)
    a_fe, f_fe = cls_metrics(yfe_val, pfe)
    r2s = []
    for k in range(len(TARGETS)):
        mask = ~np.isnan(Y_nutr_val[:,k])
        r2s.append(r2_score(Y_nutr_val[mask,k], preg[mask,k]) if mask.sum()>10 else np.nan)
    return a_g1, f_g1, a_fe, f_fe, r2s

g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
r2_folds = [[] for _ in TARGETS]
for fold, (tr, val) in enumerate(kf_strat.split(Xk_all, y_g1)):
    nm = np.nanmean(Y_nutr[tr], axis=0); ns = np.nanstd(Y_nutr[tr], axis=0)+1e-8
    Yn_tr = (Y_nutr[tr]-nm)/ns; mask_tr = ~np.isnan(Y_nutr[tr])
    a_g1, f_g1, a_fe, f_fe, r2s = train_res_fold(
        Xk_all[tr], Xd_all[tr], y_g1[tr], y_fe[tr], Yn_tr, mask_tr,
        Xk_all[val], Xd_all[val], y_g1[val], y_fe[val], Y_nutr[val], nm, ns)
    g1_accs.append(a_g1); g1_f1s.append(f_g1)
    fe_accs.append(a_fe); fe_f1s.append(f_fe)
    for k in range(len(TARGETS)): r2_folds[k].append(r2s[k])
    print(f"  Fold {fold+1}: G1 acc={a_g1:.3f} f1={f_g1:.3f} energy_r2={r2s[0]:.3f}")
save_result('M7_DarkNet_ResBlock','Group1','accuracy', g1_accs)
save_result('M7_DarkNet_ResBlock','Group1','f1_macro', g1_f1s)
save_result('M7_DarkNet_ResBlock','Fermented','accuracy', fe_accs)
save_result('M7_DarkNet_ResBlock','Fermented','f1_macro', fe_f1s)
for k,t in enumerate(TARGETS):
    save_result('M7_DarkNet_ResBlock', t, 'r2', [v for v in r2_folds[k] if not np.isnan(v)])

# ─────────────────────────────────────────────────────────────────────────────
# M8: Soft Voting Ensemble (RF + XGBoost + MLP) — classification only
# ─────────────────────────────────────────────────────────────────────────────
print("\nM8: Voting Ensemble (RF+XGB+MLP)...")

def mlp_proba(X_tr, y_tr, X_val, n_cls, cw):
    sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
    model = SingleMLP(X_tr.shape[1], n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    ce  = nn.CrossEntropyLoss(weight=torch.tensor(cw, dtype=torch.float32))
    xt  = torch.tensor(X_tr, dtype=torch.float32)
    yt  = torch.tensor(y_tr, dtype=torch.long)
    ds = TensorDataset(xt, yt)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    for _ in range(EPOCHS):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); ce(model(xb), yb).backward(); opt.step()
    model.eval()
    with torch.no_grad():
        xv = torch.tensor(X_val, dtype=torch.float32)
        return torch.softmax(model(xv), dim=1).numpy()

g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
for tr, val in kf_strat.split(X, y_g1):
    rf  = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
    xbc = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                              use_label_encoder=False, eval_metric='mlogloss', n_jobs=-1, random_state=42)
    rf.fit(X[tr], y_g1[tr])
    sw = np.array([cw_g1[y] for y in y_g1[tr]])
    xbc.fit(X[tr], y_g1[tr], sample_weight=sw)
    p_rf  = rf.predict_proba(X[val])
    p_xgb = xbc.predict_proba(X[val])
    p_mlp = mlp_proba(X[tr], y_g1[tr], X[val], len(le_g1.classes_), cw_g1)
    pred  = np.argmax(p_rf + p_xgb + p_mlp, axis=1)
    a, f  = cls_metrics(y_g1[val], pred)
    g1_accs.append(a); g1_f1s.append(f)
    print(f"  G1 fold acc={a:.3f} f1={f:.3f}")
for tr, val in kf_strat.split(X, y_fe):
    rf  = RandomForestClassifier(n_estimators=200, class_weight='balanced', n_jobs=-1, random_state=42)
    xbc = xgb.XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                              use_label_encoder=False, eval_metric='mlogloss', n_jobs=-1, random_state=42)
    rf.fit(X[tr], y_fe[tr])
    sw = np.array([cw_fe[y] for y in y_fe[tr]])
    xbc.fit(X[tr], y_fe[tr], sample_weight=sw)
    p_rf  = rf.predict_proba(X[val])
    p_xgb = xbc.predict_proba(X[val])
    p_mlp = mlp_proba(X[tr], y_fe[tr], X[val], len(le_fe.classes_), cw_fe)
    pred  = np.argmax(p_rf + p_xgb + p_mlp, axis=1)
    a, f  = cls_metrics(y_fe[val], pred)
    fe_accs.append(a); fe_f1s.append(f)
save_result('M8_Voting_Ensemble','Group1','accuracy', g1_accs)
save_result('M8_Voting_Ensemble','Group1','f1_macro', g1_f1s)
save_result('M8_Voting_Ensemble','Fermented','accuracy', fe_accs)
save_result('M8_Voting_Ensemble','Fermented','f1_macro', fe_f1s)
print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}")

# M8 regression: ensemble XGBoost + RF
from sklearn.ensemble import RandomForestRegressor
ens_r2s = [[] for _ in TARGETS]
for k, t in enumerate(TARGETS):
    mask_samp = ~np.isnan(Y_nutr[:,k])
    Xk = X[mask_samp]; yk = Y_nutr[mask_samp, k]
    for tr, val in kf_reg.split(Xk):
        r1 = xgb.XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.05,
                               subsample=0.8, colsample_bytree=0.5, n_jobs=-1, random_state=42)
        r2_m = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
        r1.fit(Xk[tr], yk[tr]); r2_m.fit(Xk[tr], yk[tr])
        pred = (r1.predict(Xk[val]) + r2_m.predict(Xk[val])) / 2
        ens_r2s[k].append(r2_score(yk[val], pred))
    save_result('M8_Voting_Ensemble', t, 'r2', ens_r2s[k])
    print(f"  {t} R²={np.mean(ens_r2s[k]):.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# M9: MLP + Mixup data augmentation
# ─────────────────────────────────────────────────────────────────────────────
print("\nM9: Multi-task MLP + Mixup...")

def mixup(x, y, alpha=0.2):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    idx = torch.randperm(x.size(0))
    return lam*x + (1-lam)*x[idx], y, y[idx], lam

class MultiTaskMLPv2(nn.Module):
    def __init__(self, in_dim, n_g1, n_fe, n_reg):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim,512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512,256),   nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256,128),   nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head_g1  = nn.Linear(128, n_g1)
        self.head_fe  = nn.Linear(128, n_fe)
        self.head_reg = nn.Linear(128, n_reg)
    def forward(self, x):
        h = self.encoder(x)
        return self.head_g1(h), self.head_fe(h), self.head_reg(h)

def train_mixup_fold(X_tr, yg1_tr, yfe_tr, Y_nutr_tr,
                     X_val, yg1_val, yfe_val, Y_nutr_val):
    sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
    nm = np.nanmean(Y_nutr_tr, axis=0); ns = np.nanstd(Y_nutr_tr, axis=0)+1e-8
    Yn_tr = (Y_nutr_tr-nm)/ns; Yn_val = (Y_nutr_val-nm)/ns
    xt = torch.tensor(X_tr, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32)
    ynt = torch.tensor(np.nan_to_num(Yn_tr, nan=0.0), dtype=torch.float32)
    mask_tr = torch.tensor(~np.isnan(Y_nutr_tr), dtype=torch.float32)
    ds = TensorDataset(xt,
                       torch.tensor(yg1_tr, dtype=torch.long),
                       torch.tensor(yfe_tr, dtype=torch.long), ynt, mask_tr)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = MultiTaskMLPv2(TOP_N, len(le_g1.classes_), len(le_fe.classes_), len(TARGETS))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce_g1 = nn.CrossEntropyLoss(weight=weight_g1)
    ce_fe = nn.CrossEntropyLoss(weight=weight_fe)
    mse_fn = nn.MSELoss(reduction='none')
    for _ in range(EPOCHS):
        model.train()
        for xb, yg1b, yfeb, ynb, mb in loader:
            xm, ya, yb2, lam = mixup(xb, yg1b, alpha=0.2)
            opt.zero_grad()
            og1, ofe, oreg = model(xm)
            l_g1 = lam*ce_g1(og1,ya) + (1-lam)*ce_g1(og1,yb2)
            # fermented and regression without mixup targets (same label)
            og1b, ofeb, oregb = model(xb)
            l_fe  = ce_fe(ofeb, yfeb)
            l_reg = (mse_fn(oregb, ynb)*mb).sum()/(mb.sum()+1e-8)
            (l_g1 + l_fe + 0.5*l_reg).backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad(): og1v, ofev, oregv = model(xv)
    pg1  = og1v.argmax(1).numpy(); pfe = ofev.argmax(1).numpy()
    preg = oregv.numpy() * ns + nm
    a_g1, f_g1 = cls_metrics(yg1_val, pg1)
    a_fe, f_fe = cls_metrics(yfe_val, pfe)
    r2s = []
    for k in range(len(TARGETS)):
        mask = ~np.isnan(Y_nutr_val[:,k])
        r2s.append(r2_score(Y_nutr_val[mask,k], preg[mask,k]) if mask.sum()>10 else np.nan)
    return a_g1, f_g1, a_fe, f_fe, r2s

g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
r2_folds = [[] for _ in TARGETS]
for fold, (tr, val) in enumerate(kf_strat.split(X, y_g1)):
    a_g1, f_g1, a_fe, f_fe, r2s = train_mixup_fold(
        X[tr], y_g1[tr], y_fe[tr], Y_nutr[tr],
        X[val], y_g1[val], y_fe[val], Y_nutr[val])
    g1_accs.append(a_g1); g1_f1s.append(f_g1)
    fe_accs.append(a_fe); fe_f1s.append(f_fe)
    for k in range(len(TARGETS)): r2_folds[k].append(r2s[k])
    print(f"  Fold {fold+1}: G1 acc={a_g1:.3f} f1={f_g1:.3f} energy_r2={r2s[0]:.3f}")
save_result('M9_MLP_Mixup','Group1','accuracy', g1_accs)
save_result('M9_MLP_Mixup','Group1','f1_macro', g1_f1s)
save_result('M9_MLP_Mixup','Fermented','accuracy', fe_accs)
save_result('M9_MLP_Mixup','Fermented','f1_macro', fe_f1s)
for k,t in enumerate(TARGETS):
    save_result('M9_MLP_Mixup', t, 'r2', [v for v in r2_folds[k] if not np.isnan(v)])

# ── Save all results ───────────────────────────────────────────────────────────
out_path = f"{OUT}/comparison_results.tsv"
with open(out_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['model','task','metric','mean','std','n'], delimiter='\t')
    w.writeheader()
    for r in results:
        w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k,v in r.items()})

print(f"\n\nSaved: {out_path}")
print(f"Total result rows: {len(results)}")
print("\n=== Summary (Group1 F1_macro) ===")
for r in results:
    if r['task']=='Group1' and r['metric']=='f1_macro':
        print(f"  {r['model']:<30} {r['mean']:.4f}±{r['std']:.4f}")
print("\n=== Summary (energy_kcal R²) ===")
for r in results:
    if r['task']=='energy_kcal' and r['metric']=='r2':
        print(f"  {r['model']:<30} {r['mean']:.4f}±{r['std']:.4f}")
