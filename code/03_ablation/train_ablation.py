"""
Ablation study: Known-only vs Dark-only vs Known+Dark
Core evidence that dark matter features independently contribute to predictions.

Conditions:
  A_known_RF:    RF on top-500 known (library-matched) features only
  B_dark_RF:     RF on top-4500 dark (unannotated) features only
  C_all_RF:      RF on top-5000 features (known+dark mixed, no split)
  D_known_MLP:   MLP on top-500 known only
  E_dark_MLP:    MLP on top-4500 dark only
  F_multi_MLP:   Multi-task MLP on top-5000 (all mixed)
  G_darknet:     FoodDarkNet dual-encoder concat (separate known/dark paths)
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
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DATA = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT  = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TARGETS   = ['energy_kcal', 'protein_g', 'fat_g', 'carb_g']
MIN_CLASS = 20
EPOCHS    = 60
BATCH     = 256
LR        = 1e-3
TOP_KNOWN = 500
TOP_DARK  = 4500

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        labels.append(row)

nutr = {}
with open(f"{DATA}/sample_nutrition_labels_extended.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        fn = row['filename']
        vals = {}
        for t in TARGETS:
            try: v = float(row[t]); vals[t] = v if not np.isnan(v) else np.nan
            except: vals[t] = np.nan
        nutr[fn] = vals

freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        all_features.append(row)
features = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known = np.array([f['library_id'] not in ('N/A', '', 'nan') for f in features], dtype=bool)

freq = np.asarray(mat_full.sum(axis=0)).ravel()
# select top features per type
known_cols    = np.where(is_known)[0]
dark_cols     = np.where(~is_known)[0]
top_known_idx = known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx  = dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]
top_all_idx   = np.argsort(freq)[::-1][:TOP_KNOWN + TOP_DARK]

g1_raw  = [r['sample_type_group1'].strip() for r in labels]
fe_raw  = [r['fermented'].strip() for r in labels]
bad     = {'', 'not entered', 'not collected', 'not provided'}
g1_keep = {k for k, v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}

valid = [i for i, row in enumerate(labels)
         if g1_raw[i] in g1_keep and fe_raw[i] not in bad
         and (fn := row.get('filename', '')) in nutr
         and not all(np.isnan(nutr[fn].get(t, np.nan)) for t in TARGETS)]

print(f"  Valid samples: {len(valid)}")
print(f"  Known features: {len(known_cols)} total, top {TOP_KNOWN} selected")
print(f"  Dark features:  {len(dark_cols)} total, top {TOP_DARK} selected")
print(f"  Annotated rate: {len(known_cols)/len(features)*100:.1f}%  "
      f"Dark matter rate: {len(dark_cols)/len(features)*100:.1f}%")

Xk = mat_full[:, top_known_idx].toarray().astype(np.float32)[valid]
Xd = mat_full[:, top_dark_idx].toarray().astype(np.float32)[valid]
Xa = mat_full[:, top_all_idx].toarray().astype(np.float32)[valid]

g1_vals = [g1_raw[i] for i in valid]
fe_vals = [fe_raw[i] for i in valid]
fnames  = [labels[i].get('filename', '') for i in valid]
le_g1   = LabelEncoder(); y_g1 = le_g1.fit_transform(g1_vals)
le_fe   = LabelEncoder(); y_fe = le_fe.fit_transform(fe_vals)
cw_g1   = compute_class_weight('balanced', classes=le_g1.classes_, y=g1_vals)
cw_fe   = compute_class_weight('balanced', classes=le_fe.classes_, y=fe_vals)
weight_g1 = torch.tensor(cw_g1, dtype=torch.float32)
weight_fe = torch.tensor(cw_fe, dtype=torch.float32)

Y_nutr = np.full((len(valid), len(TARGETS)), np.nan, dtype=np.float32)
for j, fn in enumerate(fnames):
    if fn in nutr:
        for k, t in enumerate(TARGETS):
            Y_nutr[j, k] = nutr[fn].get(t, np.nan)

# ── Helpers ───────────────────────────────────────────────────────────────────
def cls_metrics(y_true, y_pred):
    return (accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average='macro', zero_division=0))

results = []

def save_result(model, task, metric, vals):
    v = [x for x in vals if not (isinstance(x, float) and np.isnan(x))]
    results.append({'model': model, 'task': task, 'metric': metric,
                    'mean': np.mean(v), 'std': np.std(v), 'n': len(valid)})

kf_strat = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
kf_reg   = KFold(n_splits=5, shuffle=True, random_state=42)

# ── RF ablation (A, B, C) ─────────────────────────────────────────────────────
def run_rf_ablation(name, X_cls, X_reg_mat):
    print(f"\n{name}: RF...")
    g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
    for tr, val in kf_strat.split(X_cls, y_g1):
        clf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                     n_jobs=-1, random_state=42)
        clf.fit(X_cls[tr], y_g1[tr])
        a, f = cls_metrics(y_g1[val], clf.predict(X_cls[val]))
        g1_accs.append(a); g1_f1s.append(f)
    for tr, val in kf_strat.split(X_cls, y_fe):
        clf = RandomForestClassifier(n_estimators=200, class_weight='balanced',
                                     n_jobs=-1, random_state=42)
        clf.fit(X_cls[tr], y_fe[tr])
        a, f = cls_metrics(y_fe[val], clf.predict(X_cls[val]))
        fe_accs.append(a); fe_f1s.append(f)
    save_result(name, 'Group1', 'accuracy', g1_accs)
    save_result(name, 'Group1', 'f1_macro', g1_f1s)
    save_result(name, 'Fermented', 'accuracy', fe_accs)
    save_result(name, 'Fermented', 'f1_macro', fe_f1s)
    print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}  "
          f"Fe acc={np.mean(fe_accs):.4f} f1={np.mean(fe_f1s):.4f}")

    for k, t in enumerate(TARGETS):
        mask = ~np.isnan(Y_nutr[:, k])
        Xk2 = X_reg_mat[mask]; yk = Y_nutr[mask, k]
        r2s = []
        for tr, val in kf_reg.split(Xk2):
            reg = RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=42)
            reg.fit(Xk2[tr], yk[tr])
            r2s.append(r2_score(yk[val], reg.predict(Xk2[val])))
        save_result(name, t, 'r2', r2s)
        print(f"  {t} R2={np.mean(r2s):.4f}")

run_rf_ablation('A_known_only_RF',   Xk, Xk)
run_rf_ablation('B_dark_only_RF',    Xd, Xd)
run_rf_ablation('C_all_features_RF', Xa, Xa)

# ── MLP ablation (D, E, F) ─────────────────────────────────────────────────────
class MultiTaskMLP(nn.Module):
    def __init__(self, in_dim, n_g1, n_fe, n_reg):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),   nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),   nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head_g1  = nn.Linear(128, n_g1)
        self.head_fe  = nn.Linear(128, n_fe)
        self.head_reg = nn.Linear(128, n_reg)
    def forward(self, x):
        h = self.encoder(x)
        return self.head_g1(h), self.head_fe(h), self.head_reg(h)

def run_mlp_fold(X_tr, X_val, yg1_tr, yfe_tr, Yn_tr, mask_tr,
                 yg1_val, yfe_val, Y_nutr_val, nm, ns):
    sc = StandardScaler(); X_tr = sc.fit_transform(X_tr); X_val = sc.transform(X_val)
    xt = torch.tensor(X_tr, dtype=torch.float32)
    xv = torch.tensor(X_val, dtype=torch.float32)
    ynt = torch.tensor(np.nan_to_num(Yn_tr, nan=0.0), dtype=torch.float32)
    msk = torch.tensor(mask_tr, dtype=torch.float32)
    ds = TensorDataset(xt, torch.tensor(yg1_tr, dtype=torch.long),
                       torch.tensor(yfe_tr, dtype=torch.long), ynt, msk)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = MultiTaskMLP(X_tr.shape[1], len(le_g1.classes_), len(le_fe.classes_), len(TARGETS))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce_g1  = nn.CrossEntropyLoss(weight=weight_g1)
    ce_fe  = nn.CrossEntropyLoss(weight=weight_fe)
    mse_fn = nn.MSELoss(reduction='none')
    for _ in range(EPOCHS):
        model.train()
        for xb, yg1b, yfeb, ynb, mb in loader:
            opt.zero_grad()
            og1, ofe, oreg = model(xb)
            l = ce_g1(og1, yg1b) + ce_fe(ofe, yfeb) + \
                0.5 * (mse_fn(oreg, ynb) * mb).sum() / (mb.sum() + 1e-8)
            l.backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        og1v, ofev, oregv = model(xv)
    pg1 = og1v.argmax(1).numpy(); pfe = ofev.argmax(1).numpy()
    preg = oregv.numpy() * ns + nm
    a_g1, f_g1 = cls_metrics(yg1_val, pg1)
    a_fe, f_fe = cls_metrics(yfe_val, pfe)
    r2s = []
    for k in range(len(TARGETS)):
        mask = ~np.isnan(Y_nutr_val[:, k])
        r2s.append(r2_score(Y_nutr_val[mask, k], preg[mask, k]) if mask.sum() > 10 else np.nan)
    return a_g1, f_g1, a_fe, f_fe, r2s

def run_mlp_ablation(name, X_mat):
    print(f"\n{name}: MLP...")
    g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
    r2_folds = [[] for _ in TARGETS]
    for fold, (tr, val) in enumerate(kf_strat.split(X_mat, y_g1)):
        nm = np.nanmean(Y_nutr[tr], axis=0); ns = np.nanstd(Y_nutr[tr], axis=0) + 1e-8
        Yn_tr = (Y_nutr[tr] - nm) / ns; mask_tr = ~np.isnan(Y_nutr[tr])
        a_g1, f_g1, a_fe, f_fe, r2s = run_mlp_fold(
            X_mat[tr], X_mat[val],
            y_g1[tr], y_fe[tr], Yn_tr, mask_tr,
            y_g1[val], y_fe[val], Y_nutr[val], nm, ns)
        g1_accs.append(a_g1); g1_f1s.append(f_g1)
        fe_accs.append(a_fe); fe_f1s.append(f_fe)
        for k in range(len(TARGETS)): r2_folds[k].append(r2s[k])
        print(f"  Fold {fold+1}: G1 acc={a_g1:.3f} f1={f_g1:.3f}  energy_r2={r2s[0]:.3f}")
    save_result(name, 'Group1', 'accuracy', g1_accs)
    save_result(name, 'Group1', 'f1_macro', g1_f1s)
    save_result(name, 'Fermented', 'accuracy', fe_accs)
    save_result(name, 'Fermented', 'f1_macro', fe_f1s)
    for k, t in enumerate(TARGETS):
        save_result(name, t, 'r2', [v for v in r2_folds[k] if not np.isnan(v)])
    print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}  "
          f"energy R2={np.mean(r2_folds[0]):.4f}")

run_mlp_ablation('D_known_only_MLP', Xk)
run_mlp_ablation('E_dark_only_MLP',  Xd)
run_mlp_ablation('F_all_MLP',        Xa)

# ── G: FoodDarkNet dual-encoder (concat) ──────────────────────────────────────
print("\nG_DarkNet_concat: Dual-encoder FoodDarkNet...")

class FoodDarkNet(nn.Module):
    def __init__(self, n_known, n_dark, n_g1, n_fe, n_reg):
        super().__init__()
        self.enc_known = nn.Sequential(
            nn.Linear(n_known, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),     nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.enc_dark = nn.Sequential(
            nn.Linear(n_dark, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 128),    nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(),
        )
        self.head_g1  = nn.Linear(128, n_g1)
        self.head_fe  = nn.Linear(128, n_fe)
        self.head_reg = nn.Linear(128, n_reg)

    def forward(self, xk, xd):
        h = self.fusion(torch.cat([self.enc_known(xk), self.enc_dark(xd)], dim=1))
        return self.head_g1(h), self.head_fe(h), self.head_reg(h)

g1_accs, g1_f1s, fe_accs, fe_f1s = [], [], [], []
r2_folds = [[] for _ in TARGETS]

for fold, (tr, val) in enumerate(kf_strat.split(Xk, y_g1)):
    sk = StandardScaler(); Xk_tr = sk.fit_transform(Xk[tr]); Xk_val = sk.transform(Xk[val])
    sd = StandardScaler(); Xd_tr = sd.fit_transform(Xd[tr]); Xd_val = sd.transform(Xd[val])
    nm = np.nanmean(Y_nutr[tr], axis=0); ns = np.nanstd(Y_nutr[tr], axis=0) + 1e-8
    Yn_tr = (Y_nutr[tr] - nm) / ns; mask_tr = ~np.isnan(Y_nutr[tr])
    xkt = torch.tensor(Xk_tr, dtype=torch.float32); xkv = torch.tensor(Xk_val, dtype=torch.float32)
    xdt = torch.tensor(Xd_tr, dtype=torch.float32); xdv = torch.tensor(Xd_val, dtype=torch.float32)
    ynt = torch.tensor(np.nan_to_num(Yn_tr, nan=0.0), dtype=torch.float32)
    msk = torch.tensor(mask_tr, dtype=torch.float32)
    ds = TensorDataset(xkt, xdt,
                       torch.tensor(y_g1[tr], dtype=torch.long),
                       torch.tensor(y_fe[tr], dtype=torch.long), ynt, msk)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)
    model = FoodDarkNet(TOP_KNOWN, TOP_DARK,
                        len(le_g1.classes_), len(le_fe.classes_), len(TARGETS))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce_g1  = nn.CrossEntropyLoss(weight=weight_g1)
    ce_fe  = nn.CrossEntropyLoss(weight=weight_fe)
    mse_fn = nn.MSELoss(reduction='none')
    for _ in range(EPOCHS):
        model.train()
        for xkb, xdb, yg1b, yfeb, ynb, mb in loader:
            opt.zero_grad()
            og1, ofe, oreg = model(xkb, xdb)
            l = ce_g1(og1, yg1b) + ce_fe(ofe, yfeb) + \
                0.5 * (mse_fn(oreg, ynb) * mb).sum() / (mb.sum() + 1e-8)
            l.backward(); opt.step()
        sch.step()
    model.eval()
    with torch.no_grad():
        og1v, ofev, oregv = model(xkv, xdv)
    pg1 = og1v.argmax(1).numpy(); pfe = ofev.argmax(1).numpy()
    preg = oregv.numpy() * ns + nm
    a_g1, f_g1 = cls_metrics(y_g1[val], pg1)
    a_fe, f_fe = cls_metrics(y_fe[val], pfe)
    r2s = []
    for k in range(len(TARGETS)):
        mask = ~np.isnan(Y_nutr[val, k])
        r2s.append(r2_score(Y_nutr[val, k][mask], preg[:, k][mask]) if mask.sum() > 10 else np.nan)
    g1_accs.append(a_g1); g1_f1s.append(f_g1)
    fe_accs.append(a_fe); fe_f1s.append(f_fe)
    for k in range(len(TARGETS)): r2_folds[k].append(r2s[k])
    print(f"  Fold {fold+1}: G1 acc={a_g1:.3f} f1={f_g1:.3f}  energy_r2={r2s[0]:.3f}")

save_result('G_DarkNet_concat', 'Group1', 'accuracy', g1_accs)
save_result('G_DarkNet_concat', 'Group1', 'f1_macro', g1_f1s)
save_result('G_DarkNet_concat', 'Fermented', 'accuracy', fe_accs)
save_result('G_DarkNet_concat', 'Fermented', 'f1_macro', fe_f1s)
for k, t in enumerate(TARGETS):
    save_result('G_DarkNet_concat', t, 'r2', [v for v in r2_folds[k] if not np.isnan(v)])
print(f"  G1 acc={np.mean(g1_accs):.4f} f1={np.mean(g1_f1s):.4f}  "
      f"energy R2={np.mean(r2_folds[0]):.4f}")

# ── Save results ──────────────────────────────────────────────────────────────
out_path = f"{OUT}/ablation_results.tsv"
with open(out_path, 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=['model','task','metric','mean','std','n'], delimiter='\t')
    w.writeheader()
    for r in results:
        w.writerow({k: f"{v:.4f}" if isinstance(v, float) else v for k, v in r.items()})

print(f"\n\nSaved: {out_path}")
print(f"Total result rows: {len(results)}")

print("\n=== Ablation Summary: Group1 F1_macro ===")
for r in results:
    if r['task'] == 'Group1' and r['metric'] == 'f1_macro':
        label = {
            'A_known_only_RF':  'A RF known-only (top-500 annotated)',
            'B_dark_only_RF':   'B RF dark-only  (top-4500 unannotated)',
            'C_all_features_RF':'C RF all-mixed  (top-5000)',
            'D_known_only_MLP': 'D MLP known-only',
            'E_dark_only_MLP':  'E MLP dark-only',
            'F_all_MLP':        'F MLP all-mixed',
            'G_DarkNet_concat': 'G DarkNet dual-encoder',
        }.get(r['model'], r['model'])
        print(f"  {label:<45} F1={r['mean']:.4f}+/-{r['std']:.4f}")

print("\n=== Ablation Summary: energy_kcal R2 ===")
for r in results:
    if r['task'] == 'energy_kcal' and r['metric'] == 'r2':
        label = {
            'A_known_only_RF':  'A RF known-only',
            'B_dark_only_RF':   'B RF dark-only',
            'C_all_features_RF':'C RF all-mixed',
            'D_known_only_MLP': 'D MLP known-only',
            'E_dark_only_MLP':  'E MLP dark-only',
            'F_all_MLP':        'F MLP all-mixed',
            'G_DarkNet_concat': 'G DarkNet dual-encoder',
        }.get(r['model'], r['model'])
        print(f"  {label:<45} R2={r['mean']:.4f}+/-{r['std']:.4f}")

print("\n=== Dark matter contribution (B - baseline vs C/G) ===")
f1s = {r['model']: r['mean'] for r in results if r['task']=='Group1' and r['metric']=='f1_macro'}
r2s_e = {r['model']: r['mean'] for r in results if r['task']=='energy_kcal' and r['metric']=='r2'}
if 'A_known_only_RF' in f1s and 'B_dark_only_RF' in f1s and 'C_all_features_RF' in f1s:
    print(f"  RF known-only  F1={f1s['A_known_only_RF']:.4f}  R2={r2s_e.get('A_known_only_RF',float('nan')):.4f}")
    print(f"  RF dark-only   F1={f1s['B_dark_only_RF']:.4f}  R2={r2s_e.get('B_dark_only_RF',float('nan')):.4f}")
    print(f"  RF all-mixed   F1={f1s['C_all_features_RF']:.4f}  R2={r2s_e.get('C_all_features_RF',float('nan')):.4f}")
    dk_contrib = f1s['B_dark_only_RF'] - f1s['A_known_only_RF']
    print(f"  Dark-only gain over known-only: {dk_contrib:+.4f} F1 points")
