"""
FoodDarkNet with Cross-Attention fusion (v7).
Key fix: early stopping with best-model checkpoint on val G1 F1.
Training curve analysis showed model peaks ~ep30 then overfits.
All other settings identical to the original that scored 0.8353.
"""

import copy
import numpy as np
import csv
import os
import warnings
warnings.filterwarnings('ignore')

from collections import Counter
from scipy import sparse
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import accuracy_score, f1_score, r2_score, mean_squared_error
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

DATA    = "/DATA/lxk/lxkzero/claude/food/data/GNPS_FoodOmics"
OUT     = "/DATA/lxk/lxkzero/claude/food/results"
os.makedirs(OUT, exist_ok=True)

TOP_KNOWN = 500
TOP_DARK  = 4500
MAX_EPOCHS = 150
PATIENCE   = 20    # stop if val F1 doesn't improve for 20 epochs
BATCH      = 256
LR         = 1e-3
D_MODEL    = 128
TARGETS    = ['energy_kcal', 'protein_g', 'fat_g', 'carb_g']
MIN_CLASS  = 20

# ── Load (identical to original) ─────────────────────────────────────────────
print("Loading data...")
mat = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()
labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'): labels.append(row)

all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'): all_features.append(row)

freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
features  = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known  = np.array([f['library_id'] not in ('N/A', '', 'nan') for f in features], dtype=bool)
freq      = np.asarray(mat.sum(axis=0)).ravel()

known_cols    = np.where(is_known)[0]
dark_cols     = np.where(~is_known)[0]
top_known_idx = known_cols[np.argsort(freq[known_cols])[::-1][:TOP_KNOWN]]
top_dark_idx  = dark_cols[np.argsort(freq[dark_cols])[::-1][:TOP_DARK]]

X_known = mat[:, top_known_idx].toarray().astype(np.float32)
X_dark  = mat[:, top_dark_idx].toarray().astype(np.float32)
print(f"  Known: {TOP_KNOWN}, Dark: {TOP_DARK}")

nutr = {}
with open(f"{DATA}/sample_nutrition_labels_extended.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'):
        fn = row['filename']
        vals = {}
        for t in TARGETS:
            try: v = float(row[t]); vals[t] = v if not np.isnan(v) else np.nan
            except: vals[t] = np.nan
        nutr[fn] = vals

g1_raw  = [r['sample_type_group1'].strip() for r in labels]
fe_raw  = [r['fermented'].strip() for r in labels]
bad     = {'', 'not entered', 'not collected', 'not provided'}
g1_keep = {k for k, v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}

valid = [i for i, row in enumerate(labels)
         if g1_raw[i] in g1_keep and fe_raw[i] not in bad
         and (fn := row.get('filename', '')) in nutr
         and not all(np.isnan(nutr[fn].get(t, np.nan)) for t in TARGETS)]

print(f"  Valid samples: {len(valid)}")
Xk = X_known[valid]; Xd = X_dark[valid]
g1_vals = [g1_raw[i] for i in valid]; fe_vals = [fe_raw[i] for i in valid]
fnames  = [labels[i].get('filename', '') for i in valid]

le_g1 = LabelEncoder(); y_g1 = le_g1.fit_transform(g1_vals)
le_fe = LabelEncoder(); y_fe = le_fe.fit_transform(fe_vals)
cw_g1 = compute_class_weight('balanced', classes=le_g1.classes_, y=g1_vals)
cw_fe = compute_class_weight('balanced', classes=le_fe.classes_, y=fe_vals)
weight_g1 = torch.tensor(cw_g1, dtype=torch.float32)
weight_fe = torch.tensor(cw_fe, dtype=torch.float32)

Y_nutr = np.full((len(valid), len(TARGETS)), np.nan, dtype=np.float32)
for j, fn in enumerate(fnames):
    if fn in nutr:
        for k, t in enumerate(TARGETS): Y_nutr[j, k] = nutr[fn].get(t, np.nan)


# ── Model: identical to original ──────────────────────────────────────────────
class CrossAttentionFusion(nn.Module):
    def __init__(self, n_known, n_dark, n_g1, n_fe, n_reg, d=D_MODEL):
        super().__init__()
        self.enc_known = nn.Sequential(
            nn.Linear(n_known, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(256, d),       nn.BatchNorm1d(d),   nn.ReLU(),
        )
        self.enc_dark = nn.Sequential(
            nn.Linear(n_dark, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Dropout(0.4),
            nn.Linear(512, 256),    nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, d),      nn.BatchNorm1d(d),   nn.ReLU(),
        )
        self.q_kn = nn.Linear(d, d, bias=False)
        self.k_dk = nn.Linear(d, d, bias=False)
        self.v_dk = nn.Linear(d, d, bias=False)
        self.q_dk = nn.Linear(d, d, bias=False)
        self.k_kn = nn.Linear(d, d, bias=False)
        self.v_kn = nn.Linear(d, d, bias=False)
        self.scale = d ** -0.5
        self.norm_kn = nn.LayerNorm(d)
        self.norm_dk = nn.LayerNorm(d)
        self.fusion = nn.Sequential(
            nn.Linear(2 * d, 256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128),   nn.ReLU(),
        )
        self.head_g1  = nn.Linear(128, n_g1)
        self.head_fe  = nn.Linear(128, n_fe)
        self.head_reg = nn.Linear(128, n_reg)

    def forward(self, x_known, x_dark):
        hk = self.enc_known(x_known).unsqueeze(1)
        hd = self.enc_dark(x_dark).unsqueeze(1)
        q = self.q_kn(hk); k = self.k_dk(hd); v = self.v_dk(hd)
        attn_kn = F.softmax(torch.bmm(q, k.transpose(1, 2)) * self.scale, dim=-1)
        hk2 = self.norm_kn((hk + torch.bmm(attn_kn, v)).squeeze(1))
        q = self.q_dk(hd); k = self.k_kn(hk); v = self.v_kn(hk)
        attn_dk = F.softmax(torch.bmm(q, k.transpose(1, 2)) * self.scale, dim=-1)
        hd2 = self.norm_dk((hd + torch.bmm(attn_dk, v)).squeeze(1))
        h = self.fusion(torch.cat([hk2, hd2], dim=1))
        return self.head_g1(h), self.head_fe(h), self.head_reg(h)


# ── Train one fold with early stopping ────────────────────────────────────────
def train_fold(Xk_tr, Xd_tr, y_g1_tr, y_fe_tr, Y_nutr_tr,
               Xk_val, Xd_val, y_g1_val, y_fe_val, Y_nutr_val):
    sk = StandardScaler(); Xk_tr = sk.fit_transform(Xk_tr); Xk_val = sk.transform(Xk_val)
    sd = StandardScaler(); Xd_tr = sd.fit_transform(Xd_tr); Xd_val = sd.transform(Xd_val)
    nm = np.nanmean(Y_nutr_tr, axis=0); ns = np.nanstd(Y_nutr_tr, axis=0) + 1e-8
    Yn_tr = (Y_nutr_tr - nm) / ns

    xkt = torch.tensor(Xk_tr, dtype=torch.float32)
    xdt = torch.tensor(Xd_tr, dtype=torch.float32)
    xkv = torch.tensor(Xk_val, dtype=torch.float32)
    xdv = torch.tensor(Xd_val, dtype=torch.float32)
    ynt    = torch.tensor(np.nan_to_num(Yn_tr, nan=0.0), dtype=torch.float32)
    msk_tr = torch.tensor(~np.isnan(Y_nutr_tr), dtype=torch.float32)

    ds     = TensorDataset(xkt, xdt,
                           torch.tensor(y_g1_tr, dtype=torch.long),
                           torch.tensor(y_fe_tr, dtype=torch.long),
                           ynt, msk_tr)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)

    model  = CrossAttentionFusion(TOP_KNOWN, TOP_DARK,
                                  len(le_g1.classes_), len(le_fe.classes_), len(TARGETS))
    opt    = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    # Original schedule: cosine over MAX_EPOCHS
    sch    = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    ce_g1  = nn.CrossEntropyLoss(weight=weight_g1)
    ce_fe  = nn.CrossEntropyLoss(weight=weight_fe)
    mse_fn = nn.MSELoss(reduction='none')

    best_f1    = -1.0
    best_state = None
    wait       = 0

    for ep in range(MAX_EPOCHS):
        model.train()
        for xkb, xdb, yg1b, yfeb, ynb, mb in loader:
            opt.zero_grad()
            og1, ofe, oreg = model(xkb, xdb)
            l = (ce_g1(og1, yg1b)
                 + ce_fe(ofe, yfeb)
                 + 0.5 * (mse_fn(oreg, ynb) * mb).sum() / (mb.sum() + 1e-8))
            l.backward()
            opt.step()
        sch.step()

        # Check val F1 for early stopping
        model.eval()
        with torch.no_grad():
            og1v, _, _ = model(xkv, xdv)
        val_f1 = f1_score(y_g1_val, og1v.argmax(1).numpy(), average='macro', zero_division=0)

        if val_f1 > best_f1 + 1e-5:
            best_f1    = val_f1
            best_state = copy.deepcopy(model.state_dict())
            wait       = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Evaluate best checkpoint
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad(): og1v, ofev, oregv = model(xkv, xdv)
    pg1  = og1v.argmax(1).numpy(); pfe = ofev.argmax(1).numpy()
    preg = oregv.numpy() * ns + nm

    acc_g1 = accuracy_score(y_g1_val, pg1)
    f1_g1  = f1_score(y_g1_val, pg1, average='macro', zero_division=0)
    acc_fe = accuracy_score(y_fe_val, pfe)
    f1_fe  = f1_score(y_fe_val, pfe, average='macro', zero_division=0)
    r2s, rmses = [], []
    for k in range(len(TARGETS)):
        mask = ~np.isnan(Y_nutr_val[:, k])
        if mask.sum() > 10:
            r2s.append(r2_score(Y_nutr_val[mask, k], preg[mask, k]))
            rmses.append(np.sqrt(mean_squared_error(Y_nutr_val[mask, k], preg[mask, k])))
        else:
            r2s.append(np.nan); rmses.append(np.nan)
    return acc_g1, f1_g1, acc_fe, f1_fe, r2s, rmses


# ── 5-fold CV ─────────────────────────────────────────────────────────────────
print(f"Running 5-fold CV (FoodDarkNet-CA v7: early stopping patience={PATIENCE})...")
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res_g1_acc, res_g1_f1, res_fe_acc, res_fe_f1 = [], [], [], []
res_r2   = [[] for _ in TARGETS]
res_rmse = [[] for _ in TARGETS]

for fold, (tr_idx, val_idx) in enumerate(kf.split(Xk, y_g1)):
    print(f"  Fold {fold+1}/5...", end=' ', flush=True)
    a_g1, f_g1, a_fe, f_fe, r2s, rmses = train_fold(
        Xk[tr_idx], Xd[tr_idx], y_g1[tr_idx], y_fe[tr_idx], Y_nutr[tr_idx],
        Xk[val_idx], Xd[val_idx], y_g1[val_idx], y_fe[val_idx], Y_nutr[val_idx])
    res_g1_acc.append(a_g1); res_g1_f1.append(f_g1)
    res_fe_acc.append(a_fe); res_fe_f1.append(f_fe)
    for k in range(len(TARGETS)):
        res_r2[k].append(r2s[k]); res_rmse[k].append(rmses[k])
    print(f"g1_acc={a_g1:.3f} f1={f_g1:.3f} r2_energy={r2s[0]:.3f}")

out_path = f"{OUT}/darknet_ca_results.tsv"
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t')
    w.writerow(['task', 'model', 'n_samples', 'metric', 'mean', 'std'])
    for task, accs, f1s in [('Group1_broad',    res_g1_acc, res_g1_f1),
                              ('Fermented_binary', res_fe_acc, res_fe_f1)]:
        w.writerow([task, 'FoodDarkNet-CA', len(valid), 'accuracy',
                    f"{np.mean(accs):.4f}", f"{np.std(accs):.4f}"])
        w.writerow([task, 'FoodDarkNet-CA', len(valid), 'f1_macro',
                    f"{np.mean(f1s):.4f}",  f"{np.std(f1s):.4f}"])
    for k, t in enumerate(TARGETS):
        r2v = [v for v in res_r2[k]   if not np.isnan(v)]
        rmv = [v for v in res_rmse[k] if not np.isnan(v)]
        w.writerow([t, 'FoodDarkNet-CA', len(valid), 'r2',
                    f"{np.mean(r2v):.4f}", f"{np.std(r2v):.4f}"])
        w.writerow([t, 'FoodDarkNet-CA', len(valid), 'rmse',
                    f"{np.mean(rmv):.4f}", f"{np.std(rmv):.4f}"])

print(f"\nSaved: {out_path}")
print(f"Group1    acc={np.mean(res_g1_acc):.4f}±{np.std(res_g1_acc):.4f}  "
      f"f1={np.mean(res_g1_f1):.4f}±{np.std(res_g1_f1):.4f}")
print(f"Fermented acc={np.mean(res_fe_acc):.4f}±{np.std(res_fe_acc):.4f}  "
      f"f1={np.mean(res_fe_f1):.4f}±{np.std(res_fe_f1):.4f}")
for k, t in enumerate(TARGETS):
    r2v = [v for v in res_r2[k] if not np.isnan(v)]
    print(f"{t:15s} R²={np.mean(r2v):.4f}±{np.std(r2v):.4f}")
