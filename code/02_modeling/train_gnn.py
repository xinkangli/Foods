"""
Task 3: GNN FoodDarkNet.
Food-molecule bipartite graph: food samples are food-nodes, molecular features
are mol-nodes. Edges connect food to each molecule it contains (presence=1).
GCN propagates messages across the bipartite graph to build food representations.
Multi-task: Group1 + Fermented classification, 4 nutrient regression.
Saves results/gnn_results.tsv
"""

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

TOP_MOL   = 2000   # mol nodes (memory constraint on CPU)
EPOCHS    = 60
BATCH     = 128
LR        = 5e-4
TARGETS   = ['energy_kcal','protein_g','fat_g','carb_g']
MIN_CLASS = 20
MOL_DIM   = 64    # mol embedding dim
FOOD_DIM  = 128   # food embedding dim

# ── Load data ─────────────────────────────────────────────────────────────────
print("Loading data...")
mat_full = sparse.load_npz(f"{DATA}/feature_matrix_filtered.npz").tocsr()

labels = []
with open(f"{DATA}/food_samples_labels.tsv") as f:
    for row in csv.DictReader(f, delimiter='\t'): labels.append(row)

all_features = []
with open(f"{DATA}/feature_matrix_features.txt") as f:
    for row in csv.DictReader(f, delimiter='\t'): all_features.append(row)

freq_mask = np.load(f"{DATA}/feature_freq_mask.npy")
features  = [all_features[i] for i in range(len(all_features)) if freq_mask[i]]
is_known  = np.array([f['library_id'] not in ('N/A','','nan') for f in features], dtype=bool)
freq      = np.asarray(mat_full.sum(axis=0)).ravel()

# select top-TOP_MOL molecules (mix known + dark by frequency)
top_mol_idx = np.argsort(freq)[::-1][:TOP_MOL]
mat = mat_full[:, top_mol_idx]   # (n_samples, TOP_MOL)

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
bad     = {'','not entered','not collected','not provided'}
g1_keep = {k for k,v in Counter(v for v in g1_raw if v not in bad).items() if v >= MIN_CLASS}

valid = [i for i, row in enumerate(labels)
         if g1_raw[i] in g1_keep and fe_raw[i] not in bad
         and (fn := row.get('filename','')) in nutr
         and not all(np.isnan(nutr[fn].get(t, np.nan)) for t in TARGETS)]

print(f"  Valid samples: {len(valid)}, mol nodes: {TOP_MOL}")

# adjacency for valid samples: (n_valid, TOP_MOL) binary
A = mat[valid, :].toarray().astype(np.float32)   # (N, M)

g1_vals = [g1_raw[i] for i in valid]; fe_vals = [fe_raw[i] for i in valid]
fnames  = [labels[i].get('filename','') for i in valid]
le_g1   = LabelEncoder(); y_g1 = le_g1.fit_transform(g1_vals)
le_fe   = LabelEncoder(); y_fe = le_fe.fit_transform(fe_vals)
cw_g1   = compute_class_weight('balanced', classes=le_g1.classes_, y=g1_vals)
cw_fe   = compute_class_weight('balanced', classes=le_fe.classes_, y=fe_vals)
weight_g1 = torch.tensor(cw_g1, dtype=torch.float32)
weight_fe = torch.tensor(cw_fe, dtype=torch.float32)

Y_nutr = np.full((len(valid), len(TARGETS)), np.nan, dtype=np.float32)
for j, fn in enumerate(fnames):
    if fn in nutr:
        for k, t in enumerate(TARGETS): Y_nutr[j,k] = nutr[fn].get(t, np.nan)

# ── GCN Model ─────────────────────────────────────────────────────────────────
class BipartiteGCN(nn.Module):
    """
    Simplified bipartite GCN on food-molecule graph.
    Each food node aggregates its mol neighbours; each mol node has a learnable embedding.
    Two message-passing rounds, then food representation goes to task heads.
    """
    def __init__(self, n_mol, n_g1, n_fe, n_reg):
        super().__init__()
        # Learnable mol embeddings
        self.mol_emb = nn.Embedding(n_mol, MOL_DIM)

        # Round 1: food ← mol aggregate
        self.fc1 = nn.Sequential(
            nn.Linear(MOL_DIM, FOOD_DIM), nn.ReLU(),
        )
        # Round 2: update food representation
        self.fc2 = nn.Sequential(
            nn.Linear(FOOD_DIM, FOOD_DIM), nn.BatchNorm1d(FOOD_DIM), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(FOOD_DIM, 128),      nn.BatchNorm1d(128),       nn.ReLU(),
        )
        self.head_g1  = nn.Linear(128, n_g1)
        self.head_fe  = nn.Linear(128, n_fe)
        self.head_reg = nn.Linear(128, n_reg)

    def forward(self, adj):
        # adj: (B, M) binary float
        mol_all = self.mol_emb.weight   # (M, mol_dim)
        # weighted sum of mol embeddings (degree-normalised)
        deg = adj.sum(dim=1, keepdim=True).clamp(min=1)          # (B,1)
        h_food = torch.mm(adj, mol_all) / deg                    # (B, mol_dim)
        h1 = self.fc1(h_food)                                    # (B, food_dim)
        h2 = self.fc2(h1)                                        # (B, 128)
        return self.head_g1(h2), self.head_fe(h2), self.head_reg(h2)

# ── Train one fold ─────────────────────────────────────────────────────────────
def train_fold(A_tr, y_g1_tr, y_fe_tr, Y_nutr_tr,
               A_val, y_g1_val, y_fe_val, Y_nutr_val):
    nm = np.nanmean(Y_nutr_tr, axis=0); ns = np.nanstd(Y_nutr_tr, axis=0) + 1e-8
    Yn_tr = (Y_nutr_tr - nm) / ns

    at   = torch.tensor(A_tr,  dtype=torch.float32)
    av   = torch.tensor(A_val, dtype=torch.float32)
    ynt  = torch.tensor(np.nan_to_num(Yn_tr, nan=0.0), dtype=torch.float32)
    mask_tr = torch.tensor(~np.isnan(Y_nutr_tr), dtype=torch.float32)

    ds = TensorDataset(at,
                       torch.tensor(y_g1_tr, dtype=torch.long),
                       torch.tensor(y_fe_tr, dtype=torch.long),
                       ynt, mask_tr)
    loader = DataLoader(ds, batch_size=BATCH, shuffle=True)

    model = BipartiteGCN(TOP_MOL, len(le_g1.classes_), len(le_fe.classes_), len(TARGETS))
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    ce_g1 = nn.CrossEntropyLoss(weight=weight_g1)
    ce_fe = nn.CrossEntropyLoss(weight=weight_fe)
    mse   = nn.MSELoss(reduction='none')

    for _ in range(EPOCHS):
        model.train()
        for ab, yg1b, yfeb, ynb, mb in loader:
            opt.zero_grad()
            og1, ofe, oreg = model(ab)
            l = ce_g1(og1,yg1b) + ce_fe(ofe,yfeb) + 0.5*(mse(oreg,ynb)*mb).sum()/(mb.sum()+1e-8)
            l.backward(); opt.step()
        sch.step()

    model.eval()
    with torch.no_grad(): og1v, ofev, oregv = model(av)
    pg1  = og1v.argmax(1).numpy(); pfe = ofev.argmax(1).numpy()
    preg = oregv.numpy() * ns + nm

    acc_g1 = accuracy_score(y_g1_val, pg1); f1_g1 = f1_score(y_g1_val, pg1, average='macro', zero_division=0)
    acc_fe = accuracy_score(y_fe_val, pfe); f1_fe = f1_score(y_fe_val, pfe, average='macro', zero_division=0)
    r2s, rmses = [], []
    for k in range(len(TARGETS)):
        mask = ~np.isnan(Y_nutr_val[:,k])
        if mask.sum() > 10:
            r2s.append(r2_score(Y_nutr_val[mask,k], preg[mask,k]))
            rmses.append(np.sqrt(mean_squared_error(Y_nutr_val[mask,k], preg[mask,k])))
        else: r2s.append(np.nan); rmses.append(np.nan)
    return acc_g1, f1_g1, acc_fe, f1_fe, r2s, rmses

# ── 5-fold CV ─────────────────────────────────────────────────────────────────
print("Running 5-fold CV (Bipartite GCN)...")
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
res_g1_acc, res_g1_f1, res_fe_acc, res_fe_f1 = [], [], [], []
res_r2 = [[] for _ in TARGETS]; res_rmse = [[] for _ in TARGETS]

for fold, (tr_idx, val_idx) in enumerate(kf.split(A, y_g1)):
    print(f"  Fold {fold+1}/5...", end=' ', flush=True)
    a_g1, f_g1, a_fe, f_fe, r2s, rmses = train_fold(
        A[tr_idx], y_g1[tr_idx], y_fe[tr_idx], Y_nutr[tr_idx],
        A[val_idx], y_g1[val_idx], y_fe[val_idx], Y_nutr[val_idx])
    res_g1_acc.append(a_g1); res_g1_f1.append(f_g1)
    res_fe_acc.append(a_fe); res_fe_f1.append(f_fe)
    for k in range(len(TARGETS)): res_r2[k].append(r2s[k]); res_rmse[k].append(rmses[k])
    print(f"g1_acc={a_g1:.3f} f1={f_g1:.3f} r2_energy={r2s[0]:.3f}")

out_path = f"{OUT}/gnn_results.tsv"
with open(out_path, 'w', newline='') as f:
    w = csv.writer(f, delimiter='\t')
    w.writerow(['task','model','n_samples','metric','mean','std'])
    for task, accs, f1s in [('Group1_broad', res_g1_acc, res_g1_f1),
                              ('Fermented_binary', res_fe_acc, res_fe_f1)]:
        w.writerow([task,'BipartiteGCN',len(valid),'accuracy',f"{np.mean(accs):.4f}",f"{np.std(accs):.4f}"])
        w.writerow([task,'BipartiteGCN',len(valid),'f1_macro', f"{np.mean(f1s):.4f}", f"{np.std(f1s):.4f}"])
    for k,t in enumerate(TARGETS):
        r2v=[v for v in res_r2[k] if not np.isnan(v)]; rmv=[v for v in res_rmse[k] if not np.isnan(v)]
        w.writerow([t,'BipartiteGCN',len(valid),'r2',  f"{np.mean(r2v):.4f}",f"{np.std(r2v):.4f}"])
        w.writerow([t,'BipartiteGCN',len(valid),'rmse',f"{np.mean(rmv):.4f}",f"{np.std(rmv):.4f}"])

print(f"\nSaved: {out_path}")
print(f"Group1   acc={np.mean(res_g1_acc):.4f}±{np.std(res_g1_acc):.4f}  f1={np.mean(res_g1_f1):.4f}±{np.std(res_g1_f1):.4f}")
print(f"Fermented acc={np.mean(res_fe_acc):.4f}±{np.std(res_fe_acc):.4f}  f1={np.mean(res_fe_f1):.4f}±{np.std(res_fe_f1):.4f}")
for k,t in enumerate(TARGETS):
    r2v=[v for v in res_r2[k] if not np.isnan(v)]
    print(f"{t:15s} R²={np.mean(r2v):.4f}±{np.std(r2v):.4f}")
