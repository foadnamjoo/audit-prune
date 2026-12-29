#!/usr/bin/env python3
"""Table 6, the ablation at theta = 0.53 (not in arXiv v1), and the smallest audit AUC of the two simple baselines over all sizes.
Less than a minute; prints, writes nothing.

  Audit-Prune                the released TruthfulQA-476
  Audit-Prune, no add-back   the pairs left after the 403 removal steps, before the add-back pass
  Fixed-prefix               one fixed removal order, not refitted (reads the stored audit AUC of every prefix); no prefix reaches 0.53,
                             so its add-back pass never starts
  Rule cleaner               removes pairs in decreasing order of the negation imbalance: (neg_cnt + neg_lead) of the correct answer minus
                             the same sum of the incorrect answer; ties by pair id
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
import reproduce_truthfulqa476 as RP
from fixed_folds import GroupKFold  # the folds of the paper on every machine

files = sorted((RP.ROOT / "data/predictions").glob("model_predictions_*seed42*")) + [RP.ROOT / "data/predictions/model_predictions_pythia.csv"]
M = pd.concat([pd.read_csv(f) for f in files]).pivot_table(index="pair_id", columns="model_name", values="correct", aggfunc="first")
assert M.shape == (790, 14) and not M.isna().any().any()
af = RP.answer_frame(); X = af[RP.FEATS].to_numpy(float); y = af["label"].to_numpy(int); pair = af["pair_id"].to_numpy()


def audit(ids):
    """Accuracy at 0.5 and pooled AUC of the grouped 5-fold audit on these pairs."""
    m = np.isin(pair, list(ids))
    p = cross_val_predict(RP.pipe(), X[m], y[m], cv=GroupKFold(5), groups=pair[m], method="predict_proba")[:, 1]
    return float(((p >= 0.5) == y[m]).mean()), float(roc_auc_score(y[m], p))


def rho(ids):
    """Spearman correlation of the ranking of the 14 open-weight models with the ranking on all pairs."""
    return float(spearmanr(M.mean(0), M[M.index.isin(ids)].mean(0)).correlation)


everything = set(int(i) for i in pair)
ours = set(json.load(open(RP.RELEASED_MANIFEST))["pair_ids"]); no_add_back = everything - set(RP.RECORDED_ORDER[:403])
print("method                      N  add-back  accuracy  AUC     Spearman rho")
for name, ids in (("Audit-Prune", ours), ("Audit-Prune, no add-back", no_add_back)):
    acc, auc = audit(ids)
    print(f"{name:26} {len(ids)}  {len(ids - no_add_back):8}  {acc:.4f}    {auc:.4f}  {rho(ids):.4f}")

steps = json.load(open(RP.ROOT / "results" / "t5b_fixed_prefix_trajectory_surface6.json"))["trajectory"]
print(f"Fixed-prefix: smallest audit AUC {min(s['auc'] for s in steps):.4f}")
a = af.set_index(["pair_id", "label"]); s = a["neg_cnt"] + a["neg_lead"]
order = sorted(everything, key=lambda i: (-(s[(i, 1)] - s[(i, 0)]), i)); left = set(everything); best = (audit(left)[1], len(left))
for i in order[:-5]:                                                    # all sizes from 790 down to 5 pairs, one per fold
    left.discard(i); best = min(best, (audit(left)[1], len(left)))
print(f"Rule cleaner (negation imbalance): smallest audit AUC {best[0]:.4f} at N = {best[1]}")
