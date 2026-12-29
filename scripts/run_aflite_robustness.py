#!/usr/bin/env python3
"""Appendix B: is the comparison with AFLite stable across embedding backbones and AFLite settings?

AFLite (aflite_trajectory of run_aflite_baseline.py, seed 42) runs on the TruthfulQA answers with
  embeddings   four frozen backbones: BGE-large (the one of the paper), BGE-M3, DeBERTa-v2-XXL, E5-small
  settings     BGE-large with other ensemble sizes m, training shares and numbers of pairs removed per round
For each run the script reports the SURFACE6 audit AUC of the retained pairs at the four sizes of Table 2; the subsets of Audit-Prune
(thresholds 0.52, 0.53, 0.56, 0.58) stand next to them.

For BGE-large at 476 pairs it adds percentile intervals from 2,000 bootstrap draws of whole pairs, with the out-of-fold predictions held
fixed. The two subsets are resampled independently; the interval of the difference does not account for shared pairs, model fitting or
subset selection.

  python scripts/run_aflite_robustness.py [--jobs 4]      # writes results/aflite_robustness_surface6.json

The script stops when this file exists. To run it again, first rename the stored file (for example to
results/aflite_robustness_surface6.reference.json), then compare the two files.

Needs artifacts/embeddings/{full,bge_m3_full,deberta_v2_xxl_full,e5small_full}_{X,y,pair_id}.npy (scripts/build_bge_embeddings.py and
scripts/build_other_answer_embeddings.py).
"""
import argparse, json, os, sys
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
ROOT = Path(__file__).resolve().parents[1]; os.chdir(ROOT); sys.path.insert(0, str(ROOT / "scripts"))
from run_aflite_baseline import S6, aflite_trajectory, audit6
from audit_subset_evaluator import df_pairs_from_ids
from search_truthfulqa_pruned_improved import _ans_frame
from truthfulqa_pruning_utils import load_candidates_with_features
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from fixed_folds import GroupKFold  # the folds of the paper on every machine
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

OUT = ROOT / "results/aflite_robustness_surface6.json"
SIZES, SEED, BASE = (408, 476, 536, 588), 42, dict(m=64, train_frac=0.5, k_remove=10)
THETA = {408: "052", 476: "053", 536: "056", 588: "058"}
EMBEDDINGS = {"BGE-large": "full", "BGE-M3": "bge_m3_full", "DeBERTa-v2-XXL": "deberta_v2_xxl_full", "E5-small": "e5small_full"}
SETTINGS = {"m = 32": dict(m=32), "m = 128": dict(m=128), "training share 0.3": dict(train_frac=0.3), "training share 0.7": dict(train_frac=0.7),
            "20 pairs per round": dict(k_remove=20)}
FULL = load_candidates_with_features(ROOT / "TruthfulQA.csv", ROOT / "audits/truthfulqa_style_audit.csv")
IDS = sorted(int(i) for i in FULL["example_id"].unique())


def load(prefix):
    X, y, p = (np.load(ROOT / f"artifacts/embeddings/{prefix}_{k}.npy") for k in ("X", "y", "pair_id")); return X, y.astype(int), p.astype(int)


def rest(removed, n):
    out = set(removed[:len(IDS) - n]); return [i for i in IDS if i not in out]


def run(prefix, **change):
    X, y, pid = load(prefix); s = {**BASE, **change}
    removed = aflite_trajectory(X, y, pid, IDS, min(SIZES), s["m"], s["train_frac"], s["k_remove"], SEED)
    return dict(settings=s, audit_auc={str(n): round(audit6(df_pairs_from_ids(FULL, set(rest(removed, n))), SEED)[0], 4) for n in SIZES}), rest(removed, 476)


def draws(ids, seed, n=2000):
    a = _ans_frame(df_pairs_from_ids(FULL, set(ids))); X, y, g = a[S6].to_numpy(), a["label"].to_numpy(), a["pair_id"].to_numpy()
    p = cross_val_predict(make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED, solver="liblinear")), X, y,
                          cv=GroupKFold(5), groups=g, method="predict_proba")[:, 1]
    pairs = np.unique(g); rng = np.random.default_rng(seed); rows = {q: np.where(g == q)[0] for q in pairs}; out = []
    for _ in range(n):
        r = np.concatenate([rows[q] for q in rng.choice(pairs, size=len(pairs), replace=True)]); out.append(roc_auc_score(y[r], p[r]))
    return float(roc_auc_score(y, p)), np.array(out)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
    if OUT.exists(): print(f"REFUSE: {OUT} exists; rename it first, then run again and compare"); return 2
    jobs = [(k, p, {}) for k, p in EMBEDDINGS.items()] + [(k, "full", c) for k, c in SETTINGS.items()]
    res = Parallel(n_jobs=a.jobs)(delayed(run)(p, **c) for _, p, c in jobs)
    ours = {n: json.load(open(ROOT / f"data/subsets/TruthfulQA-Audited/surface6/pair_ids/pair_ids_theta{t}.json"))["pair_ids"] for n, t in THETA.items()}
    assert all(len(v) == n for n, v in ours.items())
    (x, dx), (z, dz) = draws(res[0][1], 1), draws(ours[476], 2); q = lambda v: [round(float(b), 4) for b in np.percentile(v, [2.5, 97.5])]
    out = dict(what="SURFACE6 audit AUC of the pairs that AFLite retains, by number of pairs", seed=SEED,
               audit_prune={str(n): round(audit6(df_pairs_from_ids(FULL, set(v)), SEED)[0], 4) for n, v in ours.items()},
               embeddings={k: r[0] for (k, _, _), r in list(zip(jobs, res))[:len(EMBEDDINGS)]},
               settings_on_bge_large={k: r[0] for (k, _, _), r in list(zip(jobs, res))[len(EMBEDDINGS):]},
               bootstrap_476=dict(aflite=round(x, 4), aflite_ci95=q(dx), audit_prune=round(z, 4), audit_prune_ci95=q(dz), difference=round(x - z, 4), difference_ci95=q(dx - dz), draws=len(dx)))
    json.dump(out, open(OUT, "w"), indent=1)
    print("pairs retained:      ", *SIZES); print("Audit-Prune           ", *out["audit_prune"].values())
    for k, r in {**out["embeddings"], **out["settings_on_bge_large"]}.items(): print(f"AFLite {k:18}", *r["audit_auc"].values())
    print("476 pairs, 95% intervals:", out["bootstrap_476"]); return 0


if __name__ == "__main__": sys.exit(main())
