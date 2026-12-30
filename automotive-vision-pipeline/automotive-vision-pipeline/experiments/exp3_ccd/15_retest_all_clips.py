"""STEP 15: time-matched retest on all 1,500 CCD accident clips. Run on 29 Dec 2026, AFTER the IRIS 2027 paper was submitted.

Five-fold cross-validation by clip, repeated five times. Every clip is scored by a model that did not train on it.
It includes the original test clips, so it is a larger retest and not an independent replication.

python 15_retest_all_clips.py       (about 4 minutes; writes results/eval/retest_all_clips.json)
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s13", HERE / "13_position_checks.py")
s13 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s13)
s12, ev = s13.s12, s13.ev


def main():
    d, cues, X, _ = s13.load()
    pos = ((d.t_rel >= -1) & (d.t_rel < 0)).values
    use = pos | (d.t_rel < -2).values
    y, t, clip = pos.astype(int), d["t_sec"].values, d["clip"].values
    win = use & (t >= 2 - 1e-6) & (t <= 2.9 + 1e-6)
    groups = {"Fused": ["scene", "kinematic", "motion"], "Kinematic": ["kinematic"], "Motion": ["motion"], "Scene": ["scene"]}
    sets = {k: ev.cols_for(g, cues, X) for k, g in groups.items()}
    sets["Box growth"] = [c for c in X if c.split("__")[0] in ("max_inv_ttc_path", "max_inv_ttc_all")]
    role = pd.Series(y[win], index=clip[win]).groupby(level=0).first()
    ids, W = role.index.values, np.flatnonzero(win)
    cw, yw, tw = clip[W], y[W], t[W]
    by = {k: np.flatnonzero(cw == k) for k in ids}
    rng = np.random.default_rng(0)
    boots = [np.concatenate([by[k] for k in rng.choice(ids, len(ids))]) for _ in range(1000)]
    out = {"near_clips": int(role.sum()), "far_clips": int((1 - role).sum()), "AUC": {}}
    for name, cols in sets.items():
        score = np.zeros(len(W))
        for rep in range(5):
            for a, b in StratifiedKFold(5, shuffle=True, random_state=rep).split(ids, role):
                m = win & np.isin(clip, ids[a])
                w = np.zeros(len(d))
                w[m] = s12.time_weights(t[m], y[m])
                m &= w > 0
                model = ev.fit_xgb(X.loc[m, cols], y[m], w=w[m], seed=rep)
                p = ev.smooth(d, model.predict_proba(X[cols])[:, 1]).values[W]
                k = np.isin(cw, ids[b])
                score[k] += p[k] / 5
        ci = np.percentile([s12.wauc(yw[i], score[i], tw[i]) for i in boots], [2.5, 97.5])
        out["AUC"][name] = {"AUC": round(float(s12.wauc(yw, score, tw)), 3), "ci": [round(float(c), 3) for c in ci]}
        print(name, out["AUC"][name], flush=True)
    (HERE / "results/eval/retest_all_clips.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
