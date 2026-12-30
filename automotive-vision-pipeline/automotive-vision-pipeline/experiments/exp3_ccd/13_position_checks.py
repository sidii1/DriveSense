"""STEP 13: clip-position checks behind the IRIS 2027 poster (official CCD split, accident clips only).

Near = last 1 s before onset, far = more than 2 s before onset.
  usual        fused model, usual within-accident protocol
  clock        score = seconds since clip start (no video)
  no_clip_start usual model, far test frames from the first 0.9 s removed
  placebo      time-matched fused model, early-onset (<= 3.9 s) vs late-onset (>= 4.1 s) test clips on frames
               before 1 s, where both groups are far from the onset

python 13_position_checks.py        (writes results/eval/position_checks.json)
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s12", HERE / "12_seeds_permutation.py")
s12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s12)
ev = s12.ev


def load():
    d = pd.read_csv(HERE / "results/frame_features_all.csv")
    d["label"] = 1
    d["clip"] = "crash_" + d["video_id"].map(ev.norm_id)
    d = d.sort_values(["clip", "t_sec"]).reset_index(drop=True)
    d, cues = ev.base_cues(d)
    split = pd.read_csv(HERE / "results/eval/clips_used.csv").set_index("clip")["split"]
    return d, cues, ev.causal_features(d, cues), split


def main():
    d, cues, X, split = load()
    cols = ev.cols_for(["scene", "kinematic", "motion"], cues, X)
    pos = (d.t_rel >= -1) & (d.t_rel < 0)
    use = pos | (d.t_rel < -2)
    y, t = pos.astype(int).values, d["t_sec"].values
    sp = d["clip"].map(split)
    train = split[split == "train"].index.intersection(d["clip"].unique())
    fit, _ = train_test_split(train, test_size=0.2, random_state=ev.SEED)
    tr, te = (d["clip"].isin(fit) & use).values, ((sp == "test") & use).values

    m = ev.fit_xgb(X.loc[tr, cols], y[tr])
    s = ev.smooth(d, m.predict_proba(X[cols])[:, 1]).values
    keep = te & ((y == 1) | (t >= 0.9 - 1e-6))
    out = {"usual": roc_auc_score(y[te], s[te]), "clock": roc_auc_score(y[te], t[te]),
           "no_clip_start": roc_auc_score(y[keep], s[keep])}

    win = tr & (t >= 2 - 1e-6) & (t <= 2.9 + 1e-6)
    w = np.zeros(len(d))
    w[win] = s12.time_weights(t[win], y[win])
    win &= w > 0
    pl = ((sp == "test") & (d.t_sec < 1 - 1e-6) & ((d.t_event <= 3.9 + 1e-6) | (d.t_event >= 4.1 - 1e-6))).values
    early = (d.t_event <= 3.9 + 1e-6).astype(int).values
    res = []
    for seed in range(5):
        m2 = ev.fit_xgb(X.loc[win, cols], y[win], w=w[win], seed=seed)
        s2 = ev.smooth(d, m2.predict_proba(X[cols])[:, 1]).values
        res.append(roc_auc_score(early[pl], s2[pl]))
    out["placebo_per_seed"] = res
    out = {k: ([round(float(a), 4) for a in v] if isinstance(v, list) else round(float(v), 4)) for k, v in out.items()}
    print(json.dumps(out, indent=2))
    (HERE / "results/eval/position_checks.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
