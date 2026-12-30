"""STEP 14: clock-only baseline on CCD, DoTA and A3D. Run on 29 Dec 2026, AFTER the IRIS 2027 paper was submitted.

Uses accident start times from the published annotations only: no video, no model. Score = seconds since clip start.
Near = last 1 s before onset, far = more than 2 s before onset; clips with no far frame are left out.
DoTA and A3D annotations are at 10 frames per second. The two share 44 source videos.

Get the annotations first:
  git clone https://github.com/MoonBlvd/Detection-of-Traffic-Anomaly.git
  git clone https://github.com/MoonBlvd/tad-IROS2019.git
python 14_clock_other_datasets.py --dota Detection-of-Traffic-Anomaly/dataset --a3d tad-IROS2019/datasets/A3D_labels.pkl
"""
import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent


class SafeUnpickler(pickle.Unpickler):
    """Allows only the NumPy types the A3D label file needs."""
    def find_class(self, module, name):
        core = getattr(np, "_core", None) or np.core
        if name in ("_reconstruct", "scalar") and module.endswith("multiarray"):
            return getattr(core.multiarray, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise pickle.UnpicklingError(f"blocked: {module}.{name}")


def frames(onset):
    t = np.arange(int(round(onset * 10))) / 10
    r = t - onset
    near, far = r >= -1 - 1e-9, r < -2 - 1e-9
    m = near | far
    return t[m], near[m].astype(int)


def clock(onsets, boot=500):
    clips = [f for f in map(frames, onsets) if len(set(f[1])) == 2]
    auc = lambda c: roc_auc_score(np.concatenate([f[1] for f in c]), np.concatenate([f[0] for f in c]))
    rng = np.random.default_rng(0)
    b = [auc([clips[i] for i in rng.integers(0, len(clips), len(clips))]) for _ in range(boot)]
    return {"clips": len(onsets), "clips_used": len(clips), "AUC": round(float(auc(clips)), 3),
            "ci": [round(float(v), 3) for v in np.percentile(b, [2.5, 97.5])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dota", required=True, help="folder with metadata_train.json and metadata_val.json")
    ap.add_argument("--a3d", required=True, help="A3D_labels.pkl")
    a = ap.parse_args()
    ccd = pd.read_csv(HERE / "results/frame_features_all.csv", usecols=["video_id", "t_event"])
    meta = {}
    for part in ("train", "val"):
        meta.update(json.loads((Path(a.dota) / f"metadata_{part}.json").read_text()))
    with open(a.a3d, "rb") as f:
        a3d = SafeUnpickler(f).load()
    hits = [np.flatnonzero(np.asarray(v["target"]).ravel() > 0) for v in a3d.values()]
    out = {"CCD": clock(ccd.groupby("video_id").t_event.first().values),
           "DoTA": clock([v["anomaly_start"] / 10 for v in meta.values()]),
           "A3D": clock([h[0] / 10 for h in hits if len(h)])}
    print(json.dumps(out, indent=2))
    (HERE / "results/eval/clock_other_datasets.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
