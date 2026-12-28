"""Independent numpy evaluation: own ground truth from the SQUIDLE+ poses, Recall@K, precision-recall area, verdict."""
import argparse
import os

import numpy as np
import pandas as pd

import demo

PAPER = {"megaloc": (9.5, 25.6, 36.5), "cricavpr": (9.3, 23.4, 33.5), "cosplace": (6.9, 21.2, 31.4),
         "mixvpr": (7.5, 19.8, 29.9), "netvlad": (4.6, 14.7, 23.8)}
KS = (1, 5, 10)


def poses(folder):
    """Latitude and longitude of every image, in the order of rgb.txt (the order of the similarity matrix)."""
    table = pd.read_csv(demo.CSV)
    table.index = table["path_best"].str.rsplit("/", n=1).str[1]
    with open(os.path.join(demo.BENCH, demo.NAME, folder, "rgb.txt"), encoding="utf-8") as f:
        names = [line.split("rgb/")[1].strip() for line in f if line.strip()]
    return np.radians(table.loc[names, ["pose.lat", "pose.lon"]].to_numpy())


def distances(db, query):
    dlat = db[:, None, 0] - query[None, :, 0]
    dlon = db[:, None, 1] - query[None, :, 1]
    a = np.sin(dlat / 2) ** 2 + np.cos(db[:, None, 0]) * np.cos(query[None, :, 0]) * np.sin(dlon / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def recalls(sim, positive):
    valid = positive.any(axis=0)
    order = np.argsort(-sim[:, valid], axis=0, kind="stable")[:max(KS)]
    hits = np.take_along_axis(positive[:, valid], order, axis=0)
    return [100 * hits[:k].any(axis=0).mean() for k in KS]


def average_precision(sim, positive):
    """Area under the best-single-match precision-recall curve; also the final precision (= recall)."""
    valid = positive.any(axis=0)
    best = sim[:, valid].argmax(axis=0)
    column = np.arange(valid.sum())
    right = positive[:, valid][best, column]
    right = right[np.argsort(-sim[:, valid][best, column], kind="stable")]
    precision = np.cumsum(right) / np.arange(1, len(right) + 1)
    return 100 * float((precision * right).sum() / len(right)), 100 * float(right.mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stride", type=int, default=15)
    stride = parser.parse_args().stride
    dist = distances(poses(demo.DBS), poses(demo.QUERY))
    upstream = np.load(demo.gt_file(demo.NAME))
    positive = dist <= demo.RADIUS
    print(f"database {dist.shape[0]}, queries {dist.shape[1]}, with a positive {positive.any(axis=0).sum()}, "
          f"mean positives {positive.sum(axis=0)[positive.any(axis=0)].mean():.1f}; max |own - upstream GT| "
          f"{np.abs(dist - upstream).max():.4f} m, labels that differ {(positive != (upstream <= demo.RADIUS)).sum()}")
    n_db, count = dist.shape[0], positive.sum(axis=0)[positive.any(axis=0)]
    chance = []
    for k in KS:
        miss = np.ones(len(count))
        for i in range(k):
            miss *= np.clip(n_db - count - i, 0, None) / (n_db - i)
        chance.append(100 * (1 - miss).mean())
    print("random (exact)  " + "  ".join(f"R@{k} {v:5.1f}" for k, v in zip(KS, chance)))
    ok_a, ok_b, r10 = True, True, {}
    for method, paper in PAPER.items():
        path = demo.sim_file(demo.NAME, method)
        if not os.path.exists(path):
            print(f"{method:15s} not run")
            continue
        sim = np.load(path)
        ours = recalls(sim, positive)
        everyone = [r * positive.any(axis=0).mean() for r in ours]
        within = all(abs(o - p) <= t for o, p, t in zip(ours, paper, (2.0, 3.0, 3.0)))
        ok_a &= within
        ok_b &= all(o > c for o, c in zip(ours, chance))
        r10[method] = ours[2]
        print(f"{method:15s} " + "  ".join(f"R@{k} {o:5.1f} (paper {p:4.1f})" for k, o, p in zip(KS, ours, paper))
              + f"  within tolerance: {within}; over all queries " + "/".join(f"{e:.1f}" for e in everyone))
    order = sorted(r10, key=r10.get, reverse=True)
    ok_b &= bool(order) and order[0] == "megaloc" and (order[-1] == "netvlad" or "netvlad" not in r10)
    print("order by R@10: " + " > ".join(order))

    columns = np.arange(0, dist.shape[1], stride)
    sub, valid = positive[:, columns], positive[:, columns].any(axis=0)
    inliers = np.load(demo.sim_file(f"{demo.NAME}-S{stride}", "superpoint-hierarchical"))
    error = np.load(demo.sim_file(f"{demo.NAME}-S{stride}", "reprojection-error"))
    ap_m, r_m = average_precision(np.load(demo.sim_file(demo.NAME, "megaloc"))[:, columns], sub)
    ap_h, r_h = average_precision(inliers, sub)
    print(f"re-ranking of one query in {stride} ({len(columns)}, {valid.sum()} with a positive): "
          f"AP MegaLoc {ap_m:.1f} -> SuperPoint-H {ap_h:.1f}; R@1 {r_m:.1f} -> {r_h:.1f}")
    col = np.arange(len(columns))
    precision = {}
    for label, best in (("smallest error, as evaluate.py", np.where(error > 0, error, np.inf).argmin(axis=0)),
                        ("most inliers, as the paper's text", inliers.argmax(axis=0))):
        kept = valid & (error[best, col] > 0) & (error[best, col] <= 10)
        precision[label] = 100 * sub[best, col][kept].mean()
        print(f"10-pixel filter, best match by {label}: {kept.sum()} kept, precision {precision[label]:.1f} % (paper 72 %)")
    best = np.where((error > 0) & (inliers >= 20), error, np.inf).argmin(axis=0)
    kept = valid & (error[best, col] > 0) & (error[best, col] <= 10) & (inliers[best, col] >= 20)
    print(f"  extra, not in the criterion: smallest error, only pairs with 20 matches or more: {kept.sum()} kept, "
          f"precision {100 * sub[best, col][kept].mean():.1f} %")
    ok_c = ap_h > ap_m and abs(precision["smallest error, as evaluate.py"] - 72) <= 12
    print(f"criterion A (Table II) {ok_a}, B (order) {ok_b}, C (re-ranking) {ok_c}; methods run {len(r10)}/5")
    print("[demo] RESULT: " + ("PASS" if ok_a and ok_b and ok_c and len(r10) == 5 else "FAIL"))


if __name__ == "__main__":
    main()
