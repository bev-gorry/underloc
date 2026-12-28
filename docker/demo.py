"""Run the UnderLoc pipeline on St Helens 2011-2013 without pixi, using the unmodified upstream scripts."""
import argparse
import importlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("DATA_DIR", "/data")
BENCH = os.path.join(DATA, "SQUIDLE-VPR-BENCHMARK")
LOGS = os.path.join(DATA, "logs")
CSV = os.path.join(ROOT, "datasets/squidle_csv/collection-u2171-ST_HELENS-13764-d8d73a78e8b7c1fb20e1-dataframe.csv")
QUERY = "Tasmania201306_r20130611_015335_st_helens_15_elephant_rock_shallow_repeat_full_res"
DBS = "Tasmania201106_r20110612_045149_st_helens_03_elephant_rock_shallow_repeat_full_res"
METHODS = ["megaloc", "cricavpr", "cosplace", "mixvpr", "netvlad"]
THREADS = int(os.environ.get("DOWNLOAD_THREADS", "8"))
RADIUS = 3.0  # metres, Table I of the paper
NAME = "STHELENS"
HUB_REPOS = ["gmberton_MegaLoc", "gmberton_cosplace", "Lu-Feng_CricaVPR", "facebookresearch_dinov2"]


def run(script, *args):
    """Run an upstream script in its own folder, as the pixi tasks do."""
    folder = os.path.join(ROOT, os.path.dirname(script))
    subprocess.run([sys.executable, os.path.basename(script), *args], cwd=folder, check=True)


def config(dataset, method="megaloc"):
    os.makedirs(os.path.join(DATA, "yaml"), exist_ok=True)
    path = os.path.join(DATA, "yaml", f"{dataset}_{method}.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"benchmark": BENCH, "dataset": dataset, "log_path": LOGS, "visualize": False,
                        "vpr_method": method, "vpr_loc_radius": RADIUS, "vpr_similarity_threshold": 0.85,
                        "query_folder": QUERY, "dbs_folder": DBS}, f)
    return path


def plain_text_figures(module):
    """Import an upstream module and undo its usetex setting (no LaTeX in the image; figures only)."""
    sys.path.insert(0, ROOT)
    loaded = importlib.import_module(module)
    loaded.plt.rcParams["text.usetex"] = False
    return loaded


def fetch(_):
    """Download with upstream's download_images in several threads; upstream's main() then writes the metadata."""
    sys.path.insert(0, os.path.join(ROOT, "datasets"))
    squidle = importlib.import_module("dataset_squidle")
    df = pd.read_csv(CSV)
    df = df[df["path_best"].str.contains("Tasmania201106|Tasmania201306")]
    os.makedirs(DATA, exist_ok=True)
    pair_csv = os.path.join(DATA, "sthelens_2011_2013.csv")
    df.to_csv(pair_csv, index=False)
    for key, folder in (("Tasmania201106", DBS), ("Tasmania201306", QUERY)):
        rgb = os.path.join(BENCH, NAME, folder, "rgb")
        os.makedirs(rgb, exist_ok=True)
        # the last image is left to upstream's main(), which writes no metadata when all images are present
        part = df[df["path_best"].str.contains(key)]
        last, part = os.path.join(rgb, os.path.basename(part["path_best"].iloc[-1])), part.iloc[:-1]
        if os.path.exists(last) and not os.path.exists(os.path.join(BENCH, NAME, folder, "groundtruth.txt")):
            os.remove(last)
        with ThreadPoolExecutor(THREADS) as pool:
            list(pool.map(lambda i, p=part, r=rgb: squidle.download_images(p.iloc[i::THREADS], r, [640, 480]), range(THREADS)))
    path = os.path.join(DATA, "dataset.yaml")
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump({"csv_file": pair_csv, "dataset_path": os.path.join(BENCH, NAME), "resolution": "640,480"}, f)
    run("datasets/dataset_squidle.py", "--yaml_file", path)
    for folder in (DBS, QUERY):
        if not os.path.exists(os.path.join(BENCH, NAME, folder, "groundtruth.txt")):
            sys.exit(f"[demo] {folder} is not complete: start the stage fetch again")


def groundtruth(_):
    plain_text_figures("underloc_utilities").create_groundtruth(config(NAME))


def random_baseline(_):
    """The Monte Carlo baseline of vpr/vpr.py; it draws a figure, so it runs here with LaTeX turned off."""
    sys.argv = ["vpr.py", "--yaml_file", config(NAME, "random")]
    try:
        plain_text_figures("vpr.vpr").main()
    except SystemExit as end:  # upstream ends this method with exit(0)
        if end.code:
            raise


def vpr(args):
    if args.method == "random":
        random_baseline(args)
        return
    hub = os.path.join(os.environ.get("TORCH_HOME", os.path.join(DATA, "torch")), "hub")
    os.makedirs(hub, exist_ok=True)
    os.makedirs(os.path.join(DATA, "trained_models"), exist_ok=True)
    with open(os.path.join(hub, "trusted_list"), "w", encoding="utf-8") as f:
        f.write("\n".join(HUB_REPOS) + "\n")  # torch.hub would otherwise ask on the terminal
    run("vpr/vpr.py", "--yaml_file", config(NAME, args.method))


def gt_file(dataset):
    return os.path.join(BENCH, dataset, f"groundtruth_{QUERY}-{DBS}.npy")


def sim_file(dataset, method):
    suffix = "_K10" if method in ("superpoint-hierarchical", "reprojection-error") else ""
    return os.path.join(LOGS, dataset.lower(), method, f"{method}_similarity_matrix{suffix}.npy")


def save(path, array):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, array)


def query_subset(name, columns):
    """Make a dataset with some of the queries and the complete database (links, no copies)."""
    src, dst = os.path.join(BENCH, NAME), os.path.join(BENCH, name)
    os.makedirs(os.path.join(dst, QUERY), exist_ok=True)
    for link, target in ((os.path.join(dst, DBS), os.path.join("..", NAME, DBS)),
                         (os.path.join(dst, QUERY, "rgb"), os.path.join("..", "..", NAME, QUERY, "rgb"))):
        if not os.path.islink(link):
            os.symlink(target, link)
    with open(os.path.join(src, QUERY, "rgb.txt"), encoding="utf-8") as f:
        lines = f.read().splitlines()
    with open(os.path.join(dst, QUERY, "rgb.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines[c] for c in columns) + "\n")
    save(gt_file(name), np.load(gt_file(NAME))[:, columns])
    save(sim_file(name, "megaloc"), np.load(sim_file(NAME, "megaloc"))[:, columns])


def n_queries():
    return np.load(gt_file(NAME), mmap_mode="r").shape[1]


def probe(_):
    query_subset("PROBE", np.linspace(0, n_queries() - 1, 20).astype(int))
    run("featurematching/superpoint_hierarchical.py", "--yaml_file", config("PROBE"))


def rerank(args):
    name = f"{NAME}-S{args.stride}-C{args.chunk}"
    query_subset(name, np.arange(0, n_queries(), args.stride)[args.chunk::args.chunks])
    run("featurematching/superpoint_hierarchical.py", "--yaml_file", config(name))


def merge(args):
    name = f"{NAME}-S{args.stride}"
    columns = np.arange(0, n_queries(), args.stride)
    query_subset(name, columns)
    for method in ("superpoint-hierarchical", "reprojection-error"):
        full = None
        for chunk in range(args.chunks):
            part = np.load(sim_file(f"{name}-C{chunk}", method))
            if full is None:
                full = np.full((part.shape[0], len(columns)), np.nan)
            full[:, chunk::args.chunks] = part
        save(sim_file(name, method), full)


def evaluate(args):
    module = plain_text_figures("evaluate")
    for name in (NAME, f"{NAME}-S{args.stride}"):
        if os.path.exists(gt_file(name)):
            sys.argv = ["evaluate.py", "--yaml_file", config(name)]
            module.main()


def check(args):
    subprocess.run([sys.executable, os.path.join(ROOT, "docker/check.py"), "--stride", str(args.stride)], check=True)


def everything(args):
    fetch(args)
    groundtruth(args)
    random_baseline(args)
    for method in METHODS:
        args.method = method
        if not os.path.exists(sim_file(NAME, method)):  # finished in an earlier, interrupted run
            vpr(args)
    for chunk in range(args.chunks):
        args.chunk = chunk
        if not os.path.exists(sim_file(f"{NAME}-S{args.stride}-C{chunk}", "reprojection-error")):
            rerank(args)
    merge(args)
    evaluate(args)
    check(args)


STAGES = {"fetch": fetch, "groundtruth": groundtruth, "vpr": vpr, "probe": probe, "rerank": rerank,
          "merge": merge, "evaluate": evaluate, "check": check, "all": everything}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("method", nargs="?", default="megaloc", choices=["random", *METHODS])
    parser.add_argument("--stride", type=int, default=15, help="re-rank every n-th query (1 = all, as in the paper)")
    parser.add_argument("--chunk", type=int, default=0)
    parser.add_argument("--chunks", type=int, default=4)
    options = parser.parse_args()
    STAGES[options.stage](options)
