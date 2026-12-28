"""Extra check, not part of the demo's criterion: Recall@K of a network with another backbone or descriptor size.

Run after the stages "fetch" and "groundtruth" of demo.py, for example:
    python docker/sizes.py mixvpr:ResNet50:512 cosplace:ResNet50:512
"""
import os
import subprocess
import sys

import numpy as np

import check
import demo


def main():
    positive = np.load(demo.gt_file(demo.NAME)) <= demo.RADIUS
    folder = os.path.join(demo.ROOT, "Baselines/VPR-methods-evaluation")
    images = [os.path.join(demo.BENCH, demo.NAME, name, "rgb") for name in (demo.DBS, demo.QUERY)]
    lines = []
    for spec in sys.argv[1:]:
        method, backbone, size = spec.split(":")
        out = os.path.join(demo.LOGS, "sizes", spec.replace(":", "_"))
        matrix = os.path.join(out, f"{method}_similarity_matrix.npy")
        if not os.path.exists(matrix):
            subprocess.run([sys.executable, "main.py", f"--log_dir={out}", f"--method={method}", f"--backbone={backbone}",
                            f"--descriptors_dimension={size}", f"--database_folder={images[0]}",
                            f"--queries_folder={images[1]}", "--no_labels"], cwd=folder, check=True)
        ours = check.recalls(np.load(matrix), positive)
        lines.append(f"[sizes] {spec:24s} " + "/".join(f"{v:.1f}" for v in ours)
                     + "   paper " + "/".join(f"{v:.1f}" for v in check.PAPER[method]))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
