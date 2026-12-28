---
venue: IROS
year: 2025
repo: bev-gorry__underloc
url: https://github.com/bev-gorry/underloc
commit: c9f5a5a
paper: Image-Based Relocalization and Alignment for Long-Term Monitoring of Dynamic Underwater Environments
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, Dockerfile.dockerignore, docker/demo.py, docker/check.py, docker/sizes.py
base_image: python:3.12-slim-bookworm
gpu_required: "yes"
data: "downloaded: St Helens 2011 and 2013 from the public IMOS bucket (11973 images, about 3.2 GB, 0.8 GB after resizing) and about 2.6 GB of network weights"
demo: "Five VPR networks on the complete St Helens 2011-2013 pair, SuperPoint+LightGlue re-ranking of MegaLoc's top 10 on every 15th query, comparison with Table II"
run_command: "docker build -t osrr/bev-gorry__underloc:demo . && mkdir -p out && docker run --init --rm --gpus all --shm-size=1g --user $(id -u):$(id -g) -v $PWD/out:/data osrr/bev-gorry__underloc:demo"
result: partial
result_detail: "St Helens 2011-2013, complete (6518 queries, 5455 database images). R@1/5/10: MegaLoc 9.5/25.6/36.6 (paper 9.5/25.6/36.5), CricaVPR 9.2/23.4/33.5 (9.3/23.4/33.5), NetVLAD 4.6/14.8/23.8 (4.6/14.7/23.8), CosPlace 6.6/18.6/28.9 (6.9/21.2/31.4), MixVPR 11.3/24.1/33.8 (7.5/19.8/29.9). MixVPR misses the tolerance fixed before the runs; with 512 instead of the default 4096 dimensions it gives 7.4/19.7/29.9 (check made afterwards). Re-ranking on every 15th query: R@1 8.7 to 13.1, but the precision after the 10-pixel filter is 50 % (9 of 18 matches; paper 72 %), outside the tolerance. AnyLoc and the other datasets not run."
fixes: "one pinned environment instead of three unlocked pixi environments; wget and a writable trained_models folder for the weights; torch.hub trusted list written in advance; LaTeX text off in the figures; download in 8 threads"
image_size: 6.6 GB
build_minutes: 9
work_minutes: 220
date: "2026-12-27"
---

## Summary

The pipeline runs on a complete sequence pair of the paper, St Helens 2011-2013, with the authors' scripts unchanged. **Three of the five networks tested (MegaLoc, CricaVPR, NetVLAD) reproduce Table II within 0.1 points, and CosPlace is within our tolerance (up to 2.6 points lower). MixVPR is 3.8 to 4.3 points higher than the paper**; a check made afterwards gives the paper's numbers with 512-dimensional descriptors, while the code uses 4096.

Re-ranking with SuperPoint and LightGlue improves the best match, as the paper says, but we ran it on 435 of the 6518 queries only. The precision after the 10-pixel filter, 50 % on 18 matches, misses the tolerance; so few matches cannot confirm or refute the paper's 72 %. The demo therefore ends with `FAIL` against the criterion fixed before the runs.

**Later tests on a second computer** (section "Test of this branch") explain most of the differences: the paper used MixVPR with 512 dimensions and CosPlace with ResNet101 and 512, and with these sizes all five networks agree with Table II within 0.1 points. Re-ranking all queries gives nearly the curve of the paper; the precision after the filter is 56 %, or 71 % with a minimum of 20 matches.

## Repository

- Python scripts run through pixi. The networks come from the authors' fork of `VPR-methods-evaluation` and from LightGlue; both are cloned at run time. All weights are pretrained and public.
- Images are listed as URLs in `datasets/squidle_csv/`. The paper is DOI 10.1109/IROS60139.2025.11247445 (Crossref), arXiv 2503.04096.
- The paper's segmentation step (SAM2) cannot be run: `pixi.toml` calls `segmentation/segment.py`, which is not in the repository.

## Steps

1. **Choice of data.** St Helens is the only paper dataset within our 10 GB limit. Okinawa is about 47 GB. The four Eiffel Tower archives are 10.6 to 16.5 GB each. The host of the Tasman Fracture URLs (`d2q4jxtqdwwjno.cloudfront.net`) no longer resolves. The Okinawa demo pair (about 6 GB) would have passed the limit together with St Helens, and it is not a row of the paper.
2. **Roles and radius.** Query 2013, database 2011 (Fig. 2 colours; Fig. 4e axes end at 6517 and 5454, so the sequences are complete). Radius 3.0 m (Table I). The yaml files in the repository are for Okinawa and have 5 m.
3. **Criterion, written before the download and the build:** (A) R@1 within 2 points and R@5, R@10 within 3 points of Table II for all five networks; (B) by R@10 MegaLoc first, NetVLAD last, all above random; (C) on the same queries, re-ranking raises the area under the precision-recall curve above MegaLoc's, and the precision after the 10-pixel filter, as `evaluate.py` computes it, is 72 +- 12 %. The demo prints `PASS` only if all three hold.
4. **Fixes.** MixVPR stopped with `Permission denied: 'trained_models'` and NetVLAD with `No such file or directory: 'wget'`; both are fixed in the Dockerfile. The method list is run by `docker/demo.py`, because `run_all_methods.py` rewrites the yaml file and calls pixi.
5. **Download.** All 11973 images arrived. The authors' `download_images` does the resizing (640x480, JPEG); it was called from 8 threads, since one image takes about 2 s from Europe.
6. **Re-ranking subset.** A probe took 5.57 s per query, or 10 hours for all. By the rule in the criterion, every 15th query was used (435 queries, 312 with a positive; 36 minutes).
7. **Evaluation** with the authors' `evaluate.py` and with `docker/check.py`, which computes distances from the CSV poses and the recall itself. Ground truth labels are identical, and so is Recall@K.
8. **Check after the results (not part of the criterion):** MixVPR and CosPlace with other descriptor sizes.

## Result

St Helens 2011-2013, Recall in %, over the 4673 queries with at least one database image within 3 m:

| Method | R@1 ours / paper | R@5 ours / paper | R@10 ours / paper | Within tolerance |
| --- | --- | --- | --- | --- |
| MegaLoc | 9.5 / 9.5 | 25.6 / 25.6 | 36.6 / 36.5 | yes |
| CricaVPR | 9.2 / 9.3 | 23.4 / 23.4 | 33.5 / 33.5 | yes |
| NetVLAD | 4.6 / 4.6 | 14.8 / 14.7 | 23.8 / 23.8 | yes |
| CosPlace | 6.6 / 6.9 | 18.6 / 21.2 | 28.9 / 31.4 | yes |
| MixVPR | 11.3 / 7.5 | 24.1 / 19.8 | 33.8 / 29.9 | **no** |
| Random (exact) | 1.0 | 5.1 | 9.9 | |

Our order by R@10 is MegaLoc, MixVPR, CricaVPR, CosPlace, NetVLAD; in the paper MixVPR is fourth.

Other descriptor sizes, tried after seeing the table (R@1/R@5/R@10):

| Network | Result | Paper |
| --- | --- | --- |
| MixVPR, 512 | 7.4 / 19.7 / 29.9 | 7.5 / 19.8 / 29.9 |
| MixVPR, 128 | 4.9 / 16.7 / 26.8 | |
| CosPlace, ResNet50, 512 | 6.6 / 19.4 / 30.0 | 6.9 / 21.2 / 31.4 |
| CosPlace, ResNet18, 512 | 7.1 / 19.5 / 30.6 | |

The paper's MixVPR numbers are thus probably from the 512-dimensional model. `vpr/vpr.py` passes no size, so the fork's defaults apply (4096 for MixVPR; ResNet50 with 2048 for CosPlace). None of these CosPlace models gives the paper's numbers; ResNet101 with 512 dimensions, tried later, does (see "Test of this branch").

Re-ranking on every 15th query (312 with a positive):

| | MegaLoc | MegaLoc + SuperPoint | Paper |
| --- | --- | --- | --- |
| R@1 (%) | 8.7 | 13.1 | only a curve (Fig. 4e) |
| Area under the precision-recall curve (%) | 0.7 | 7.2 | only a curve (Fig. 4e) |
| Precision after the 10-pixel filter, `evaluate.py` | | 50 % (9 of 18; 95 % interval 26 to 74 %) | 72 % |
| Same, best match by number of matches (paper's text) | | 75 % (9 of 12; 43 to 95 %) | 72 % |

```
order by R@10: megaloc > mixvpr > cricavpr > cosplace > netvlad
criterion A (Table II) False, B (order) True, C (re-ranking) False; methods run 5/5
[demo] RESULT: FAIL
```

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/bev-gorry__underloc.git
cd bev-gorry__underloc
docker build -t osrr/bev-gorry__underloc:demo .
mkdir -p out
docker run --init --rm --gpus all --shm-size=1g --user "$(id -u):$(id -g)" -v "$PWD/out:/data" osrr/bev-gorry__underloc:demo
```

This runs all stages and takes several hours on a small GPU. Single stages (`fetch`, `groundtruth`, `vpr megaloc`, `rerank`, `merge`, `evaluate`, `check`) are in the header of the `Dockerfile`. We ran them one by one, not with the single command. A later test showed that the single command of that branch stops at the random baseline, because its figure needs LaTeX; this is repaired in the branch with this log. `--stride 1` re-ranks all queries, as in the paper.

## Limitations / notes

- One of the paper's five dataset pairs. AnyLoc was not tried (DINOv2 ViT-g, GPU of 6 GB). SuperPoint brute force has no St Helens value in the paper.
- **Two definitions of the filtered best match.** The paper takes the candidate with most matches and then discards errors above 10 pixels. `evaluate.py` takes the candidate with the smallest error, whatever its number of matches (10 or more).
- **Recall leaves out queries without a positive** (1845 of 6518), in the code but not in the paper's definition. Over all queries MegaLoc's R@10 is 26.2 %. The re-ranking script also skips those queries by looking at the ground truth, so its output is not that of a deployed system.
- `dataset_squidle.py` writes no `rgb.txt` or ground truth if all images of a sequence are already present; our download leaves the last image to it.
- Each network was run once. The hub code and weights of MegaLoc, CosPlace and CricaVPR are the current ones, not pinned.
- Times on a Quadro P3000 with 2 CPU cores at a load of about 3, for all images: MegaLoc 48 min, NetVLAD 14, CricaVPR 9, CosPlace 7, MixVPR 3. They are not comparable with Table III (RTX 4090).

## Reviewer note (2026-12-27)

Recomputed with separate code from the saved matrices and the CSV poses: the 4673 queries with a positive, all fifteen Recall@K values, MixVPR with 512 dimensions, R@1 of 13.1 after re-ranking, and 9 of 18 and 9 of 12 correct matches after the 10-pixel filter; all agree with the log. Confirmed in `evaluate.py`: matches are ranked by the inverse of the reprojection error, and queries without a positive are skipped.

## Test of this branch

Second computer: RTX 3090 (shared), 3 CPU cores, 24 GB, new download of all 11973 images and all weights, same image (6.6 GB, built in 6 minutes).

**Table II.** The fifteen Recall@K values of the first replication are the same here to 0.1 points (one rounding differs: CosPlace R@1 is 6.55). Over the 4673 queries with a positive:

| Network and size | R@1 / R@5 / R@10 | Paper |
| --- | --- | --- |
| MegaLoc | 9.52 / 25.57 / 36.57 | 9.5 / 25.6 / 36.5 |
| CricaVPR | 9.22 / 23.41 / 33.51 | 9.3 / 23.4 / 33.5 |
| NetVLAD | 4.60 / 14.74 / 23.75 | 4.6 / 14.7 / 23.8 |
| MixVPR 4096 (default of the released code) | 11.28 / 24.07 / 33.83 | 7.5 / 19.8 / 29.9 |
| **MixVPR 512** | **7.45 / 19.75 / 29.92** | 7.5 / 19.8 / 29.9 |
| CosPlace ResNet50 2048 (default of the released code) | 6.55 / 18.60 / 28.89 | 6.9 / 21.2 / 31.4 |
| CosPlace ResNet50 512 | 6.59 / 19.45 / 30.04 | |
| CosPlace VGG16 512 | 5.54 / 16.73 / 25.19 | |
| **CosPlace ResNet101 512** | **6.87 / 21.14 / 31.44** | 6.9 / 21.2 / 31.4 |
| CosPlace ResNet152 512 | 5.84 / 18.53 / 28.76 | |

- **The paper used other sizes than the released code: MixVPR with 512 dimensions, CosPlace with ResNet101 and 512.** Fig. 4e of the paper is vector graphics, so its curves can be read point by point. With these two sizes our precision-recall curves are the same as in the figure at all 100 thresholds (largest difference 0.04 points in recall; in precision 0.02 on average, at most 0.6). With the default sizes they are not.
- **Origin of the difference.** `vpr/vpr.py` passes no size. The default for MixVPR and CosPlace in `VPR-methods-evaluation` was 512 until its commit ac83164 (2 March 2025, "Set best performing dimensionality for each method"), which reached the authors' fork on 3 March 2025 (f5491c2). ResNet101 was never a default (it was ResNet50 before and after), so it was probably chosen by hand.
- The ResNet101 model was the fourth of five that we tried here. The agreement of the whole curve, not only of three numbers, makes a chance agreement very unlikely.
- `docker/sizes.py` repeats these runs. A copy of `vpr/vpr.py` that passes the two sizes gives identical similarity matrices.

**Re-ranking, every 15th query (the preset criterion).** R@1 8.7 to 11.5 (first computer 13.1), area under the curve 7.0 % (7.2 %). After the 10-pixel filter `evaluate.py` keeps 17 matches, 11 correct: 65 % (first computer: 9 of 18, 50 %). With the rule of the paper's text: 10 of 12, 83 % (9 of 12). So part C of the criterion passes here and failed on the first computer. **The result is still `FAIL`, because of MixVPR (part A).** On this computer the runs are repeatable: the pairs that are in both runs here have identical numbers of matches and errors. The two computers differ; we did not look for the cause.

**Re-ranking, all 6518 queries (extra run, not part of the criterion).** About 1.5 hours of a shared GPU, in 12 parts. What we expected was written down before.

| | Here | Paper |
| --- | --- | --- |
| R@1, MegaLoc | 9.5 | 9.5 |
| R@1 after re-ranking | 10.16 | 10.21 (end of the curve in Fig. 4e) |
| Area under the precision-recall curve | 5.12 % | 5.07 % (points of Fig. 4e) |
| Recall at a precision of at least 90 / 75 / 50 / 25 % | 2.9 / 3.9 / 4.6 / 5.5 | 2.8 / 3.9 / 4.4 / 5.6 |
| 10-pixel filter, `evaluate.py` (smallest error) | **110 of 198, 55.6 %** (95 % interval 49 to 62 %) | 72 % |
| 10-pixel filter, rule of the text (most matches) | 102 of 123, 82.9 % (75 to 89 %) | |
| `evaluate.py`, only pairs with 20 matches or more | 106 of 149, 71.1 % | |

- **We expected something else**: that the 72 % would agree with the rule of the text. It agrees with neither rule.
- **The crosses of Fig. 4e** give the image pairs of the paper: 108 green and 39 red, 73.5 % (the text says 72 %). For the other pairs the same count gives 38.9, 99.3 (Okinawa 2017-2018) and 22.1 %, as in the text. All 147 pairs are among MegaLoc's top 10 here, and the 108 green ones are correct in our ground truth too (within 2 images). 120 of them are also kept here with the rule of `evaluate.py`, and 100 with the rule of the text, so the figure was made with the rule of `evaluate.py`.
- **The likely reason is a minimum number of matches.** 43 of our 78 additional pairs are wrong ones with 10 to 19 matches, while only 2 of the paper's 147 pairs have fewer than 20 matches here (18 each). The released script has the limit 10. We found the value 20 on the first 2174 queries (31 of 43 correct) and wrote a prediction for the others: 90 to 125 pairs, 65 to 80 %. The other 4344 queries give 75 of 106, 70.8 %; with the limit 10 they give 77 of 137, 56.2 %. It remains a hypothesis: only the authors can confirm it.

**`dataset_squidle.py`.** With four images of each sequence already in place, the released script writes neither `rgb.txt` nor the ground truth. Without the `continue` in the branch "Images already downloaded" it writes all four files, and a second run leaves them unchanged.

**Tasman Fracture.** The host name of its images still had no DNS entry on 2026-12-28.

**Changes for this branch.** `docker/sizes.py` is new. `demo.py` has `DOWNLOAD_THREADS` (32 threads needed 70 minutes on our connection, where one image took 6 to 15 s) and, when it is started again, skips the networks and re-ranking parts that are finished. The criterion is unchanged. `check.py` prints one more line, for pairs with 20 matches or more. The first tests of the complete command found two errors in our `demo.py`, now repaired: it stopped at the random baseline (its figure needs LaTeX), and it stopped if all images were present but not their metadata.

**Final test**, image built from a fresh clone of this branch, the default command, 2 CPU cores. All images and most weights were already there, but not the metadata of the images. We stopped the command after 30 minutes and started it again; it continued with NetVLAD, the network that was interrupted. Total 45 minutes:

```
order by R@10: megaloc > mixvpr > cricavpr > cosplace > netvlad
re-ranking of one query in 15 (435, 312 with a positive): AP MegaLoc 0.7 -> SuperPoint-H 7.0; R@1 8.7 -> 11.5
10-pixel filter, best match by smallest error, as evaluate.py: 17 kept, precision 64.7 % (paper 72 %)
10-pixel filter, best match by most inliers, as the paper's text: 12 kept, precision 83.3 % (paper 72 %)
  extra, not in the criterion: smallest error, only pairs with 20 matches or more: 14 kept, precision 71.4 %
criterion A (Table II) False, B (order) True, C (re-ranking) True; methods run 5/5
[demo] RESULT: FAIL
```

**Limits used**: 2 or 3 CPU cores and 24 GB per container; the GPU was shared with other jobs, so the times are not comparable with Table III.

