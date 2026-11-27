"""Evaluate the QR score maps saved via SECOND_QR_DUMP_DIR (no model, no GPU).

Usage (from lmms-eval-vicuna/):
  python -I audit/second_qr/qr_eval.py <qr_dump_dir> <run artifacts dir> <enhanced_features.jsonl>

Per source stage it prints
  * AUC target > non-target content of the QR score (legacy SECOND: 0.60 / 0.78 / 0.85);
  * same-image correlation of the score across different questions (legacy: 1.000 / 0.98 / 0.98;
    lower = the selection now depends on the question);
  * share of GT=yes questions that lose >=1 / >50% of their target cells at that transition.
"""
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

STAGES = [("-2", "-1"), ("-1", "0"), ("0", "1")]


def auc(pos, neg):
    if pos.size == 0 or neg.size == 0:
        return None
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(allv.size)
    sv = allv[order]
    i = 0
    while i < sv.size:
        j = i
        while j + 1 < sv.size and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return (ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size)


def target_cells(n, canvas, pad, bbox, min_frac):
    x, y, w, h = bbox
    x, y, s = x + pad["left"], y + pad["top"], canvas / n
    c0 = np.arange(n) * s
    ox = np.clip(np.minimum(c0 + s, x + w) - np.maximum(c0, x), 0, None) / s
    oy = np.clip(np.minimum(c0 + s, y + h) - np.maximum(c0, y), 0, None) / s
    return np.outer(oy, ox) > min_frac


def main(dump_dir, artifacts, feats_path):
    feats = {json.loads(l)["question_id"]: json.loads(l) for l in open(feats_path)}
    meta = {}
    for sj in Path(artifacts).rglob("sample.json"):
        if sj.stat().st_size:
            s = json.loads(sj.read_text())
            meta[str(s["question_id"])] = s
    res = {a: {"auc": [], "any": 0, "most": 0, "n_yes": 0} for a, _ in STAGES}
    by_img = defaultdict(list)
    n = 0
    for qdir in sorted(Path(dump_dir).iterdir()):
        qid = qdir.name
        if qid not in meta or qid not in feats:
            continue
        n += 1
        s, f = meta[qid], feats[qid]
        canvas, pad = s["image_transform"]["model_input_size"]["width"], s["image_transform"]["padding"]
        maps = {}
        for a, b in STAGES:
            p = qdir / f"token_000_stage_{a}_to_{b}.npz"
            if not p.exists():
                continue
            z = np.load(p)
            score, keep, cand = z["qr_score"], z["qr_keep"] > 0.5, (z["observed"] > 0.5) & (z["content"] > 0.5)
            maps[a] = (score, cand)
            if s["ground_truth"] == "yes" and f.get("target_bbox"):
                g = score.shape[0]
                tc = target_cells(g, canvas, pad, list(f["target_bbox"]), 0.5) & cand
                nt = cand & ~target_cells(g, canvas, pad, list(f["target_bbox"]), 0.0)
                v = auc(score[tc], score[nt])
                if v is not None and score[cand].std() > 0:
                    res[a]["auc"].append(v)
                tall = target_cells(g, canvas, pad, list(f["target_bbox"]), 0.0) & (z["content"] > 0.5)
                if tall.any():
                    lost = (~keep & tall).sum() / tall.sum()
                    res[a]["n_yes"] += 1
                    res[a]["any"] += int(lost > 0)
                    res[a]["most"] += int(lost > 0.5)
        by_img[f["image_id"]].append(maps)
    print(f"questions with QR dumps: {n}")
    for a, b in STAGES:
        r = res[a]
        cors = []
        for group in by_img.values():
            for m1, m2 in combinations(group, 2):
                if a in m1 and a in m2:
                    both = m1[a][1] & m2[a][1]
                    x, y = m1[a][0][both], m2[a][0][both]
                    if x.size > 2 and x.std() > 0 and y.std() > 0:
                        cors.append(np.corrcoef(x, y)[0, 1])
        auc_s = f"{np.mean(r['auc']):.3f} (n={len(r['auc'])})" if r["auc"] else "n/a"
        cor_s = f"{np.mean(cors):.3f} (pairs={len(cors)})" if cors else "n/a"
        loss = (f"{r['any']}/{r['n_yes']} lose any, {r['most']}/{r['n_yes']} lose >50%" if r["n_yes"] else "n/a")
        print(f"  {a:>2} -> {b:>2}: AUC target>non-target {auc_s} | same-image cross-question r {cor_s} | targets: {loss}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
