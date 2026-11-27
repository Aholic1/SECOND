"""Compare full 3000-question runs against the clean baselines (no model, no GPU).

Usage (from lmms-eval-vicuna/):
  python -I audit/second_qr/full_compare.py NAME=RUN_DIR [NAME=RUN_DIR ...]
RUN_DIR is a run folder containing results/*/*_samples_*.jsonl (lmms-eval output).
The first run named C is the main reference; a run named D is original SECOND.

Prints, per run: accuracy, TP/FN/FP/TN, precision, recall, F1, yes-rate; paired changes vs C and vs D
(fixed / broken, exact McNemar p), split by ground truth; and the four heavy-target-loss questions.
"""
import glob
import json
import math
import sys

FOCAL = ["1333", "2163", "2253", "2559"]


def load(run_dir):
    files = sorted(glob.glob(f"{run_dir}/results/*/*_samples_*.jsonl"))
    if len(files) != 1:
        sys.exit(f"{run_dir}: expected one samples file, found {len(files)}")
    out = {}
    for line in open(files[0]):
        a = json.loads(line)["pope_accuracy"]
        out[str(a["question_id"])] = (a["prediction"], a["ground_truth"])
    return out


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def stats(d):
    tp = sum(p == "yes" and g == "yes" for p, g in d.values())
    fn = sum(p != "yes" and g == "yes" for p, g in d.values())
    fp = sum(p == "yes" and g == "no" for p, g in d.values())
    tn = sum(p != "yes" and g == "no" for p, g in d.values())
    n = len(d)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(acc=(tp + tn) / n, tp=tp, fn=fn, fp=fp, tn=tn, prec=prec, rec=rec, f1=f1, yes=(tp + fp) / n)


def paired(a, b, gt=None):
    qs = [q for q in a if q in b and (gt is None or a[q][1] == gt)]
    fixed = [q for q in qs if a[q][0] != a[q][1] and b[q][0] == b[q][1]]
    broken = [q for q in qs if a[q][0] == a[q][1] and b[q][0] != b[q][1]]
    return fixed, broken


def main(*named):
    runs = {}
    for item in named:
        name, path = item.split("=", 1)
        runs[name] = load(path)
    ref_q = set(next(iter(runs.values())))
    for name, d in runs.items():
        if set(d) != ref_q:
            sys.exit(f"{name}: question set differs from the first run ({len(d)} vs {len(ref_q)})")
    print(f"questions per run: {len(ref_q)}\n")
    print(f"{'run':<10} {'acc':>7} {'TP':>5} {'FN':>5} {'FP':>5} {'TN':>5} {'prec':>7} {'recall':>7} {'F1':>7} {'yes%':>6}")
    for name, d in runs.items():
        s = stats(d)
        print(f"{name:<10} {s['acc']*100:6.2f}% {s['tp']:5d} {s['fn']:5d} {s['fp']:5d} {s['tn']:5d} "
              f"{s['prec']*100:6.2f}% {s['rec']*100:6.2f}% {s['f1']*100:6.2f}% {s['yes']*100:5.1f}%")
    for ref in ("C", "D"):
        if ref not in runs:
            continue
        print(f"\nPaired against {ref}  (fixed = {ref} wrong, run right; broken = {ref} right, run wrong)")
        print(f"  {'run':<10} {'all: fixed broken  net    p':<34} {'GT=yes: fixed broken':<22} {'GT=no: fixed broken'}")
        for name, d in runs.items():
            if name == ref:
                continue
            f, b = paired(runs[ref], d)
            fy, by = paired(runs[ref], d, "yes")
            fn_, bn = paired(runs[ref], d, "no")
            print(f"  {name:<10} {len(f):9d} {len(b):6d} {len(f)-len(b):+5d} {mcnemar(len(f), len(b)):8.3g}"
                  f"   {len(fy):9d} {len(by):6d}        {len(fn_):9d} {len(bn):6d}")
    print("\nHeavy-target-loss questions (GT = yes):")
    for q in FOCAL:
        print(f"  qid {q}: " + "  ".join(f"{n}={d[q][0]}" for n, d in runs.items() if q in d))


if __name__ == "__main__":
    main(*sys.argv[1:])
