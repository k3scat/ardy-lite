"""Compare encoders: vector error, then paired motion R@3 loss against the original encoder.

python -m ardy_lite.report <set> [--ref teacher]
"""

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
MEAN = Path(__file__).with_name("mean.npy")  # average teacher vector over 2,764 motion prompts
CHECKPOINTS = {
    "soma60": "nvidia/ARDY-SOMA-RP-30FPS-Horizon60",
    "core40": "nvidia/ARDY-Core-RP-20FPS-Horizon40",
    "g1": "nvidia/ARDY-G1-RP-25FPS-Horizon52",
}


def projections():
    """{checkpoint: {root, body: [1024, 4096]}}: the only place text enters ARDY."""
    out = {}
    for name, repo in CHECKPOINTS.items():
        f = safe_open(f"{snapshot_download(repo)}/denoiser.safetensors", "pt")
        for k in f.keys():
            if m := re.search(r"(root|body)_model\.embed_text\.weight$", k):
                out.setdefault(name, {})[m[1]] = f.get_tensor(k).float()
    assert all(set(v) == {"root", "body"} for v in out.values()) and len(out) == len(CHECKPOINTS)
    return out


def vector_metrics(z, t, mu, w):
    """Centered cosine and median relative error (worse branch) after ARDY's text projections."""
    a, b = [torch.cat([(x - mu) @ w[k].T for k in ("root", "body")], -1) for x in (z, t)]
    err = [(((z - t) @ w[k].T).norm(dim=-1) / ((t - mu) @ w[k].T).norm(dim=-1)).median().item() for k in w]
    return torch.cosine_similarity(a, b, dim=-1).mean().item(), max(err)


def hits(text, motion, k=3, dup=0.99, same=None):
    """Per-prompt R@k as in Kimodo's TMR metric: near-duplicate texts share their best rank."""
    sim, same = text @ motion.T, (text @ text.T) > 2 * dup - 1 if same is None else same.copy()
    np.fill_diagonal(same, True)
    best = np.where(same, sim, -np.inf).max(1, keepdims=True)
    return ((sim > best).sum(1) < k).astype(float)


def frechet(a, b):
    from scipy import linalg

    ca, cb = np.cov(a, rowvar=False), np.cov(b, rowvar=False)
    root = linalg.sqrtm(ca @ cb).real
    return float(((a.mean(0) - b.mean(0)) ** 2).sum() + np.trace(ca + cb - 2 * root))


def upper_bound(diff, groups, n=4000, seed=0):
    """Mean and one-sided 95% upper bound, resampling whole motion families."""
    ids = np.unique(groups, return_inverse=True)[1]
    total, count = np.bincount(ids, diff), np.bincount(ids)
    pick = np.random.default_rng(seed).integers(0, len(count), (n, len(count)))
    return diff.mean(), np.quantile(total[pick].sum(1) / count[pick].sum(1), 0.95)


def save_scores(name, prompts, scores):
    """docs/scores/<name>.csv: how often each prompt was a hit, in percent of seeds, for `ardy_lite.scores`."""
    fam = np.unique([p.get("family", p["id"]) for p in prompts], return_inverse=True)[1]
    out, names = ROOT / f"docs/scores/{name}.csv", ["teacher", *sorted(set(scores) - {"teacher", "teacher-free"})]
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "kind", "family", *names])
        for i, p in enumerate(prompts):
            w.writerow([p["id"], p["kind"], fam[i], *(f"{scores[n][i]:.4g}" for n in names)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("--ref", default="teacher")
    ap.add_argument("--switch", action="store_true")
    a = ap.parse_args()
    data = json.loads((ROOT / f"sets/{a.set}.json").read_text())
    prompts, texts = data["prompts"], data["texts"]
    vec, run = ROOT / "vec" / a.set, ROOT / "runs" / (a.set + "-switch" * a.switch)
    row = {t: i for i, t in enumerate(texts)}
    kind = np.array([p["kind"] for p in prompts])
    fam = np.array([p.get("family", p["id"]) for p in prompts])
    idx = [row[p["text"]] for p in prompts]
    teacher = torch.tensor(np.load(vec / "teacher.npy"))[idx]
    mu, w = torch.tensor(np.load(MEAN)), projections()

    from ardy_lite.prompts import sanitize_text

    text = np.load(run / "text.npy")[[row[sanitize_text(p["text"])] for p in prompts]] if run.exists() else None
    runs = defaultdict(dict)
    for f in run.glob("*.npz"):
        name, seed = f.stem.rsplit(".s", 1)
        runs[name][int(seed)] = np.load(f)["emb"]
    score = defaultdict(dict)
    for n, r in runs.items():
        for s, e in r.items():
            score[n][s] = np.zeros(len(prompts))
            for k in np.unique(kind):
                score[n][s][kind == k] = hits(text[kind == k], e[kind == k]) * 100
    ref = score.get(a.ref, {})
    if "teacher" in score:
        save_scores(run.name, prompts, {n: np.mean(list(r.values()), 0) for n, r in score.items()})
    for f in sorted(vec.glob("*.npy")):
        n = f.stem
        z = torch.tensor(np.load(f))[idx]
        line = " ".join(f"{c}:{x:.3f}/{e:.3f}" for c, wc in w.items() for x, e in [vector_metrics(z, teacher, mu, wc)])
        raw = torch.cosine_similarity(z - mu, teacher - mu, dim=-1).mean()
        dist = ((z - teacher).norm(dim=-1) / teacher.norm(dim=-1)).mean()
        print(f"\n{n}\n  cos/err  {line}\n  raw 4096-d: centered cos {raw:.3f}, relative distance {dist:.3f}")
        for k in np.unique(kind):
            x, e = vector_metrics(z[kind == k], teacher[kind == k], mu, w["soma60"])
            msg = f"  {k:16s} n={int((kind == k).sum()):4d} cos {x:.3f} err {e:.3f}"
            seeds = sorted(set(score.get(n, {})) & set(ref))
            if seeds:
                mine, base = [np.mean([q[s][kind == k] for s in seeds], 0) for q in (score[n], ref)]
                loss, ub = upper_bound(base - mine, fam[kind == k])
                msg += f" | R@3 {mine.mean():.1f} loss {loss:+.2f} (95% upper {ub:+.2f})"
            print(msg)
        if n in score and ref:
            seeds = sorted(set(score[n]) & set(ref))
            mine, base = [np.mean([q[s] for s in seeds], 0) for q in (score[n], ref)]
            loss, ub = upper_bound(base - mine, fam)
            fid = np.mean([frechet(runs[n][s], runs[a.ref][s]) for s in seeds])
            print(f"  ALL ({len(seeds)} seeds) R@3 {mine.mean():.1f} loss {loss:+.2f}", end=" ")
            print(f"(95% upper {ub:+.2f}) FID to ref {fid:.4f}")


if __name__ == "__main__":
    main()
