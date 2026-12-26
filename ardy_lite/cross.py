"""Motion check for checkpoints that NVIDIA's TMR scorer cannot read (Core, G1).

python -m ardy_lite.cross write                 # sets/cross.json: 300 benchmark prompts of each type
python -m ardy_lite.motion cross teacher --checkpoint core8 --first-seed 10 --seeds 5   # reference motions
python -m ardy_lite.motion cross teacher <vectors...> --checkpoint core8 --seeds 3
python -m ardy_lite.cross report

Score: how often a prompt's reference motions, made with the original encoder, rank an encoder's own motion for that
prompt in the top 3 of 900. Features are whitened by how much the original varies between seeds.
"""

import json
import random
import sys
from collections import defaultdict

import numpy as np

from ardy_lite.prompts import ROOT, sanitize_text, write_set
from ardy_lite.report import hits, save_scores, upper_bound

FIRST_REFERENCE = 10


def write():
    prompts = json.loads((ROOT / "sets/bench.json").read_text())["prompts"]
    by_kind = defaultdict(list)
    for p in prompts:
        by_kind[p["kind"]].append(p)
    write_set("cross", [p for ps in by_kind.values() for p in random.Random(0).sample(ps, 300)])
    row = {t: i for i, t in enumerate(json.loads((ROOT / "sets/bench.json").read_text())["texts"])}
    idx = [row[t] for t in json.loads((ROOT / "sets/cross.json").read_text())["texts"]]
    (ROOT / "vec/cross").mkdir(exist_ok=True)
    for f in (ROOT / "vec/bench").glob("*.npy"):
        np.save(ROOT / "vec/cross" / f.name, np.load(f)[idx])


def whitener(ref, dims=128):
    """ref [seeds, prompts, D] -> function to unit vectors where seed-to-seed variation is equal in every direction."""
    flat = ref.reshape(-1, ref.shape[-1])
    mean, std = flat.mean(0), flat.std(0) + 1e-3
    basis = np.linalg.svd((flat - mean) / std, full_matrices=False)[2][:dims].T
    low = ((ref - mean) / std) @ basis
    within = np.cov((low - low.mean(0)).reshape(-1, dims), rowvar=False)
    val, vec = np.linalg.eigh(within + 0.1 * np.trace(within) / dims * np.eye(dims))
    basis = basis @ vec / np.sqrt(val)

    def apply(x):
        y = ((x - mean) / std) @ basis
        return y / np.linalg.norm(y, axis=-1, keepdims=True)

    return apply


def report():
    data = json.loads((ROOT / "sets/cross.json").read_text())
    prompts, row = data["prompts"], {t: i for i, t in enumerate(data["texts"])}
    fam = np.array([p["family"] for p in prompts])
    for run in sorted((ROOT / "runs").glob("cross*")):
        text = np.load(run / "text.npy")[[row[sanitize_text(p["text"])] for p in prompts]]
        same = text @ text.T > 0.98
        runs = defaultdict(dict)
        for f in run.glob("*.npz"):
            name, seed = f.stem.rsplit(".s", 1)
            runs[name][int(seed)] = np.load(f)
        ref = np.stack([d["feat"] for s, d in runs["teacher"].items() if s >= FIRST_REFERENCE]).astype(np.float64)
        white = whitener(ref)
        query = white(ref).mean(0)
        scores = {
            n: np.mean([hits(query, white(d["feat"]), same=same) for s, d in r.items() if s < FIRST_REFERENCE], 0) * 100
            for n, r in runs.items()
        }
        tmr = {n: np.mean([hits(text, d["emb"]) for s, d in r.items() if s < FIRST_REFERENCE], 0) * 100
               for n, r in runs.items()}  # fmt: skip
        save_scores(f"match-{run.name.partition('@')[2] or 'soma'}", prompts, scores)
        if run.name == "cross@soma-kimodo":
            save_scores("soma-kimodo", prompts, tmr)
        print(f"\n{run.name}")
        for n in runs:
            line = []
            for label, x in (("match", scores), ("TMR", tmr)):
                if label == "TMR" and not np.abs(runs[n][0]["emb"]).any():
                    continue
                loss, ub = upper_bound(x["teacher"] - x[n], fam)
                line.append(f"{label} {x[n].mean():5.1f} loss {loss:+6.2f} (95% upper {ub:+6.2f})")
            print(f"  {n:8s}", " | ".join(line))


if __name__ == "__main__":
    {"write": write, "report": report}[sys.argv[1]]()
