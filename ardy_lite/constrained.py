"""Text plus pose or path constraints, with Kimodo's constraint configs.

python -m ardy_lite.constrained write                        # sets/constrained.json
python -m ardy_lite.constrained run <vectors...> [--seeds 3]
python -m ardy_lite.constrained report

The benchmark reads its target poses from BONES-SEED, whose licence most people cannot accept. Here the targets come
from motions the original encoder generates for the same text with another seed, so any bias favours the original.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

from ardy_lite.motion import StoredEncoder, embed_texts, generate, load_tmr
from ardy_lite.prompts import ROOT, family, sanitize_text, write_set
from ardy_lite.report import hits, upper_bound

RUN, BATCH = ROOT / "runs/constrained", 32


def write():
    part = "testsuite/content/constraints_withtext"
    repo = snapshot_download(
        "nvidia/Kimodo-Motion-Gen-Benchmark", repo_type="dataset", allow_patterns=[f"{part}/**"], local_files_only=True
    )
    root, out = Path(repo) / part, []
    for f in sorted(root.rglob("seed_constraints.json")):
        meta, motion = [json.loads((f.parent / n).read_text()) for n in ("meta.json", "seed_motion.json")]
        out.append({"id": str(f.parent.relative_to(root)), "kind": "/".join(f.relative_to(root).parts[:2]),
                    "family": family(motion["move_name"]), "text": meta["text"], "duration": meta["duration"],
                    "constraints": json.loads(f.read_text())})  # fmt: skip
    write_set("constrained", out)


def fill(seeds, motion, b, skeleton):
    """Constraint types and frames from the benchmark, target values from motion `b` of a batch."""
    from ardy.constraints import load_constraints_lst
    from ardy.geometry import matrix_to_axis_angle

    out = []
    for c in seeds:
        at, c = c["frame_indices"], dict(c)
        c["root_2d"] = motion["root_positions"][b, at][:, [0, 2]].tolist()
        if c["type"] != "root2d":
            c["local_joints_rot"] = matrix_to_axis_angle(motion["local_rot_mats"][b, at]).tolist()
            c["root_positions"] = motion["root_positions"][b, at].tolist()
        elif c.get("use_global_orient"):
            c["global_root_heading"] = motion["global_root_heading"][b, at].tolist()
        out.append(c)
    return load_constraints_lst(out, skeleton)


def miss(constraints, joints):
    """Mean distance in metres between constrained joints and their targets."""
    out = []
    for c in constraints:
        got = joints[c.frame_indices]
        if c.name == "root2d":
            out.append((got[:, 0][:, [0, 2]] - c.root_2d).norm(dim=-1))
        else:
            pick = c.pos_indices if hasattr(c, "pos_indices") else slice(None)
            out.append((got[:, pick] - c.global_joints_positions[:, pick]).norm(dim=-1).flatten())
    return torch.cat(out).mean().item()


@torch.no_grad()
def run(names, seeds):
    from ardy.model import load_model

    data = json.loads((ROOT / "sets/constrained.json").read_text())
    prompts, texts, vec = data["prompts"], data["texts"], ROOT / "vec/constrained"
    RUN.mkdir(parents=True, exist_ok=True)
    tmr = load_tmr()
    np.save(RUN / "text.npy", embed_texts(tmr, np.load(vec / "teacher.npy")))
    model = load_model("soma", device="cuda", text_encoder=StoredEncoder(texts, np.load(vec / "teacher.npy")))
    parts, conditions = [], []
    for seconds in sorted({p["duration"] for p in prompts}):
        same = [i for i, p in enumerate(prompts) if p["duration"] == seconds]
        parts += [(int(seconds * 30), same[k : k + BATCH]) for k in range(0, len(same), BATCH)]
    for b, (frames, idx) in enumerate(parts):
        source = generate(model, [prompts[i]["text"] for i in idx], frames, 900_000 + b)
        cons = [fill(prompts[i]["constraints"], source, k, model.skeleton) for k, i in enumerate(idx)]
        observed, mask = model.motion_rep.create_conditions_from_constraints_batched(
            cons, torch.full((len(idx),), frames, device="cuda"), to_normalize=True, device="cuda"
        )
        mask = mask.to(observed.dtype)
        conditions.append((cons, (observed * mask).cpu(), mask.cpu()))
    for name in names:
        model.text_encoder = StoredEncoder(texts, np.load(vec / f"{name.removesuffix('-free')}.npy"))
        for seed in range(seeds):
            out = RUN / f"{name}.s{seed}.npz"
            if out.exists():
                continue
            t0, emb, err = time.time(), np.zeros((len(prompts), 256), np.float32), np.zeros(len(prompts))
            for b, ((frames, idx), (cons, observed, mask)) in enumerate(zip(parts, conditions)):
                cond = (None, None) if name.endswith("-free") else (observed.cuda(), mask.cuda())
                o = generate(model, [prompts[i]["text"] for i in idx], frames, 1000 * seed + b, *cond)
                err[idx] = [miss(c, j) for c, j in zip(cons, o["posed_joints"])]
                pj = model.skeleton.output_to_SOMASkeleton77(o)["posed_joints"]
                n = torch.full((len(idx),), frames, device="cuda")
                emb[idx] = tmr.encode_motion(pj, lengths=n, unit_vector=True).cpu().numpy()
            np.savez(out, emb=emb, err=err)
            print(f"{out.name} {time.time() - t0:.0f} s", flush=True)


def report():
    data = json.loads((ROOT / "sets/constrained.json").read_text())
    prompts, row = data["prompts"], {t: i for i, t in enumerate(data["texts"])}
    kind, fam = [np.array([p[k] for p in prompts]) for k in ("kind", "family")]
    text = np.load(RUN / "text.npy")[[row[sanitize_text(p["text"])] for p in prompts]]
    err, hit = defaultdict(list), defaultdict(list)
    for f in sorted(RUN.glob("*.npz")):
        d, name, h = np.load(f), f.stem.rsplit(".s", 1)[0], np.zeros(len(prompts))
        for k in np.unique(kind):
            h[kind == k] = hits(text[kind == k], d["emb"][kind == k])
        err[name].append(d["err"] * 100)
        hit[name].append(h * 100)
    err, hit = [{n: np.mean(v, 0) for n, v in x.items()} for x in (err, hit)]
    group = np.array([k.split("/")[0] for k in kind])
    for name in err:
        print(f"\n{name}")
        for g in ["all", *np.unique(group)]:
            m = (group == g) | (g == "all")
            loss, ub = upper_bound((hit["teacher"] - hit[name])[m], fam[m])
            extra, eub = upper_bound((err[name] - err["teacher"])[m], fam[m])
            print(f"  {g:14s} n={m.sum():4d} R@3 {hit[name][m].mean():.1f} loss {loss:+.2f} (95% upper {ub:+.2f}) | "
                  f"miss {err[name][m].mean():.2f} cm, extra {extra:+.3f} (95% upper {eub:+.3f})")  # fmt: skip


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["write", "run", "report"])
    ap.add_argument("vectors", nargs="*", help='"teacher-free" ignores the constraints, as a sanity check')
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    run(a.vectors, a.seeds) if a.step == "run" else {"write": write, "report": report}[a.step]()
