"""Generate motions from stored vectors and embed them with NVIDIA's TMR scorer.

python -m ardy_lite.motion <set> <vectors> [...] [--seeds 5] [--joints] [--checkpoint core8]
Prompts are batched by length in a fixed order, so every encoder gets identical noise per prompt and seed.
"""

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ext/kimodo"))


class StoredEncoder:
    def __init__(self, texts, vectors):
        self.table = dict(zip(texts, vectors))

    def __call__(self, texts):
        x = np.stack([self.table[t] if t.strip() else np.zeros(4096, np.float32) for t in texts])
        return torch.from_numpy(x).float().cuda()[:, None], [1] * len(texts)

    def to(self, device=None, dtype=None):
        return self

    def eval(self):
        return self


def load_tmr():
    """TMR without its own 8B text encoder; text goes in as stored teacher vectors."""
    from kimodo.model.load_model import instantiate_from_dict

    path = snapshot_download("nvidia/TMR-SOMA-RP-v1")
    conf = OmegaConf.merge(OmegaConf.load(f"{path}/config.yaml"), {"checkpoint_dir": path})
    conf = OmegaConf.to_container(conf, resolve=True)
    conf.pop("checkpoint_dir")
    conf["text_encoder"] = None
    return instantiate_from_dict(conf, overrides={"device": "cuda"}).eval()


def embed_texts(tmr, vectors):
    y = torch.as_tensor(vectors).float().cuda()[:, None]
    mask = torch.ones(len(y), 1, dtype=torch.bool, device="cuda")
    return tmr.encode_text({"x": y, "mask": mask}, unit_vector=True).cpu().numpy()


def batches(prompts, size, fps=30, patch=4):
    """Same-length batches. Lengths round up to ARDY's 2 s window (2-10 s)."""
    by_len = defaultdict(list)
    for i, p in enumerate(prompts):
        windows = min(max(math.ceil(p["duration"] / 2 - 1e-6), 1), 5)
        by_len[windows * 2 * fps // patch * patch].append(i)
    for frames, idx in sorted(by_len.items()):
        for k in range(0, len(idx), size):
            yield frames, idx[k : k + size]


@torch.no_grad()
def generate(model, texts, frames, seed, observed=None, mask=None):
    from ardy.tools import seed_everything

    fps, patch = model.motion_rep.fps, model.num_frames_per_token
    window = (int(10 * fps) // patch) * patch
    history = ((window - model.gen_horizon_len) // patch) * patch
    seed_everything(seed)
    motion = model(
        texts,
        frames,
        num_denoising_steps=int(model.diffusion.num_base_steps),
        pad_mask=torch.ones(len(texts), frames, dtype=torch.bool, device="cuda"),
        first_heading_angle=torch.zeros(len(texts), device="cuda"),
        motion_mask=mask,
        observed_motion=observed,
        cfg_weight=(2.0, 2.0),
        crop_history_length=history,
        progress_bar=lambda x: x,
    )
    return model.motion_rep.inverse(motion, is_normalized=True)


@torch.no_grad()
def extend(model, motion, vectors, frames, seed):
    """Append `frames` frames for text `vectors` [B, 1, 4096], continuing `motion` as ARDY's interactive demo does."""
    from ardy.tools import seed_everything

    patch, horizon = model.num_frames_per_token, model.gen_horizon_len
    most = (int(10 * model.motion_rep.fps) - horizon) // patch * patch
    done = 0
    while done < frames:
        history = None if motion is None else motion[:, -min(most, motion.shape[1] // patch * patch) :]
        n = 0 if history is None else history.shape[1]
        seed_everything(seed + done)
        new = model.autoregressive_step(
            num_frames=n + horizon,
            num_denoising_steps=int(model.diffusion.num_base_steps),
            motion_mask=None,
            observed_motion=None,
            cfg_weight=(2.0, 2.0),
            text_feat=vectors,
            text_pad_mask=torch.ones(len(vectors), 1, dtype=torch.bool, device=vectors.device),
            init_history_sequence=history,
        )[:, n : n + min(horizon, frames - done)]
        motion = new if motion is None else torch.cat([motion, new], 1)
        done += new.shape[1]
    return motion


def switched(model, prompts, vectors, idx, seed):
    """2 s of another prompt, then 4 s of the prompt itself; only the part after the switch is returned."""
    other = [prompts[(i + 7) % len(prompts)]["text"] for i in idx]
    first, second = [vectors(t)[0] for t in (other, [prompts[i]["text"] for i in idx])]
    motion = extend(model, extend(model, None, first, 60, seed), second, 120, seed + 500)
    return model.motion_rep.inverse(motion[:, 60:], is_normalized=True)


def describe(joints):
    """[B, T, J, 3] -> [B, D]: pose over eight time slices, root path, joint speed. Works for any skeleton."""
    root = joints[:, :, :1] * joints.new_tensor([1, 0, 1])
    local = (joints - root).flatten(2)
    slices = [torch.cat([x.mean(1), r.mean(1).flatten(1)], -1) for x, r in zip(local.chunk(8, 1), root.chunk(8, 1))]
    speed = joints.diff(dim=1).norm(dim=-1).mean(1)
    return torch.cat([*slices, local.std(1), speed], -1)


@torch.no_grad()
def main():
    from ardy.model import load_model
    from ardy.skeleton import SOMASkeleton30

    ap = argparse.ArgumentParser()
    ap.add_argument("set")
    ap.add_argument("vectors", nargs="+")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--checkpoint", default="soma", help="others write runs/<set>@<checkpoint>")
    ap.add_argument("--joints", action="store_true", help="also save 30-joint positions for rule-based checks")
    ap.add_argument("--switch", action="store_true", help="switch to each prompt mid-motion; writes runs/<set>-switch")
    a = ap.parse_args()
    data = json.loads((ROOT / f"sets/{a.set}.json").read_text())
    prompts, texts = data["prompts"], data["texts"]
    tag = "" if a.checkpoint == "soma" else f"@{a.checkpoint}"
    vec, run = ROOT / "vec" / a.set, ROOT / "runs" / (a.set + "-switch" * a.switch + tag)
    run.mkdir(parents=True, exist_ok=True)
    tmr = load_tmr()
    np.save(run / "text.npy", embed_texts(tmr, np.load(vec / "teacher.npy")))
    model = load_model(a.checkpoint, device="cuda", text_encoder=StoredEncoder([], []))
    fps, patch, soma = int(model.motion_rep.fps), model.num_frames_per_token, isinstance(model.skeleton, SOMASkeleton30)
    for name in a.vectors:
        model.text_encoder = StoredEncoder(texts, np.load(vec / f"{name}.npy"))
        for seed in range(a.first_seed, a.first_seed + a.seeds):
            out = run / f"{name}.s{seed}.npz"
            if out.exists():
                continue
            t0, emb, feat, joints = time.time(), np.zeros((len(prompts), 256), np.float32), {}, {}
            even = [{**p, "duration": 4.0} for p in prompts] if a.switch else prompts
            for b, (frames, idx) in enumerate(batches(even, a.batch, fps, patch)):
                if a.switch:
                    o = switched(model, prompts, model.text_encoder, idx, 1000 * (100 * seed + b))
                else:
                    o = generate(model, [prompts[i]["text"] for i in idx], frames, 1000 * seed + b)
                if a.joints:
                    for i, j in zip(idx, o["posed_joints"].cpu().numpy().astype(np.float16)):
                        joints[f"j{i}"] = j
                feat.update(zip(idx, describe(o["posed_joints"]).cpu().numpy()))
                if soma:
                    pj = model.skeleton.output_to_SOMASkeleton77(o)["posed_joints"]
                    n = torch.full((len(idx),), frames, device="cuda")
                    emb[idx] = tmr.encode_motion(pj, lengths=n, unit_vector=True).cpu().numpy()
            np.savez(out, emb=emb, feat=np.stack([feat[i] for i in range(len(prompts))]), **joints)
            print(f"{out.name} {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
