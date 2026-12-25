"""Distil the teacher's vectors: python -m ardy_lite.train <backbone> <out> [--steps N] [--batch N] [--lr X]"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from ardy_lite.encoder import ArdyLiteEncoder
from ardy_lite.report import MEAN, ROOT, projections, vector_metrics


class Loss:
    """Error after ARDY's text projections, each root/body branch of each checkpoint weighted equally,
    plus a smaller raw 4096-d term so the vector stays usable elsewhere."""

    def __init__(self, w, mu, targets):
        self.w = torch.stack([m for c in w.values() for m in c.values()]).cuda()
        self.mu = mu.cuda()
        c = targets.cuda() - self.mu
        self.power = self.project(c).pow(2).sum(-1).mean(0)
        self.raw_power = c.pow(2).sum(-1).mean()

    def project(self, x):
        return torch.einsum("bd,khd->bkh", x, self.w)

    def __call__(self, z, t):
        a, b = self.project(z - self.mu), self.project(t - self.mu)
        size = 0.5 * (b.pow(2).sum(-1) + self.power)
        branch = ((a - b).pow(2).sum(-1) / size).mean()
        cos = 1 - torch.cosine_similarity(a, b, dim=-1).mean()
        raw = (z - t).pow(2).sum(-1).mean() / self.raw_power
        return branch + 0.5 * cos + 0.3 * raw


def epoch_batches(lengths, size, rng):
    """Shuffled batches of similar length, so little is spent on padding."""
    idx = rng.permutation(len(lengths))
    for k in range(0, len(idx), size * 50):
        chunk = idx[k : k + size * 50]
        chunk = chunk[np.argsort(lengths[chunk], kind="stable")]
        parts = [chunk[i : i + size] for i in range(0, len(chunk) - size + 1, size)]
        for j in rng.permutation(len(parts)):
            yield parts[j]


@torch.no_grad()
def evaluate(enc, sets, mu, w):
    enc.eval()
    out = {}
    for name, (texts, kinds, target) in sets.items():
        z = torch.zeros(len(texts), 4096)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for i in range(0, len(order), 128):
            part = order[i : i + 128]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z[part] = enc.vectors(**enc.tokenize([texts[j] for j in part]).to("cuda")).cpu()
        for k in sorted(set(kinds)):
            m = np.array(kinds) == k
            cos, err = vector_metrics(z[m], target[m], mu, w["soma60"])
            raw = torch.cosine_similarity(z[m] - mu, target[m] - mu, dim=-1).mean().item()
            out[f"{name}/{k}"] = (cos, err, raw)
    enc.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("backbone")
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=4500)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=5e-4)
    ap.add_argument("--ema", type=float, default=0.9995)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    torch.set_float32_matmul_precision("high")
    rng = np.random.default_rng(a.seed)

    texts = json.loads((ROOT / "sets/train.json").read_text())["texts"]
    target = np.load(ROOT / "vec/train/teacher.npy", mmap_mode="r")
    assert len(texts) == len(target)
    lengths = np.array([len(t) for t in texts])
    mu, w = torch.tensor(np.load(MEAN)), projections()
    sample = torch.tensor(target[np.sort(rng.choice(len(texts), 8192, replace=False))]).float()
    loss_fn = Loss(w, mu, sample)
    sets = {}
    for s in ("val", "ood"):
        d = json.loads((ROOT / f"sets/{s}.json").read_text())
        row = {t: i for i, t in enumerate(d["texts"])}
        t = torch.tensor(np.load(ROOT / f"vec/{s}/teacher.npy"))[[row[p["text"]] for p in d["prompts"]]]
        sets[s] = ([p["text"] for p in d["prompts"]], [p["kind"] for p in d["prompts"]], t)

    enc = ArdyLiteEncoder.from_backbone(a.backbone, mu, (sample - mu).std().item() * 1.0).cuda().train()
    head = [p for n, p in enc.named_parameters() if not n.startswith("backbone.")]
    opt = torch.optim.AdamW([{"params": enc.backbone.parameters(), "lr": a.lr}, {"params": head, "lr": a.head_lr}],
                            betas=(0.9, 0.98), weight_decay=0.01, fused=True)  # fmt: skip
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, s / 1000) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1, s / a.steps))))
    )
    ema = {k: v.detach().clone() for k, v in enc.state_dict().items()}
    out, best, step, t0, run = Path(a.out), -1.0, 0, time.time(), 0.0
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "log.jsonl", "a")
    while step < a.steps:
        for idx in epoch_batches(lengths, a.batch, rng):
            idx = np.sort(idx)
            x = enc.tokenize([texts[i] for i in idx]).to("cuda")
            y = torch.from_numpy(target[idx]).cuda().float()
            n = max(1, a.max_tokens // x.input_ids.shape[1])  # split batches of long prompts to fit in memory
            for k in range(0, len(idx), n):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    z = enc.vectors(x.input_ids[k : k + n], x.attention_mask[k : k + n])
                loss = loss_fn(z, y[k : k + n]) * len(z) / len(idx)
                loss.backward()
                run += loss.detach()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            step += 1
            decay = min(a.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for k, v in enc.state_dict().items():
                    ema[k].lerp_(v, 1 - decay) if v.is_floating_point() else ema[k].copy_(v)
            if step % a.eval_every == 0 or step == a.steps:
                live = {k: v.detach().clone() for k, v in enc.state_dict().items()}
                enc.load_state_dict(ema)
                r = evaluate(enc, sets, mu, w)
                score = float(np.mean([v[0] for v in r.values()]))
                if score > best:
                    best = score
                    enc.save_pretrained(out)
                enc.load_state_dict(live)
                row = {
                    "step": step,
                    "loss": float(run) / a.eval_every,
                    "score": score,
                    "sec": round(time.time() - t0),
                    **r,
                }
                log.write(json.dumps(row) + "\n")
                log.flush()
                cols = " ".join(f"{k.split('/')[1]} {v[0]:.3f}/{v[1]:.2f}" for k, v in r.items())
                print(f"{step} loss {row['loss']:.4f} score {score:.4f} {row['sec']} s | {cols}", flush=True)
                run = 0.0
            if step >= a.steps:
                break
    print("TRAIN_DONE best", best)


if __name__ == "__main__":
    main()
