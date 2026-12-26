"""Side-by-side playground: python -m ardy_lite.serve teacher models/qwen06 [more encoders] [--port 8787]

Serves the built page from web/out and one ARDY model that several text encoders share.
Every encoder gets the same noise, so any difference on screen comes from the text vector.
"""

import argparse
import json
import mimetypes
import threading
import time
import uuid
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch

from ardy_lite.embed import ROOT, load
from ardy_lite.motion import extend

LABELS = {
    "teacher": "Original Llama 8B",
    "nf4": "Llama 8B, 4-bit",
    "ubaada": "ubaada Qwen3 0.6B",
    "mizu": "mizu1 Qwen2.5 0.5B",
    "qwen06": "ARDY-Lite Qwen3 0.6B",
    "mbert": "ARDY-Lite ModernBERT",
}
WEB, MAX_SESSIONS = ROOT / "web/out", 32


def skin_file():
    """Header (json, padded) then float32 positions, inverse bind matrices, weights, uint16 joints, uint32 faces."""
    from ardy.assets import skeleton_asset_path

    d = np.load(skeleton_asset_path("somaskel77", "skin_standard.npz"))
    top = np.argsort(-d["lbs_weights"], axis=1)[:, :4]  # three.js blends four joints per vertex, not eight
    weights = np.take_along_axis(d["lbs_weights"], top, 1)
    parts = {
        "position": d["bind_vertices"].astype("<f4"),
        "inverse": np.linalg.inv(d["bind_rig_transform"]).transpose(0, 2, 1).astype("<f4"),
        "weight": (weights / weights.sum(1, keepdims=True)).astype("<f4"),
        "index": d["faces"].astype("<u4"),
        "joint": np.take_along_axis(d["lbs_indices"], top, 1).astype("<u2"),
    }
    head = json.dumps({k: v.size for k, v in parts.items()}).encode()
    head += b" " * (-len(head) % 4)
    return len(head).to_bytes(4, "little") + head + b"".join(v.tobytes() for v in parts.values())


def quaternions(m):
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(m.reshape(-1, 3, 3)).as_quat().reshape(*m.shape[:-2], 4).astype("<f4")


class Studio:
    def __init__(self, names, device, checkpoint):
        from ardy.model import load_model

        self.device, self.lock, self.sessions = device, threading.Lock(), OrderedDict()
        self.model = load_model(checkpoint, device=device, text_encoder=False)
        self.checkpoint, self.encoders, self.info = checkpoint, {}, []
        for path in names:
            name, before = Path(path).name, self.allocated()
            self.encoders[name] = load(path, device)
            gb = (self.allocated() - before) / 1e9
            self.info.append({"id": name, "label": LABELS.get(name, name), "gb": round(gb, 2)})
            self.vector(name, "A person waves.")
            print(name, f"{gb:.2f} GB", flush=True)

    def allocated(self):
        return torch.cuda.memory_allocated() if self.device == "cuda" else 0

    @torch.no_grad()
    def vector(self, name, text):
        if not text.strip():
            return torch.zeros(1, 1, 4096, device=self.device), 0.0
        t0 = time.time()
        v = self.encoders[name](text).float().to(self.device)[None, None]
        if self.device == "cuda":
            torch.cuda.synchronize()
        return v, (time.time() - t0) * 1000

    def generate(self, req):
        """{session?, cut?, seed, encoders, segments: [{text, frames}]} -> new frames for each encoder."""
        names = [n for n in req["encoders"] if n in self.encoders][:2]
        segments = [(str(s["text"])[:600], max(4, min(300, int(s["frames"]))) // 4 * 4) for s in req["segments"]][:8]
        seed = int(req.get("seed", 0)) % 100_000 * 1000
        with self.lock:
            key = req.get("session")
            state = self.sessions.pop(key, None) or {}
            key, new = key if state else uuid.uuid4().hex, {}
            total = next(iter(state.values())).shape[1] if state else 0
            cut = min(total, max(4, int(req.get("cut", total)) // 4 * 4)) if total else 0
            out, meta = [], []
            for name in names:
                motion = state[name][:, :cut] if cut and name in state else None
                ms, t0 = 0.0, time.time()
                for k, (text, frames) in enumerate(segments):
                    v, t = self.vector(name, text)
                    ms += t
                    motion = extend(self.model, motion, v, frames, seed + cut + 100 * k)
                new[name] = motion
                pose = self.model.motion_rep.inverse(motion[:, cut:], is_normalized=True)
                pose = self.model.skeleton.output_to_SOMASkeleton77({k: v[0] for k, v in pose.items()})
                p = pose["posed_joints"].cpu().numpy().astype("<f4")
                q = quaternions(pose["global_rot_mats"].cpu().numpy())
                out.append(np.concatenate([p, q], -1).tobytes())
                meta.append({"id": name, "encodeMs": round(ms, 1), "motionMs": round((time.time() - t0) * 1000 - ms)})
            self.sessions[key] = new
            while len(self.sessions) > MAX_SESSIONS:
                self.sessions.popitem(last=False)
        head = json.dumps({"session": key, "cut": cut, "frames": len(p), "runs": meta}).encode()
        head += b" " * (-len(head) % 4)
        return len(head).to_bytes(4, "little") + head + b"".join(out)


def handler(studio, skin):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, body, kind="application/json", code=200, cache="no-store"):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/api/info":
                return self.reply(json.dumps({"checkpoint": studio.checkpoint, "encoders": studio.info}).encode())
            if path == "/api/skin":
                return self.reply(skin, "application/octet-stream", cache="max-age=86400")
            f = (WEB / path.lstrip("/")).resolve()
            f = f / "index.html" if f.is_dir() else f
            if not f.is_relative_to(WEB.resolve()) or not f.is_file():
                return self.reply(b"not found", "text/plain", 404)
            self.reply(f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")

        def do_POST(self):
            size = int(self.headers.get("Content-Length", 0))
            if size > 100_000:
                return self.reply(b"too large", "text/plain", 413)
            try:
                req = json.loads(self.rfile.read(size))
                if self.path == "/api/generate":
                    return self.reply(studio.generate(req), "application/octet-stream")
                if self.path == "/api/vote":
                    row = {k: req.get(k) for k in ("left", "right", "vote", "text", "seed")}
                    (ROOT / "runs").mkdir(exist_ok=True)
                    with open(ROOT / "runs/votes.jsonl", "a") as f:
                        f.write(json.dumps({"time": int(time.time()), **row}) + "\n")
                    return self.reply(b"{}")
                self.reply(b"not found", "text/plain", 404)
            except (KeyError, ValueError, TypeError) as e:
                self.reply(json.dumps({"error": repr(e)}).encode(), code=400)

        def log_message(self, *args):
            pass

    return Handler


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("encoders", nargs="+")
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 opens it to your network; there is no login")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--checkpoint", default="soma", choices=["soma", "soma-kimodo"])
    a = ap.parse_args()
    studio = Studio(a.encoders, a.device, a.checkpoint)
    print(f"ready on port {a.port}", flush=True)
    ThreadingHTTPServer((a.host, a.port), handler(studio, skin_file())).serve_forever()


if __name__ == "__main__":
    main()
