"""GPU memory and speed of one encoder together with ARDY: python -m ardy_lite.memory <encoder>

Start a new process for each encoder. Takes the same names as ardy_lite.embed.
"""

import os
import subprocess
import sys
import time

import numpy as np
import torch

from ardy_lite.embed import load
from ardy_lite.motion import extend

PROMPTS = [
    "A person waves.",
    "A person walks forward, turns around and sits down on a chair.",
    "Someone jogs in a small circle, stops to catch their breath, then stretches both arms above the head.",
]


def smi():
    """Memory of this process in GiB, as nvidia-smi reports it."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], text=True
    )
    return {int(p): int(m) / 1024 for p, m in (line.split(",") for line in out.splitlines())}[os.getpid()]


@torch.no_grad()
def main():
    from ardy.model import load_model

    name, gib = sys.argv[1], 2**30
    encode = load(name)
    encoder = torch.cuda.memory_allocated() / gib
    model = load_model("soma", device="cuda", text_encoder=False)
    both = torch.cuda.memory_allocated() / gib
    torch.cuda.reset_peak_memory_stats()
    ms = []
    for i in range(33):
        t0 = time.perf_counter()
        v = encode(PROMPTS[i % 3])
        torch.cuda.synchronize()
        ms.append((time.perf_counter() - t0) * 1000)
    extend(model, None, v.float()[None, None], 300, 0)  # ten seconds of motion
    peak = torch.cuda.max_memory_allocated() / gib
    print(f"{name}: encoder {encoder:.2f} GiB, with ARDY {both:.2f}, peak {peak:.2f}, nvidia-smi {smi():.2f}")
    print(f"{name}: {np.median(ms[3:]):.1f} ms per prompt")


if __name__ == "__main__":
    main()
