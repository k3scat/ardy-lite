"""Checks from joint positions that the TMR score can miss: side, direction, turning, jump count, order.

python -m ardy_lite.behave write              # sets/rules.json
python -m ardy_lite.behave score <encoder>... # after ardy_lite.motion rules <encoder>... --joints

Read the numbers against the original encoder's: it does not follow every prompt either.
"""

import json
import sys
from collections import defaultdict

import numpy as np
from scipy.signal import find_peaks

from ardy_lite.prompts import ROOT, write_set

WHO = ["A person", "The man", "A woman", "Someone"]
FPS = 30


def build():
    out = []

    def add(rule, want, text, dur=4.0):
        out.append({"id": f"{rule}/{len(out)}", "kind": rule, "want": want, "text": text, "duration": dur})

    for who in WHO:
        for side in ("left", "right"):
            for act in ("raises the {} arm", "waves with the {} hand", "salutes with the {} hand",
                        "scratches the head with the {} hand", "throws a punch with the {} fist"):  # fmt: skip
                add("arm_side", side, f"{who} {act.format(side)}.")
            for act in (
                "kicks with the {} leg",
                "lifts the {} knee",
                "stands and balances on the other foot with the {} foot up",
            ):
                add("leg_side", side, f"{who} {act.format(side)}.")
            for act in ("turns to the {}", "makes a quarter turn to the {}", "walks and then turns {}"):
                add("turn", side, f"{who} {act.format(side)}.")
            for act in ("steps to the {}", "walks sideways to the {}"):
                add("travel", side, f"{who} {act.format(side)}.")
        for way in ("forward", "backward"):
            for act in ("walks {}", "takes a few steps {}", "jogs {}"):
                add("travel", way, f"{who} {act.format(way)}.")
        for n, word in ((1, "once"), (2, "twice"), (3, "three times")):
            add("jump_count", n, f"{who} jumps up and down {word}.")
            add("jump_count", n, f"{who} jumps in place {word} and then stands still.", 6.0)
        for a, b in (("left", "right"), ("right", "left")):
            add("order_arms", a, f"{who} raises the {a} arm, lowers it, and then raises the {b} arm.", 6.0)
            add("order_arms", a, f"{who} waves with the {a} hand. After that, they wave with the {b} hand.", 6.0)
        add("order_walk_jump", "walk", f"{who} walks forward and then jumps.", 6.0)
        add("order_walk_jump", "jump", f"{who} jumps and then walks forward.", 6.0)
        add("order_walk_sit", "walk", f"{who} walks forward and then sits down.", 6.0)
        add("order_walk_sit", "sit", f"{who} sits down, then stands up and walks forward.", 8.0)
    write_set("rules", out)


def judge(j, p, col):
    """True if the motion does what the prompt asks. ARDY starts facing +Z with +Y up, so left is +X."""
    j = j.astype(np.float32)
    root, rule, want = j[:, col["Hips"]], p["kind"], p["want"]
    rise = {s: j[:, col[f"{s}Hand"], 1] - j[:, col[f"{s}Shoulder"], 1] for s in ("Left", "Right")}
    travelled = np.linalg.norm(root[:, [0, 2]] - root[0, [0, 2]], axis=1)
    height = root[:, 1] - np.median(root[:, 1])
    if rule == "arm_side":
        reach = {s: np.linalg.norm(np.diff(j[:, col[f"{s}Hand"]] - root, axis=0), axis=1).sum() for s in rise}
        return max(reach, key=reach.get).lower() == want
    if rule == "leg_side":
        lift = {s: (j[:, col[f"{s}Foot"], 1]).max() for s in ("Left", "Right")}
        return max(lift, key=lift.get).lower() == want
    if rule == "turn":
        across = j[:, col["LeftLeg"]] - j[:, col["RightLeg"]]
        yaw = np.unwrap(np.arctan2(-across[:, 2], across[:, 0]))
        return abs(yaw[-1] - yaw[0]) > 0.35 and ("left" if yaw[-1] > yaw[0] else "right") == want
    if rule == "travel":
        x, z = root[-1, 0] - root[0, 0], root[-1, 2] - root[0, 2]
        way = ("left" if x > 0 else "right") if abs(x) > abs(z) else ("forward" if z > 0 else "backward")
        return max(abs(x), abs(z)) > 0.15 and way == want
    jumps = find_peaks(height, height=0.1, prominence=0.1, distance=8)[0]
    if rule == "jump_count":
        return len(jumps) == want
    if rule == "order_arms":
        first = "left" if rise["Left"].argmax() < rise["Right"].argmax() else "right"
        return min(r.max() for r in rise.values()) > -0.1 and first == want
    walked = np.argmax(travelled > 0.6) if travelled.max() > 0.6 else None
    if rule == "order_walk_jump":
        return len(jumps) > 0 and walked is not None and ("jump" if jumps[0] < walked else "walk") == want
    sat = root[:, 1] < root[:3, 1].mean() - 0.25
    return bool(sat.any()) and walked is not None and ("sit" if np.argmax(sat) < walked else "walk") == want


def score(names):
    from ardy.skeleton.definitions import SOMASkeleton30

    col = {n: i for i, (n, _) in enumerate(SOMASkeleton30.bone_order_names_with_parents)}
    prompts = json.loads((ROOT / "sets/rules.json").read_text())["prompts"]
    for name in names:
        ok = defaultdict(list)
        for f in sorted((ROOT / "runs/rules").glob(f"{name}.s*.npz")):
            d = np.load(f)
            for i, p in enumerate(prompts):
                ok[p["kind"]].append(judge(d[f"j{i}"], p, col))
        total = np.mean([x for v in ok.values() for x in v])
        print(f"{name:10s} all {total:.3f} | " + " ".join(f"{k} {np.mean(v):.2f}" for k, v in ok.items()))


if __name__ == "__main__":
    build() if sys.argv[1] == "write" else score(sys.argv[2:])
