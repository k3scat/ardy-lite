"""Prompt sets with family-level hold-out: python -m ardy_lite.prompts

Families that touch the benchmark's content test split are never used for training or validation.
"""

import hashlib
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "ext/bench"  # splits/ and testsuite/ of nvidia/Kimodo-Motion-Gen-Benchmark
sys.path.insert(0, str(ROOT / "ext/kimodo/kimodo"))
from sanitize import sanitize_text  # noqa: E402

SUBJECT = re.compile(r"^(a|the) (person|man|woman|character|figure)\s*,?\s+", re.I)


def norm(t):
    return " ".join(t.lower().split())


def family(filename):
    """'Idle_Left_001__A017_M' -> 'Idle_Left': drop actor, mirror flag and take number."""
    return re.sub(r"_\d+$", "", re.sub(r"__A\d+(_M)?$", "", filename))


def is_val(fam):
    return int(hashlib.sha256(fam.encode()).hexdigest(), 16) % 10 == 0


def join(texts, rng):
    out = texts[0].rstrip()
    for t in texts[1:]:
        rest = SUBJECT.sub("", t.strip(), count=1)
        if rest == t.strip() or rng.random() < 0.4:
            out = f"{out} {rng.choice(['Then', 'Next', 'After that'])}, {t.strip()[0].lower()}{t.strip()[1:]}"
        elif rng.random() < 0.5:
            out = f"{out} {rng.choice(['Then', 'Next', 'After that'])}, the person {rest}"
        else:
            out = f"{out.rstrip('.')}{rng.choice([', then', ' and then'])} {rest}"
    return out if out.endswith((".", "!", "?")) else out + "."


def seed_motions():
    """[(family, split, overview, [(duration, event)])] with split in train/val/test."""
    lines = (BENCH / "splits/test_content_split_paths.txt").read_text().splitlines()
    test = {family(x.strip().split("/")[-1]) for x in lines if x.strip()}
    seed = Path(snapshot_download("nvidia/SEED-Timeline-Annotations", repo_type="dataset", local_files_only=True))
    out = []
    for line in (seed / "timelines.jsonl").read_text().splitlines():
        m = json.loads(line)
        fam = family(m["filename"])
        split = "test" if fam in test else "val" if is_val(fam) else "train"
        # A few labels are leaked annotation templates that contain the word "description".
        ev = [(e["end_time"] - e["start_time"], e["description"].strip()) for e in m["events"]]
        ev = [(d, t) for d, t in ev if t and "description" not in t.lower()]
        ov = m["overview_description"].strip()
        out.append((fam, split, "" if "description" in ov.lower() else ov, ev))
    return out


def bench_cases():
    out = []
    for p in sorted((BENCH / "testsuite/content").rglob("meta.json")):
        rel = p.parent.relative_to(BENCH / "testsuite/content")
        if rel.parts[0].startswith("text2motion"):
            m, motion = [json.loads((p.parent / n).read_text()) for n in ("meta.json", "seed_motion.json")]
            out.append({"id": rel.as_posix(), "kind": rel.parts[1], "family": family(motion["move_name"]),
                        "text": m["text"], "duration": float(m["duration"])})  # fmt: skip
    return out


def write_set(name, prompts):
    """ARDY reads the raw text, the TMR scorer the sanitized one, so both get vectors."""
    raw = {p["text"] for p in prompts}
    texts = sorted(raw | {sanitize_text(t) for t in raw})
    (ROOT / "sets").mkdir(exist_ok=True)
    (ROOT / f"sets/{name}.json").write_text(json.dumps({"prompts": prompts, "texts": texts}))
    print(name, len(prompts), "prompts,", len(texts), "texts")


def val_motion(motions, n=500, seed=0):
    """n single events, n overviews and n joined multi-event prompts, one of each per motion at most."""
    rng = random.Random(seed)
    val = [m for m in motions if m[1] == "val"]
    trained = {norm(t) for fam, s, ov, ev in motions if s != "val" for t in [ov, *(e[1] for e in ev)]}
    rng.shuffle(val)
    seen, by_kind, per_family = set(), defaultdict(list), defaultdict(int)

    def add(kind, fam, text, dur):
        k = norm(text)
        if not k or k in seen or k in trained or len(by_kind[kind]) >= n or per_family[kind, fam] >= 20:
            return
        seen.add(k)
        per_family[kind, fam] += 1
        by_kind[kind].append({"id": f"{kind}/{len(by_kind[kind])}", "kind": kind, "family": fam, "text": text,
                              "duration": round(dur, 2)})  # fmt: skip

    for fam, _, ov, ev in val:
        if not ev:
            continue
        add("overview", fam, ov, sum(d for d, _ in ev))
        d, t = rng.choice(ev)
        add("event", fam, t, d)
        if len(ev) > 1:
            k = min(len(ev), 3 if rng.random() < 0.3 else 2)
            i = rng.randrange(len(ev) - k + 1)
            add("multi", fam, join([t for _, t in ev[i : i + k]], rng), sum(d for d, _ in ev[i : i + k]))
    print("families per kind:", {k: len({p["family"] for p in v}) for k, v in by_kind.items()})
    return [p for v in by_kind.values() for p in v]


def main():
    motions = seed_motions()
    fams = defaultdict(set)
    for fam, s, *_ in motions:
        fams[s].add(fam)
    print({s: len(f) for s, f in fams.items()}, "families")
    write_set("val", val_motion(motions))
    write_set("bench", bench_cases())


if __name__ == "__main__":
    main()
