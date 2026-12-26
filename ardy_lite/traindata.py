"""Training prompts in two steps around the LLM rewriter (augment.py):

python -m ardy_lite.traindata jobs    # data/jobs.jsonl
python -m ardy_lite.traindata merge   # sets/train.json, sets/ood.json
"""

import json
import random
import re
import sys
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

from ardy_lite.prompts import ROOT, join, norm, sanitize_text, seed_motions

ACTIONS = """walking|running|sneaking|jumping|hopping|skipping|crawling|climbing a wall|climbing stairs|climbing a ladder|falling
|getting up from the ground|sitting down|standing up from a chair|kneeling|crouching|lying down|rolling|cartwheels|handstands
|backflips|boxing|kickboxing|karate|judo throws|fencing|sword fighting|spear fighting|archery|shooting a gun|throwing a grenade
|taking cover|dodging|blocking|being hit|dying dramatically|spell casting|zombie walk|robot dance|ballet|hip hop|salsa|waltz
|breakdancing|tap dancing|K-pop dance|folk dance|cheerleading|conducting an orchestra|playing guitar|playing drums|playing piano
|playing violin|singing|basketball|football kick|goalkeeping|tennis|golf|baseball batting|pitching|volleyball|badminton|bowling
|swimming|surfing|skateboarding|skiing|ice skating|rowing|cycling|yoga|push-ups|squats|jumping jacks|stretching|weight lifting
|jump rope|meditating|cooking|eating|drinking|washing dishes|sweeping|mopping|vacuuming|painting a wall|hammering|sawing|digging
|gardening|picking fruit|fishing|carrying a heavy box|pushing a cart|pulling a rope|opening a door|picking something up
|putting something on a shelf|throwing a ball|catching a ball|typing|phone call|taking a selfie|reading|writing on a whiteboard
|tying shoes|putting on a jacket|brushing teeth|combing hair|looking around|searching for something|pointing|waving|bowing
|saluting|clapping|shrugging|handshake|hugging|high five|arguing|laughing|crying|angry gestures|fear|celebrating|tired|drunk
|injured limp|old person|toddler|sleepwalking|shivering|sneezing|coughing|yawning|scratching|dizzy|balancing on a beam
|walking a dog|riding a horse|driving a car|flying like a bird|animal imitation|gorilla|chicken|cat stretch|mime in a box
|fashion runway|marching|patrol guard|bartender|waiter|police officer|magician|preacher|teacher|street performer|stealth takedown
|parkour vault|wall run|sliding|swinging on a rope|tug of war|walking against strong wind|walking in snow|walking in mud
|crossing a river on stones|sideways walking|walking backwards|turning in place|circling|zigzag running|stopping suddenly
|idle standing|curtsy|flexing both arms|nodding|shaking the head|blowing a kiss|catwalk model|thumbs up
|leaning on a wall|sitting cross-legged|warming hands at a fire|umbrella in rain|swatting a fly"""
ACTIONS = [a.replace("\n", "").strip() for a in ACTIONS.split("|")]
STYLES = [
    "a game developer typing short commands, often without 'a person' and without punctuation",
    "an animator writing precise descriptions with body parts, sides, direction and speed",
    "a casual user chatting, lower case, sometimes with small typos",
    "a film director describing the character's mood and story",
    "a person writing one plain full sentence each",
    "someone describing two to four actions in sequence, using words like then, before, after, while and finally",
    "someone using he, she, they, a man, a woman, a soldier, a child or another character as subject",
    "an app that writes one sentence each of 25 to 135 characters, in the form 'A person / girl / woman / man does X.'",
    "an app that writes 'A person / girl / woman does X' with a manner, such as timidly, happily, with small hurried "
    "steps, or like a model on a catwalk",
    "someone who gives exact counts, directions, distances and left or right sides",
]
REWORD = """Rewrite this description of a human motion in 3 different ways. Keep the exact meaning: same actions, order, \
left/right sides, directions, counts and speed.
Line 1: a short command. Line 2: natural everyday wording with different verbs. Line 3: different sentence structure.
Description: {}
Output only the 3 lines, without numbering."""
COMBINE = """These are consecutive steps of one human motion:
{}
Write 2 natural prompts that describe the whole motion in this exact order. Do not copy the wording. \
Line 1: one flowing sentence. Line 2: a compact version. Output only the 2 lines, without numbering."""
EDIT = """Description of a human motion: {}
Write 2 variants that each change exactly one important detail ({}) and keep all other words the same. \
Output only the 2 lines, without numbering."""
INVENT = """Write 10 different text prompts for a human motion generator about: {}.
Write like {}. Each prompt describes only body motion of one person, 3 to 40 words. Make them varied. \
Output only the 10 lines, without numbering."""
DETAILS = ["left or right side", "direction", "speed", "number of repetitions", "body part", "order of the actions",
           "the action itself", "how it ends",
           "left or right hand", "forward or backward", "what the person sits or lies on", "the manner or mood"]  # fmt: skip


def write_jobs():
    rng, motions, seen, jobs = random.Random(0), seed_motions(), set(), []
    val = json.loads((ROOT / "sets/val.json").read_text())["prompts"]
    for fam, split, ov, ev in motions:
        for t in [ov, *(t for _, t in ev)]:
            if split == "train" and t and norm(t) not in seen:
                seen.add(norm(t))
                jobs.append(("reword", split, REWORD.format(t)))
                if rng.random() < 0.5:
                    jobs.append(("edit", split, EDIT.format(t, rng.choice(DETAILS))))
    multi = [(fam, ev) for fam, split, _, ev in motions if split == "train" and len(ev) > 1]
    for fam, ev in rng.sample(multi, 30000):
        k = min(len(ev), rng.choice([2, 2, 3, 4]))
        i = rng.randrange(len(ev) - k + 1)
        steps = [t for _, t in ev[i : i + k]]
        if rng.random() < 0.3:
            rng.shuffle(steps)
        jobs.append(("combine", "train", COMBINE.format("\n".join(f"{j + 1}. {t}" for j, t in enumerate(steps)))))
    held = set(rng.sample(ACTIONS, len(ACTIONS) // 10))
    for a in ACTIONS:
        for s in STYLES:
            for _ in range(6):
                jobs.append(("invent", "val" if a in held else "train", INVENT.format(a, s)))
    for p in val:
        jobs.append(("reword", "val", REWORD.format(p["text"])))
    (ROOT / "data").mkdir(exist_ok=True)
    with open(ROOT / "data/jobs.jsonl", "w") as f:
        for task, split, prompt in jobs:
            f.write(json.dumps({"task": task, "split": split, "prompt": prompt}) + "\n")
    print(len(jobs), "jobs; held-out actions:", sorted(held))


def humanml(split):
    keep = ["texts.zip", f"{split}.txt"]
    d = Path(snapshot_download("lavinal712/HumanML3D", repo_type="dataset", allow_patterns=keep))
    ids = set((d / f"{split}.txt").read_text().split())
    with zipfile.ZipFile(d / "texts.zip") as z:
        for n in sorted(z.namelist()):
            if n.endswith(".txt") and Path(n).stem in ids:
                for line in z.read(n).decode("utf8", "replace").splitlines():
                    yield line.split("#")[0].strip()


def roughen(t, rng):
    """How people really type: lower case, no full stop, now and then a typo."""
    t = t.lower().rstrip(".")
    if rng.random() < 0.3 and len(t) > 8:
        i = rng.randrange(1, len(t) - 2)
        t = t[:i] + t[i + 1] + t[i] + t[i + 2 :]
    return t


def gist(t):
    """Content words only, so 'The man yawns' matches a held-out 'A person yawns.'"""
    drop = "a an the person man woman girl boy someone somebody he she they his her their its one is are with and then"
    return " ".join(w for w in re.findall(r"[a-z]+", t.lower()) if w not in drop.split())


def merge():
    rng, motions = random.Random(1), seed_motions()
    llm = {"train": [], "val": []}
    for line in (ROOT / "data/llm.jsonl").read_text().splitlines():
        r = json.loads(line)
        for t in r["out"].splitlines():
            t = re.sub(r"^\s*(line\s*)?(\d+[.):]|[-*•])\s*", "", t.strip(), flags=re.I).strip("\"'“”` *")
            if 1 < len(t.split()) <= 90 and not re.search(r"[^\x00-\x7f‘’“”–—é]", t):
                llm[r["split"]].append((r["task"], t))
    # Your own test sentences, one per line; optional. They and close variants stay out of training.
    held = ROOT / "data/heldout.txt"
    held = {gist(t) for t in held.read_text().splitlines() if t.strip()} if held.exists() else set()
    hand = (ROOT / "docs/hand_prompts.txt").read_text().splitlines()
    block = {norm(t) for t in hand}
    block |= {norm(t) for s in ("val", "bench") for t in json.loads((ROOT / f"sets/{s}.json").read_text())["texts"]}
    block |= {norm(t) for _, s, ov, ev in motions if s != "train" for t in [ov, *(t for _, t in ev)]}
    block |= {norm(sanitize_text(t)) for t in block if t}

    ood, seen = [], set(block)
    pools = {
        "hand": hand,
        "humanml": rng.sample(sorted(set(humanml("test"))), 500),
        "reword": rng.sample(sorted({t for k, t in llm["val"] if k == "reword"}), 500),
        "invent": rng.sample(sorted({t for k, t in llm["val"] if k == "invent"}), 500),
    }
    for kind, ts in pools.items():
        ood += [{"id": f"{kind}/{i}", "kind": kind, "text": t, "duration": 6.0} for i, t in enumerate(ts) if t]
    seen |= {norm(p["text"]) for p in ood}

    train = []

    def add(kind, t):
        if norm(t) and norm(t) not in seen and norm(sanitize_text(t)) not in block and gist(t) not in held:
            seen.add(norm(t))
            train.append({"kind": kind, "text": t.strip()})

    for _, s, ov, ev in motions:
        if s == "train":
            for t in [ov, *(t for _, t in ev)]:
                add("seed", t)
    multi = [ev for _, s, _, ev in motions if s == "train" and len(ev) > 1]
    for ev in rng.sample(multi, 30000):
        k = min(len(ev), rng.choice([2, 2, 3, 4]))
        i = rng.randrange(len(ev) - k + 1)
        steps = [t for _, t in ev[i : i + k]]
        add("join", join(steps, rng))
        if rng.random() < 0.4:
            add("join", join(steps[::-1], rng))
    for t in humanml("train"):
        add("humanml", t)
    for kind, t in llm["train"]:
        add(kind, t)
    for p in rng.sample(train, len(train) // 12):
        train.append({"kind": "rough", "text": roughen(p["text"], rng)})
    rng.shuffle(train)
    texts = [p["text"] for p in train]
    (ROOT / "sets/train.json").write_text(json.dumps({"kinds": [p["kind"] for p in train], "texts": texts}))
    if (ROOT / "data/heldout.txt").exists():
        ts = (ROOT / "data/heldout.txt").read_text().split("\n")
        ood += [{"id": f"app/{i}", "kind": "app", "text": t, "duration": 4.0} for i, t in enumerate(ts) if t]
    raw = {p["text"] for p in ood}
    (ROOT / "sets/ood.json").write_text(
        json.dumps({"prompts": ood, "texts": sorted(raw | {sanitize_text(t) for t in raw})})
    )
    counts = {k: sum(p["kind"] == k for p in train) for k in sorted({p["kind"] for p in train})}
    print(len(held), "of your own test sentences blocked")
    print(len(train), counts, "| ood", len(ood))


if __name__ == "__main__":
    {"jobs": write_jobs, "merge": merge}[sys.argv[1]]()
