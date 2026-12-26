"""Test prompts written by people who had no part in the training text: python -m ardy_lite.outside

Writes sets/outside.json with up to 500 captions each from KIT Motion-Language (unzip its *_annotations.json files into
ext/kit) and the SnapMoGen test split. One caption per motion, picked at random; anything seen in training is dropped.
"""

import json
import random

from huggingface_hub import hf_hub_download

from ardy_lite.prompts import ROOT, norm, sanitize_text, write_set


def kit(rng):
    """(id, family, captions, seconds). Clip lengths are not in the text files, so every prompt gets six seconds."""
    files = sorted((ROOT / "ext/kit").glob("*_annotations.json"))
    rng.shuffle(files)
    for f in files:
        name = f.name.split("_")[0]
        yield name, name, json.loads(f.read_text(encoding="utf8")), 6.0


def snapmogen(rng):
    get = lambda name: hf_hub_download("Ericguo5513/SnapMoGen", name, repo_type="dataset")  # noqa: E731
    with open(get("data_split_info/test_fnames.txt")) as f:
        test = {x.strip() for x in f if not x.startswith("m_")}  # m_ marks mirrored copies
    with open(get("all_caption_clean.json"), encoding="utf8") as f:
        clips = {k: v["manual"] for k, v in json.load(f).items() if k.split("#")[0] in test}
    for name in rng.sample(sorted(clips), len(clips)):
        recording, start, end = name.split("#")
        yield name, recording, clips[name], (int(end) - int(start)) / 30


def main(n=500):
    seen = {norm(t) for t in json.loads((ROOT / "sets/train.json").read_text())["texts"]}
    prompts = []
    for kind, source in (("kit", kit), ("snapmogen", snapmogen)):
        rng, kept, dropped = random.Random(0), 0, 0
        for name, family, captions, seconds in source(rng):
            captions = [t.strip() for t in captions if t.strip()]
            if kept == n or not captions:
                continue
            text = rng.choice(captions)
            if norm(text) in seen or norm(sanitize_text(text)) in seen:
                dropped += 1
                continue
            seen.add(norm(text))
            kept += 1
            prompts.append({"id": f"{kind}/{name}", "kind": kind, "family": f"{kind}/{family}", "text": text,
                            "duration": round(seconds, 2)})  # fmt: skip
        print(f"{kind}: {kept} kept, {dropped} dropped as seen in training or repeated")
    write_set("outside", prompts)


if __name__ == "__main__":
    main()
