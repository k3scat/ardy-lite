"""Embed a prompt set with any encoder: python -m ardy_lite.embed <encoder> <set.json> [...]

Encoders: teacher (NVIDIA's bf16 LLM2Vec), nf4, ubaada, mizu, or a path to a trained student.
"teacher-large" batches prompts by length, for the training set.
Writes vec/<set>/<name>.npy, aligned with the set's "texts".
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
MNTP = "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp"
LLAMA_MIRROR = "NousResearch/Meta-Llama-3-8B-Instruct"


def single(enc):
    return lambda t: enc([t])[0][0, 0]


def load_teacher():
    """NVIDIA's own loader. Only the gated Llama base is redirected, to a public mirror of the same weights."""
    import os
    import shutil

    local = ROOT / "teacher"
    for repo in (MNTP, f"{MNTP}-supervised"):
        if not (local / repo).exists():
            shutil.copytree(snapshot_download(repo), local / repo)
    # transformers reads a local folder with a config as "base weights plus embedded adapter".
    base = snapshot_download(LLAMA_MIRROR, allow_patterns=["*.json", "model-*.safetensors"])
    for f in Path(base).glob("model*.safetensors*"):
        if not (local / MNTP / f.name).exists():
            (local / MNTP / f.name).symlink_to(f.resolve())
    os.environ["TEXT_ENCODERS_DIR"] = str(local)
    from ardy.model.load_model import load_text_encoder

    enc = load_text_encoder(mode="local", device="cuda")
    del os.environ["TEXT_ENCODERS_DIR"]  # ARDY's wrapper would apply it to every encoder loaded later
    assert enc.model.model.config._name_or_path == "meta-llama/Meta-Llama-3-8B-Instruct", "prompt format would change"
    return enc


def embed_large(enc, texts, out, batch=64):
    """Teacher vectors for many prompts. Batches hold only equal token counts, so there is no padding error."""
    m = enc.model
    prep = ["!@#$%^&*()" + t for t in texts]
    n = [len(x) for x in m.tokenizer([m.prepare_for_tokenization(t) for t in texts]).input_ids]
    order = sorted(range(len(texts)), key=n.__getitem__)
    v = np.lib.format.open_memmap(out, "w+", np.float16, (len(texts), 4096))
    i, t0 = 0, time.time()
    while i < len(order):
        part = [j for j in order[i : i + batch] if n[j] == n[order[i]]]
        v[part] = m._encode([prep[j] for j in part], device="cuda").float().cpu().numpy()
        if i // 50000 != (i + len(part)) // 50000:
            print(f"{i + len(part)}/{len(order)} {time.time() - t0:.0f} s", flush=True)
        i += len(part)
    v.flush()
    check = np.random.default_rng(0).choice(len(texts), 200, replace=False)
    one = np.stack([enc([texts[j]])[0][0, 0].float().cpu().numpy() for j in check])
    cos = (one * v[check]).sum(1) / np.linalg.norm(one, axis=1) / np.linalg.norm(v[check].astype(np.float32), axis=1)
    print(f"batched vs one by one: cosine mean {cos.mean():.5f} min {cos.min():.5f}")


def load_nf4():
    from ardy.model.llm2vec import LLM2VecEncoder

    enc = LLM2VecEncoder(snapshot_download("voxta/Llama-3-8B-LLM2Vec-ARDY-NF4"), None, "bfloat16", 4096, "cuda")
    enc.model.model.config._name_or_path = "meta-llama/Meta-Llama-3-8B-Instruct"
    return single(enc)


def load_ubaada():
    sys.path.insert(0, str(ROOT / "ext/kimodo-qwen-adapter"))
    from kimodo_qwen_encoder import QwenKimodoEncoder

    enc = QwenKimodoEncoder.from_pretrained("ubaada/kimodo-qwen3-0.6b-adapter", device="cuda")
    return single(enc)


def load_mizu():
    """mizu1's student. Causal on purpose: that is how the released encoder behaves (cosine 0.99999 to it)."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer, Qwen2Config, Qwen2Model

    d = ROOT / "mizu"
    tok = AutoTokenizer.from_pretrained(d)
    model = Qwen2Model(Qwen2Config.from_pretrained(d)).to(torch.bfloat16)
    sd = {k.removeprefix("model."): v for k, v in load_file(d / "model.safetensors").items()}
    missing, _ = model.load_state_dict(sd, strict=False)
    assert not missing, missing
    model.cuda().eval()
    head = next(iter(torch.load(d / "head.pt", weights_only=True).values())).float().cuda()

    def encode(t):
        ids = tok(t.strip(), return_tensors="pt").input_ids.cuda()
        return head @ model(input_ids=ids).last_hidden_state[0].float().mean(0)

    return encode


def load(name, device="cuda"):
    """text -> 4096-d vector. `device` only applies to trained students; the others need a GPU."""
    known = {
        "teacher": lambda: single(load_teacher()),
        "nf4": load_nf4,
        "ubaada": load_ubaada,
        "mizu": load_mizu,
    }
    if name in known:
        return known[name]()
    from ardy_lite.encoder import ArdyLiteEncoder

    enc = ArdyLiteEncoder.from_pretrained(name, device=device)
    return single(enc)


@torch.no_grad()
def main():
    name, *sets = sys.argv[1:]
    if name == "teacher-large":
        (s,) = sets
        out = ROOT / "vec" / Path(s).stem / "teacher.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        return embed_large(load_teacher(), json.loads(Path(s).read_text())["texts"], out)
    fn = load(name)
    for s in sets:
        texts = json.loads(Path(s).read_text())["texts"]
        out = ROOT / "vec" / Path(s).stem / f"{Path(name).name}.npy"
        out.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        v = np.stack([fn(t).float().cpu().numpy() for t in texts])
        assert np.isfinite(v).all()
        np.save(out, v)
        ms = (time.time() - t0) / len(texts) * 1000
        gib = torch.cuda.max_memory_allocated() / 2**30
        print(
            f"{out}: {v.shape} norm {np.linalg.norm(v, axis=1).mean():.2f} {ms:.1f} ms/prompt peak {gib:.2f} GiB",
            flush=True,
        )


if __name__ == "__main__":
    main()
