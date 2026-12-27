# ARDY-Lite

English | [简体中文](README.zh-CN.md)

**Run [NVIDIA ARDY](https://github.com/nv-tlabs/ardy) text-to-motion with about 2 GB of GPU memory instead of 15.**

ARDY is small, but the Llama 3 8B encoder that reads its prompts is not. ARDY-Lite replaces that encoder with a small one. ARDY's own weights stay untouched.

![Cartwheel, hip hop, roundhouse kick, breakdance, ninja, K-pop and pirouette with the original, Qwen3 and ModernBERT encoders](media/compare.gif)

*Only the text encoder differs. Same noise for all three, seed 0, no retries. Prompts hand-picked for flashy motion; trails added for looks.*

| | Original | ARDY-Lite Qwen3 | ARDY-Lite ModernBERT |
|---|---|---|---|
| Encoder size | 8B, 14.1 GiB | 0.6B, 1.19 GiB | 0.17B, 0.35 GiB |
| Encoder + ARDY in `nvidia-smi` | 15.63 GiB | 2.69 GiB | 1.85 GiB |
| Time per prompt, RTX 5090 | 27 ms | 9 ms | 5 ms |
| NVIDIA's benchmark, R@3 | 69.2 | 69.2 | 69.3 |
| Prompts from outside sources, R@3 | 37.5 | 36.3 | 36.5 |
| 428 rare moves, from the name alone | 79% | 76% | 74% |
| Weights | [LLM2Vec](https://huggingface.co/McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp-supervised) | [Hugging Face](https://huggingface.co/k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B) | [Hugging Face](https://huggingface.co/k3scat/Llama-3-ARDY-Lite-ModernBERT) |

R@3 is how often a motion's own prompt ranks in the top 3. Differences this small on the benchmark are noise, not an improvement. The outside prompts are 1,000 sentences by people who had no part in the training text. They are hard for the original too. The last row counts how often a name such as "wing chun" gives the right move. Ours were trained on these names ([details](docs/RESULTS.md#named-moves)).

**Which one?** Qwen3 by default, because its vectors stay closer to the original's on new wording. In our motion tests the two score about the same, so take ModernBERT if every megabyte counts.

## New in v0.2: named moves

![Gangnam style, hadouken, wing chun, kamehameha and kendo with the original encoder, v0.1 and v0.2](media/named.gif)

*Only the name in the prompt. Same noise for all three, seed 0. Moves hand-picked because v0.1 missed them.*

v0.1 often missed moves that are rare in motion datasets. v0.2 was trained further on more named moves and short commands. On 428 of the rare moves it trained on, it went from 68% to 76% (Qwen3) and from 68% to 74% (ModernBERT). On ordinary prompts, no difference to v0.1 was larger than chance.

## Use it

Install [ARDY](https://github.com/nv-tlabs/ardy), then:

```sh
pip install git+https://github.com/k3scat/ardy-lite
```

```python
from ardy.model import load_model
from ardy_lite import ArdyLiteEncoder

encoder = ArdyLiteEncoder.from_pretrained("k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B")
model = load_model("soma", text_encoder=encoder)  # also core, core8, g1, g18, soma-kimodo
```

**ARDY's interactive demo:** in `scripts/interactive_demo/loading.py`, return the encoder from `_build_text_encoder`:

```python
from ardy_lite import ArdyLiteEncoder
return ArdyLiteEncoder.from_pretrained("k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B", device=device)
```

Then delete `.cache/text_embeddings`. The demo caches vectors by prompt text only and would keep using the old encoder's.

**Only the vector:** `vectors, _ = encoder(["A person waves."])` gives `[1, 1, 4096]`. Do not normalise it. To run it on a CPU, pass `device="cpu"`: about 100 ms (Qwen3) or 30 ms (ModernBERT) per prompt.

## Memory

![GPU memory of ARDY with each encoder](media/memory.png)

ARDY can also run its original encoder on the CPU. That frees the same GPU memory, but took 15 GB of RAM and about 1.4 s per prompt in our test, against 0.02-0.06 s for these two.

## Quality

![Quality loss of each encoder](media/quality.png)

- **Prompt switches mid-motion, pose and path constraints:** no meaningful loss for either model.
- **All six ARDY checkpoints** (SOMA, Core, G1) were tested with both models.
- Full numbers, method and caveats: [docs/RESULTS.md](docs/RESULTS.md)

![A boxing prompt with five different encoders](media/encoders.gif)

## Limits

- **Names it never trained on can still fail.** Among 35 such moves that the original handles, v0.2 got 54% (Qwen3) and 66% (ModernBERT) right, against 86%. Describing the movement works better than the name.
- English only. Nobody has rated the motions by eye in a controlled test yet.
- ARDY itself often ignores the order of actions in one prompt, with any encoder. Send actions one after another.

## Try your own prompts

A side-by-side viewer with live prompts and a blind test:

```sh
git clone https://github.com/k3scat/ardy-lite && cd ardy-lite
cd web && bun install && bun run build && cd ..
pip install -e ".[eval]"
python -m ardy_lite.serve k3scat/Llama-3-ARDY-Lite-Qwen3-0.6B k3scat/Llama-3-ARDY-Lite-ModernBERT    # port 8787
```

Add `teacher` to include the original encoder (needs 15 GB more). To open it to your network, add `--host 0.0.0.0`; there is no login.

To retrain or repeat the tests, see [docs/REPRODUCE.md](docs/REPRODUCE.md).

## Licence and credits

Code: Apache 2.0. Weights: **Built with Meta Llama 3.** They were trained to match the outputs of a Llama 3 based encoder and are shared under the [Llama 3 licence](https://llama.meta.com/llama3/license/). That licence restricts using Llama 3 outputs to improve other language models. Whether that covers small encoders like these is unclear, so check it before commercial use. ARDY's weights have their own NVIDIA licence.

Built on [ARDY](https://github.com/nv-tlabs/ardy), [Kimodo](https://github.com/nv-tlabs/kimodo), [LLM2Vec](https://github.com/McGill-NLP/llm2vec), [Qwen3-Embedding](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B) and [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base). Training text: [SEED Timeline Annotations](https://huggingface.co/datasets/nvidia/SEED-Timeline-Annotations) by NVIDIA (CC BY 4.0, filtered, reworded and combined), [HumanML3D](https://github.com/EricGuo5513/HumanML3D) and prompts written with language models.

Thanks to [mizu1/ardy-0.5b](https://github.com/mizu1/ardy-0.5b), which started this idea for ARDY, and [ubaada's Kimodo adapter](https://huggingface.co/ubaada/kimodo-qwen3-0.6b-adapter).

Not affiliated with NVIDIA or Meta.
