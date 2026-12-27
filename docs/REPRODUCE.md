# Reproduce

Needs Linux, a 32 GB GPU, about 60 GB of disk and [uv](https://docs.astral.sh/uv/). Tested with an RTX 5090, PyTorch 2.9.1 and transformers 5.8.1.

## Set up

```sh
git clone https://github.com/nv-tlabs/ardy ext/ardy && git -C ext/ardy checkout e706e27
git clone https://github.com/nv-tlabs/kimodo ext/kimodo && git -C ext/kimodo checkout e1c219c
git clone https://github.com/ubaada/kimodo-qwen-adapter ext/kimodo-qwen-adapter    # only to compare
hf download nvidia/Kimodo-Motion-Gen-Benchmark --repo-type dataset --local-dir ext/bench
hf download nvidia/SEED-Timeline-Annotations --repo-type dataset

# mizu1's encoder, only to compare
git clone https://github.com/mizu1/ardy-0.5b ext/ardy-0.5b && cp -r ext/ardy-0.5b/ardy-0.5b-model/student-final mizu
for f in model.safetensors head.pt; do
  curl -fL -o mizu/$f https://www.modelscope.cn/models/GenshinImpartStart/ardy-0.5b/resolve/master/$f
done

uv venv --python 3.11 && . .venv/bin/activate
uv pip install --torch-backend=auto "torch==2.9.1" -e ext/ardy -e ".[eval]" bitsandbytes accelerate
```

ARDY's original encoder needs Llama 3 8B Instruct. `embed.py` loads it from a public mirror of the same weights.

## Train

```sh
python -m ardy_lite.prompts                                          # validation and benchmark prompts
python -m ardy_lite.traindata jobs
python ardy_lite/augment.py Qwen/Qwen3-VL-4B-Instruct                # in a separate environment with vLLM
python -m ardy_lite.traindata merge                                  # 527k training prompts
python -m ardy_lite.embed teacher sets/val.json sets/ood.json sets/bench.json
python -m ardy_lite.embed teacher-large sets/train.json
python -m ardy_lite.train Qwen/Qwen3-Embedding-0.6B models/qwen06                       # 3.4 h
python -m ardy_lite.train answerdotai/ModernBERT-base models/mbert --max-tokens 9000    # 1.3 h
```

These steps give v0.1. v0.2 continues from those weights for up to 8,000 (Qwen3) and 10,000 (ModernBERT) more steps, with extra prompts for named moves and short commands mixed into the same text. The extra prompts are not in this repo, so v0.2 cannot be rebuilt from it alone.

The loss compares vectors after ARDY's own text layers, because that is the only place they are used. Prompts written by the language model will differ slightly between runs. To keep your own test sentences out of training, put them in `data/heldout.txt` first.

## Test

```sh
python -m ardy_lite.embed models/qwen06 sets/val.json sets/ood.json sets/bench.json
python -m ardy_lite.motion bench teacher qwen06 --seeds 5 && python -m ardy_lite.report bench
python -m ardy_lite.motion val teacher qwen06 --seeds 3 --switch && python -m ardy_lite.report val --switch
```

| Script | What it tests |
|---|---|
| `ardy_lite.outside` | Builds the outside prompts; then embed and test them like the sets above |
| `ardy_lite.memory` | GPU memory and speed |
| `ardy_lite.constrained` | Text plus pose or path constraints |
| `ardy_lite.cross` | Core and G1 checkpoints |
| `ardy_lite.behave` | Left and right, turning, walking direction |

Each file starts with the commands it needs. Every report also writes per-prompt scores to `docs/scores`, and `python -m ardy_lite.scores` turns those into the tables.
