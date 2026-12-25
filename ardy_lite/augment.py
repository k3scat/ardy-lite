"""Run data/jobs.jsonl through an Apache-licensed LLM with vLLM (own environment): python augment.py <model>"""

import json
import sys
from pathlib import Path

from vllm import LLM, SamplingParams

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    jobs = [json.loads(x) for x in (ROOT / "data/jobs.jsonl").read_text().splitlines()]
    llm = LLM(sys.argv[1], max_model_len=1536, gpu_memory_utilization=0.6, limit_mm_per_prompt={"image": 0, "video": 0})
    params = [
        SamplingParams(temperature=1.0 if j["task"] == "invent" else 0.8, top_p=0.95, max_tokens=700, seed=i)
        for i, j in enumerate(jobs)
    ]
    outs = llm.chat([[{"role": "user", "content": j["prompt"]}] for j in jobs], params)
    with open(ROOT / "data/llm.jsonl", "w") as f:
        for j, o in zip(jobs, outs):
            f.write(json.dumps({"task": j["task"], "split": j["split"], "out": o.outputs[0].text}) + "\n")
    print("LLM_DONE", len(outs))
