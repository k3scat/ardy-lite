"""Drop-in replacement for ARDY's 8B text encoder.

from ardy.model import load_model
from ardy_lite.encoder import ArdyLiteEncoder
model = load_model("soma", text_encoder=ArdyLiteEncoder.from_pretrained("path/or/repo"))
"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

DIM = 4096


class ArdyLiteEncoder(nn.Module):
    """Text -> one 4096-d vector per prompt, in the space of ARDY's original LLM2Vec encoder.

    Pools the mean over all tokens and one edge token: the last for a causal backbone, the first otherwise.
    """

    def __init__(self, backbone, tokenizer, hidden=2048, max_length=256):
        super().__init__()
        self.backbone, self.tokenizer = backbone, tokenizer
        self.causal = backbone.config.model_type.startswith("qwen")
        self.hidden, self.max_length = hidden, max_length
        d = 2 * backbone.config.hidden_size
        self.norm = nn.LayerNorm(d)
        self.linear = nn.Linear(d, DIM)
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, DIM))
        self.scale = nn.Parameter(torch.ones(()))

    @classmethod
    def from_backbone(cls, repo, mean, scale):
        """Untrained head on a pretrained backbone. `mean` and `scale` describe the target vectors."""
        enc = cls(AutoModel.from_pretrained(repo, dtype=torch.float32), AutoTokenizer.from_pretrained(repo))
        nn.init.zeros_(enc.mlp[2].weight)
        nn.init.zeros_(enc.mlp[2].bias)
        with torch.no_grad():
            enc.linear.weight.mul_(0.1)
            enc.linear.bias.copy_(mean / scale)
            enc.scale.fill_(scale)
        return enc

    @classmethod
    def from_pretrained(cls, path, device="cuda", dtype=torch.bfloat16, revision=None):
        """Local folder or Hugging Face repo. The backbone runs in `dtype`; the small output head stays in float32."""
        if not Path(path).is_dir():
            from huggingface_hub import snapshot_download

            path = snapshot_download(path, revision=revision)
        path = Path(path)
        conf = json.loads((path / "ardy_lite.json").read_text())
        backbone = AutoModel.from_config(AutoConfig.from_pretrained(path), dtype=dtype)
        enc = cls(backbone, AutoTokenizer.from_pretrained(path), **conf)
        enc.load_state_dict({k: v.float() if not k.startswith("backbone.") else v for k, v in
                             load_file(path / "model.safetensors").items()})  # fmt: skip
        return enc.to(device).eval().requires_grad_(False)

    def save_pretrained(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.backbone.config.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        (path / "ardy_lite.json").write_text(json.dumps({"hidden": self.hidden, "max_length": self.max_length}))
        half = {k: v.detach().to(torch.bfloat16 if k.startswith("backbone.") else torch.float32).cpu().contiguous()
                for k, v in self.state_dict().items()}  # fmt: skip
        save_file(half, path / "model.safetensors", metadata={"format": "pt"})

    def tokenize(self, texts):
        return self.tokenizer(
            [t.strip() for t in texts],
            padding=True,
            padding_side="right",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

    def vectors(self, input_ids, attention_mask):
        """Batched and differentiable; `forward` is the interface ARDY calls."""
        h = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state.float()
        n = attention_mask.sum(1)
        mean = (h * attention_mask[..., None]).sum(1) / n[:, None]
        edge = h[torch.arange(len(h), device=h.device), n - 1] if self.causal else h[:, 0]
        with torch.autocast(h.device.type, enabled=False):
            x = self.norm(torch.cat([mean, edge], -1))
            return (self.linear(x) + self.mlp(x)) * self.scale

    @torch.no_grad()
    def forward(self, text):
        """str or list of str -> ([B, 1, 4096], lengths). One prompt at a time, so batching never changes a result."""
        texts = [text] if isinstance(text, str) else list(text)
        device = self.scale.device
        out = torch.zeros(len(texts), 1, DIM, device=device)
        for i, t in enumerate(texts):
            if t.strip():  # ARDY uses zeros for "no text"
                out[i, 0] = self.vectors(**self.tokenize([t]).to(device))[0]
        return (out[0], 1) if isinstance(text, str) else (out, [1] * len(texts))

    def to(self, device=None, dtype=None):
        """ARDY calls .to(device=..., dtype=...) on its encoder; only the backbone follows `dtype`."""
        if device is not None:
            super().to(device)
        if dtype is not None:
            for p in self.backbone.parameters():  # not .to(dtype): that would also round the position buffers
                p.data = p.data.to(dtype)
        return self

    def get_device(self):
        return self.scale.device
