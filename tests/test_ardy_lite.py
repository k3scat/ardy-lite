import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import AutoModel, ModernBertConfig, PreTrainedTokenizerFast, Qwen3Config

from ardy_lite import ArdyLiteEncoder, serve
from ardy_lite.report import ROOT, hits, upper_bound
from ardy_lite.scores import table

SIZE = {"vocab_size": 8, "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2}
TOKENS = {"pad_token_id": 0, "bos_token_id": 1, "eos_token_id": 1, "cls_token_id": 1, "sep_token_id": 1}
CONFIGS = {
    "qwen3": Qwen3Config(**SIZE, num_key_value_heads=2, head_dim=8),
    "modernbert": ModernBertConfig(**SIZE, **TOKENS),
}


@pytest.fixture(params=CONFIGS)
def encoder(request):
    words = ["[PAD]", "[UNK]", "a", "person", "waves", "jumps", "."]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]")
    torch.manual_seed(0)
    return ArdyLiteEncoder(AutoModel.from_config(CONFIGS[request.param]), tok, hidden=8).eval()


def test_save_and_load_keep_the_vectors(encoder, tmp_path):
    encoder.to(dtype=torch.bfloat16)
    encoder.save_pretrained(tmp_path)
    loaded = ArdyLiteEncoder.from_pretrained(tmp_path, device="cpu")
    assert torch.equal(encoder(["a person waves."])[0], loaded(["a person waves."])[0])


def test_batches_match_single_prompts_and_empty_text_is_zero(encoder):
    batch, lengths = encoder(["a person waves.", " ", "a person jumps. a person waves."])
    assert batch.shape == (3, 1, 4096) and lengths == [1, 1, 1]
    assert not batch[1].any()
    assert torch.equal(batch[2], encoder("a person jumps. a person waves.")[0])


def test_repo_id_and_revision_reach_the_hub_unchanged(encoder, tmp_path, monkeypatch):
    encoder.save_pretrained(tmp_path)
    calls = []

    def download(repo, revision):
        calls.append((repo, revision))
        return tmp_path

    monkeypatch.setattr("huggingface_hub.snapshot_download", download)
    ArdyLiteEncoder.from_pretrained("someone/some-model", device="cpu", revision="v1")
    assert calls == [("someone/some-model", "v1")]


def test_hits_count_ranks_and_share_duplicates():
    text = np.eye(5)
    assert hits(text, np.eye(5)).all()
    ranked = np.outer([5, 4, 3, 2, 1], np.ones(5))  # every prompt ranks the motions 0, 1, 2, 3, 4
    assert hits(text, ranked).tolist() == [1, 1, 1, 0, 0]
    twins = text.copy()
    twins[4] = twins[0]
    assert hits(twins, ranked).tolist() == [1, 1, 1, 0, 1]


def test_upper_bound_is_wider_when_families_move_together():
    diff = np.repeat([0.0, 10.0], 50)
    alone, together = upper_bound(diff, np.arange(100)), upper_bound(diff, np.arange(100) // 10)
    assert alone[0] == together[0] == 5 and together[1] > alone[1] > 5


def test_published_scores_give_the_published_numbers():
    t = table(ROOT / "docs/scores/bench.csv")
    assert [round(x, 2) for x in t["qwen06"]] == [69.37, -0.17, 0.42]


@pytest.fixture
def server(tmp_path, monkeypatch):
    class Studio:
        checkpoint, info = "soma", []

        def generate(self, req):
            return req["segments"]

    monkeypatch.setattr(serve, "ROOT", tmp_path)
    monkeypatch.setattr(serve, "WEB", tmp_path / "web")
    (tmp_path / "web").mkdir()
    (tmp_path / "secret.txt").write_text("x")
    http = ThreadingHTTPServer(("127.0.0.1", 0), serve.handler(Studio(), b"skin"))
    threading.Thread(target=http.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{http.server_port}"
    http.shutdown()


def status(url, body=None):
    try:
        return urllib.request.urlopen(url, body).status
    except urllib.error.HTTPError as e:
        return e.code


def test_votes_are_saved_on_a_fresh_clone(server, tmp_path):
    assert status(f"{server}/api/vote", b'{"left": "a", "right": "b", "vote": "a"}') == 200
    assert json.loads((tmp_path / "runs/votes.jsonl").read_text())["vote"] == "a"


def test_bad_requests_get_an_error_code(server):
    assert status(f"{server}/api/generate", b"{}") == 400
    assert status(f"{server}/../secret.txt") == 404
