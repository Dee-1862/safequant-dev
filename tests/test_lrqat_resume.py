"""
A LR-QAT run that is paused and resumed must end exactly where an uninterrupted run ends.
CPU only, toy model: no checkpoint is loaded.
"""
import argparse
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

lrqat = pytest.importorskip("experiments.trained_repair.lrqat")
R = lrqat.R


class Toy(nn.Module):
    """Embedding plus linear head returning an object with .logits, like a causal LM."""

    def __init__(self, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.emb = nn.Embedding(32, 16)
        self.head = nn.Linear(16, 32)
        for p in self.parameters():
            p.data = torch.randn(p.shape, generator = g) * 0.3
        self.config = types.SimpleNamespace(use_cache = True)

    def forward(self, input_ids):
        return types.SimpleNamespace(logits = self.head(self.emb(input_ids)))


def make_args(tmp_path, ckpt):
    return argparse.Namespace(
        steps = 24, lr = 5e-3, rank = 4, alpha = 8.0, seq_len = 8, grad_accum = 2, n_bits = 2,
        role = "read", group_size = 128, n_train_docs = 10, temperature = 1.0, ce_weight = 0.0,
        grad_clip = 1.0, val_every = 6, patience = 3, n_val_blocks = 4, layer_lo = None,
        layer_hi = None, grad_checkpointing = False, log_every = 100, ckpt_every = 5,
        ckpt_dir = str(tmp_path / "ck") if ckpt else None)


def run(tmp_path, ckpt, pause_after = None, resume = False, monkeypatch = None):
    """Train a fresh student for the toy setup; optionally pause after a number of steps."""
    monkeypatch.setattr(lrqat, "bnb", None)
    torch.manual_seed(0)
    np.random.seed(0)
    student, teacher = Toy(1), Toy(2)
    for p in teacher.parameters():
        p.requires_grad_(False)
    trainable = list(student.parameters())
    blocks = torch.randint(0, 32, (30, 8))
    args = make_args(tmp_path, ckpt)
    calls = {"n": 0}

    def left():
        calls["n"] += 1
        return 0.0 if pause_after is not None and calls["n"] > pause_after else None

    monkeypatch.setattr(R, "seconds_left", left)
    state = R.load_state(tmp_path / "ck" / R.STATE_FILE) if resume else None
    out = lrqat.train_adapters(student, teacher, trainable, blocks[4:], blocks[:4], args,
                               "cpu", state = state)
    return out, [p.detach().clone() for p in trainable]


def test_pause_and_resume_match_uninterrupted(tmp_path, monkeypatch):
    ref, ref_params = run(tmp_path / "a", ckpt = False, monkeypatch = monkeypatch)

    part, _ = run(tmp_path / "b", ckpt = True, pause_after = 9, monkeypatch = monkeypatch)
    assert part["paused"] and part["steps_run"] == 10
    # the pause must be resumable more than once
    mid, _ = run(tmp_path / "b", ckpt = True, pause_after = 7, resume = True, monkeypatch = monkeypatch)
    assert mid["paused"] and mid["steps_run"] == 18
    out, params = run(tmp_path / "b", ckpt = True, resume = True, monkeypatch = monkeypatch)

    assert not out.get("paused")
    assert out["chunks"] == 3
    assert out["steps_run"] == ref["steps_run"]
    assert out["tokens_seen"] == ref["tokens_seen"]
    assert out["history"] == ref["history"]
    assert out["best_val_kl"] == ref["best_val_kl"]
    for a, b in zip(params, ref_params):
        assert torch.equal(a, b)

    # a finished run can be loaded for the evaluation without training again
    done = R.load_state(tmp_path / "b" / "ck" / R.STATE_FILE)
    assert done["done"]
    fresh = Toy(1)
    stats = lrqat.finish_from_state(done, list(fresh.parameters()), "torch.AdamW")
    assert stats["steps_run"] == ref["steps_run"]
    for a, b in zip(fresh.parameters(), ref_params):
        assert torch.equal(a.detach(), b)


def test_resume_refuses_other_settings(tmp_path, monkeypatch):
    run(tmp_path, ckpt = True, pause_after = 3, monkeypatch = monkeypatch)
    state = R.load_state(tmp_path / "ck" / R.STATE_FILE)
    state["fingerprint"]["lr"] = 1.0
    R.save_state(tmp_path / "ck" / R.STATE_FILE, state)
    with pytest.raises(AssertionError):
        run(tmp_path, ckpt = True, resume = True, monkeypatch = monkeypatch)
