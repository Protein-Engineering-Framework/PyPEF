"""plm_train keeps the best epoch's LoRA weights in memory (no model_saves/ files)."""
import os
import sys
from functools import partial

import numpy as np
import torch

# --import-mode=importlib (CI pip_specific step) does not put tests/ on sys.path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_model_pickles import tiny_esm  # noqa: E402
from pypef.plm.inference import (  # noqa: E402
    plm_inference, plm_train, restore_trainable_parameters, snapshot_trainable_parameters
)
from pypef.plm.utils import hybrid_corr_mse_loss  # noqa: E402

L = 12


def toy_data():
    rng = np.random.default_rng(0)
    wt = np.concatenate([[0], rng.integers(4, 24, L - 2), [2]])
    seqs = []
    for i in range(30):
        s = wt.copy()
        pos = 1 + i % (L - 2)
        s[pos] = 4 + (wt[pos] - 4 + 1 + i // 10) % 20
        seqs.append(s)
    return np.array(seqs), rng.normal(size=30), torch.tensor(wt), torch.tensor(np.ones(L, dtype=int))


def test_snapshot_restore_round_trip():
    _, lora, _, _ = tiny_esm()
    snap = snapshot_trainable_parameters(lora)
    assert snap and all('lora_' in k for k in snap)  # only the adapter weights
    frozen = {k: v.clone() for k, v in lora.named_parameters() if not v.requires_grad}
    with torch.no_grad():
        for p in lora.parameters():
            if p.requires_grad:
                p.add_(1.0)
    restore_trainable_parameters(lora, snap)
    for name, p in lora.named_parameters():
        expected = snap[name] if p.requires_grad else frozen[name]
        assert torch.equal(p.detach().cpu(), expected)


def test_plm_train_writes_no_files_and_returns_restored_model_predictions(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    x, y, wt, mask = toy_data()
    _, lora, _, _ = tiny_esm()
    optimizer = torch.optim.Adam(lora.parameters(), lr=1.0)
    preds = plm_train(x, y, partial(hybrid_corr_mse_loss, method='listMLE'), lora, optimizer,
                      wt, mask, batch_size=5, n_epochs=20, device='cpu', seed=42, verbose=False)
    assert os.listdir(tmp_path) == []  # no model_saves/ checkpoints
    assert torch.isfinite(preds).all()
    # Returned predictions come from the model with the restored best-epoch weights
    again = plm_inference(torch.tensor(x), wt, mask, lora, device='cpu', verbose=False)
    torch.testing.assert_close(preds, again.cpu(), rtol=1e-6, atol=1e-5)  # float noise of batching
