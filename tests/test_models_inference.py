"""Model architecture, param budget, determinism and single-window inference invariants."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from evaluator.data import DatasetArtifacts
from loop.config_space import all_model_configs, make_config
from pipeline.models import (
    InputNormalizer,
    MovingAverageDecomposition,
    ResidualMLP,
    build_model,
    count_parameters,
)
from pipeline.train import (
    configure_determinism,
    model_state_hash,
    predict_array,
    predict_one,
    seed_everything,
    train_model,
)
from tests.helpers import ROOT


def test_all_72_models_param_budget_and_finite(cfg):
    configs = all_model_configs(cfg)
    x = torch.randn(2, 96, 7)
    for c in configs:
        model = build_model(c)
        n = count_parameters(model)
        assert n <= 1_000_000, (c.config_id, n)
        model.eval()
        with torch.inference_mode():
            y = model(x)
        assert y.shape == (2, 96, 7)
        assert torch.isfinite(y).all()
    # largest config should still be well under the limit
    biggest = max(all_model_configs(cfg), key=lambda c: count_parameters(build_model(c)))
    assert count_parameters(build_model(biggest)) < 1_000_000


def test_moving_average_replicate_padding_and_identity():
    torch.manual_seed(0)
    z = torch.randn(2, 96, 7)
    for k in (9, 13, 25, 49):
        dec = MovingAverageDecomposition(k, 96)
        trend, seasonal = dec(z)
        assert torch.allclose(trend + seasonal, z, atol=1e-5, rtol=1e-5)
        # manual replication-padded moving average for first position and a middle position
        pad = (k - 1) // 2
        z_np = z.double().numpy()
        for i in (0, 1, 47, 95):
            window = []
            for p in range(i, i + k):
                orig = min(max(p - pad, 0), 95)
                window.append(z_np[:, orig, :])
            ref = np.mean(np.stack(window, axis=0), axis=0)
            got = trend[:, i, :].double().numpy()
            np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-5)


def test_input_normalizers():
    torch.manual_seed(1)
    x = torch.randn(2, 96, 7) * 3 + 5
    # nlinear: subtract last observation per sample
    norm = InputNormalizer("nlinear")
    z, ctx = norm.forward(x)
    assert torch.allclose(z, x - x[:, -1:, :])
    assert torch.allclose(norm.inverse(z, ctx), x)
    # batch-position check: z of sample 1 uses sample 1's last value only
    assert torch.allclose(z[1, 0], x[1, 0] - x[1, 95])
    # revin_no_affine: correction=0 + epsilon inside sqrt
    norm = InputNormalizer("revin_no_affine")
    z, ctx = norm.forward(x)
    mu = x.mean(dim=1, keepdim=True)
    sigma = torch.sqrt(torch.var(x, dim=1, keepdim=True, correction=0) + 1e-5)
    assert torch.allclose(z, (x - mu) / sigma, atol=1e-6)
    assert torch.allclose(norm.inverse(z, ctx), x, atol=1e-5)
    # zero-variance input: no NaN because of eps inside sqrt, no learnable affine params
    const = torch.zeros(1, 96, 7) + 2.0
    zc, ctxc = norm.forward(const)
    assert torch.isfinite(zc).all()
    assert list(norm.parameters()) == []
    # none: identity
    zn, cn = InputNormalizer("none").forward(x)
    assert cn is None and torch.equal(zn, x)


def test_residual_mlp_zero_init_and_shared_weights():
    mlp = ResidualMLP(96, 32, 0.1)
    assert torch.count_nonzero(mlp.fc2.weight) == 0
    assert torch.count_nonzero(mlp.fc2.bias) == 0
    s = torch.randn(2, 96, 7)
    mlp.eval()
    with torch.inference_mode():
        assert torch.count_nonzero(mlp(s)) == 0
    c0 = make_config(25, False, "none", 0)
    c1 = make_config(25, False, "none", 32)
    m0, m1 = build_model(c0), build_model(c1)
    assert m0.residual_mlp is None and m1.residual_mlp is not None
    # MLP params scale with one shared set, not 7 copies
    extra = count_parameters(m1) - count_parameters(m0)
    assert extra == 96 * 32 + 32 + 32 * 96 + 96


def test_unified_inverse_order_and_nlinear_shift_equivariance():
    torch.manual_seed(2)
    c = make_config(13, True, "nlinear", 32)
    model = build_model(c)
    model.eval()
    x = torch.randn(2, 96, 7)
    with torch.inference_mode():
        out = model(x)
        # manual composition: single normalize -> decomposition -> branches -> single inverse
        z, ctx = model.normalizer(x)
        trend_z, seasonal_z = model.decomposition(z)
        fz = model.trend_branch(trend_z) + model.seasonal_branch(seasonal_z) + model.residual_mlp(seasonal_z)
        manual = model.normalizer.inverse(fz, ctx)
    assert torch.allclose(out, manual, atol=1e-6)
    # nlinear: constant shift of the whole input window shifts forecast by the same constant
    x2 = x.clone()
    x2[0] = x2[0] + 4.0
    with torch.inference_mode():
        out2 = model(x2)
    assert torch.allclose(out2[0] - out[0], torch.full_like(out[0], 4.0), atol=1e-4)
    assert torch.allclose(out2[1], out[1], atol=1e-6)


def test_revin_batch_independence():
    torch.manual_seed(3)
    c = make_config(9, False, "revin_no_affine", 32)
    model = build_model(c)
    model.eval()
    x = torch.randn(3, 96, 7)
    with torch.inference_mode():
        out = model(x)
    x2 = x.clone()
    x2[1] = x2[1] * 5 + 10
    with torch.inference_mode():
        out2 = model(x2)
    assert torch.allclose(out2[0], out[0], atol=1e-5)
    assert torch.allclose(out2[2], out[2], atol=1e-5)


def _tiny_artifacts(n_train_windows=64):
    rng = np.random.default_rng(0)
    scaled = rng.normal(size=(96 + n_train_windows + 96, 7)).astype(np.float64)
    windows = np.arange(96, 96 + n_train_windows, dtype=np.int64)
    return DatasetArtifacts(
        raw_values=scaled,
        scaled_values=scaled,
        scaler=None,
        windows={"train": windows},
        data_info={},
        splits={"train": [0, len(scaled)]},
    )


def test_predict_one_invariants_and_predict_array_consistency():
    torch.manual_seed(4)
    c = make_config(13, True, "revin_no_affine", 32)
    model = build_model(c)
    model.eval()
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5, 96, 7)).astype(np.float32)

    # shape errors rejected
    with pytest.raises(ValueError):
        predict_one(model, X)  # [N,96,7]
    with pytest.raises(ValueError):
        predict_one(model, X[0, :, :6])
    with pytest.raises(ValueError):
        predict_one(model, X[0].reshape(-1))

    before = model_state_hash(model)
    single = predict_one(model, X[2])
    assert single.shape == (96, 7)
    batch = predict_array(model, X)
    np.testing.assert_allclose(single, batch[2], rtol=1e-5, atol=1e-6)

    # order invariance
    perm = [4, 0, 2, 1, 3]
    batch_perm = predict_array(model, X[perm])
    np.testing.assert_allclose(batch_perm, batch[perm], rtol=1e-5, atol=1e-6)

    # modifying other windows does not change the current window output
    X_mod = X.copy()
    X_mod[0] += 100.0
    X_mod[4] *= -3.0
    assert np.allclose(predict_one(model, X_mod[2]), single, rtol=1e-5, atol=1e-6)

    # repeated inference is deterministic (dropout disabled in eval)
    assert np.allclose(predict_one(model, X[2]), single, rtol=0, atol=0)
    # params and buffers unchanged by inference
    assert model_state_hash(model) == before


def test_training_determinism_same_seed(cfg):
    configure_determinism(cfg.determinism)
    assert torch.are_deterministic_algorithms_enabled()
    assert torch.backends.cudnn.deterministic is True
    assert torch.backends.cudnn.benchmark is False
    art = _tiny_artifacts(40)
    c = make_config(25, False, "none", 0)
    train_cfg = SimpleNamespace(
        optimizer="Adam", batch_size=16, epochs=1, loss="MSE", early_stopping=False, scheduler="none",
        weight_decay=0.0, gradient_clip_norm=None, num_workers=0, train_shuffle=True, seeds=[0], max_params=1_000_000,
    )
    import tempfile

    with tempfile.TemporaryDirectory() as td:
        ck1 = train_model(c, 0, 0.001, art, training=train_cfg, determinism=cfg.determinism, checkpoint_dir=td, checkpoint_name="a.pt", device="cuda" if torch.cuda.is_available() else "cpu")
        ck2 = train_model(c, 0, 0.001, art, training=train_cfg, determinism=cfg.determinism, checkpoint_dir=td, checkpoint_name="b.pt", device="cuda" if torch.cuda.is_available() else "cpu")
        from pipeline.train import load_model_from_checkpoint

        m1, _ = load_model_from_checkpoint(ck1.checkpoint_path)
        m2, _ = load_model_from_checkpoint(ck2.checkpoint_path)
        assert model_state_hash(m1) == model_state_hash(m2)
        # different seed changes result
        ck3 = train_model(c, 1, 0.001, art, training=train_cfg, determinism=cfg.determinism, checkpoint_dir=td, checkpoint_name="c.pt", device="cuda" if torch.cuda.is_available() else "cpu")
        m3, _ = load_model_from_checkpoint(ck3.checkpoint_path)
        assert model_state_hash(m3) != model_state_hash(m1)
