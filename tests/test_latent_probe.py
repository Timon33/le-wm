import numpy as np
import pytest
import torch

from src.latent_probe import LinearProbe, _compute_metrics


class TestComputeMetrics:
    def test_perfect_linear_fit(self):
        rng = np.random.default_rng(0)
        targets = rng.standard_normal((64, 3)).astype(np.float64)
        preds = targets.copy()
        m = _compute_metrics(preds, targets)
        assert m["mse"] == pytest.approx(0.0, abs=1e-12)
        assert m["r2"] == pytest.approx(1.0, abs=1e-9)
        assert m["pearson"] == pytest.approx(1.0, abs=1e-9)

    def test_r2_bounded_above(self):
        rng = np.random.default_rng(1)
        targets = rng.standard_normal((64, 2)).astype(np.float64)
        preds = rng.standard_normal((64, 2)).astype(np.float64)
        m = _compute_metrics(preds, targets)
        assert m["r2"] <= 1.0 + 1e-9
        assert m["pearson"] >= -1.0 - 1e-9
        assert m["pearson"] <= 1.0 + 1e-9

    def test_pearson_range_random(self):
        rng = np.random.default_rng(2)
        targets = rng.standard_normal((128, 4)).astype(np.float64)
        preds = rng.standard_normal((128, 4)).astype(np.float64)
        m = _compute_metrics(preds, targets)
        assert -1.0 - 1e-9 <= m["pearson"] <= 1.0 + 1e-9
        # R^2 is bounded above by 1 but can be arbitrarily negative.
        assert m["r2"] <= 1.0 + 1e-9

    def test_constant_target_column_pearson_zero(self):
        rng = np.random.default_rng(3)
        targets = rng.standard_normal((64, 2)).astype(np.float64)
        targets[:, 1] = 5.0  # constant column -> undefined correlation
        preds = rng.standard_normal((64, 2)).astype(np.float64)
        m = _compute_metrics(preds, targets)
        assert np.isfinite(m["pearson"])
        # The constant column contributes 0; the other column contributes a
        # finite value in [-1, 1], so the average must lie in [-0.5, 0.5].
        assert -0.5 - 1e-9 <= m["pearson"] <= 0.5 + 1e-9
        assert not np.isnan(m["pearson"])

    def test_shape_mismatch_raises(self):
        preds = np.zeros((10, 2))
        targets = np.zeros((10, 3))
        with pytest.raises(ValueError):
            _compute_metrics(preds, targets)

    def test_1d_inputs(self):
        rng = np.random.default_rng(4)
        targets = rng.standard_normal(64).astype(np.float64)
        preds = targets.copy()
        m = _compute_metrics(preds, targets)
        assert m["mse"] == pytest.approx(0.0, abs=1e-12)
        assert m["pearson"] == pytest.approx(1.0, abs=1e-9)


class TestLinearProbeFit:
    def test_fit_recovers_linear_relationship(self):
        rng = np.random.default_rng(0)
        N, D_in, D_out = 200, 16, 3
        X = rng.standard_normal((N, D_in)).astype(np.float64)
        W = rng.standard_normal((D_in, D_out)).astype(np.float64)
        b = rng.standard_normal(D_out).astype(np.float64)
        y = X @ W + b + 1e-4 * rng.standard_normal((N, D_out))

        from sklearn.linear_model import LinearRegression

        model = LinearRegression().fit(X, y)
        probe = LinearProbe(model)

        X_t = torch.from_numpy(X)
        preds_t = probe.predict(X_t)
        assert preds_t.shape == (N, D_out)
        assert preds_t.dtype == X_t.dtype

        m = _compute_metrics(preds_t.numpy(), y)
        assert m["r2"] > 0.99
        assert m["pearson"] > 0.99

    def test_predict_preserves_device_and_dtype(self):
        rng = np.random.default_rng(1)
        N, D_in, D_out = 64, 8, 2
        X = rng.standard_normal((N, D_in)).astype(np.float32)
        y = rng.standard_normal((N, D_out)).astype(np.float32)

        from sklearn.linear_model import LinearRegression

        model = LinearRegression().fit(X, y)
        probe = LinearProbe(model)

        x_t = torch.from_numpy(X)
        preds = probe.predict(x_t)
        assert preds.dtype == torch.float32
        assert preds.shape == (N, D_out)
