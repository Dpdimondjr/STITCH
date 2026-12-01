"""Unit and mathematical-property tests for pure STITCH CNF architectures (2D Scene + All-Sky Tabular)."""
import numpy as np
import pytest


def _dummy_scene_batch(batch=8, n_cont=48, seed=123):
    import torch

    g = torch.Generator().manual_seed(seed)
    x_cont = torch.randn(batch, n_cont, generator=g)
    cats = torch.stack(
        [
            torch.randint(0, 5, (batch,), generator=g),
            torch.randint(0, 5, (batch,), generator=g),
            torch.randint(0, 17, (batch,), generator=g),
            torch.randint(0, 120, (batch,), generator=g),
            torch.randint(0, 5, (batch,), generator=g),
        ],
        dim=1,
    )
    phys_scales = torch.rand(batch, 4, generator=g)
    st5 = torch.randn(batch, 5, 11, 11, generator=g)
    st2 = torch.rand(batch, 2, 11, 11, generator=g)
    ph = torch.randn(batch, 2, generator=g) * 0.4
    return x_cont, cats, phys_scales, st5, st2, ph


def test_stitch_cnf_exact_median_and_monotonic_quantiles():
    torch = pytest.importorskip("torch")
    pytest.importorskip("zuko")
    torch.set_num_threads(1)
    from stitch.cnf import StitchCNF

    model = StitchCNF(n_cont=48, width=64, blocks=2, flow_context=16, transforms=2, bins=6)
    model.eval()
    batch = _dummy_scene_batch(batch=6, n_cont=48)
    _, mu = model.encode(*batch)
    q = model.predict_quantiles(*batch)

    torch.testing.assert_close(q["q50"], mu, atol=1e-6, rtol=1e-6)
    assert (q["q025"] < q["q16"]).all()
    assert (q["q16"] < q["q50"]).all()
    assert (q["q50"] < q["q84"]).all()
    assert (q["q84"] < q["q975"]).all()
    assert (q["sigma_68"] > 0).all()
    assert torch.isfinite(q["skewness"]).all()
    assert torch.isfinite(q["tail_ratio"]).all()


def test_stitch_cnf_log_prob_integrates_to_one():
    torch = pytest.importorskip("torch")
    pytest.importorskip("zuko")
    torch.set_num_threads(1)
    from stitch.cnf import StitchCNF

    torch.manual_seed(7)
    model = StitchCNF(n_cont=32, width=32, blocks=1, flow_context=16, transforms=2, bins=6)
    model.eval()
    batch = _dummy_scene_batch(batch=1, n_cont=32, seed=9)
    with torch.no_grad():
        h, mu = model.encode(*batch)
        y_grid = torch.linspace(float(mu.item()) - 15.0, float(mu.item()) + 15.0, 2001)
        h_rep = h.expand(len(y_grid), -1)
        p_rep = batch[2].expand(len(y_grid), -1)
        mu_rep = mu.expand(len(y_grid))
        log_p, _ = model.flow_log_prob(h_rep, p_rep, mu_rep, y_grid)
        integral = float(torch.trapz(torch.exp(log_p), y_grid).item())
    assert abs(integral - 1.0) < 0.015, f"Flow density integral drifted from 1.0: {integral}"


def test_stitch_cnf_samples_match_analytic_quantiles():
    torch = pytest.importorskip("torch")
    pytest.importorskip("zuko")
    torch.set_num_threads(1)
    from stitch.cnf import StitchCNF

    torch.manual_seed(42)
    model = StitchCNF(n_cont=32, width=32, blocks=1, flow_context=16, transforms=2, bins=6)
    model.eval()
    batch = _dummy_scene_batch(batch=2, n_cont=32, seed=42)
    q = model.predict_quantiles(*batch)
    samples = model.sample(*batch, n_samples=4000)
    assert samples.shape == (4000, 2)
    emp_med = torch.quantile(samples, 0.50, dim=0)
    emp_16 = torch.quantile(samples, 0.16, dim=0)
    emp_84 = torch.quantile(samples, 0.84, dim=0)
    torch.testing.assert_close(emp_med, q["q50"], atol=0.12, rtol=0.05)
    torch.testing.assert_close(emp_16, q["q16"], atol=0.12, rtol=0.05)
    torch.testing.assert_close(emp_84, q["q84"], atol=0.12, rtol=0.05)


def test_stitch_cnf_joint_loss_backward():
    torch = pytest.importorskip("torch")
    pytest.importorskip("zuko")
    torch.set_num_threads(1)
    from stitch.cnf import StitchCNF, joint_cnf_loss

    model = StitchCNF(n_cont=32, width=32, blocks=1, flow_context=16, transforms=2, bins=6)
    batch_size, k_partners = 4, 2
    n_tot = batch_size * (1 + k_partners)
    x_cont, cats, psc, st5, st2, ph = _dummy_scene_batch(batch=n_tot, n_cont=32)
    y_all = torch.randn(n_tot) * 0.6

    total, nll, pair = joint_cnf_loss(model, x_cont, cats, psc, st5, st2, ph, y_all, batch_size, k_partners)
    assert torch.isfinite(total) and torch.isfinite(nll) and torch.isfinite(pair)
    total.backward()
    has_cnn_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.scene_cnn.parameters())
    has_flow_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.flow.parameters())
    assert has_cnn_grad and has_flow_grad


def test_stitch_cnf_tabular_and_fourier():
    torch = pytest.importorskip("torch")
    pytest.importorskip("zuko")
    torch.set_num_threads(1)
    from stitch.cnf import StitchCNFTabular, fourier_position_features

    ff = fourier_position_features(np.array([500.0, 1500.0]), np.array([200.0, 1800.0]), np.array([0.1, -0.3]), np.array([-0.2, 0.4]))
    assert ff.shape == (2, 36) and np.isfinite(ff).all()

    x_cont, cats, psc, _, _, _ = _dummy_scene_batch(batch=5, n_cont=36)
    model = StitchCNFTabular(n_cont=36, width=32, blocks=2, flow_context=16, transforms=2, bins=6)
    model.eval()
    h, mu = model.encode(x_cont, cats[:, :4], psc)
    lp, _ = model.flow_log_prob(h, psc, mu, torch.randn(5) * 0.5)
    q = model.predict_quantiles(x_cont, cats[:, :4], psc)
    assert torch.isfinite(lp).all()
    torch.testing.assert_close(q["q50"], mu, atol=1e-6, rtol=1e-6)
    assert (q["q025"] < q["q16"]).all() and (q["q16"] < q["q50"]).all() and (q["q50"] < q["q84"]).all() and (q["q84"] < q["q975"]).all()
