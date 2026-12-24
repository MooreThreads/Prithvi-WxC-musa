"""Minimal GPU numerical & forward/backward test suite for Prithvi-WxC.

Designed to run on NVIDIA CUDA (A100 reference) and Moore Threads MUSA
(torch_musa on MTT S5000) without external datasets or pretrained weights.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from PrithviWxC.model import PrithviWxC, masked_inference
from PrithviWxC.rollout import rollout_iter


def _get_gpu_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    try:
        import torch_musa  # noqa: F401
    except ImportError:
        pass
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.device("musa")
    pytest.fail("No GPU device available (neither CUDA nor MUSA).")


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.synchronize(device)


def _seed_all(seed: int, device: torch.device) -> None:
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif device.type == "musa" and hasattr(torch, "musa"):
        torch.musa.manual_seed_all(seed)


def _build_compact_model(
    *,
    device: torch.device,
    in_channels: int = 8,
    input_size_time: int = 2,
    in_channels_static: int = 4,
    n_lats_px: int = 32,
    n_lons_px: int = 64,
    patch_size_px: tuple[int, int] = (2, 2),
    mask_unit_size_px: tuple[int, int] = (8, 16),
    embed_dim: int = 64,
    n_blocks_encoder: int = 2,
    n_blocks_decoder: int = 1,
    mlp_multiplier: int = 2,
    n_heads: int = 4,
    mask_ratio_inputs: float = 0.0,
    residual: str = "climate",
    masking_mode: str = "both",
    positional_encoding: str = "fourier",
    encoder_shifting: bool = False,
    decoder_shifting: bool = True,
    checkpoint_encoder: list[int] | None = None,
    checkpoint_decoder: list[int] | None = None,
) -> PrithviWxC:
    static_scaler_len = (
        in_channels_static + 3
        if positional_encoding == "fourier"
        else in_channels_static
    )
    model = PrithviWxC(
        in_channels=in_channels,
        input_size_time=input_size_time,
        in_channels_static=in_channels_static,
        input_scalers_mu=torch.zeros(in_channels, dtype=torch.float32),
        input_scalers_sigma=torch.ones(in_channels, dtype=torch.float32),
        input_scalers_epsilon=1e-6,
        static_input_scalers_mu=torch.zeros(static_scaler_len, dtype=torch.float32),
        static_input_scalers_sigma=torch.ones(static_scaler_len, dtype=torch.float32),
        static_input_scalers_epsilon=1e-6,
        output_scalers=torch.ones(in_channels, dtype=torch.float32),
        n_lats_px=n_lats_px,
        n_lons_px=n_lons_px,
        patch_size_px=patch_size_px,
        mask_unit_size_px=mask_unit_size_px,
        mask_ratio_inputs=mask_ratio_inputs,
        mask_ratio_targets=0.0,
        embed_dim=embed_dim,
        n_blocks_encoder=n_blocks_encoder,
        n_blocks_decoder=n_blocks_decoder,
        mlp_multiplier=mlp_multiplier,
        n_heads=n_heads,
        dropout=0.0,
        drop_path=0.0,
        parameter_dropout=0.0,
        residual=residual,
        masking_mode=masking_mode,
        positional_encoding=positional_encoding,
        encoder_shifting=encoder_shifting,
        decoder_shifting=decoder_shifting,
        checkpoint_encoder=checkpoint_encoder or [],
        checkpoint_decoder=checkpoint_decoder or [],
    )
    return model.to(device)


def _make_synthetic_batch(
    *,
    device: torch.device,
    batch_size: int = 2,
    input_size_time: int = 2,
    in_channels: int = 8,
    in_channels_static: int = 4,
    n_lats_px: int = 32,
    n_lons_px: int = 64,
    positional_encoding: str = "fourier",
    include_climate: bool = True,
) -> dict[str, torch.Tensor]:
    static_channels = (
        in_channels_static + 2
        if positional_encoding == "fourier"
        else in_channels_static
    )
    batch: dict[str, torch.Tensor] = {
        "x": torch.randn(
            batch_size, input_size_time, in_channels, n_lats_px, n_lons_px,
            device=device, dtype=torch.float32,
        ),
        "y": torch.randn(
            batch_size, in_channels, n_lats_px, n_lons_px,
            device=device, dtype=torch.float32,
        ),
        "static": torch.randn(
            batch_size, static_channels, n_lats_px, n_lons_px,
            device=device, dtype=torch.float32,
        ),
        "input_time": torch.full((batch_size,), -6.0, device=device, dtype=torch.float32),
        "lead_time": torch.full((batch_size,), 6.0, device=device, dtype=torch.float32),
    }
    if include_climate:
        batch["climate"] = torch.randn(
            batch_size, in_channels, n_lats_px, n_lons_px,
            device=device, dtype=torch.float32,
        )
    return batch


@pytest.fixture(scope="module")
def gpu_device() -> torch.device:
    return _get_gpu_device()


def test_gpu_environment_available(gpu_device: torch.device) -> None:
    x = torch.randn(16, 16, device=gpu_device)
    y = x @ x.T
    _sync_device(gpu_device)
    assert y.device.type == gpu_device.type
    assert torch.isfinite(y).all()


def test_prithvi_wxc_forward_backward_climate_fourier(gpu_device: torch.device) -> None:
    """Core forward, backward, gradient flow, and optimization step on GPU."""
    _seed_all(42, gpu_device)
    model = _build_compact_model(
        device=gpu_device,
        mask_ratio_inputs=0.5,
        residual="climate",
        masking_mode="both",
        positional_encoding="fourier",
        encoder_shifting=False,
        decoder_shifting=True,
    )
    model.train()
    batch = _make_synthetic_batch(device=gpu_device, positional_encoding="fourier")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # First forward/backward pass (local masking)
    out = model(batch)
    assert out.shape == batch["y"].shape
    assert out.device.type == gpu_device.type
    assert torch.isfinite(out).all()

    loss_initial = F.mse_loss(out, batch["y"])
    assert torch.isfinite(loss_initial)
    loss_initial.backward()
    _sync_device(gpu_device)

    grad_norms = {}
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
        grad_norms[name] = param.grad.norm().item()

    assert grad_norms["mask_token"] > 0.0
    assert grad_norms["patch_embedding.proj.weight"] > 0.0
    assert grad_norms["unembed.weight"] > 0.0

    optimizer.step()
    optimizer.zero_grad()

    # Swap masking mode (global masking) and verify a second training step
    model.swap_masking()
    out_step2 = model(batch)
    assert out_step2.shape == batch["y"].shape
    assert torch.isfinite(out_step2).all()
    loss_step2 = F.mse_loss(out_step2, batch["y"])
    loss_step2.backward()
    _sync_device(gpu_device)
    assert torch.isfinite(loss_step2)


def test_prithvi_wxc_encoder_shifting_and_temporal_residual(
    gpu_device: torch.device,
) -> None:
    """Covers SWINShiftNoBuffer (encoder_shifting), temporal residual, absolute PE."""
    _seed_all(123, gpu_device)
    model = _build_compact_model(
        device=gpu_device,
        mask_ratio_inputs=0.0,
        residual="temporal",
        masking_mode="global",
        positional_encoding="absolute",
        encoder_shifting=True,
        decoder_shifting=True,
    )
    model.train()
    batch = _make_synthetic_batch(
        device=gpu_device,
        positional_encoding="absolute",
        include_climate=False,
    )

    out = model(batch)
    assert out.shape == batch["y"].shape
    assert torch.isfinite(out).all()

    loss = F.mse_loss(out, batch["y"])
    loss.backward()
    _sync_device(gpu_device)

    for name, param in model.named_parameters():
        if name == "mask_token":
            # mask_ratio_inputs == 0.0, so mask_token is not gathered into recon
            continue
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"


def test_prithvi_wxc_gradient_checkpointing_consistency(
    gpu_device: torch.device,
) -> None:
    """Gradient checkpointing produces numerically matching outputs and gradients."""
    _seed_all(7, gpu_device)
    model_ref = _build_compact_model(
        device=gpu_device,
        mask_ratio_inputs=0.0,
        checkpoint_encoder=[],
        checkpoint_decoder=[],
    )
    model_ckpt = _build_compact_model(
        device=gpu_device,
        mask_ratio_inputs=0.0,
        checkpoint_encoder=[0, 1],
        checkpoint_decoder=[0],
    )
    model_ckpt.load_state_dict(model_ref.state_dict())

    batch = _make_synthetic_batch(device=gpu_device, batch_size=1)

    _seed_all(1001, gpu_device)
    out_ref = model_ref(batch)
    loss_ref = F.mse_loss(out_ref, batch["y"])
    loss_ref.backward()

    _seed_all(1001, gpu_device)
    out_ckpt = model_ckpt(batch)
    loss_ckpt = F.mse_loss(out_ckpt, batch["y"])
    loss_ckpt.backward()
    _sync_device(gpu_device)

    torch.testing.assert_close(out_ckpt, out_ref, rtol=1e-4, atol=1e-4)
    for (n1, p1), (n2, p2) in zip(
        model_ref.named_parameters(), model_ckpt.named_parameters(), strict=True
    ):
        assert n1 == n2
        if p1.grad is None:
            continue
        assert p2.grad is not None
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-3, atol=1e-3)


def test_prithvi_wxc_autocast_bfloat16_forward_backward(
    gpu_device: torch.device,
) -> None:
    """Verifies bfloat16 autocast forward/backward path (Flash/Efficient SDPA)."""
    _seed_all(99, gpu_device)
    model = _build_compact_model(device=gpu_device, mask_ratio_inputs=0.0)
    batch = _make_synthetic_batch(device=gpu_device, batch_size=1)

    _seed_all(2002, gpu_device)
    with torch.no_grad():
        out_fp32 = model(batch)

    _seed_all(2002, gpu_device)
    with torch.amp.autocast(device_type=gpu_device.type, dtype=torch.bfloat16):
        out_bf16 = model(batch)
        loss = F.mse_loss(out_bf16, batch["y"])

    loss.backward()
    _sync_device(gpu_device)

    assert torch.isfinite(out_bf16).all()
    assert torch.isfinite(loss)
    max_abs_diff = (out_bf16.float() - out_fp32).abs().max().item()
    assert max_abs_diff < 0.25, f"bf16 vs fp32 max abs diff too large: {max_abs_diff}"


def test_masked_inference_global_and_local(gpu_device: torch.device) -> None:
    """Covers masked_inference with explicit global and local boolean masks on GPU."""
    _seed_all(2025, gpu_device)
    model = _build_compact_model(device=gpu_device, mask_ratio_inputs=0.0)
    model.eval()
    batch = _make_synthetic_batch(device=gpu_device, batch_size=1)

    mask_global = torch.zeros(model.global_shape_mu, dtype=torch.bool, device=gpu_device)
    mask_global[0, 0] = True
    mask_global[1, 1] = True

    mask_local = torch.zeros(model.local_shape_mu, dtype=torch.bool, device=gpu_device)
    mask_local[0, 0] = True

    with torch.no_grad():
        out_global = masked_inference(model, batch, mask_global=mask_global)
        out_local = masked_inference(model, batch, mask_local=mask_local)
    _sync_device(gpu_device)

    assert out_global.shape == batch["y"].shape
    assert out_local.shape == batch["y"].shape
    assert torch.isfinite(out_global).all()
    assert torch.isfinite(out_local).all()


def test_rollout_iter_gpu(gpu_device: torch.device) -> None:
    """Covers multi-step autoregressive rollout_iter forward and backward on GPU."""
    _seed_all(314, gpu_device)
    nsteps = 3
    batch_size = 1
    in_channels = 8
    in_channels_static = 4
    n_lats_px = 32
    n_lons_px = 64

    model = _build_compact_model(
        device=gpu_device,
        in_channels=in_channels,
        in_channels_static=in_channels_static,
        n_lats_px=n_lats_px,
        n_lons_px=n_lons_px,
        mask_ratio_inputs=0.0,
    )
    model.train()

    batch = {
        "x": torch.randn(
            batch_size, 2, in_channels, n_lats_px, n_lons_px,
            device=gpu_device, dtype=torch.float32,
        ),
        "ys": torch.randn(
            batch_size, nsteps, in_channels, n_lats_px, n_lons_px,
            device=gpu_device, dtype=torch.float32,
        ),
        "statics": torch.randn(
            batch_size, nsteps, in_channels_static + 2, n_lats_px, n_lons_px,
            device=gpu_device, dtype=torch.float32,
        ),
        "climates": torch.randn(
            batch_size, nsteps, in_channels, n_lats_px, n_lons_px,
            device=gpu_device, dtype=torch.float32,
        ),
        "input_time": torch.full((batch_size,), -6.0, device=gpu_device, dtype=torch.float32),
        "lead_time": torch.full((batch_size, nsteps), 6.0, device=gpu_device, dtype=torch.float32),
    }

    out = rollout_iter(nsteps=nsteps, model=model, batch=batch)
    assert out.shape == (batch_size, in_channels, n_lats_px, n_lons_px)
    assert torch.isfinite(out).all()

    loss = F.mse_loss(out, batch["ys"][:, -1])
    loss.backward()
    _sync_device(gpu_device)
    assert torch.isfinite(loss)
    assert model.patch_embedding.proj.weight.grad is not None
    assert torch.isfinite(model.patch_embedding.proj.weight.grad).all()


def test_numerical_determinism_eval_gpu(gpu_device: torch.device) -> None:
    """Two identical eval forward passes on GPU with the same seed must agree."""
    _seed_all(777, gpu_device)
    model = _build_compact_model(device=gpu_device, mask_ratio_inputs=0.0)
    model.eval()
    batch = _make_synthetic_batch(device=gpu_device, batch_size=2)

    with torch.no_grad():
        _seed_all(888, gpu_device)
        out1 = model(batch)
        _seed_all(888, gpu_device)
        out2 = model(batch)
    _sync_device(gpu_device)

    torch.testing.assert_close(out1, out2, rtol=1e-5, atol=1e-5)
