"""模块 3 单元测试：验证 State/Image 共享编码器（零 BN）与 1D-UNet 多长度兼容。"""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from src.models import ConditionalUnet1D, build_obs_encoder


def test_image_encoder_has_zero_batchnorm_and_valid_output():
    """验证 ImageObsEncoder 已将全部 BatchNorm2d 替换为 GroupNorm，并正确输出条件向量。"""
    enc = build_obs_encoder(obs_mode="image", obs_horizon=2, cond_dim=256)

    bn_layers = [m for m in enc.modules() if isinstance(m, nn.BatchNorm2d)]
    gn_layers = [m for m in enc.modules() if isinstance(m, nn.GroupNorm)]
    assert len(bn_layers) == 0, "ResNet18 中仍残留 BatchNorm2d！"
    assert len(gn_layers) > 0, "未成功替换为 GroupNorm！"

    obs_dict = {
        "image": torch.rand(4, 2, 3, 96, 96),
        "agent_pos": torch.randn(4, 2, 2),
    }
    z_seq = enc.encode_frames(obs_dict)
    cond = enc(obs_dict)
    assert z_seq.shape == (4, 2, 128)
    assert cond.shape == (4, 256)
    assert torch.isfinite(cond).all()


def test_state_encoder_shapes():
    enc = build_obs_encoder(obs_mode="state", obs_horizon=3, frame_latent_dim=64, cond_dim=128)
    obs_dict = {"obs": torch.randn(4, 3, 5)}
    assert enc.encode_frames(obs_dict).shape == (4, 3, 64)
    assert enc(obs_dict).shape == (4, 128)


@pytest.mark.parametrize("pred_horizon", [8, 10, 16, 24])
def test_conditional_unet1d_arbitrary_horizons(pred_horizon: int):
    """验证 1D-UNet 对 4 的倍数与非 4 的倍数动作块长度都能准确输入输出并反传梯度。"""
    net = ConditionalUnet1D(action_dim=2, global_cond_dim=128, down_dims=(32, 64, 128))
    x = torch.randn(4, pred_horizon, 2, requires_grad=True)
    t = torch.randint(0, 100, (4,))
    cond = torch.randn(4, 128)

    out = net(x, t, cond)
    assert out.shape == (4, pred_horizon, 2)
    out.pow(2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
