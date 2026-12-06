"""模块 4~6 & 9 单元测试：验证三范式同参数量、核心数学性质与世界模型辅助损失。"""

from __future__ import annotations

import pytest
import torch

from src.policies import DiffusionPolicy, FlowMatchingPolicy, build_policy


def _make_batch(obs_mode: str = "state", batch_size: int = 4, obs_horizon: int = 2, pred_horizon: int = 16):
    batch = {"action": torch.rand(batch_size, pred_horizon, 2) * 2 - 1}
    if obs_mode == "state":
        batch["obs"] = torch.rand(batch_size, obs_horizon, 5) * 2 - 1
        batch["next_obs"] = torch.rand(batch_size, 1, 5) * 2 - 1
    else:
        batch["image"] = torch.rand(batch_size, obs_horizon, 3, 96, 96)
        batch["agent_pos"] = torch.rand(batch_size, obs_horizon, 2) * 2 - 1
        batch["next_image"] = torch.rand(batch_size, 1, 3, 96, 96)
        batch["next_agent_pos"] = torch.rand(batch_size, 1, 2) * 2 - 1
    return batch


@pytest.mark.parametrize("obs_mode", ["state", "image"])
def test_three_paradigms_exact_same_parameter_count(obs_mode: str):
    """公平对比铁律：BC / Diffusion / Flow Matching 共享完全相同的核心参数量。"""
    p_bc = build_policy("bc", obs_mode=obs_mode, down_dims=(32, 64, 128))
    p_diff = build_policy("diffusion", obs_mode=obs_mode, down_dims=(32, 64, 128))
    p_flow = build_policy("flow", obs_mode=obs_mode, down_dims=(32, 64, 128))

    assert p_bc.count_parameters() == p_diff.count_parameters() == p_flow.count_parameters()


@pytest.mark.parametrize("policy_type", ["bc", "diffusion", "flow"])
def test_policies_train_step_and_predict_action(policy_type: str):
    """验证三种范式均可正常前向算 Loss、反向传播与闭环推理。"""
    policy = build_policy(policy_type, obs_mode="state", down_dims=(32, 64, 128), use_world_model=True)
    batch = _make_batch("state")

    loss, metrics = policy.compute_loss(batch)
    assert torch.isfinite(loss)
    assert "action_loss" in metrics and "wm_loss" in metrics

    loss.backward()
    # 验证梯度成功回传至编码器与骨干网络
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.obs_encoder.parameters())
    assert has_grad

    policy.eval()
    pred = policy.predict_action({"obs": batch["obs"]}, num_inference_steps=5)
    assert pred.shape == (4, 16, 2)
    assert torch.isfinite(pred).all()


def test_diffusion_noise_schedule_and_samplers():
    """验证 Diffusion 前向加噪信噪比单调衰减，且 DDPM 与低步数 DDIM 均可正常采样。"""
    policy = build_policy("diffusion", obs_mode="state", down_dims=(32, 64, 128), num_train_steps=100)
    assert isinstance(policy, DiffusionPolicy)

    # alpha_bar 应从接近 1 单调递减到接近 0
    ab = policy.alphas_cumprod
    assert ab[0] > 0.98 and ab[-1] < 0.02
    assert (ab[1:] < ab[:-1]).all()

    # 验证 q_sample：k=0 几乎等于 x0，k=99 接近标准高斯噪声
    x0 = torch.ones(64, 16, 2)
    noise = torch.randn_like(x0)
    x_k0 = policy.q_sample(x0, torch.zeros(64, dtype=torch.long), noise)
    x_k99 = policy.q_sample(x0, torch.full((64,), 99, dtype=torch.long), noise)
    assert (x_k0 - x0).abs().mean() < 0.15
    assert (x_k99 - noise).abs().mean() < 0.15

    obs = {"obs": torch.randn(2, 2, 5)}
    policy.eval()
    out_ddpm = policy.predict_action(obs, sampler="ddpm")
    assert out_ddpm.shape == (2, 16, 2) and torch.isfinite(out_ddpm).all()

    for nfe in [20, 10, 5, 3]:
        out_ddim = policy.predict_action(obs, num_inference_steps=nfe, sampler="ddim")
        assert out_ddim.shape == (2, 16, 2) and torch.isfinite(out_ddim).all()


def test_flow_matching_exact_straight_line_ode_recovery():
    """核心数学检验：若速度场完美等于常数 (x_target - x_t) / (1 - t) 或线性流场，ODE 积分应精确还原目标。"""
    policy = build_policy("flow", obs_mode="state", down_dims=(32, 64, 128))
    assert isinstance(policy, FlowMatchingPolicy)

    # 构造恒定目标速度场 v(x, t) = target_x - x_0（当轨迹为直线时，Euler 任意步数都严格命中 target_x！）
    target_x = torch.full((2, 16, 2), 0.75)

    torch.manual_seed(0)
    fixed_x0 = torch.randn((2, 16, 2))
    const_velocity = target_x - fixed_x0

    # 用恒定真实速度场临时替换 _predict_velocity，验证 Euler 与 Midpoint 积分器无 bug
    policy._predict_velocity = lambda x_t, t, obs_cond: const_velocity  # type: ignore[method-assign]

    obs = {"obs": torch.zeros(2, 2, 5)}
    for solver in ["euler", "midpoint"]:
        for nfe in [1, 3, 10]:
            torch.manual_seed(0)
            pred = policy.predict_action(obs, num_inference_steps=nfe, solver=solver)
            assert torch.allclose(pred, target_x, atol=1e-5), f"{solver} NFE={nfe} 未精确还原！"


def test_world_model_causal_alignment_receives_exact_causal_action():
    """10 号审查第 2.4 节第 3 条：验证世界模型预测器输入是 (z_t, a_t) 且目标是 z_{t+1}，绝不错位一帧。"""
    captured = {}
    pol = build_policy(
        "flow",
        obs_mode="state",
        down_dims=(32, 64, 128),
        use_world_model=True,
        wm_alignment="causal",
    )
    assert pol.world_model is not None

    orig_predict = pol.world_model.predict_next_latent

    def spy_predict(z_curr, act):
        captured["z_curr"] = z_curr.detach().clone()
        captured["act"] = act.detach().clone()
        return orig_predict(z_curr, act)

    pol.world_model.predict_next_latent = spy_predict  # type: ignore[method-assign]

    batch = _make_batch("state", batch_size=3, obs_horizon=2, pred_horizon=16)
    with torch.no_grad():
        expected_z_t = pol.obs_encoder.encode_frames(batch)[:, -1]
    loss, metrics = pol.compute_loss(batch)
    assert torch.isfinite(loss) and "wm_loss" in metrics
    # 预测器收到的状态必须是当前帧 z_t（而非 z_{t-1}），动作必须是当前动作 a_t
    assert torch.allclose(captured["z_curr"], expected_z_t, atol=1e-6)
    assert torch.allclose(captured["act"], batch["action"][:, 0], atol=1e-6)
