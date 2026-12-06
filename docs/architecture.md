# 公平对比规范与模块接口契约

为了确保 **BC vs Diffusion Policy vs Flow Matching Policy** 的对比结果经得起审稿与复现核查，本项目固定以下控制变量、统计规范与统一接口。

## 1. 严格控制变量（Fair Comparison Protocol）

| 维度 | 固定规范 | 说明 |
| :--- | :--- | :--- |
| **数据集与按局划分** | 官方 PushT Zarr 数据集（206 局，25,650 帧） | 新协议使用 `split_episode_indices(206, val_episodes=20, split_seed=42)` 按局互斥划分为 186 局训练 + 20 局留出验证；历史 v1 模型使用全量 206 局，文档中严格分表不混比 |
| **归一化方式** | Min-Max 归一化到 `[-1, 1]` | 统计量**仅在训练局上拟合**并随 checkpoint 保存，验证集与闭环评测复用同一份归一化器 |
| **观测与动作窗口** | 默认 $T_o = 2,\; T_p = 16,\; T_a = 8$ | PushT 环境步长 `0.1 s (10 Hz)`，$T_a=8$ 对应每 `0.8 s`（`1.25 Hz`）重规划一次；Horizon 消融单独扫描 $T_a \in \{1, 4, 8, 16\}$ |
| **观测编码器** | State：2 层 MLP；Image：ResNet18（GroupNorm + SpatialSoftmax） | 三种策略共用同一编码器类与 `obs_cond_dim=256`；机理对照额外提供 `--use-bn`（BatchNorm）与 `--high-res-feat`（layer4 `stride=1`，特征图由 `3×3` 升至 `6×6`）开关 |
| **动作骨干网络** | 共享 Conditional 1D-UNet（FiLM 注入时间步 $t$ 与观测条件 `obs_cond`） | 三范式总参数量对齐（State `11,479,170` / Image `22,769,602`）。**注意有效参数细节**：BC 传入全零动作占位与 $t=0$，首层 `down1_block1.conv1` 的 `128×2×5 = 1,280` 个权重反向梯度恒为 `0`（仅偏置与后续 FiLM 调制层接收梯度）；已验证 BC 仍能输出随时间变化的动作块（时间恒定预测器训练 loss 下限为 `0.0145`，BC 可降至 `~0.0001`） |
| **优化器与训练细节** | AdamW（`lr=1e-4`）+ Cosine LR + EMA（`decay=0.995`） | 按固定 `total_steps` 对齐梯度更新步数；未对三范式分别做学习率网格搜索，结果代表统一超参基线下的对比 |
| **选模与闭环评测协议** | 选模使用独立验证种子（默认 `--eval-seed-start 200000`），最终测试使用独立种子段，最大步数 `max_steps = 300` | 汇报：**成功率（`coverage >= 0.95`）+ Wilson 95% 置信区间**、**平均最高覆盖率**、**边缘失败局数（`0.90–0.95`）**；支持按局重置策略采样种子以开展逐局配对检验（McNemar / 配对 t / Wilcoxon） |
| **推理延迟与吞吐测速** | 闭环评测前预热 1 整局 rollout，随后在全部评测局次的所有重规划步骤上统计单次 `predict_action` 的均值、`P95` 延迟（ms）与推理吞吐 `1000 / mean_infer_ms`（Hz） | CUDA 下在计时前后均调用 `torch.cuda.synchronize()`；推理吞吐反映模型计算速率，不等同于闭环重规划频率（`10 / T_a` Hz） |
| **已知实现约定（透明披露）** | ① State 模式下 T 块角度直接按 `[0, 2π)` 做 Min-Max 归一化，未做 `sin/cos` 周期化；② DDIM 跳步使用 `np.linspace(99, 0, steps)`（如 `N=3` 取 `[99, 50, 0]`，不同于 diffusers 默认的 `[66, 33, 0]`） | 保持与已存档 checkpoint 及历史实验向后兼容，供复现与审稿透明查阅 |

## 2. 统一策略接口契约（`src/policies/`）

三种范式继承同一个极简基类 `BasePolicy`，仅需实现核心损失与动作生成方法，使 `train.py` 与 `eval.py` 完全与具体算法解耦：

```python
class BasePolicy(nn.Module):
    def compute_action_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """输入归一化后的观测与真值动作块，返回标量主动作 Loss。"""
        ...

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: dict[str, torch.Tensor],
        num_inference_steps: int | None = None,
        sampler: str | None = None,
        clip_sample: bool | None = None,
    ) -> torch.Tensor:
        """输入当前观测窗口，返回预测动作块 [B, T_p, action_dim]（归一化空间）。"""
        ...
```

> 单元测试 `test_three_paradigms_exact_same_parameter_count` 用于作为代码回归保护（防止重构时意外改动某个范式的网络结构），而非单独构成公平性证明。

## 3. 核心数学约定

- **Diffusion Policy**：
  - 离散时间步 $k \in \{0, 1, \dots, 99\}$，$k=0$ 为干净动作 $a_0$，$k=99$ 为近似标准高斯噪声；Cosine 噪声调度与 diffusers `DDPMScheduler` 数值对拍最大误差 `4×10⁻⁶`。
  - 预测目标：注入噪声 $\epsilon_\theta(a_k, k, c)$，Loss 为 $\mathbb{E}[\|\epsilon - \epsilon_\theta(a_k, k, c)\|^2]$。
  - 采样器：支持 **DDPM**（随机采样）与 **DDIM**（确定性跳步采样，$\eta=0$），暴露 `clip_sample` 开关（默认 `True`，用于验证每步 $\hat{x}_0 \in [-1, 1]$ 截断对低步数数值稳定性的关键作用）。
- **Flow Matching Policy (Conditional Flow Matching / Rectified Flow)**：
  - 连续时间 $t \in [0, 1]$，采用线性插值路径 $x_t = (1 - t) x_0 + t x_1$，其中 $x_0 \sim \mathcal{N}(0, I),\; x_1 = a_{\text{gt}}$，目标速度场 $u_t = x_1 - x_0$，从 $t=0$ 积分到 $t=1$。
  - Loss 为 $\mathbb{E}_{t, x_0, x_1}[\|v_\theta(x_t, t, c) - (x_1 - x_0)\|^2]$。
  - 采样器：实现 **Euler ODE** 与 **Midpoint (RK2)** 求解器，支持任意步数（3 / 5 / 10 / 20 / 100 步）。
- **可选潜空间单步预测器（`src/world_model/latent_predictor.py`）**：
  - 默认采用严格因果对齐 `wm_alignment="causal"`：输入 $(z_t, a_t)$ 预测 $\text{stop\_grad}(z_{t+1})$（数据集开启 `return_next_obs=True` 返回真实下一帧并丢弃每局末帧），并在 L2 单位球面上计算 MSE 防止表示坍缩；保留 `legacy_buggy` 仅用于对照复现。

## 4. 视觉 OOD 扰动集合（`src/env/visual_ood.py`）

在 PushT 渲染帧送入策略前注入可控扰动（仅评测阶段，不影响物理引擎，每局由 `seed + 1000003` 派生固定随机流以保证各模型面对完全相同的扰动序列）：

1. **`brightness`**：全局亮度缩放（乘以 `0.65`，即 `-35%`）；
2. **`color_jitter`**：通道白平衡与对比度偏移；
3. **`gaussian_noise`**：加性高斯噪声；
4. **`cutout` / `cutout_fixed` / `cutout_corner`**：`20×20` 纯黑局部遮挡块——其中 `cutout` 为**每帧重新随机位置**，`cutout_fixed` 为**每局固定位置**，`cutout_corner` 为**固定在远离 T 块的左上角**（用于排查机理对照）；
5. **`combined`**：上述多项扰动组合（加 Clean 共 6 组基础对照）。
