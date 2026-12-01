# 公平对比规范与模块接口契约

为了确保 **BC vs Diffusion Policy vs Flow Matching Policy** 的对比结果具有说服力（经得起面试官追问），本项目在设计之初固定以下控制变量与统一接口。

## 1. 严格控制变量（Fair Comparison Protocol）

| 维度 | 固定规范 | 说明 |
| :--- | :--- | :--- |
| **数据集与划分** | 同一份 PushT 专家示范数据（LeRobot / 官方 PushT zarr） | 所有模型读取完全相同的 `(obs_seq, action_chunk)` 样本 |
| **归一化方式** | Min-Max 归一化到 `[-1, 1]` | 动作与低维状态统一映射到 `[-1, 1]`；图像使用标准归一化 |
| **观测与动作窗口** | 默认 $T_o = 2,\; T_p = 16,\; T_a = 8$ | 消融实验仅在 M8 中单独变动 $T_p, T_a$ |
| **观测编码器** | State 模式：2 层 MLP；Image 模式：ResNet18（GroupNorm + SpatialSoftmax） | 三种策略完全共享同一编码器类与特征维度 `obs_cond_dim` |
| **动作骨干网络** | 共享 Conditional 1D-UNet（FiLM 注入时间步 $t$ 与观测条件 `obs_cond`） | BC 固定传入虚拟时间步 $t = 0$ 与零动作占位输入（或同参数量对齐），确保参数量与表达能力一致 |
| **优化器与训练细节** | AdamW + Cosine LR + EMA（指数移动平均权重） | 相同 batch size、相同总更新步数（而非只比 epoch）、固定随机种子 |
| **闭环评测协议** | 固定 50 个环境种子（如 `seed = 100000..100049`），最大步数 `max_steps = 300` | 汇报：**成功率（coverage ≥ 0.95 或环境 done）** + **平均最大覆盖率（mean max reward）** |
| **推理延迟测速** | 相同设备、warmup 20 次后统计 100 次 `predict_action` 的均值与 P95（ms / Hz） | CUDA 下必须使用 `torch.cuda.synchronize()` 精确计时 |

## 2. 统一策略接口契约（`src/policies/`）

三种范式继承同一个极简基类，仅需实现两个核心方法，从而让 `train.py` 与 `eval.py` 完全与具体算法解耦：

```python
class BasePolicy(nn.Module):
    def compute_loss(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """输入归一化后的观测与真值动作块，返回标量训练 Loss。"""
        ...

    @torch.no_grad()
    def predict_action(
        self,
        obs_dict: dict[str, torch.Tensor],
        num_inference_steps: int | None = None,
    ) -> torch.Tensor:
        """输入当前观测窗口，返回预测动作块 [B, T_p, action_dim]（归一化空间）。"""
        ...
```

## 3. 核心数学约定（提前统一符号，避免混淆）

后续手写代码时统一采用以下时间方向约定（与 π0 / π0.5 及主流实现对齐，具体写代码前会再逐项确认）：

- **Diffusion Policy**：
  - 离散时间步 $k \in \{0, 1, \dots, K-1\}$（如 $K=100$），$k=0$ 为干净动作 $a_0$，$k=K-1$ 为近似标准高斯噪声。
  - 预测目标：噪声 $\epsilon_\theta(a_k, k, c)$，Loss 为 $\mathbb{E}[\|\epsilon - \epsilon_\theta(a_k, k, c)\|^2]$。
  - 采样器：同时实现 **DDPM**（随机采样）与 **DDIM**（确定性加速采样，$\eta=0$）。
- **Flow Matching Policy (Conditional Flow Matching / Rectified Flow)**：
  - 连续时间 $t \in [0, 1]$，采用线性插值路径：
    $$x_t = (1 - t) x_0 + t x_1$$
    其中一端为标准高斯噪声，另一端为真实动作块（实现前约定清晰方向，例如 $x_0 \sim \mathcal{N}(0, I),\; x_1 = a_{\text{gt}}$，目标速度场 $u_t = x_1 - x_0$，从 $t=0$ 积分到 $t=1$）。
  - Loss 为 $\mathbb{E}_{t, x_0, x_1}[\|v_\theta(x_t, t, c) - (x_1 - x_0)\|^2]$。
  - 采样器：实现 **Euler ODE** 与 **Midpoint (RK2)** 求解器，支持任意步数（3 / 5 / 10 / 20 / 100 步）。

## 4. 视觉 OOD 扰动集合（用于 M8）

在 PushT 渲染帧送入策略前注入可控扰动（仅评测阶段，不影响物理引擎）：
1. **光照偏移**：亮度 / 对比度缩放（`±30%` / `±50%`）
2. **颜色抖动**：色相 / 饱和度偏移
3. **传感器噪声**：加性高斯噪声（$\sigma \in \{0.03, 0.06, 0.10\}$）
4. **局部遮挡**：随机矩形黑色遮挡块（Cutout）
