# 小白也能彻底看懂的项目深度剖析与面试手撕指南

> 这份文档专为**从零吃透本项目、并能在具身智能 / VLA 面试中把原理、代码、实验统计与审稿级复盘讲透甚至白板手撕**而写。
> 全程采用 **“生活直觉 → 张量形状流转 → 核心源码逐行翻译 → 真实对照与面试怎么答”** 的结构，实事求是，绝不夸大结论。

---

## 第一章：3 分钟俯瞰全局——这个项目到底在干嘛？

想象你在教一个机器人玩 **PushT（桌面推 T 形木块）** 游戏：
- 桌上有一个 **灰色 T 形木块** 和一个 **绿色 T 形目标轮廓**；
- 机器人是一个 **蓝色小圆点**，环境每 `0.1` 秒（`10 Hz`）接收一个目标坐标 `(x, y)`，让它把灰色 T 块推到绿色目标区域里（重叠面积 ≥ 95% 即判成功）。

人类专家玩了 **206 局全部成功**，录下来 25,650 帧示范数据。我们要用**相同的神经网络骨干**，让机器人用 **三种完全不同的“生成动作的思想”** 去模仿人类专家，做严格控制变量的对比与机理排查：

1. **BC（Behavioral Cloning，MSE 直接回归）**：看见画面，网络一步吐出未来动作块，与专家动作算均方误差（MSE）。
2. **Diffusion Policy（扩散策略，DDPM / DDIM）**：训练时往专家动作上加不同强度的高斯噪声，让网络学习预测噪声；推理时从随机噪声出发逐步去噪还原动作。
3. **Flow Matching Policy（流匹配策略，π0 / π0.5 动作专家核心）**：在“标准高斯噪声”和“专家动作”之间拉一条直线插值路径，让网络学习恒定速度场；推理时从随机噪声出发，沿速度场走 3~10 步 ODE 积分得到动作。

### 整套代码数据流一张图看懂

```text
[离线训练期]
官方 206 局录像 (.zarr)
  └─▶ 模块 1 (src/data/): 按局划分(186训练/20留出验证) + 滑窗(看过去2帧, 猜未来16步) + 训练集拟合 [-1, 1] 归一化
        └─▶ 模块 3 (src/models/): 共享观测编码器 -> 256维“局势摘要” obs_cond
              ├─▶ 模块 4 (bc.py):            直接回归动作块            -> MSE Loss
              ├─▶ 模块 5 (diffusion.py):     加噪 -> 预测噪声 eps      -> MSE Loss
              ├─▶ 模块 6 (flow_matching.py): 直线插值 -> 预测速度 v    -> MSE Loss
              └─▶ 模块 9 (world_model/):     (可选对照) 因果对齐 (z_t, a_t) -> stop_grad(z_{t+1}) 辅助 Loss
                    └─▶ AdamW + Cosine LR + EMA(指数移动平均权重) + 独立验证种子选模 -> 保存 best.pt

[在线闭环评测期]
PushT 物理引擎 (gym-pusht 0.1.8)
  └─▶ 模块 2 (src/env/): 维护最新 2 帧观测队列 (+ 可选视觉 OOD 扰动)
        └─▶ 加载 best.pt 的 EMA 权重，按局固定策略噪声种子，调 policy.predict_action() 生成 [-1, 1] 动作块
              └─▶ clamp(-1, 1) -> 反归一化回 [0, 512] 桌面坐标
                    └─▶ Receding Horizon：执行前 T_a=8 步(0.8s) -> 重新规划 -> 循环到成功/300步
```

---

## 第二章：模块 1 深度拆解——数据是怎么喂给神经网络的？

对应源码：[src/data/normalizer.py](../src/data/normalizer.py)、[src/data/pusht_dataset.py](../src/data/pusht_dataset.py)

### 2.1 为什么要把动作和状态归一化到 `[-1, 1]`？
- PushT 桌面坐标原始范围是 `[0, 512]`，而 Diffusion / Flow Matching 的先验起点都是**标准正态分布噪声 $\mathcal{N}(0, 1)$**。
- 如果不归一化，往 `300` 上加一个 `+1.2` 的噪声几乎看不出变化，信噪比调度会完全失效。
- 压到 `[-1, 1]` 后，数据尺度和高斯噪声匹配，推理末段也可以安全 `clamp(-1, 1)` 防止动作飞出桌面。
- **严谨划分**：新协议使用 `split_episode_indices(206, val_episodes=20, split_seed=42)` 按局互斥切出 186 局训练 + 20 局验证，**归一化统计量只在 186 训练局上拟合**，验证集与闭环评测直接复用，彻底杜绝统计泄漏。

### 2.2 什么是 Action Chunking（动作分块）和边界 Padding？
- **看过去 2 帧（$T_o = 2$）**：单张静态图看不出速度和方向，连看 `[t-1, t]` 两帧才能感知运动趋势。
- **猜未来 16 步（$T_p = 16$）**：一次预测一整段 16 步轨迹，动作更连贯（与 ACT、π0/π0.5 一致）。
- **两个边界细节**：
  1. **绝不跨局拼接**：按 `episode_ends` 切开单独滑窗，防止上一局结尾和下一局开头拼在一起。
  2. **首尾 Padding**：
     ```python
     logic_indices = np.arange(start, end)
     clipped_indices = np.clip(logic_indices, 0, ep_len - 1)
     return ep_array[clipped_indices]
     ```
     开头越界重复首帧（与 `env.reset()` 开局一致）；结尾越界重复末帧动作（到位后保持静止）。

### 2.3 `state` 与 `image` 两种模式
- **`state` 模式**：输入 5 维状态 `[蓝点x, 蓝点y, T块x, T块y, T块角度]`，训练快，适合先验证三范式底层数学与 NFE 差异（注：当前直接对 `[0, 2π)` 角度做 Min-Max 归一化，未做 `sin/cos` 周期化，面试被问到可主动指出改进方向）。
- **`image` 模式**：输入 `96×96` RGB 俯视图 + 自身坐标 `agent_pos (2维)`，隐藏 T 块坐标，用于高维视觉对比与视觉 OOD / 架构机理对照。

---

## 第三章：模块 2 深度拆解——闭环考场与 Receding Horizon

对应源码：[src/env/pusht_evaluator.py](../src/env/pusht_evaluator.py)、[src/env/visual_ood.py](../src/env/visual_ood.py)

### 3.1 为什么预测 16 步（$T_p=16$），只执行前 8 步（$T_a=8$）？
这就是 **Receding Horizon Control（滚动时域控制）**：
- 环境步长是 `0.1 s (10 Hz)`，每次执行 $T_a=8$ 步即每 `0.8 s`（`1.25 Hz`）重新观测并规划一次；
- **$T_a$ 太大（如 16）**：开环时间太长（1.6 秒），中间推偏了来不及纠错；
- **$T_a$ 太小（如 1）**：重规划计算量放大 8 倍，且在高不确定性视觉场景下频繁重新采样容易来回切换方向；
- **$T_a \in \{4, 8\}$** 在连贯性、闭环纠错与算力开销之间取得平衡。

### 3.2 评测器里的 4 个专业工程细节
1. **开局队列对齐**：`obs_queue = deque([first_obs] * T_o, maxlen=T_o)`，与训练期 Head Padding 严格一致。
2. **GPU 精准测速**：先预热 1 整局 rollout，随后在每次 `predict_action` 前后调用 `torch.cuda.synchronize()`，统计均值、P95 延迟（ms）与**推理吞吐** `1000 / mean_infer_ms`（Hz）。（注意区分“推理吞吐 Hz”与“实际闭环重规划频率 `10 / T_a` Hz”！）
3. **按局独立固定策略噪声种子**：每局开始按局种子重置随机数，确保不同模型或不同步数在同一个测试种子上具有严格可配对性（支持 McNemar、配对 t 和 Wilcoxon 检验）。
4. **视觉 OOD 固定随机流与对照**：每局由 `seed + 1000003` 派生扰动序列；`cutout` 为每帧随机位置黑块，并新增 `cutout_fixed`（每局固定位置）与 `cutout_corner`（固定左上角远离 T 块）用于机理排查。

---

## 第四章：模块 3 深度拆解——三范式共享的“神经网络大脑”

对应源码：[src/models/obs_encoder.py](../src/models/obs_encoder.py)、[src/models/unet1d.py](../src/models/unet1d.py)

三范式共享同一套编码器与 1D-UNet（总参数量对齐为 State `11,479,170` / Image `22,769,602`；单测 `test_three_paradigms_exact_same_parameter_count` 作为重构回归保护）。

### 4.1 视觉编码器里的两大关键设计（及分辨率权衡）

1. **把所有 `BatchNorm2d` 替换为 `GroupNorm`**（`replace_bn_with_gn`）
   - **原因**：BatchNorm 依赖 batch 统计量和滑动平均 `running_mean/var`，与 EMA 权重、闭环单帧推理及光照分布漂移冲突；GroupNorm 在单张图内部按通道分组做 `(x - mean) / std`，完全不依赖 batch 大小，且对全局线性亮度缩放近似不变。
   - **实测验证**：我们的同协议 GN vs BN 对照直接测得：`-35%` 亮度下，GN 首层特征相对 L2 差仅 `0.00081`、关键点漂移 `0.012 px`、闭环 `30% SR`；而 BN 首层特征差高达 `1.691`（2,081×）、关键点漂移 `37.86 px`（3,105×）、闭环归零 `0% SR`（`p=0.0039`）！
2. **用 `SpatialSoftmax` 取代 `GlobalAvgPool`（并注意特征图分辨率限制！）**
   - `GlobalAvgPool` 会抹平空间坐标；`SpatialSoftmax` 对每个通道的 `H×W` 特征图求 Softmax 热力图并输出加权期望坐标 $(\mathbb{E}[x], \mathbb{E}[y])$，将 512 个通道变为 512 个 2D 关键点。
   - **重要补充（审稿实测修正）**：默认 ResNet18 经过 32× 下采样后，输入 `96×96` 图像只剩下 **`3×3` 的特征图**（每一格对应 `32×32` 像素感受野），**并非“几何位置一点不丢”**，存在明显的空间量化损失！我们为此做了同协议对照：把 `layer4` stride 改为 1 使特征图升至 **`6×6`**，在延迟基本不变的前提下，Flow-5 成功率从 `14%` 提升至 `32%`（`p=0.035`）。

### 4.2 Conditional 1D-UNet 与 FiLM 条件调制
- 输入动作块 `[B, 16, 2]` 转置为 `[B, 2, 16]` 后沿时间轴做 1D 卷积（下采样 `16 → 8 → 4` 捕捉宏观走向，上采样 + Skip Connection `4 → 8 → 16` 恢复局部细节）。
- 时间步编码 `SinusoidalPosEmb`（128 维）与 `obs_cond`（256 维）拼接为 384 维条件向量，经 **FiLM** 在每一层动态预测通道缩放 `scale` 与偏移 `bias`。
- **透明细节（面试加分项）**：因为 BC 喂入全零占位输入 `dummy_action = 0`，首层 `down1_block1.conv1` 的 `128×2×5 = 1,280` 个卷积权重反向梯度恒为 `0`（仅偏置和后续 FiLM 层接收梯度）；但这不影响 BC 输出随时间变化的动作块（BC 训练集 MSE 可降到 `~0.0001`，远低于时间恒定预测器的下限 `0.0145`）。

---

## 第五章：核心源码逐行精读——三大动作生成范式

### 5.1 范式 1：BC（MSE 回归）

对应源码：[src/policies/bc.py](../src/policies/bc.py)

```python
dummy_action = torch.zeros((B, T_p, 2), device=device)
zero_t = torch.zeros((B,), device=device)
pred_action = self.backbone(dummy_action, zero_t, obs_cond)
loss = F.mse_loss(pred_action, action_gt)
```

- **优点**：单步推理（NFE=1），极快（`~7 ms`）。
- **核心短板**：最小化 MSE 的最优解是条件期望 $\mathbb{E}[a \mid o]$，在“左绕/右绕”等多模态局面下容易输出折中动作；在我们的 200 种子独立 State 测试上，虽然 BC 二值成功率（`65.0%`）与 `Flow-3`（`64.0%`）接近，但平均最高覆盖率显著落后（`0.853` vs `0.922–0.936`，`p < 0.0005`），失败局经常出现大偏离。

### 5.2 范式 2：Diffusion Policy（DDPM + DDIM）

对应源码：[src/policies/diffusion.py](../src/policies/diffusion.py)

- **训练**：随机抽离散步 $k \in \{0,\dots,99\}$，按余弦调度加噪 $x_k = \sqrt{\bar{\alpha}_k}x_0 + \sqrt{1-\bar{\alpha}_k}\epsilon$，预测噪声 $\epsilon$。
- **DDPM（100 步随机采样）**：逐步去噪，延迟较高（`~721–747 ms/chunk`）。
- **DDIM（确定性跳步采样）**：每步先反推干净动作估计 $\hat{x}_0$ 并**截断到 `[-1, 1]`（`clip_sample=True`）**，再跳至下一步 $k_{\text{prev}}$：
  $$\hat{x}_0 = \text{clamp}\!\left(\frac{x_k - \sqrt{1 - \bar{\alpha}_k}\,\hat{\epsilon}}{\sqrt{\bar{\alpha}_k}},\; -1,\; 1\right)$$
- **硬核实测发现**：我们的消融实验证明，**DDIM 在少步（3–10 步）不崩高度依赖这一行 `clip_sample=True` 截断**！一旦关掉它，由于 $1/\sqrt{\bar{\alpha}_k}$ 在高噪步数放大微小误差，DDIM 3/5/10 步的离散化 L2 误差暴增至 `73.6–126.0`，闭环成功率全部归零（`0/50`，`p < 1e-8`）。

### 5.3 范式 3：Flow Matching Policy（π0 / π0.5 同款动作专家核心）

对应源码：[src/policies/flow_matching.py](../src/policies/flow_matching.py)

- **直线插值与恒定速度场**：起点 $x_0 \sim \mathcal{N}(0, I)$，终点 $x_1 = a_{\text{gt}}$，中间态 $x_t = (1-t)x_0 + t x_1$，目标速度 $u_t = x_1 - x_0$。
- **训练（6 行核心代码）**：
  ```python
  x_0 = torch.randn_like(action_gt)
  t = torch.rand((B,), device=device)
  x_t = (1.0 - t.view(-1, 1, 1)) * x_0 + t.view(-1, 1, 1) * action_gt
  pred_v = self._predict_velocity(x_t, t, obs_cond)
  loss = F.mse_loss(pred_v, action_gt - x_0)
  ```
- **Euler ODE 采样（5 行核心代码）**：
  ```python
  dt = 1.0 / steps
  x = torch.randn((B, T_p, 2), device=device)
  for i in range(steps):
      t = torch.full((B,), i * dt, device=device)
      x = x + dt * self._predict_velocity(x, t, obs_cond)
  ```
- **关于 `time_scale = 100.0` 的客观说明**：代码中将 $t \in [0, 1]$ 乘以 `100.0` 再送入 `SinusoidalPosEmb`，是为了与 Diffusion 离散步 `[0, 100]` 的频率范围对齐。我们实测了 2,000 步消融：`time_scale = 1 / 10 / 100` 的验证损失分别为 `0.0762 / 0.0777 / 0.0758`，差异极小——所以它只是频率对齐的工程习惯，并非决定成败的敏感超参。

### 5.4 三大范式速查表

| 对比维度 | BC (MSE 回归) | Diffusion Policy (DDPM/DDIM) | Flow Matching Policy |
| :--- | :--- | :--- | :--- |
| **预测目标** | 动作本身 $a$ | 注入噪声 $\epsilon$ | 速度场 $v = x_1 - x_0$ |
| **调度与稳定性** | 无调度 | 需 Cosine 调度；少步强依赖 `clip_sample` 截断 | 无调度表；全程不依赖每步截断 |
| **多模态表达** | 差（条件期望均值化） | 强（多峰分布） | 强（多峰分布） |
| **典型推理步数** | 1 步 | DDPM 100 步 / DDIM 5~20 步 | **Euler 3~10 步**（3 步优势显著） |
| **工业界代表** | 传统模仿学习基线 | Diffusion Policy (RSS'23) | **π0 / π0.5 (Physical Intelligence)** |

---

## 第六章：工程细节与客观复盘

### 6.1 EMA（指数移动平均权重，`src/utils/ema.py`）
EMA 维护平滑影子权重 $\theta_{\text{ema}} \leftarrow \gamma \theta_{\text{ema}} + (1 - \gamma) \theta$（warmup 至 `0.995`）。在 State 模式 50 局独立消融上：Flow-10 开启 EMA 为 `72.0%` vs 关闭 `62.0%`（`+10 pp`, McNemar `p=0.44`）；DDIM-10 开启 EMA 为 `72.0%` vs 关闭 `58.0%`（`+14 pp`, McNemar `p=0.14`, Wilcoxon 覆盖率 `p=0.0037`），方向一致为正。

### 6.2 可选对照：潜空间单步预测器（World Model，`src/world_model/latent_predictor.py`）
- **因果对齐设计**：使用当前帧潜向量与当前动作 $(z_t, a_t)$ 预测下一帧 $\text{stop\_grad}(z_{t+1})$（数据集开启 `return_next_obs=True` 并丢弃每局末帧），在 L2 归一化单位球面上算 MSE 防表示坍缩，推理零开销。
- **诚实踩坑复盘（极佳面试素材）**：
  1. 早期第一版误用了 `(z_{t-1}, a_t) → z_t`（动作滞后 1 帧），自查发现后改为严格因果对齐并用单测锁定；
  2. 随后在严格同协议（186/20 划分、`200000` 选模，30 局 OOD）下对比了 `无 WM 基线`、`因果对齐 WM`、`旧对齐 WM`：诊断显示在 10 Hz 采样下相邻帧极近，`val_wm_loss` 几百步就跌到 `~6.4×10⁻⁵`（**存在近似恒等捷径**），且同协议下无 WM 基线在 6 种视觉条件的平均覆盖率均排第一——说明**单步潜空间预测在高频控制里容易偷懒，后续应改为多步 rollout（如预测 $z_{t+4}/z_{t+8}$）或先自监督预训练编码器**。

---

## 第七章：面试实战宝典（严谨高分话术 + 白板手撕模板）

### 7.1 如何把“项目一（PushT）”和“项目二（π0.5）”串成高分简历故事？
> “我做了两个强联动的具身项目：**项目一**是不依赖黑盒框架、用纯 PyTorch 从零手写并严格对比 BC / Diffusion / Flow Matching（含 200 种子配对检验和同协议机理对照），**项目二**是在 `pi0.5forMyOwnStudy` 里做 Physical Intelligence 的 π0.5 微调与闭环部署。因为 Physical Intelligence 从 π0 第一版开始就采用 **Flow Matching 动作专家**（π0.5 沿用该设计），我想从底层彻底验证它在低去噪步数下到底比 Diffusion DDIM 强在哪里、边界在哪，所以用 PushT 把从数据管道、ODE/DDIM 采样、离散化稳定性到视觉编码器 GroupNorm/SpatialSoftmax 全部验了一遍。”

### 7.2 面试官高频 8 问严谨答法

1. **Q：BC (MSE) 为什么在机器人操作上弱于生成式策略？**
   - 答：专家示范存在多模态性，MSE 收敛到条件期望容易均值化；在 200 种子独立测试上，即使 BC 二值成功率（65%）接近 Flow-3（64%），平均最高覆盖率仍显著落后（`0.853 vs 0.922–0.936`, `p<0.0005`），失败局更容易出现严重推偏。
2. **Q：离线 `val_loss` 反弹是否意味着模型一定在闭环崩坏？**
   - 答：不一定。我们在 186/20 留出验证集上发现 BC、Diffusion、Flow 三者的离线单步 `val_loss` 都在 3k–5k 步触底反弹（Diffusion 升 2.57×、Flow 升 2.87×），但 Diffusion/Flow 在 10k–15k 步闭环成功率仍达 62%–72%。离线单步回归误差和闭环多步动力学鲁棒性并不同步，因此必须用独立验证种子做闭环选模。
3. **Q：为什么把 ResNet18 的 BatchNorm 换成 GroupNorm、AvgPool 换成 SpatialSoftmax？**
   - 答：BN 依赖 batch 统计和 running stats，在闭环单帧推理和亮度偏移下极易失效——我们的同协议对照显示 `-35%` 亮度下 BN 关键点漂移 `37.86 px`、闭环归零 `0%`，而 GN 漂移仅 `0.012 px`、保持 `30%`（`p=0.0039`）。SpatialSoftmax 保留 2D 关键点期望坐标，但要注意 96×96 经标准 ResNet18 下采样只剩 3×3 特征图，把 `layer4` stride 改为 1 升到 6×6 后 Flow-5 成功率从 14% 升至 32%（`p=0.035`）。
4. **Q：Flow Matching 在低 NFE 下为什么比 DDIM 稳？**
   - 答：一方面 200 种子独立配对主检验表明 State 3 步下 Flow 领先 DDIM `+15.5 pp`（`64.0% vs 48.5%`, McNemar `p=0.0032`）；另一方面离散化消融显示，DDIM 少步不崩高度依赖每步 `clip_sample` 强截断（关掉后 3/5/10 步 L2 误差飙到 `73–126`，闭环全 0%），而 Flow Matching 的直线速度场积分天生数值更稳。同时也要客观指出：步数升到 5–10 步后两者在 State 上统计接近，在 Image 200 种子上 DDIM-5 覆盖率反而高于 Flow-5。
5. **Q：Action Chunking 里 $T_o, T_p, T_a$ 怎么权衡？**
   - 答：$T_o$ 提供速度历史，$T_p$ 保证规划长远，$T_a$ 控制重规划周期（PushT 10 Hz 下 $T_a=8$ 对应 0.8s 重规划）。消融显示两端各有一侧显著变差：State 长开环 $T_a=16$ 显著掉分（`p=0.024`），Image 每步重规划 $T_a=1$ 显著掉分（`p=0.017`），$T_a \in \{4, 8\}$ 最实用。
6. **Q：你们的 Image 模式为什么只有 25%–32% 成功率，而 Diffusion Policy 原论文 PushT Image 能到 ~0.91？**
   - 答：双因素共同导致：① 核对官方 `real-stanford/diffusion_policy` 的 `image_pusht_diffusion_policy_cnn.yaml`，官方用 `RandomCrop(84×84)` + `batch_size=64` + `3050 epochs`（逾 1.1M 步），而我们无增强且仅从零训 25k 步（约 62 epochs）；② 默认 ResNet18 输出 3×3 粗糙特征图，升到 6×6 后在同等 25k 步下已有明显正向提升。
7. **Q：为什么局部黑块遮挡（Cutout）会让所有模型 0% 成功率？**
   - 答：我们专门做了 `cutout_fixed` 和 `cutout_corner`（固定在远离 T 块的左上角）对照，结果依然全部 0% 且关键点漂移 `14–17 px`。这说明不是被“跳动遮挡”晃晕，而是 3×3 粗糙特征图 + GroupNorm 局部零值扭曲统计 + SpatialSoftmax 缺乏遮挡增强导致的全局偏移；真机部署需引入 RandomErasing 增强与更长时序记忆。
8. **Q：你的 World Model 辅助损失有效吗？**
   - 答：坦诚说在严格同协议对照下无效。修正因果对齐 `(z_t, a_t) → stop_grad(z_{t+1})` 后，10 Hz 相邻帧变化太小导致预测器快速走近似恒等捷径（`val_wm_loss ~ 6.4e-5`），无 WM 基线在 6 种条件下覆盖率均排第一。这提醒我设计辅助任务不能只看 loss 下降，更要防止时序捷径。

### 7.3 面试白板手撕 30 行默写卡片

```python
# ========== 1. Diffusion Policy（5 行训练） ==========
k = torch.randint(0, K, (B,), device=device)
eps = torch.randn_like(a0)
a_k = sqrt_ab[k].view(-1, 1, 1) * a0 + sqrt_1_minus_ab[k].view(-1, 1, 1) * eps
loss_diff = F.mse_loss(unet(a_k, k, cond), eps)

# ========== 2. DDIM 跳步采样核心（注意 clip_sample 对低步数至关重要！） ==========
eps_pred = unet(x, k, cond)
x0_hat = torch.clamp((x - sqrt_1_minus_ab[k] * eps_pred) / sqrt_ab[k], -1.0, 1.0)
x = sqrt_ab[k_prev] * x0_hat + sqrt_1_minus_ab[k_prev] * eps_pred

# ========== 3. Flow Matching（5 行训练 + 5 行采样） ==========
# 训练：
x0 = torch.randn_like(a_gt)
t = torch.rand((B,), device=device)
x_t = (1.0 - t.view(-1, 1, 1)) * x0 + t.view(-1, 1, 1) * a_gt
loss_fm = F.mse_loss(unet(x_t, t * 100.0, cond), a_gt - x0)

# Euler ODE 采样：
x = torch.randn((B, T_p, action_dim), device=device)
dt = 1.0 / num_steps
for i in range(num_steps):
    t = torch.full((B,), i * dt, device=device)
    x = x + dt * unet(x, t * 100.0, cond)
```

---

## 第八章：真实数据与审稿级复盘——每张图讲清“是什么、为什么、边界在哪”

本章带你按 **7 张高清图表**（全部存于 [docs/figures/](figures/)）复盘完整实验证据：

1. **图 1（[fig1_state_nfe_pareto.png](figures/fig1_state_nfe_pareto.png)）— 独立 200 种子主检验**：
   - State 模式压到 **NFE=3** 时，`Flow-3` 以 **`64.0% (128/200)` `[57.1%, 70.3%]`** 显著战胜 `DDIM-3` 的 **`48.5% (97/200)` `[41.7%, 55.4%]`**（`+15.5 pp`，McNemar **`p = 0.0032`**，Wilcoxon 覆盖率 **`p = 0.0040`**），单块耗时 `19.4 ms`（T4，推理吞吐 `51.5 Hz`）。
   - 同时如实看到：升到 NFE=5/10 后两者统计持平（`75.5% vs 71.0%`、`71.0% vs 75.0%`）；State 大量失败局都集中在 `0.90–0.95` 临界区（`Flow-3` 有 61 局、`DDIM-3` 有 78 局）。
2. **图 2 & 图 6（[fig2_image_nfe_pareto.png](figures/fig2_image_nfe_pareto.png)、[fig6_discretization_and_paired200.png](figures/fig6_discretization_and_paired200.png)）— 离散化稳定性与 Image 200 种子真相**：
   - 图 6 左图直击本质：关掉 `clip_sample` 后，DDIM 3/5/10/20 步 L2 偏差暴增到 `26.4–126.0`、闭环全部 `0%`；Flow Matching 全程不截断即可稳定收敛。
   - 图 6 右图揭示 Image 200 种子细节：`DDIM-5` 覆盖率（`0.696`）和成功率（`28.5%`）均高于 `Flow-5`（`0.544 / 24.0%`），只有压到 3 步时 `DDIM-3` 因 41 局卡在 `0.90–0.95` 门槛外而掉至 `12.5%`（低于 `Flow-3` 的 `27.5%`, `p=0.00013`）。
3. **图 5（[fig5_valsplit_loss_curves.png](figures/fig5_valsplit_loss_curves.png)）— 打破“只有 BC 过拟合”的刻板印象**：
   - 在 186/20 留出验证集上，三种范式的离线单步 `val_loss` 全在 3k–5k 步触底反弹，但 Diffusion/Flow 在 10k–15k 步仍保持高闭环成功率——教会我们用独立验证种子做闭环选模，而不是盲信离线单步 loss。
4. **图 3（[fig3_horizon_ablation.png](figures/fig3_horizon_ablation.png)）— $T_a$ 两端各有一侧显著变差**：
   - State 显著掉分在右端 $T_a=16$（`48%` vs $T_a=4$ `72%`, `p=0.024`），Image 显著掉分在左端 $T_a=1$（`8%` vs $T_a=4/8$ `28%/26%`, `p=0.017/0.031`），综合甜点区仍在 $T_a \in \{4, 8\}$。
5. **图 4 & 图 7（[fig4_visual_ood_and_wm.png](figures/fig4_visual_ood_and_wm.png)、[fig7_mechanism_controls.png](figures/fig7_mechanism_controls.png)）— 同协议机理对照三联实证**：
   - **GN vs BN**：实锤 GroupNorm 对 `-35%` 亮度偏移的决定性保护作用（`p=0.0039`，关键点漂移 `0.012 vs 37.86 px`）；
   - **3×3 vs 6×6**：实锤高分辨率特征图对视觉定位的正向贡献（NFE=5 `14% → 32%`, `p=0.035`）；
   - **WM 三方对照**：实事求是承认单步潜空间预测存在近似恒等捷径、未带来一致 OOD 增益——这种**发现问题、设计同协议对照、诚实修正结论**的科研素养，在面试中往往比“强行讲一个全胜故事”更有含金量。
