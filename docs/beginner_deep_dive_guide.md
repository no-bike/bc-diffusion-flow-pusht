# 小白也能彻底看懂的项目深度剖析与面试手撕指南

> 这份文档专为**从零吃透本项目、并能在具身智能 / VLA 面试中把原理、代码与实验讲透甚至白板手撕**而写。
> 全程采用 **“生活直觉 → 张量形状流转 → 核心源码逐行翻译 → 面试怎么答”** 的结构，绝不堆砌听不懂的数学黑话。

---

## 第一章：3 分钟俯瞰全局——这个项目到底在干嘛？

想象你在教一个机器人玩 **PushT（桌面推 T 形木块）** 游戏：
- 桌上有一个 **灰色 T 形木块** 和一个 **绿色 T 形目标轮廓**；
- 机器人是一个 **蓝色小圆点**，每 0.1 秒给它发一个目标坐标 `(x, y)`，让它把灰色 T 块推到绿色目标区域里（重叠面积 ≥ 95% 即判成功）。

人类专家玩了 **206 局全部成功**，录下来 25,650 帧示范数据。我们要用**完全相同的神经网络大脑**，让机器人用 **三种完全不同的“生成动作的思想”** 去模仿人类专家，看谁推得最准、最快、最抗干扰：

1. **BC（Behavioral Cloning，MSE 直接回归）**：最直觉的“学霸背答案”——看见画面，网络直接一步吐出动作坐标，算和专家动作的均方误差（MSE）。
2. **Diffusion Policy（扩散策略，DDPM / DDIM）**：先故意往专家动作上泼满高斯噪声变成一团乱麻，让网络学会“看清画面后，把乱麻里的噪声一点点擦掉，还原出动作”。
3. **Flow Matching Policy（流匹配策略，π0 / π0.5 同款动作专家核心！）**：在“一团纯高斯噪声”和“专家动作”之间**直接拉一条笔直的高速公路**，让网络学习公路上每个点的前进速度；推理时从随机噪声出发，沿着速度走 3~10 步就能精准到达专家动作！

### 整套代码数据流一张图看懂

```text
[离线训练期]
官方 206 局录像 (.zarr)
  └─▶ 模块 1 (src/data/): 按局切开 + 滑窗(看过去2帧, 猜未来16步) + 坐标压到 [-1, 1]
        └─▶ 模块 3 (src/models/): 共享观测编码器 -> 256维“局势摘要” obs_cond
              ├─▶ 模块 4 (bc.py):            直接回归动作块            -> MSE Loss
              ├─▶ 模块 5 (diffusion.py):     加噪 -> 预测噪声 eps      -> MSE Loss
              ├─▶ 模块 6 (flow_matching.py): 直线插值 -> 预测速度 v    -> MSE Loss
              └─▶ 模块 9 (world_model/):     (可选彩蛋) 用上一帧+动作预测当前帧潜向量 -> 辅助 Loss
                    └─▶ AdamW + Cosine LR + EMA(指数移动平均权重) -> 保存 best.pt

[在线闭环考试期]
PushT 物理引擎 (gym-pusht)
  └─▶ 模块 2 (src/env/): 维护最新 2 帧观测队列 (+ 可选视觉 OOD 扰动)
        └─▶ 加载 best.pt 的 EMA 权重，调 policy.predict_action() 生成 [-1, 1] 未来 16 步动作块
              └─▶ clamp(-1, 1) -> 反归一化回 [0, 512] 桌面坐标
                    └─▶ Receding Horizon：只执行前 8 步 -> 重新看画面 -> 重新规划 -> 循环到成功/300步
```

---

## 第二章：模块 1 深度拆解——数据是怎么喂给神经网络的？

对应源码：[src/data/normalizer.py](../src/data/normalizer.py)、[src/data/pusht_dataset.py](../src/data/pusht_dataset.py)

### 2.1 为什么要把动作和状态归一化到 `[-1, 1]`？
- PushT 桌面坐标原始范围是 `[0, 512]`（方差几万）。
- Diffusion 和 Flow Matching 的起点都是**标准正态分布噪声 $\mathcal{N}(0, 1)$**（数值几乎都在 `[-3, +3]` 之间）。
- 如果不归一化，往坐标 `300` 上加一个 `+1.2` 的噪声变成 `301.2`，原动作几乎纹丝未动，网络根本学不会“从纯噪声去噪还原动作”。
- 压到 `[-1, 1]` 后，数据尺度和高斯噪声完美匹配，而且采样结束时可以安全地 `clamp(-1, 1)` 防止动作飞出桌面！
- **工程避坑**：`MinMaxNormalizer` 同时支持 NumPy（Dataset 读数据用）和 GPU 上的 PyTorch Tensor（训练/推理用）；对常量特征（`max == min`）用 `eps` 保护防止除零出 `NaN`。

### 2.2 什么是 Action Chunking（动作分块）和边界 Padding？
- **看过去 2 帧（$T_o = 2$）**：单张静态图看不出速度和移动方向，连看 `[t-1, t]` 两帧才能感知动态。
- **猜未来 16 步（$T_p = 16$）**：只猜 1 步容易抖动、卡死；一次规划一整段 16 步轨迹，动作更丝滑（与 ACT、π0.5 完全一致）。
- **两个致命边界坑**：
  1. **绝不能跨局拼接**：206 局录像拼在一个大数组里，必须按 `episode_ends` 切开单独切片，否则第 0 局结尾和第 1 局开头拼在一起，机器人会学到“瞬间瞬移”。
  2. **开头/结尾不够切怎么办？** 我们用极其优雅的 3 行代码解决：
     ```python
     logic_indices = np.arange(start, end)
     clipped_indices = np.clip(logic_indices, 0, ep_len - 1)
     return ep_array[clipped_indices]
     ```
     - **开头越界**（如 `t=0` 要取 `[-1, 0]`）→ clip 成 `[0, 0]` → 重复首帧（与闭环 `env.reset()` 刚开局一模一样！）。
     - **结尾越界**（如快成功了只剩 2 步，要切 16 步动作）→ 超出部分全 clip 到最后一帧 → 重复末帧动作（教会机器人“推到位就停住别乱碰”！）。

### 2.3 为什么同时做 `state` 和 `image` 两种模式？
- **`state` 模式**：输入 5 维数字 `[蓝点x, 蓝点y, T块x, T块y, T块角度]`（上帝视角）。**训练极快**（GPU 几分钟），最适合先验证三大算法本身有没有写错。
- **`image` 模式**：只输入 `96×96` 彩色俯视图 + 机器人自身坐标 `agent_pos (2维)`，**隐藏 T 块坐标**，逼模型靠视觉“看懂”T 块位置，用来做完整视觉主实验和视觉 OOD 消融。

---

## 第三章：模块 2 深度拆解——闭环考场与 Receding Horizon

对应源码：[src/env/pusht_evaluator.py](../src/env/pusht_evaluator.py)、[src/env/visual_ood.py](../src/env/visual_ood.py)

### 3.1 为什么预测 16 步（$T_p=16$），却只执行前 8 步（$T_a=8$）？
这就是机器人控制里鼎鼎大名的 **Receding Horizon Control（滚动时域控制）**：
- 像你开车看前方 100 米规划路线（$T_p=16$），但你不会闭着眼睛把这 100 米一口气开完，而是开 30 米（$T_a=8$）就重新看一眼路况再规划下一段！
- **$T_a$ 太大（比如 16）**：闭环纠错太慢，中途把 T 块推歪了没法及时救回来。
- **$T_a$ 太小（比如 1）**：① 算力开销暴涨 8 倍；② 更致命的是，遇到左右都能绕的多模态局面时，第 1 步选左绕、第 2 步又随机选右绕，结果在原地反复横跳卡死！
- **$T_a = 8$** 刚好在“保持模态连贯”和“及时闭环纠错”之间取得甜点。

### 3.2 评测器里的 3 个专业级工程细节
1. **开局队列严格对齐**：`obs_queue = deque([first_obs] * T_o, maxlen=T_o)`，开局复制首帧填满队列，与模块 1 的 Head Padding 严丝合缝。
2. **GPU 精准测速必须同步**：CUDA / MPS 是异步执行内核的！计时前后必须调用 `torch.cuda.synchronize()`，否则测出来的是“CPU 派活时间”而不是“GPU 真正算完去噪的时间”。
3. **绝对公平的视觉 OOD 随机流**：给每局 OOD 扰动派生固定种子 `seed + 1000003`，确保 BC、Diffusion、Flow Matching 在同一局里看到的**黑色遮挡块位置、高斯噪点完全一模一样**！

---

## 第四章：模块 3 深度拆解——三范式共享的“神经网络大脑”

对应源码：[src/models/obs_encoder.py](../src/models/obs_encoder.py)、[src/models/unet1d.py](../src/models/unet1d.py)

为了做到**绝对公平对比**，BC、Diffusion、Flow Matching 的参数量完全一模一样（单测 `test_three_paradigms_exact_same_parameter_count` 已用断言锁死！），共用同一个编码器和同一个 1D-UNet。

### 4.1 视觉编码器里的两大面试必问改动（`obs_encoder.py`）
如果直接套一个标准图像分类用的 ResNet18，闭环推 T 块会直接翻车！必须动两刀：

1. **把所有 `BatchNorm2d` 全部换成 `GroupNorm`**（`replace_bn_with_gn`）
   - **原因**：BatchNorm 依赖整个 batch 的均值/方差统计量，还维护一组滑动平均 `running_mean/var`。在模仿学习中我们用了 **EMA 权重平滑**，且闭环推理时每次 `batch_size = 1`、画面分布也会随着机器人动作漂移，BatchNorm 的统计量很容易失效导致闭环崩塌！GroupNorm 只在单张图片内部的通道分组上归一化，**完全不依赖 batch 大小**，稳如泰山。
2. **用 `SpatialSoftmax` 取代末层的 `GlobalAvgPool`**
   - **原因**：图像分类关心“图里有没有猫”，不关心猫在左上角还是右下角，所以 `GlobalAvgPool` 把整张特征图求平均扔掉了位置信息；但机器人推方块必须**像素级精确知道蓝点和 T 块在 `(x, y)` 哪儿**！
   - **做法**：`SpatialSoftmax` 对每个通道的 `H×W` 特征图做 Softmax 得到注意力热力图，然后计算加权期望坐标 $(\mathbb{E}[x], \mathbb{E}[y])$，直接把 512 张特征图变成 **512 个 2D 关键点坐标**（1024 维），几何位置一点不丢！

### 4.2 Conditional 1D-UNet 怎么吃下“动作轨迹 + 时间步 + 观测画面”？
- 输入动作块形状 `[B, 16, 2]`（16 个时间步，每步 2 个坐标），转置成 `[B, 2, 16]` 后沿时间轴做 **1D 卷积**：
  - **下采样（16 → 8 → 4）**：视野变宽，看清整段 16 步的宏观走向（比如决定往左绕还是往右绕）；
  - **上采样 + Skip Connection（4 → 8 → 16）**：结合粗粒度规划与细粒度局部位置，恢复精准平滑的每一步坐标。
- **时间步编码（`SinusoidalPosEmb`）**：用不同频率的 $\sin/\cos$ 把一个标量时间步（如 `k=50` 或 `t=0.5`）映射成 128 维向量，告诉网络“现在处于去噪的哪一阶段”。
- **FiLM 条件调制（`ConditionalResidualBlock1D`）**：
  ```python
  scale, bias = self.film_proj(cond).chunk(2, dim=-1)
  h = h * (1.0 + scale.unsqueeze(-1)) + bias.unsqueeze(-1)
  ```
  把 `t_emb`（128 维）和 `obs_cond`（256 维）拼成一个 384 维“总指挥信号”，在 UNet 的**每一层**都动态预测每个通道的缩放 `scale` 和偏移 `bias`，强力控制整段动作的生成方向！

---

## 第五章：全书最核心！三大动作生成范式逐行精读

这三份代码加起来不到 280 行，却是整个具身智能领域过去 3 年演进的精华。我们一个一个彻底吃透！

### 5.1 范式 1：BC（MSE 回归）—— 为什么它会失败？

对应源码：[src/policies/bc.py](../src/policies/bc.py)

```python
# 核心仅 4 行：喂全零占位 + 时间步 0，一步前向直接输出动作，和专家算 MSE
dummy_action = torch.zeros((B, T_p, 2), device=device)
zero_t = torch.zeros((B,), device=device)
pred_action = self.backbone(dummy_action, zero_t, obs_cond)
loss = F.mse_loss(pred_action, action_gt)
```

- **推理速度**：极快，只跑 **1 次**神经网络（NFE = 1）。
- **致命死穴——多模态均值坍缩（Multimodal Averaging）**：
  - 想象开局蓝点正对着灰色 T 块：在 206 局专家示范里，大约一半专家选择**从左边绕下去推**（动作 `-1`），另一半专家选择**从右边绕下去推**（动作 `+1`）。
  - 数学上，最小化均方误差 $\mathbb{E}[\|\hat{a} - a\|^2]$ 的唯一最优解是**条件期望 $\mathbb{E}[a \mid o]$**！
  - 左绕 `-1` 和右绕 `+1` 的平均值是 **`0`**——于是 BC 学出来的动作就是**笔直往正中间撞向 T 块，直接卡死推不动**！
  - 这就是为什么纯 MSE 回归在复杂灵巧操作任务上始终有天花板，必须升级为能表达**多峰概率分布**的生成式策略！

---

### 5.2 范式 2：Diffusion Policy（DDPM + DDIM）—— 泼墨与擦画

对应源码：[src/policies/diffusion.py](../src/policies/diffusion.py)

#### ① 形象理解
把一段干净的专家动作 $x_0$ 想象成一幅画：
- **训练期（学当“擦墨大师”）**：随机挑一个污染程度 $k \in \{0, \dots, 99\}$，按余弦调度系数 $\bar{\alpha}_k$ 往画上泼对应浓度的标准高斯噪声 $\epsilon \sim \mathcal{N}(0, I)$：
  $$x_k = \sqrt{\bar{\alpha}_k}\, x_0 + \sqrt{1 - \bar{\alpha}_k}\, \epsilon$$
  （$k=0$ 时 $\bar{\alpha}_0 \approx 1$，几乎还是原画；$k=99$ 时 $\bar{\alpha}_{99} \approx 0$，彻底变成一团纯白噪点！）
  然后把脏画 $x_k$、污染等级 $k$ 和当前画面 `obs_cond` 交给 1D-UNet，让它猜**“刚才到底泼了什么噪声 $\epsilon$？”**
  ```python
  timesteps = torch.randint(0, self.num_train_steps, (B,), device=device)
  noise = torch.randn_like(action_gt)
  noisy_action = self.q_sample(action_gt, timesteps, noise)
  eps_pred = self.backbone(noisy_action, timesteps, obs_cond)
  loss = F.mse_loss(eps_pred, noise)
  ```
- **为什么它能解决多模态问题？**
  推理时我们是从一个**随机抽取的高斯噪声 $x_{99} \sim \mathcal{N}(0, I)$** 出发的！如果这次抽到的随机起点稍微偏左，去噪过程就会把它顺滑地雕琢成一条完整的“左绕轨迹”；如果下次起点稍微偏右，就会雕琢成一条完整的“右绕轨迹”——**绝不会把左右取平均！**

#### ② DDPM vs DDIM 两种采样器有什么区别？
- **DDPM（100 步随机去噪）**：每一步只敢擦掉 1% 的噪声，还按后验方差 $\tilde{\beta}_k$ 重新撒一点小噪声保持随机性；必须老老实实走完 **100 步（NFE=100）**，效果好但推理慢！
- **DDIM（跳步确定性加速，支持 20 / 10 / 5 / 3 步）**：核心思想是**每一步都先直接反推出当前的“终极干净画猜测 $\hat{x}_0$”**：
  $$\hat{x}_0 = \text{clamp}\!\left(\frac{x_k - \sqrt{1 - \bar{\alpha}_k}\,\hat{\epsilon}}{\sqrt{\bar{\alpha}_k}},\; -1,\; 1\right)$$
  然后再按目标下一步 $k_{\text{prev}}$ 的信噪比直接跳过去（例如从 99 直接跳到 74 → 49 → 24 → 0，只走 5 步！）：
  $$x_{k_{\text{prev}}} = \sqrt{\bar{\alpha}_{k_{\text{prev}}}}\,\hat{x}_0 + \sqrt{1 - \bar{\alpha}_{k_{\text{prev}}}}\,\hat{\epsilon}$$
  - **局限**：Diffusion 的底层去噪轨迹在几何上是**弯曲的**，当你强行压到 3~5 步大跨步跳跃时，切线方向偏离弯道，精度往往开始掉崖——这正是下一代主角 **Flow Matching** 登场的理由！

---

### 5.3 范式 3：Flow Matching Policy（π0 / π0.5 同款核心！）—— 拉直的高速公路

对应源码：[src/policies/flow_matching.py](../src/policies/flow_matching.py)

你会惊讶地发现：**Flow Matching 比 Diffusion 数学更简单、代码更短、推理更快！**

#### ① 形象理解
不再搞复杂的 $\beta_k, \alpha_k, \bar{\alpha}_k$ 调度表了！我们在时间 $t \in [0, 1]$ 上规定：
- **起点（$t = 0$）**：纯标准高斯噪声 $x_0 \sim \mathcal{N}(0, I)$
- **终点（$t = 1$）**：真实专家动作块 $x_1 = a_{\text{gt}}$
- **中间任意时刻 $t$**：直接用**直线**把起点和终点连起来！
  $$x_t = (1 - t)\, x_0 + t\, x_1$$
- **这条直线上的前进速度是多少？** 对 $t$ 求个初中导数：
  $$u_t = \frac{dx_t}{dt} = x_1 - x_0 \quad\text{（全程恒定速度！）}$$

#### ② 训练代码（真的只有 6 行！）
```python
x_0 = torch.randn_like(action_gt)             # 起点：纯高斯噪声
x_1 = action_gt                               # 终点：真实动作块
t = torch.rand((B,), device=device)           # 随机抽时间 t ∈ [0, 1]
t_view = t.view(-1, 1, 1)
x_t = (1.0 - t_view) * x_0 + t_view * x_1     # 直线插值中间态
target_v = x_1 - x_0                          # 真实速度 = 终点 - 起点
pred_v = self._predict_velocity(x_t, t, obs_cond)
loss = F.mse_loss(pred_v, target_v)           # 让网络预测速度场！
```

#### ③ 推理采样（Euler ODE，真的只有 5 行！）
从 $t=0$ 的纯噪声出发，把 `[0, 1]` 切成 $N$ 步（步长 $\Delta t = 1 / N$），每步问一次网络“现在该往哪边走多快”，然后向前迈一步：
```python
dt = 1.0 / steps
x = torch.randn((B, T_p, 2), device=device)
for i in range(steps):
    t = torch.full((B,), i * dt, device=device)
    v = self._predict_velocity(x, t, obs_cond)
    x = x + dt * v
```
（我们还顺手实现了二阶 **Midpoint RK2** 求解器：先探半步算中点速度再走整步，曲线更准，但每步调用 2 次网络。）

#### ④ 新手极易踩死的隐藏暗坑：`time_scale = 100.0`！
注意看 `flow_matching.py` 第 61 行：
```python
return self.backbone(x_t, t * self.time_scale, obs_cond)
```
**为什么要把 `t ∈ [0, 1]` 乘以 `100.0` 再送进正弦时间编码？**
因为标准 `SinusoidalPosEmb` 是按离散时间步 `0 ~ 1000` 设计的，低频分量波长很长！如果直接传 `0.1` 和 `0.9` 进去，它们在低频维度上的 $\sin/\cos$ 值几乎完全重叠，网络分不清“刚出发”还是“快到终点了”！乘以 `100.0` 把它拉回 `[0, 100]`，既和 Diffusion 保持完全相同的频率尺度，又让网络瞬间精准感知时间！

---

### 5.4 三大范式终极对比速查表

| 对比维度 | BC (MSE 回归) | Diffusion Policy (DDPM/DDIM) | Flow Matching Policy |
| :--- | :--- | :--- | :--- |
| **网络输入** | 零占位 + $t=0$ | 加噪动作 $x_k$ + 离散步 $k$ | 插值动作 $x_t$ + 连续时间 $t$ |
| **网络预测目标** | 动作本身 $a$ | 注入的噪声 $\epsilon$ | 传输速度场 $v = x_1 - x_0$ |
| **核心调度复杂度** | 无 | 需维护 Cosine $\beta_k, \alpha_k, \bar{\alpha}_k$ | 零调度表，纯线性插值 |
| **多模态表达能力** | 差（输出条件期望导致坍缩） | 强（完整多峰分布） | 强（完整多峰分布） |
| **传输轨迹几何** | 无轨迹 | 弯曲曲线（低步数易失真） | 近似直线（大步长误差极小） |
| **典型推理步数 (NFE)** | 1 步（极快） | DDPM 100 步 / DDIM 10~20 步 | **Euler 5~10 步**（甚至 3 步可用） |
| **工业界代表** | 传统模仿学习基线 | Diffusion Policy (RSS'23) | **π0 / π0.5 (Physical Intelligence)** |

---

## 第六章：让实验出彩的 3 个加分工程细节

### 6.1 EMA（指数移动平均权重，`src/utils/ema.py`）
训练时梯度每个 batch 都在抖动，直接拿最后一步的权重去闭环推方块，成绩会上下剧烈波动。EMA 维护一份“慢吞吞平滑更新”的影子权重：
$$\theta_{\text{ema}} \leftarrow \gamma \cdot \theta_{\text{ema}} + (1 - \gamma) \cdot \theta$$
其中 $\gamma$ 前期从低到高 warmup（`(1+step)/(10+step)` 直到 `0.995`），评测时始终用 `ema.model`——在 PushT 上通常能直接带来 **+5% ~ +15%** 的稳定闭环提升！

### 6.2 为什么按 `total_steps` 对齐而不是只看 `epochs`？
为了在改变 `batch_size` 或做消融时保证三范式经历完全相同次数的梯度更新与 Cosine LR 衰减曲线，`scripts/train.py` 统一用 `total_steps` 驱动，且优化器、学习率、EMA、梯度裁剪全部锁死一致。

### 6.3 可选彩蛋：极简潜空间单步预测器（World Model，`src/world_model/latent_predictor.py`）
- **思想来源**：呼应 **JEPA / World Model**——“真正理解物理世界的模型，不仅要会模仿动作，还要能在脑海里预测‘我做这个动作后，世界下一秒会变成什么样’”。
- **极简实现**：直接复用共享视觉编码器逐帧抽出的潜向量 $z_{t-1}, z_t$，外挂一个小 MLP：$f_\psi(z_{t-1}, a_t) \to \hat{z}_t$，最小化它与 $\text{stop\_grad}(z_t)$ 在单位球面上的距离，以权重 `0.1` 加到总 Loss 里。
- **两大面试亮点**：
  1. **为什么必须加 `.detach()`（stop-gradient）和 `F.normalize`？** 如果不锁死目标分支的梯度，编码器会偷懒把所有图片都编码成同一个全 0 常数向量，Loss 瞬间降为 0——这就是自监督学习经典的 **表示坍缩（Representation Collapse）**！
  2. **零推理延迟开销**：它只在训练期帮视觉编码器学出更抗光照/噪声的物理特征，闭环推理时完全不运行，速度 0 损失！

---

## 第七章：面试实战宝典（高分话术 + 白板手撕模板）

### 7.1 如何把“本项目”和“项目一 π0.5”串成王炸简历故事？
面试官问：“你简历上这两个 VLA / 具身项目有什么联系？”
你可以这样回答（非常加分！）：
> “我在第一个项目（`pi0.5forMyOwnStudy`）里实践了 Physical Intelligence 的 π0.5 微调与闭环部署，当时就对 π0.5 为什么放弃传统 Diffusion 转而用 **10 步 Flow Matching 动作专家** 特别好奇。所以我立刻开了第二个项目，**不依赖任何黑盒框架，用纯 PyTorch 从零手写并严格控制同网络骨架（相同 ResNet18+GroupNorm+SpatialSoftmax 与 Conditional 1D-UNet 参数量）**，在 PushT 闭环仿真上系统对比了 BC、Diffusion Policy (DDPM/DDIM) 和 Flow Matching，还实测了 100→3 步的 NFE-延迟帕累托曲线、Horizon 消融和视觉 OOD 鲁棒性，把 π0.5 底层动作生成的机理彻底验穿了。”

### 7.2 面试官高频 8 问速答清单

1. **Q：BC (MSE) 为什么在机器人操作里表现不好？**
   - 答：人类示范天然存在多模态性（如绕左/绕右推 T 块）；MSE 最小化收敛到条件期望 $\mathbb{E}[a|o]$，会把两个可行解平均成一个不可行的碰撞动作（均值坍缩）。
2. **Q：Diffusion Policy 为什么把 ResNet 里的 BatchNorm 换成 GroupNorm、AvgPool 换成 SpatialSoftmax？**
   - 答：BN 的 running stats 与 EMA 权重及闭环单帧推理分布冲突，易导致训练 Loss 很低但闭环崩掉；AvgPool 会抹平空间位置信息，SpatialSoftmax 保留了每个通道的 2D 期望坐标 $(E[x], E[y])$，对精确定位物体至关重要。
3. **Q：Action Chunking 里 $T_o, T_p, T_a$ 三个 Horizon 分别起什么作用？**
   - 答：$T_o$（观测步长）提供速度/运动趋势信息；$T_p$（预测步长）保证规划长远与时序平滑；$T_a$（执行步长）控制重新规划频率——太小会模态抖动且算力翻倍，太大会退化成开环无法及时纠错。
4. **Q：为什么动作要先归一化到 `[-1, 1]`？**
   - 答：匹配标准高斯先验 $\mathcal{N}(0, I)$ 的信噪比调度（否则 `[0, 512]` 大尺度下加噪失效），同时允许采样末段安全 `clamp(-1, 1)` 防越界。
5. **Q：DDPM 和 DDIM 的本质区别？**
   - 答：训练目标完全一致（都是预测噪声 $\epsilon$）；推理时 DDPM 是马尔可夫随机反向过程，需走满 $K$ 步；DDIM 构造了同边缘分布的非马尔可夫过程，$\eta=0$ 时变为确定性 ODE 跳步，可用 10~20 步大幅加速。
6. **Q：Flow Matching 相比 Diffusion 的核心优势是什么？**
   - 答：无需复杂的噪声调度表，直接定义噪声到数据的直线插值路径 $x_t=(1-t)x_0+tx_1$ 并回归恒定速度场 $x_1-x_0$；因为传输轨迹更笔直，大步长 Euler ODE 离散化误差远小于弯曲的扩散轨迹，因此在 3~10 步低 NFE 下显著领先 DDIM，非常适合高频率机器人实时控制。
7. **Q：Flow Matching 实现中有什么容易忽略的细节？**
   - 答：连续时间 $t \in [0, 1]$ 送入标准正弦位置编码前必须放大尺度（如 `t * 100.0`），否则编码区分度太弱会导致训练收敛变慢或掉分。
8. **Q：潜空间单步预测器（World Model 彩蛋）怎么防止表示坍缩？**
   - 答：对目标帧潜向量 `z_t` 做 `stop_gradient`（`.detach()`）并在 L2 归一化单位球面上算预测损失，避免编码器把所有帧映射成同一个常量向量作弊。

### 7.3 面试白板手撕 30 行默写卡片（睡前看两遍，直接默写！）

```python
# ========== 1. Diffusion Policy（5 行训练） ==========
k = torch.randint(0, K, (B,), device=device)
eps = torch.randn_like(a0)
a_k = sqrt_ab[k].view(-1, 1, 1) * a0 + sqrt_1_minus_ab[k].view(-1, 1, 1) * eps
loss_diff = F.mse_loss(unet(a_k, k, cond), eps)

# ========== 2. DDIM 跳步采样核心（每步 3 行） ==========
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
