# PushT 动作生成三范式极简公平对比：BC vs Diffusion Policy vs Flow Matching

基于 **纯 PyTorch** 从零极简实现三大机器人模仿学习动作生成范式——**Behavioral Cloning (MSE 回归)**、**Diffusion Policy (DDPM / DDIM)** 与 **Flow Matching Policy (Conditional Flow Matching / Rectified Flow)**，在 **PushT** 闭环仿真环境中进行严格控制变量的公平对比与系统消融（零 RL，NVIDIA L4 完整复现，全部原始结果留档于 [results/](results/)）。

> - 🔗 **项目联动**：个人 VLA / 具身智能方向第二个核心实践项目，与项目一 [pi0.5forMyOwnStudy](https://github.com/no-bike/pi0.5forMyOwnStudy) 中的 **π0.5（Flow Matching 动作专家）** 形成从工业级微调部署到底层算法从零手写与机理验证的完整闭环。
> - 📖 **小白深度剖析与面试手撕指南**：[docs/beginner_deep_dive_guide.md](docs/beginner_deep_dive_guide.md)（零基础大白话图解 + 核心源码逐行精读 + 真实实验数据复盘 + 30 行面试白板手撕卡片）
> - 📊 **完整科研级实验分析报告**：[docs/experiment_report.md](docs/experiment_report.md)
> - 📐 **公平对比实验协议**：[docs/architecture.md](docs/architecture.md)
> - ☁️ **Colab T4/L4 一键复现 Notebook**：[notebooks/colab_full_experiments.ipynb](notebooks/colab_full_experiments.ipynb)

---

## 核心实测结论（TL;DR）

在**完全锁死相同网络骨架与参数量**（State 模式严格对齐 **`11,479,170`** 参数；Image 模式严格对齐 **`22,769,602`** 参数，单测断言校验）、同归一化、同 EMA 与 50 个固定闭环评测种子（`100000..100049`）下，核心发现如下：

1. **Flow Matching 在极低去噪步数（3–5 步）实现绝对帕累托占优**：
   - **State 模式**：Flow Matching (Euler) 压到 **3 步（`21.8 ms / 45.9 Hz`）** 仍稳居 **`0.994` 平均最高分 / `68.0%` 成功率**——推理比 100 步 DDPM（`721.5 ms / 1.39 Hz`）**快 33.1 倍**且得分更高（`0.994` vs `0.946`）；而同为 **3 步的 Diffusion DDIM 发生明显掉崖**（得分跌至 `0.930`，成功率跌至 `54.0%`，落后 Flow Matching **-14% SR**）。
   - **Image 模式**：Flow Matching **5 步 Euler（`38.8 ms / 25.7 Hz`）** 拿下全场最高 **`30.0%` 成功率**（相对 BC 的 `18.0%` 提升 **+66.7%**）；压到 **3 步** 时 Flow (`22.0%` SR) 更是 3 步 DDIM (`8.0%` SR) 的 **2.75 倍**。
2. **揭示 BC (MSE) 的两重多模态失效机理**：
   - 在低维 State 下，BC 训练 `loss` 虽一路降至 `0.0001`，但闭环成功率却随训练变深从 Step 5k 的 `80%` 一路过拟合崩跌至 Step 20k 的 `30%`（而 Diffusion / Flow 后期始终稳健）；
   - 在高维视觉 Image 下，生成式范式全面拉开 BC 差距（Diffusion DDPM 得分 `0.772` 领先 BC `0.615` 达 **`+0.157`**；Flow 5 步成功率 `30%` 领先 BC `18%` 达 **`+12%`**）。
3. **Execution Horizon ($T_a \in \{1, 4, 8, 16\}$) 验证完美倒 U 型曲线**：
   - State 与 Image 双双验证：$T_a=1$ 频繁重规划引发多模态来回切换抖动（Image 成功率骤降至 `8.0%`，得分 `0.463`）；$T_a=16$ 退化为长开环无法及时纠错（State SR 从 `72%` 跌至 `48%`，Image 跌至 `16%`）；**$T_a \in \{4, 8\}$ 为明确甜点区间**。
4. **6 类视觉 OOD 扰动与潜空间 World Model 彩蛋揭示真实感知瓶颈**：
   - 得益于 `GroupNorm + SpatialSoftmax` 对线性亮度缩放的不变性，三范式对 `brightness (-35%)` 和 `gaussian_noise` 表现稳健（Flow 分别保持 `0.756` / `0.754`）；但在 `cutout (20×20)` 局部遮挡下全部崩跌至 `~0.19`（高对比度黑块边缘劫持 SpatialSoftmax 坐标热点）；
   - 外挂极简潜空间单步预测器（`LatentStepPredictor`，零额外推理延迟）在 **`color_jitter` 色偏扰动下将 Flow 成功率从 `10.0%` 翻倍提升至 `23.3%`**，同时在有限 25k 步预算下呈现出与干净 ID 拟合之间的多任务梯度权衡。

---

## 闭环仿真 Rollout 实录（真实模型推理录制）

### 1. 三大范式 Image 模式对比（同一套 22.77M 视觉骨架）

| BC (MSE, NFE=1) — 多模态卡边失败 | Diffusion (DDPM-100) — 144 步成功（747ms） | Flow Matching (**仅 5 步 Euler**) — 成功（38.8ms / 25.7Hz） |
| :---: | :---: | :---: |
| ![BC 失败实录](docs/figures/gif_bc_image_fail.gif) | ![Diffusion 成功实录](docs/figures/gif_diffusion_image_ddpm100_success.gif) | ![Flow 5步成功实录](docs/figures/gif_flow_image_nfe5_success.gif) |

### 2. State 5 步极速成功 & 视觉 OOD 模型第一视角

| Flow State (**仅 5 步 Euler**, 0.995 分) | OOD 高斯噪点（模型视角）— 依然成功 | OOD 局部黑块遮挡（模型视角）— 坐标劫持失败 |
| :---: | :---: | :---: |
| ![Flow State 5步成功](docs/figures/gif_flow_state_nfe5_success.gif) | ![OOD 高斯噪点成功](docs/figures/gif_flow_ood_noise_success.gif) | ![OOD 局部遮挡失败](docs/figures/gif_flow_ood_cutout_fail.gif) |

---

## 核心实验结果与高清图表（NVIDIA L4 实测）

### 实验 1 & 2：三范式同骨架公平对比与 NFE–延迟帕累托曲线

#### ① State 模式（11.48M 同参数量，20k 步，50 固定种子）

| 范式 | 采样器 | 有效 NFE | 闭环成功率 (SR) | 平均最高得分 | 平均最高覆盖率 | 单块延迟 (ms) | 控制频率 (Hz) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BC (MSE, best ckpt) | Direct | 1 | 68.0% | 0.964 | 0.924 | **7.62** | **131.3** |
| Diffusion Policy | DDPM | 100 | 58.0% | 0.946 | 0.903 | 721.46 | 1.39 |
| Diffusion Policy | DDIM | 20 | 52.0% | 0.983 | 0.938 | 147.61 | 6.77 |
| Diffusion Policy | DDIM | 10 | 68.0% | 0.974 | 0.929 | 74.59 | 13.41 |
| Diffusion Policy | DDIM | 5 | 68.0% | 0.961 | 0.919 | 37.99 | 26.32 |
| Diffusion Policy | DDIM | 3 | 54.0% *(掉崖)* | 0.930 | 0.887 | 23.07 | 43.34 |
| **Flow Matching** | **Euler ODE** | 20 | **68.0%** | **0.995** | **0.953** | 139.14 | 7.19 |
| **Flow Matching** | **Euler ODE** | 10 | 66.0% | **0.995** | 0.951 | 70.46 | 14.19 |
| **Flow Matching** | **Euler ODE** | **5** | **68.0%** | **0.995** | 0.951 | **35.94** | **27.82** |
| **Flow Matching** | **Euler ODE** | **3** | **68.0%** | **0.994** | **0.953** | **21.80** | **45.86** |

![State 模式 NFE 与延迟帕累托曲线](docs/figures/fig1_state_nfe_pareto.png)

#### ② Image 模式（22.77M 同参数量，ResNet18-GN-SpatialSoftmax 从零训练 25k 步，50 固定种子）

| 范式 | 采样器 | 有效 NFE | 闭环成功率 (SR) | 平均最高得分 | 平均最高覆盖率 | 单块延迟 (ms) | 控制频率 (Hz) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BC (MSE) | Direct | 1 | 18.0% | 0.615 | 0.585 | **11.42** | **87.60** |
| Diffusion Policy | DDPM | 100 | 24.0% | **0.772** | **0.736** | 746.74 | 1.34 |
| Diffusion Policy | DDIM | 10 | 16.0% | 0.760 | 0.723 | 76.98 | 12.99 |
| Diffusion Policy | DDIM | 5 | 26.0% | 0.746 | 0.710 | 40.47 | 24.71 |
| Diffusion Policy | DDIM | 3 | 8.0% *(崩塌)* | 0.643 | 0.611 | 25.64 | 39.00 |
| **Flow Matching** | **Euler ODE** | **5** | **30.0%** *(最高)* | 0.703 | 0.672 | **38.84** | **25.75** |
| **Flow Matching** | **Euler ODE** | **3** | **22.0%** *(2.75x DDIM)* | 0.650 | 0.619 | **25.10** | **39.85** |
| Flow Matching | Midpoint (RK2) | 10 *(5步)* | **30.0%** | 0.702 | 0.669 | 75.50 | 13.25 |

![Image 模式三范式与 NFE 权衡图](docs/figures/fig2_image_nfe_pareto.png)

---

### 实验 3a：Execution Horizon ($T_a$) 倒 U 型消融（$T_o=2, T_p=16$，Flow Euler 10 步，50 种子）

| Execution Horizon $T_a$ | State 成功率 | State 平均最高分 | Image 成功率 | Image 平均最高分 | 控制特征 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| $T_a = 1$ | 70.0% | 0.908 | 8.0% | 0.463 | 频繁重规划引发多模态抖动，计算量 ×8 |
| $T_a = 4$ | **72.0%** | 0.975 | **28.0%** | 0.610 | 高频闭环纠错 + 较好模态连贯性 |
| **$T_a = 8$** | 66.0% | **0.995** | 26.0% | **0.625** | **综合最高得分与覆盖率甜点区** |
| $T_a = 16$ | 48.0% | 0.968 | 16.0% | 0.507 | 退化为纯开环，推偏后无法及时修正 |

![Execution Horizon 倒 U 型消融曲线](docs/figures/fig3_horizon_ablation.png)

---

### 实验 3b & 4：6 类视觉 OOD 扰动与潜空间 World Model 消融（30 固定种子）

![6 类视觉 OOD 扰动样例](docs/figures/fig0_visual_ood_gallery.png)

| 模型（Image 模式） | Clean (ID) | Brightness (-35%) | Color Jitter | Gaussian Noise | Cutout (20×20) | Combined OOD | 延迟 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BC (NFE=1) | 0.638 *(16.7%)* | 0.667 *(23.3%)* | 0.524 *(10.0%)* | 0.646 *(16.7%)* | 0.185 *(0%)* | 0.191 *(0%)* | 11.3 |
| Diffusion DDIM-10 | **0.779** *(13.3%)* | **0.789** *(26.7%)* | **0.753** *(20.0%)* | 0.701 *(16.7%)* | **0.218** *(0%)* | **0.211** *(0%)* | 78.2 |
| **Flow Euler-10** | 0.708 *(**30.0%**)* | 0.756 *(**33.3%**)* | 0.641 *(10.0%)* | **0.754** *(**26.7%**)* | 0.188 *(0%)* | 0.186 *(0%)* | 73.5 |
| Flow + WorldModel (彩蛋) | 0.655 *(16.7%)* | 0.591 *(13.3%)* | 0.644 *(**23.3%**)* | 0.703 *(**26.7%**)* | 0.184 *(0%)* | 0.198 *(0%)* | **73.2** *(零开销)* |

*(括号内为闭环成功率 SR)*

![视觉 OOD 与 World Model 消融对比图](docs/figures/fig4_visual_ood_and_wm.png)

---

## 工程架构与关键实现亮点

```text
bc-diffusion-flow-pusht/
├── README.md
├── requirements.txt
├── pyproject.toml
├── results/                         # 全部 16 份原始 50/30 种子评测 JSON 留档
├── docs/
│   ├── beginner_deep_dive_guide.md  # 小白深度剖析、真实数据复盘与面试手撕指南
│   ├── experiment_report.md         # 完整科研级实验分析报告
│   ├── architecture.md              # 公平对比协议与接口契约
│   ├── roadmap.md                   # 分阶段路线图
│   └── figures/                     # 300 DPI 高清实验图表
├── notebooks/
│   └── colab_full_experiments.ipynb # Colab T4/L4 一键全量复现笔记本
├── scripts/
│   ├── download_pusht.py            # 下载官方 31MB PushT Zarr 数据集
│   ├── train.py                     # 统一训练（AdamW + Cosine + EMA + BF16/FP16 AMP）
│   ├── eval.py                      # 统一闭环评测 + NFE / Horizon / OOD 扫描 + GIF 录制
│   └── plot_results.py              # 一键从 results/ 复现全部高清论文图表
├── src/
│   ├── data/                        # MinMaxNormalizer + 预归一化零拷贝 PushTDataset
│   ├── env/                         # PushTEvaluator (Receding Horizon) + 5 类 Visual OOD
│   ├── models/                      # ResNet18(GroupNorm+SpatialSoftmax) + Conditional 1D-UNet (FiLM)
│   ├── policies/                    # 纯 PyTorch 极简手写 BC / Diffusion(DDPM+DDIM) / Flow Matching
│   ├── world_model/                 # 可选彩蛋：LatentStepPredictor (stop_grad + L2 球面防坍缩)
│   └── utils/                       # EMA / Checkpoint / Seed
└── tests/                           # 25 条全覆盖单元测试（含同参数量断言与 ODE 精确还原单测）
```

**工程细节与性能调优亮点**：
- **DataLoader 吞吐提升百倍**：将 `PushTDataset` 改为 `__init__` 一次性矢量预归一化 + CHW `uint8` 预缓存 + 非越界零拷贝切片快速路径，本机单线程实测吞吐从 ~20 batches/s 飙升至 **`2728 batches/s`（State）** 与 **`298 batches/s`（Image）**；结合 CUDA 自动混合精度（L4 原生 **BF16** / T4 自动 **FP16 + GradScaler**）与 `persistent_workers=True`，大幅缩短 GPU 训练时间。
- **25/25 单元测试全绿**：包含跨 Episode 零泄漏、归一化可逆性、ResNet18 零 BatchNorm 校验、三范式严格同参数量断言、Cosine Schedule 信噪比单调性、以及 Flow Matching 直线速度场 1 步精确 ODE 还原数学单测。

---

## 快速复现

```bash
# 1. 安装依赖、下载官方 PushT Zarr 数据集并运行 25 条单元测试
pip install -r requirements.txt
python scripts/download_pusht.py
pytest -v

# 2. 训练三范式（支持 --obs-mode state / image、--amp、--use-world-model）
python scripts/train.py --policy flow --obs-mode state --amp --num-workers 4 --total-steps 20000

# 3. 闭环评测、NFE/Horizon/OOD 扫描与一键重绘本 README 全部图表
python scripts/eval.py --ckpt outputs/flow_state/best.pt --sampler euler --nfe-sweep 100,20,10,5,3 --num-episodes 50 --save-gif
python scripts/plot_results.py --results-dir results --out-dir docs/figures
```
