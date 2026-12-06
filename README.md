# PushT 动作生成三范式公平对比：BC vs Diffusion Policy vs Flow Matching

基于 **纯 PyTorch** 从零实现三大机器人模仿学习动作生成范式——**Behavioral Cloning (MSE 回归)**、**Diffusion Policy (DDPM / DDIM)** 与 **Flow Matching Policy (Conditional Flow Matching / Rectified Flow)**，在 **PushT** 闭环仿真环境中开展受控对比、统计配对检验与机理对照实验（全部原始结果存档于 [results/](results/) 与 [results/review_v2/](results/review_v2/)）。

> - 🔗 **项目联动**：个人 VLA / 具身智能方向**项目一（底层算法从零实现与机理验证）**，与**项目二** [pi0.5forMyOwnStudy](https://github.com/no-bike/pi0.5forMyOwnStudy)（π0.5 工业级微调与闭环部署）形成从底层动作生成机理到 VLA 工程落地的联动闭环。
> - 📖 **深度剖析与面试手撕指南**：[docs/beginner_deep_dive_guide.md](docs/beginner_deep_dive_guide.md)（通俗图解 + 核心源码逐行精读 + 真实数据与审稿复盘 + 白板手撕卡片）
> - 📊 **完整实验分析报告**：[docs/experiment_report.md](docs/experiment_report.md)（含 200 种子独立配对检验、留出验证集曲线与同协议机理对照）
> - 📐 **实验协议与接口契约**：[docs/architecture.md](docs/architecture.md)
> - ☁️ **Colab 复现 Notebook**：[notebooks/colab_full_experiments.ipynb](notebooks/colab_full_experiments.ipynb)（v1 主实验）、[notebooks/colab_review_remediation.ipynb](notebooks/colab_review_remediation.ipynb)（v2 配对检验与机理对照）

---

## 核心实测结论（TL;DR）

在相同网络骨架（State 总参数 `11,479,170`；Image 总参数 `22,769,602`；29 条单元测试含结构回归保护与数学对拍）、统一 `lr=1e-4` 优化超参与同归一化下，经独立 200 种子配对评测与同协议机理对照验证后的核心结论如下：

1. **极低去噪步数（NFE=3）下，Flow Matching 显著优于 Diffusion DDIM（独立 200 种子主检验通过）**：
   - **主检验（State 模式，Tesla T4，200 个独立测试种子 `200000..200199`）**：`Flow Euler-3` 取得 **`64.0% (128/200)`** `[57.1%, 70.3%]`（平均最高覆盖率 `0.922`），显著高于 `DDIM-3` 的 **`48.5% (97/200)`** `[41.7%, 55.4%]`（`0.911`），净胜 **`+15.5 pp`**，**McNemar 精确检验 `p = 0.0032`**，Wilcoxon 覆盖率检验 `p = 0.0040`。
   - **高步数收敛与 Image 细微分化**：State 升至 `NFE=5/10` 后，Flow 与 DDIM 统计上趋近无显著差异（`75.5% vs 71.0%`, `p=0.33`；`71.0% vs 75.0%`, `p=0.43`）。Image 模式 200 种子上，`Flow-3` 成功率高于 `DDIM-3`（`27.5% vs 12.5%`, `p=0.00013`），但 **`DDIM-5` 的平均覆盖率 (`0.696`) 与成功率 (`28.5%`) 均高于 `Flow-5` (`0.544 / 24.0%`)**——说明 DDIM 在 3 步时主要受限于大量局次卡在 `0.90–0.95` 临界区（41 局），步数升至 5 步后迅速恢复。
   - **推理吞吐说明**：State `Flow-3` 单块推理耗时 `19.4 ms (T4) / 21.8 ms (L4)`，对应推理吞吐 **`45.9–51.5 Hz`**（约为 100 步 DDPM `721.5 ms / 1.39 Hz` 的 33× 推理提速；在 PushT `10 Hz` 环境且 $T_a=8$ 下，实际重规划周期为 `0.8 s / 1.25 Hz`）。
2. **揭示 DDIM 少步数值稳定性的真实依赖**：
   - 离散化误差诊断表明，开启每步 `clip_sample=True` 时，DDIM 相对 100 步参考的偏差与 Flow 相对 1000 步参考处于同一量级（NFE=3 时 `0.204` vs `0.181`）；但一旦关闭 `clip_sample`，DDIM 在 NFE=3/5/10/20 的 L2 偏差飙升至 **`26.4–126.0`**，闭环成功率全部归零（`0/50`，McNemar `p < 1e-8`）。Flow Matching 全程无需每步截断即可稳定收敛。
3. **留出 20 局验证集曲线修正了“仅 BC 过拟合”的片面认识**：
   - 在严格按局留出（186 局训练 / 20 局验证）的 State 实验中，**BC、Diffusion、Flow 三种范式的离线单步 `val_loss` 均在 3k–5k 步触底后反弹**（Diffusion 较谷值升 `2.57×`、Flow 升 `2.87×`、BC 横盘），但离线单步损失与闭环控制并不同步——Diffusion/Flow 在 10k–15k 步闭环成功率仍达 `62%–72%`，而 BC 后期在 20k 步闭环下降（`32%`），且在 200 种子独立测试上平均最高覆盖率显著低于生成式策略（`0.853` vs `0.935`，`p < 0.0005`）。
4. **Execution Horizon ($T_a \in \{1, 4, 8, 16\}$) 呈现两端各有一侧显著变差的权衡**：
   - State 模式在长开环 $T_a=16$ 时显著下降（SR 由 $T_a=4$ 的 `72%` 降至 `48%`，`p=0.024`），而 $T_a=1$ 与 $T_a=4/8$ 成功率接近（但平均覆盖率由 `0.951` 降至 `0.871`）；Image 模式在每步重规划 $T_a=1$ 时显著下降（SR `8%` vs $T_a=4/8$ 的 `28%/26%`，`p=0.017/0.031`）。综合算力与稳定性，$T_a \in \{4, 8\}$ 为实用甜点区。
5. **同协议机理对照验证了 GroupNorm、Cutout、6×6 特征图与 World Model 的真实效应**：
   - **GroupNorm vs BatchNorm**（单训练种子，30 局）：`brightness (-35%)` 下，GN 首层特征相对 L2 差 `0.00081`、关键点漂移 `0.012 px`、闭环 `30.0% SR (Cov 0.643)`；而 BN 首层 L2 差高达 `1.691`（2,081×）、关键点漂移 `37.86 px`（3,105×）、闭环 **`0.0% SR (Cov 0.160)`**（McNemar `p=0.0039`，配对 t `p=2.4e-8`）。
   - **Cutout 对照**（30 局）：不仅每帧随机 `cutout`，连每局固定位置 `cutout_fixed` 和固定左上角远离 T 块的 `cutout_corner` 均全部 `0/30`（Cov `0.106–0.139`，关键点漂移 `13.9–16.7 px`），说明失效根源是 3×3 粗糙特征图 + GroupNorm + SpatialSoftmax 对局部大零块的全局分布敏感性。
   - **6×6 特征图对照**（单训练种子，50 局）：将 ResNet18 `layer4` stride 改为 1 后，NFE=5 成功率由 `14.0%` 升至 **`32.0%`**（McNemar `p=0.035`），NFE=10 由 `22.0%` 升至 `28.0%`，说明 `3×3` 特征图分辨率确是 Image 性能受限因素之一。
   - **同协议 World Model 三方对照**（修正因果对齐 `(z_t, a_t) → stop_grad(z_{t+1})` 后，单训练种子，30 局）：无 WM 干净基线在全部 6 种视觉条件下的平均覆盖率均排第一，当前单步潜空间辅助损失未展现一致的 OOD 增益（10 Hz 相邻帧存在近似恒等捷径）。

---

## 闭环仿真 Rollout 实录（代表性局次录制样例）

### 1. 三大范式 Image 模式对比（同一套 22.77M 视觉骨架）

| BC (MSE, NFE=1) — 失败样例 | Diffusion (DDPM-100) — 成功样例（747 ms/chunk） | Flow Matching（5 步 Euler）— 成功样例（38.8 ms/chunk） |
| :---: | :---: | :---: |
| ![BC 失败实录](docs/figures/gif_bc_image_fail.gif) | ![Diffusion 成功实录](docs/figures/gif_diffusion_image_ddpm100_success.gif) | ![Flow 5步成功实录](docs/figures/gif_flow_image_nfe5_success.gif) |

### 2. State 5 步成功 & 视觉 OOD 模型第一视角

| Flow State（5 步 Euler） | OOD 高斯噪点（模型视角）— 成功样例 | OOD 局部黑块遮挡（模型视角）— 失败样例 |
| :---: | :---: | :---: |
| ![Flow State 5步成功](docs/figures/gif_flow_state_nfe5_success.gif) | ![OOD 高斯噪点成功](docs/figures/gif_flow_ood_noise_success.gif) | ![OOD 局部遮挡失败](docs/figures/gif_flow_ood_cutout_fail.gif) |

---

## 核心实验结果与高清图表

> **严格分表原则**：历史 v1 实验（206 局训练、NVIDIA L4、种子 `100000..100049`）与审稿补跑 v2 实验（200 种子独立配对测试 `200000..200199` 及 186/20 新协议机理对照，Tesla T4）**分表汇报，不跨卡/跨协议混比**。

### 实验 1：独立 200 种子配对评测（Tesla T4，种子 `200000..200199`，`results/review_v2/`）

下表对同一批 checkpoint 在独立 200 个测试种子上逐局配对评测（每局独立重置策略噪声种子）。**主检验为 State `Flow-3 vs DDIM-3`**，其余为次要对比：

| 模式与模型 | 有效 NFE | 成功率 (成功/200) | 95% Wilson CI | 平均最高覆盖率 | 边缘失败 (`0.90–0.95`) | 单块延迟 (ms) | 推理吞吐 (Hz) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| State BC (Direct) | 1 | 65.0% (130/200) | `[58.2%, 71.3%]` | 0.853 | 38 | **6.91** | **144.7** |
| State Diffusion DDIM | 10 | 75.0% (150/200) | `[68.6%, 80.5%]` | 0.936 | 41 | 70.42 | 14.2 |
| State Diffusion DDIM | 5 | 71.0% (142/200) | `[64.4%, 76.8%]` | 0.934 | 50 | 35.25 | 28.4 |
| State Diffusion DDIM | **3** | **48.5% (97/200)** | `[41.7%, 55.4%]` | 0.911 | **78** | 21.22 | 47.1 |
| State Flow (Euler) | 10 | 71.0% (142/200) | `[64.4%, 76.8%]` | 0.935 | 52 | 64.02 | 15.6 |
| State Flow (Euler) | 5 | **75.5% (151/200)** | `[69.1%, 80.9%]` | 0.932 | 42 | 32.18 | 31.1 |
| **State Flow (Euler)** *(主检验)* | **3** | **64.0% (128/200)** | `[57.1%, 70.3%]` | **0.922** | **61** | **19.41** | **51.5** |
| Image BC (Direct) | 1 | 19.5% (39/200) | `[14.6%, 25.5%]` | 0.506 | 24 | **10.95** | **91.3** |
| Image Diffusion DDIM | 5 | **28.5% (57/200)** | `[22.7%, 35.1%]` | **0.696** | 32 | 39.37 | 25.4 |
| Image Diffusion DDIM | 3 | 12.5% (25/200) | `[8.6%, 17.8%]` | 0.677 | **41** | 26.28 | 38.1 |
| Image Flow (Euler) | 5 | 24.0% (48/200) | `[18.6%, 30.4%]` | 0.544 | 24 | 35.74 | 28.0 |
| Image Flow (Euler) | 3 | 27.5% (55/200) | `[21.8%, 34.1%]` | 0.541 | 17 | 22.53 | 44.4 |

> 关键配对检验（完整 38 组见 [paired_tests_summary.json](results/review_v2/paired_tests_summary.json)）：
> - **【主检验】State `Flow-3 vs DDIM-3`**：`+15.5 pp`，McNemar `(68, 37)` **`p = 0.0032`**，Wilcoxon 覆盖率 **`p = 0.0040`**；
> - *次要* State `DDIM-10 vs BC`：`+10.0 pp`，McNemar `p = 0.035`，Coverage `+0.082` (`t p = 0.00010`)；
> - *次要* Image `Flow-3 vs DDIM-3`：SR `+15.0 pp` (McNemar `p = 0.00013`)，但 Coverage `-0.136` (`t p = 6.6e-7`)；Image `Flow-5 vs DDIM-5`：SR `-4.5 pp` (`p = 0.31`)，Coverage `-0.152` (`t p = 2.5e-8`)。

![State 模式 NFE 扫描与 200 种子独立配对对比](docs/figures/fig1_state_nfe_pareto.png)

---

### 实验 2：历史 v1 完整 NFE 扫描（NVIDIA L4，50 种子 `100000..100049`，`results/`）

> 注：旧 v1 模型的 `best.pt` 经种子 `100000..100019` 选出，存在一定选模乐观偏置（详见 [experiment_report.md](docs/experiment_report.md) 选模核查表）。此处按 `results/` 原文件完整列出全部行（不省略任意 NFE 或求解器）。

#### ① State 模式（11.48M 参数，20k 步，50 种子）

| 范式 | 采样器 | 有效 NFE | 闭环成功率 [95% Wilson CI] | 平均最高得分 | 平均最高覆盖率 | 单块延迟 (ms) | 推理吞吐 (Hz) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BC (MSE, step 5k) | Direct | 1 | 68.0% `[54.2%, 79.2%]` | 0.964 | 0.924 | **7.62** | **131.3** |
| Diffusion Policy | DDPM | 100 | 58.0% `[44.2%, 70.6%]` | 0.946 | 0.903 | 721.46 | 1.39 |
| Diffusion Policy | DDIM | 100 | 66.0% `[52.2%, 77.6%]` | 0.971 | 0.928 | 725.80 | 1.38 |
| Diffusion Policy | DDIM | 20 | 52.0% `[38.5%, 65.2%]` | 0.983 | 0.938 | 147.61 | 6.77 |
| Diffusion Policy | DDIM | 10 | 68.0% `[54.2%, 79.2%]` | 0.974 | 0.929 | 74.59 | 13.41 |
| Diffusion Policy | DDIM | 5 | 68.0% `[54.2%, 79.2%]` | 0.961 | 0.919 | 37.99 | 26.32 |
| Diffusion Policy | DDIM | 3 | 54.0% `[40.4%, 67.0%]` | 0.930 | 0.887 | 23.07 | 43.34 |
| Flow Matching | Euler ODE | 100 | 48.0% `[34.8%, 61.5%]` | 0.989 | 0.944 | 687.00 | 1.46 |
| Flow Matching | Euler ODE | 20 | 68.0% `[54.2%, 79.2%]` | 0.995 | 0.953 | 139.14 | 7.19 |
| Flow Matching | Euler ODE | 10 | 66.0% `[52.2%, 77.6%]` | 0.995 | 0.951 | 70.46 | 14.19 |
| Flow Matching | Euler ODE | 5 | 68.0% `[54.2%, 79.2%]` | 0.995 | 0.951 | 35.94 | 27.82 |
| Flow Matching | Euler ODE | 3 | 68.0% `[54.2%, 79.2%]` | 0.994 | 0.953 | 21.80 | 45.86 |
| Flow Matching | Midpoint (RK2) | 20 *(10步)* | 52.0% `[38.5%, 65.2%]` | 0.974 | 0.931 | 138.37 | 7.23 |
| Flow Matching | Midpoint (RK2) | 10 *(5步)* | 64.0% `[50.1%, 75.9%]` | 0.993 | 0.950 | 69.38 | 14.41 |
| Flow Matching | Midpoint (RK2) | 6 *(3步)* | 62.0% `[48.2%, 74.1%]` | 0.977 | 0.935 | 42.01 | 23.80 |

#### ② Image 模式（22.77M 参数，ResNet18-GN-SpatialSoftmax 从零训 25k 步，50 种子）

| 范式 | 采样器 | 有效 NFE | 闭环成功率 [95% Wilson CI] | 平均最高得分 | 平均最高覆盖率 | 单块延迟 (ms) | 推理吞吐 (Hz) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BC (MSE) | Direct | 1 | 18.0% `[9.8%, 30.8%]` | 0.615 | 0.585 | **11.42** | **87.60** |
| Diffusion Policy | DDPM | 100 | 24.0% `[14.3%, 37.4%]` | 0.772 | 0.736 | 746.74 | 1.34 |
| Diffusion Policy | DDIM | 100 | 18.0% `[9.8%, 30.8%]` | 0.672 | 0.641 | 745.86 | 1.34 |
| Diffusion Policy | DDIM | 20 | 24.0% `[14.3%, 37.4%]` | 0.736 | 0.701 | 150.32 | 6.65 |
| Diffusion Policy | DDIM | 10 | 16.0% `[8.3%, 28.5%]` | 0.760 | 0.723 | 76.98 | 12.99 |
| Diffusion Policy | DDIM | 5 | 26.0% `[15.9%, 39.6%]` | 0.746 | 0.710 | 40.47 | 24.71 |
| Diffusion Policy | DDIM | 3 | 8.0% `[3.2%, 18.8%]` | 0.643 | 0.611 | 25.64 | 39.00 |
| Flow Matching | Euler ODE | 100 | 28.0% `[17.5%, 41.7%]` | 0.727 | 0.693 | 692.60 | 1.44 |
| Flow Matching | Euler ODE | 20 | 20.0% `[11.2%, 33.0%]` | 0.653 | 0.621 | 142.14 | 7.04 |
| Flow Matching | Euler ODE | 10 | 26.0% `[15.9%, 39.6%]` | 0.625 | 0.598 | 73.56 | 13.60 |
| Flow Matching | Euler ODE | 5 | 30.0% `[19.1%, 43.8%]` | 0.703 | 0.672 | 38.84 | 25.75 |
| Flow Matching | Euler ODE | 3 | 22.0% `[12.8%, 35.2%]` | 0.650 | 0.619 | 25.10 | 39.85 |
| Flow Matching | Midpoint (RK2) | 20 *(10步)* | 20.0% `[11.2%, 33.0%]` | 0.622 | 0.592 | 144.89 | 6.90 |
| Flow Matching | Midpoint (RK2) | 10 *(5步)* | 30.0% `[19.1%, 43.8%]` | 0.702 | 0.669 | 75.50 | 13.25 |
| Flow Matching | Midpoint (RK2) | 6 *(3步)* | 22.0% `[12.8%, 35.2%]` | 0.651 | 0.620 | 46.89 | 21.33 |

![Image 模式三范式与 NFE 权衡图](docs/figures/fig2_image_nfe_pareto.png)

![State 离散化稳定性与 Image 200 种子独立评测](docs/figures/fig6_discretization_and_paired200.png)

---

### 实验 3：留出验证集曲线、Execution Horizon 消融与同协议机理对照

#### ① 留出 20 局验证集（186/20 划分）State 训练/验证损失曲线

![留出验证集 loss 与闭环成功率曲线](docs/figures/fig5_valsplit_loss_curves.png)

#### ② Execution Horizon ($T_a$) 消融（$T_o=2, T_p=16$，Flow Euler 10 步，v1 L4，50 种子）

两端各有一侧显著变差：State 在长开环 $T_a=16$ 显著下滑（相对 $T_a=4$ `p=0.024`），Image 在每步重规划 $T_a=1$ 显著下滑（相对 $T_a=4/8$ `p=0.017/0.031`）：

| Execution Horizon $T_a$ | State SR [95% CI] | State 平均最高覆盖率 | Image SR [95% CI] | Image 平均最高覆盖率 |
| :---: | :---: | :---: | :---: | :---: |
| $T_a = 1$ | 70.0% `[56.2%, 80.9%]` | 0.871 | 8.0% `[3.2%, 18.8%]` | 0.441 |
| $T_a = 4$ | 72.0% `[58.3%, 82.5%]` | 0.935 | 28.0% `[17.5%, 41.7%]` | 0.582 |
| $T_a = 8$ | 66.0% `[52.2%, 77.6%]` | 0.951 | 26.0% `[15.9%, 39.6%]` | 0.598 |
| $T_a = 16$ | 48.0% `[34.8%, 61.5%]` | 0.925 | 16.0% `[8.3%, 28.5%]` | 0.483 |

![Execution Horizon 消融曲线](docs/figures/fig3_horizon_ablation.png)

#### ③ 5 类视觉 OOD 扰动（+ Clean 共 6 组）与同协议机理对照

![5 类视觉 OOD 扰动与 Clean 样例](docs/figures/fig0_visual_ood_gallery.png)

**同协议机理对照表（186 局训练 / `200000` 选模 / 测试种子 `100000+` / Tesla T4；各模型仅 1 个训练种子，30 局 95% CI 半宽约 17 pp，仅看方向不夸大幅度）**：

| 同协议 Image 新模型（Flow Euler） | Clean SR / Cov | Brightness (-35%) SR / Cov | Color Jitter SR / Cov | Gaussian Noise SR / Cov | 50 局 Clean (NFE=5 / 10) SR / Cov |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`flow_image_base`（3×3 + GN, 无 WM）** | 26.7% / **0.634** | **30.0%** / **0.643** | 10.0% / **0.658** | **20.0%** / **0.636** | 14.0% (`0.595`) / 22.0% (`0.579`) |
| `flow_image_wm_causal`（因果对齐 WM） | 0.0% / 0.607 | 10.0% / 0.620 | 13.3% / 0.641 | 3.3% / 0.541 | — |
| `flow_image_wm_legacy`（旧对齐 WM） | 26.7% / 0.586 | 16.7% / 0.549 | 16.7% / 0.563 | 13.3% / 0.554 | — |
| `flow_image_bn`（BatchNorm 对照） | 10.0% / 0.499 | **0.0%** / **0.160** *(p=0.0039)* | — | — | — |
| `flow_image_6x6`（6×6 特征图对照） | — | — | — | — | **32.0%** (`0.646`, `p=0.035`) / **28.0%** (`0.630`) |

![Part 5 同协议机理对照三联图](docs/figures/fig7_mechanism_controls.png)

![旧 v1 30 种子视觉 OOD 对比图](docs/figures/fig4_visual_ood_and_wm.png)

---

## 工程架构与关键实现亮点

```text
bc-diffusion-flow-pusht/
├── README.md
├── requirements.txt                 # 锁定关键仿真与数据版本（gym-pusht==0.1.8 等）
├── pyproject.toml
├── results/
│   ├── *.json                       # 历史 v1 16 份 L4 评测结果
│   └── review_v2/                   # 审稿补跑 51 份 T4 结果（含 200 种子配对与 38 组检验汇总）
├── docs/
│   ├── beginner_deep_dive_guide.md  # 深度剖析、真实数据复盘与白板手撕指南
│   ├── experiment_report.md         # 完整实验分析报告（含统计检验与局限性）
│   ├── architecture.md              # 实验协议与接口契约
│   ├── roadmap.md                   # 分阶段路线图
│   └── figures/                     # 全部静态高清实验图表与演示 GIF
├── notebooks/
│   ├── colab_full_experiments.ipynb # Colab 主实验 Notebook
│   └── colab_review_remediation.ipynb # 审稿补跑与配对检验全流程 Notebook
├── scripts/
│   ├── download_pusht.py            # 下载官方 31MB PushT Zarr 数据集
│   ├── train.py                     # 统一训练（按局划分、验证 loss、EMA、sm_80+ BF16 / T4 FP16 AMP）
│   ├── eval.py                      # 统一闭环评测 + NFE / Horizon / OOD 扫描 + Wilson CI + 元数据
│   ├── diagnose_mechanisms.py       # 机理诊断（WM 捷径 / time_scale / 离散化误差 / 关键点漂移）
│   ├── stats_analysis.py            # 逐局配对统计检验（McNemar / 配对 t / Wilcoxon）
│   ├── generate_ood_gallery.py      # 一键生成 fig0_visual_ood_gallery.png
│   └── plot_results.py              # 一键从 results/ 复现全部 7 张静态实验图表
├── src/
│   ├── data/                        # MinMaxNormalizer + 按局划分 + 预归一化零拷贝 PushTDataset
│   ├── env/                         # PushTEvaluator (Receding Horizon) + 5 类 Visual OOD (+ fixed/corner)
│   ├── models/                      # ResNet18(GN/BN, 3×3/6×6, SpatialSoftmax) + Conditional 1D-UNet (FiLM)
│   ├── policies/                    # 纯 PyTorch 手写 BC / Diffusion(DDPM+DDIM) / Flow Matching
│   ├── world_model/                 # 可选 LatentStepPredictor (因果对齐 + stop_grad + L2 球面防坍缩)
│   └── utils/                       # EMA / Checkpoint / Seed
└── tests/                           # 29 条单元测试（含跨局零泄漏、因果对齐、每局可配对、ODE 还原）
```

**工程细节与性能调优亮点**：
- **DataLoader 吞吐优化**：`PushTDataset` 在 `__init__` 一次性矢量预归一化 + CHW `uint8` 预缓存 + 非越界零拷贝切片快速路径，本机单线程实测吞吐达 **`2,728 batches/s`（State, `batch_size=256`）** 与 **`298 batches/s`（Image, `batch_size=64`）**；训练端自动区分 GPU 架构（`sm_80+` 启用原生 BF16，T4 `sm_75` 启用硬件 FP16 + GradScaler，避免软件模拟 BF16 降速）。
- **29/29 单元测试全绿**：覆盖按局互斥划分、跨 Episode 零泄漏、归一化可逆性、零 BatchNorm 校验、三范式同参数量回归保护、Cosine Schedule 对拍、Flow Matching 1 步精确 ODE 还原、世界模型因果对齐及按局可复现噪声种子。

---

## 快速复现

```bash
# 1. 安装依赖、下载官方 PushT Zarr 数据集并运行 29 条单元测试
pip install -r requirements.txt
python scripts/download_pusht.py
pytest -v

# 2. 训练三范式（支持 --obs-mode state/image、--val-episodes 20、--eval-seed-start 200000、--amp）
python scripts/train.py --policy flow --obs-mode state --amp --val-episodes 20 --eval-seed-start 200000 --total-steps 20000

# 3. 闭环评测、NFE/Horizon/OOD 扫描，并一键重绘本 README 全部静态图表
python scripts/eval.py --ckpt outputs/flow_state/best.pt --sampler euler --nfe-sweep 100,20,10,5,3 --num-episodes 50 --seed-start 200000
python scripts/plot_results.py --results-dir results --out-dir docs/figures
python scripts/generate_ood_gallery.py --out docs/figures/fig0_visual_ood_gallery.png
```
