# PushT 动作生成范式极简公平对比：BC vs Diffusion Policy vs Flow Matching

基于纯 PyTorch 从零极简实现三大机器人模仿学习动作生成范式——**Behavioral Cloning (MSE 回归)**、**Diffusion Policy (DDPM / DDIM)** 与 **Flow Matching Policy (Conditional Flow Matching)**，在 **PushT** 闭环仿真环境中进行严格控制变量的公平对比与消融实验（零 RL，Colab T4/L4 可一键复现）。

> - 个人 VLA / 具身智能方向的第二个实践项目，与项目一 [pi0.5forMyOwnStudy](https://github.com/no-bike/pi0.5forMyOwnStudy) 中的 π0.5（Flow Matching 动作专家）形成底层机理与手写实现的闭环联动。
> - 📖 **小白深度剖析与面试手撕指南**：[docs/beginner_deep_dive_guide.md](docs/beginner_deep_dive_guide.md)（逐模块大白话图解 + 核心代码精读 + 高频面试题与 30 行手撕默写卡）
> - 📐 **公平对比实验规范**：[docs/architecture.md](docs/architecture.md)
> - ☁️ **Colab T4/L4 一键全量实验 Notebook**：[notebooks/colab_full_experiments.ipynb](notebooks/colab_full_experiments.ipynb)

---

## 核心研究问题与实验设计

1. **三范式同骨架公平对比与多模态失败模式分析**
   - 严格锁死相同的观测编码器（`StateObsEncoder` / `ResNet18+GroupNorm+SpatialSoftmax`）、相同的动作骨干（`ConditionalUnet1D + FiLM`，**三范式参数量 100% 严格相等**）、相同的 `[-1, 1]` 归一化、相同总步数 + Cosine LR + EMA，在 50 个固定种子闭环仿真上公平对比 BC / Diffusion / Flow Matching。
2. **去噪步数 vs 推理延迟 (ms / Hz) 帕累托权衡曲线**
   - 扫描 `NFE ∈ {100, 20, 10, 5, 3}`，对比 DDPM、DDIM 与 Flow Matching (Euler / Midpoint) 在闭环得分与端到端延迟上的权衡。
3. **Horizon 与视觉扰动 OOD 泛化消融**
   - 消融执行步长 $T_a \in \{1, 4, 8, 16\}$；在闭环图像观测中注入 5 类可控视觉 OOD 扰动（`brightness` / `color_jitter` / `gaussian_noise` / `cutout` / `combined`）。
4. **可选加分彩蛋：极简潜空间单步预测器（World Model / JEPA 雏形）**
   - 外挂 `LatentStepPredictor` 辅助损失（带 `stop_grad` + L2 球面防坍缩），零额外推理延迟。

---

## 快速开始（本机 / Colab 通用）

### 1. 安装依赖与下载官方 PushT 数据（31 MB）
```bash
pip install -r requirements.txt
python scripts/download_pusht.py
pytest -v
```

### 2. 训练三范式（支持 `--obs-mode state` 快速验证 或 `--obs-mode image` 主实验）
```bash
# BC (MSE 回归)
python scripts/train.py --policy bc --obs-mode state --total-steps 20000

# Diffusion Policy (Cosine DDPM)
python scripts/train.py --policy diffusion --obs-mode state --total-steps 20000

# Flow Matching Policy（可加 --use-world-model 开启世界模型潜空间预测彩蛋）
python scripts/train.py --policy flow --obs-mode state --total-steps 20000
```

### 3. 闭环评测、消融扫描与一键出图
```bash
# 50 种子闭环评测 + NFE 步数帕累托扫描 + 导出成功/失败 GIF
python scripts/eval.py --ckpt outputs/flow_state/best.pt --sampler euler --nfe-sweep 100,20,10,5,3 --num-episodes 50 --save-gif

# Execution Horizon 消融
python scripts/eval.py --ckpt outputs/flow_state/best.pt --action-horizons 1,4,8,16 --num-episodes 50

# 视觉 OOD 扰动消融（Image 模式）
python scripts/eval.py --ckpt outputs/flow_image/best.pt --ood-modes none,brightness,color_jitter,gaussian_noise,cutout,combined --num-episodes 30

# 生成高清论文/简历级实验图
python scripts/plot_results.py --inputs outputs/*/eval_results.json --out-dir docs/figures
```

---

## 实验结果总览（待在 Colab T4/L4 跑完完整 25k 步后填入）

| 范式 | 采样器 | 推理步数 (NFE) | 闭环成功率 | 平均最高得分 | 平均最高覆盖率 | 推理延迟 (ms) | 控制频率 (Hz) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BC (MSE) | Direct | 1 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Diffusion Policy | DDPM | 100 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Diffusion Policy | DDIM | 10 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Flow Matching | Euler ODE | 10 | 待测 | 待测 | 待测 | 待测 | 待测 |
| Flow Matching | Euler ODE | 5 | 待测 | 待测 | 待测 | 待测 | 待测 |

---

## 仓库目录结构

```text
bc-diffusion-flow-pusht/
├── README.md
├── requirements.txt
├── pyproject.toml
├── docs/
│   ├── beginner_deep_dive_guide.md  # 小白深度剖析与面试手撕指南
│   ├── architecture.md              # 公平对比规范与模块接口契约
│   ├── roadmap.md                   # 开发路线图
│   └── figures/                     # 实验曲线图与闭环 Rollout GIF
├── notebooks/
│   └── colab_full_experiments.ipynb # Colab T4/L4 一键全量实验
├── scripts/
│   ├── download_pusht.py            # 下载官方 PushT Zarr 数据集
│   ├── train.py                     # 统一训练入口（AdamW + Cosine + EMA）
│   ├── eval.py                      # 50 种子闭环评测 + NFE/Horizon/OOD 扫描
│   └── plot_results.py              # 一键绘制帕累托与 OOD 对比图
├── src/
│   ├── data/                        # MinMaxNormalizer + Episode-aware PushTDataset
│   ├── env/                         # PushTEvaluator (Receding Horizon) + Visual OOD
│   ├── models/                      # State/Image 共享编码器 + Conditional 1D-UNet
│   ├── policies/                    # BC / Diffusion (DDPM+DDIM) / Flow Matching
│   ├── world_model/                 # 可选彩蛋：LatentStepPredictor
│   └── utils/                       # EMA / Checkpoint / Seed
└── tests/                           # 25 条单元测试（数据/环境/网络/数学性质全覆盖）
```

## 当前进度

- [x] 模块 0：项目选型、公平对比规范与最小仓库骨架初始化
- [x] 模块 1：PushT 数据集加载、Action Chunking 滑窗与 `[-1, 1]` 归一化
- [x] 模块 2：PushT 闭环评测器（Receding Horizon）、视觉 OOD 扰动与 GIF 录制
- [x] 模块 3：共享观测编码器（ResNet18+GroupNorm+SpatialSoftmax）+ 共享 1D-UNet
- [x] 模块 4~6：纯 PyTorch 手写 BC / Diffusion Policy (DDPM+DDIM) / Flow Matching Policy
- [x] 模块 7~8：统一训练/评测/NFE 帕累托/Horizon/OOD 消融与一键出图脚本 + Colab Notebook
- [x] 模块 9（可选彩蛋）：极简潜空间单步预测器（World Model）
- [x] 深度剖析与面试手撕完全指南（`docs/beginner_deep_dive_guide.md`）
- [ ] 在 Colab T4/L4 跑完完整 25k 步主实验并回填 README 表格、图表与 GIF
