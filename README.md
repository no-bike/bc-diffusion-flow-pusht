# PushT 动作生成范式极简公平对比：BC vs Diffusion Policy vs Flow Matching

基于纯 PyTorch 从零极简实现三大机器人模仿学习动作生成范式——**Behavioral Cloning (MSE 回归)**、**Diffusion Policy (DDPM / DDIM)** 与 **Flow Matching Policy (Conditional Flow Matching)**，在 **PushT** 闭环仿真环境中进行严格控制变量的公平对比与消融实验（零 RL，Colab T4/L4 可快速复现）。

> 本仓库为个人 VLA / 具身智能方向的第二个实践项目，与第一个项目 [pi0.5forMyOwnStudy](https://github.com/no-bike/pi0.5forMyOwnStudy) 中的 π0.5（Flow Matching 动作专家）形成理论与底层手写实现的闭环联动。

## 核心研究问题与实验设计

1. **三范式同骨架公平对比与多模态失败模式分析**
   - 在**完全相同的观测编码器、动作骨干网络、数据集划分、归一化方式与闭环评测协议**下，对比 BC (MSE)、Diffusion Policy (DDPM/DDIM) 与 Flow Matching Policy 的闭环成功率与平均覆盖率（Coverage Score）。
   - 定性 + 定量剖析 BC 在 PushT 多模态动作分布下产生的“均值坍缩 / 多模态平均”失败模式（如从左侧推与从右侧推的均值撞向中心死区）。
2. **去噪步数 vs 推理延迟 (ms / Hz) 帕累托权衡曲线**
   - 扫描推理步数 `NFE ∈ {100, 20, 10, 5, 3}`，对比 DDPM、DDIM 与 Flow Matching (Euler / Midpoint) 在闭环成功率与端到端控制频率（ms / Hz）上的权衡，直观验证 Flow Matching 在极低步数（3~10 步）下为何被 π0 / π0.5 等现代 VLA 广泛采用。
3. **Action Horizon / Execution Horizon 与视觉扰动 OOD 泛化消融**
   - 消融观测步长 $T_o$、预测动作块长度 $T_p$（Action Horizon）与执行步长 $T_a$（Execution Horizon）对闭环平滑度、纠错能力及计算开销的影响。
   - 在闭环评测中注入视觉 OOD 扰动（亮度/对比度变化、颜色抖动、高斯噪声、随机遮挡），评估三种生成范式与数据增强的鲁棒性。
4. **可选加分彩蛋：极简潜空间单步预测器（World Model 雏形）**
   - 在共享视觉编码器的潜空间 $z_t$ 上外挂轻量级单步动力学预测头 $\hat{z}_{t+k} = f_\psi(z_t, a_{t:t+k})$，作为辅助表示学习目标或前瞻状态一致性模块，验证其对闭环成功率与视觉 OOD 泛化的增益。

## 实验结果总览（进行中）

### 1. 同骨架三范式闭环对比（PushT，50 个固定评测种子）

| 范式 | 采样器 | 推理步数 (NFE) | 闭环成功率 | 平均最高覆盖率 | 单步推理延迟 (ms) | 控制频率 (Hz) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| BC (MSE) | 单步前向 | 1 | 待测 | 待测 | 待测 | 待测 |
| Diffusion Policy | DDPM | 100 | 待测 | 待测 | 待测 | 待测 |
| Diffusion Policy | DDIM | 10 | 待测 | 待测 | 待测 | 待测 |
| Flow Matching | Euler ODE | 10 | 待测 | 待测 | 待测 | 待测 |
| Flow Matching | Euler ODE | 5 | 待测 | 待测 | 待测 | 待测 |

## 仓库目录结构

```text
bc-diffusion-flow-pusht/
├── README.md
├── requirements.txt
├── configs/                # 实验超参配置
├── docs/
│   ├── roadmap.md          # 开发与学习路线图（12 月 15 日前收尾）
│   ├── architecture.md     # 公平对比规范与模块接口契约
│   └── figures/            # 实验曲线图与闭环 Rollout GIF
├── src/
│   ├── data/               # PushT 数据加载、Action Chunking 与归一化
│   ├── env/                # PushT 闭环仿真封装与视觉 OOD 扰动
│   ├── models/             # 共享视觉/状态编码器与共享 1D-UNet 动作网络
│   ├── policies/           # BC / Diffusion (DDPM+DDIM) / Flow Matching 核心算法
│   ├── world_model/        # 可选彩蛋：潜空间单步预测器
│   └── utils/              # 种子固定、延迟测速、统计与可视化
├── scripts/                # 训练、闭环评测与延迟基准脚本
├── notebooks/              # Colab T4/L4 一键运行笔记本
└── tests/                  # 张量维度与核心数学性质单元测试
```

## 当前状态

- [x] 完成项目选型、公平对比规范与最小仓库骨架初始化
- [ ] 模块 1：PushT 数据集加载与 Action Chunking 滑窗
- [ ] 模块 2：PushT 闭环评测器与视频/GIF 录制
- [ ] 模块 3：共享观测编码器 + 共享 1D-UNet 骨干网络
- [ ] 模块 4：BC (MSE) 基线训练与多模态失败案例复现
- [ ] 模块 5：Diffusion Policy (DDPM + DDIM) 逐行手写与验证
- [ ] 模块 6：Flow Matching Policy 逐行手写与低步数验证
- [ ] 模块 7：NFE 步数 vs 推理延迟帕累托曲线实验
- [ ] 模块 8：Horizon 与视觉扰动 OOD 泛化消融实验
- [ ] 模块 9（可选）：极简潜空间单步预测器彩蛋
- [ ] 整理实验报告、高清图表、闭环 GIF 与面试手撕复盘清单
