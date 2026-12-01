# 开发路线图与协作约定（目标：12 月 15 日前收尾）

## 一、核心合作约定

1. **小步推进，拒绝黑盒**：每次只推进**一个**独立小模块，代码保持极简、无过度抽象。
2. **核心算法逐行共写**：以下核心逻辑必须先讲清数学公式、维度流转与边界条件，再逐行一起写或由我补全核心行：
   - Action Chunking 滑窗切片与 `[-1, 1]` 归一化 / 反归一化
   - Diffusion 前向加噪 $x_t = \sqrt{\bar{\alpha}_t} x_0 + \sqrt{1 - \bar{\alpha}_t} \epsilon$、噪声预测 Loss、DDPM 与 DDIM 采样循环
   - Flow Matching 线性插值路径 $x_t = (1 - t) x_0 + t x_1$（或噪声到数据的等价约定）、目标速度场 $v_t$ Loss、Euler / Midpoint ODE 采样循环
   - 闭环 Receding Horizon 控制循环（执行 $T_a$ 步再重新规划）
3. **本机快验 + Colab 训练**：本机 macOS 负责写代码、跑单元测试和 State 模式快速验证；Colab T4/L4 负责 Image 模式主训练与大批量消融。
4. **随时可复现、可面试手撕**：每个算法模块完成后都要通过对应的单元测试，并能在白板上手写出前向训练 Loss 和反向采样伪代码。

---

## 二、分阶段推进计划（共 9 个小模块）

> 策略建议：**先用 Low-dim State 模式把整个链路和三范式数学正确性 100% 跑通（单次训练仅需几分钟），再无缝接入 ResNet18 图像编码器跑主实验和视觉 OOD 消融**。两种输入模式共享完全一致的策略与训练代码。

| 阶段 | 建议日期 | 模块内容 | 交付物 & 验收标准 | 面试手撕检查点 |
| :---: | :---: | :--- | :--- | :--- |
| **M0** | 12/01 | 仓库初始化与公平对比规范 | 目录骨架、`docs/architecture.md`、Git 仓库就绪 | 清晰说明为何三范式要锁死同骨架与同归一化 |
| **M1** | 阶段 1 | PushT 数据集与 Action Chunking | `src/data/` + 维度单测通过，可视化一段示范轨迹 | 为什么动作要归一化到 `[-1, 1]`？episode 边界怎么 padding？ |
| **M2** | 阶段 1 | PushT 闭环评测环境封装 | `src/env/` + 随机策略跑通 1 局并导出 GIF | $T_o, T_p, T_a$ 三个 Horizon 在闭环里如何配合？ |
| **M3** | 阶段 2 | 共享编码器 + 共享 1D-UNet 骨干 | `src/models/` + 前向/时间嵌入维度单测通过 | FiLM 条件注入和正弦时间步编码怎么做？ |
| **M4** | 阶段 2 | **BC (MSE) 基线** | `src/policies/bc.py` + 训练/评测脚本跑通，抓出多模态失败 GIF | 为什么 MSE 回归在双峰动作分布下会输出条件期望导致失败？ |
| **M5** | 阶段 3 | **Diffusion Policy (DDPM + DDIM)** | `src/policies/diffusion.py` + 数学性质单测 + 闭环成功率大幅超 BC | 手写加噪公式、$\epsilon$-prediction Loss、DDPM 与 DDIM 采样更新式 |
| **M6** | 阶段 3 | **Flow Matching Policy** | `src/policies/flow_matching.py` + 3~10 步 ODE 采样跑通 | 手写 CFM 插值与速度场 Loss，对比 Diffusion 与 Flow Matching 轨迹曲率差异 |
| **M7** | 阶段 4 | **NFE 步数 vs 推理延迟实验** | 100/20/10/5/3 步帕累托图（成功率 vs ms/Hz） | 结合项目一 π0.5 讲清为何现代 VLA 偏爱低步数 Flow Matching |
| **M8** | 阶段 4 | **Horizon 与视觉 OOD 消融** | $T_p / T_a$ 消融表 + 亮度/噪声/遮挡 OOD 对比图 | 增大 $T_a$ 会怎样（省算力 vs 闭环纠错迟钝）？OOD 下失败根因是什么？ |
| **M9** | 阶段 5（可选） | **潜空间单步预测器彩蛋** | `src/world_model/` + 辅助 Loss 对照结果 | 潜空间动力学预测与 JEPA / World Model 的思想联系 |
| **收尾** | 12/13–12/15 | 报告、可视化与简历打磨 | `README.md` 完整数据/GIF + `docs/experiment_report.md` + 简历 STAR  bullets | 独立白板手撕三种策略核心 30 行代码 |
