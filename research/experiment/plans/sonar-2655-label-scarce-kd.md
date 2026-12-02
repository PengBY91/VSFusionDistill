# 少标注 Train2655：跨模态蒸馏能否稳定带来增益（预登记）

2026-11-30 登记，用户批准路线与判据。诊断依据见 `doc/logs/2026-11-29-train2655-kd-null-result-review.md`：此前所有跨模态 KD 都只作用在有声呐标注、教师已拟合的训练图上，KD 目标与硬标签重合，占比到第 10 轮已降到 2% 以下，因此没有增益可传。本实验只改这一点：让 KD 作用在学生没有声呐标注的录音上。

## 假设

在只有部分录音有声呐标注时，配对相机教师对其余录音的排序式 KD 能稳定提高纯声呐学生的 Val885 mAP，且增益来自配对本身：换成其他录音的相机图就不涨。

## 设计

- **划分**：Train2655 按录音分为 L 和 U，每类按固定哈希序取 4 条录音进 L，其余进 U。L 共 12 条录音、989 对，U 共 20 条录音、1666 对。各类 L/U 为 340/595、309/476、340/595。冻结文件：`runs/sonar-2655-label-scarce-kd/split.json`（sha256 `0945ea99…e4205`），由 `tools/baselines/sonar_label_split_2655.py` 生成。Val885 / Test885 不变。
- **三臂**（同一 seed 内共用 loader、采样、镜像、初始化和硬损失路径，只差 KD 项）：
  - `none`：声呐硬损失只在 L 上算，不用教师。
  - `paired`：同上，另加 CMOLD 排序式 KD（objectness 概率 MSE + T=2 类别 KL，0.5/0.5，阈值 0.10），只在 U 样本上算，并且只在 U 样本上求平均。
  - `shuffled`：同 `paired`，但每个 U 样本配另一条录音的相机图（跨录音错位排列，约 31% 同类）。
- **固定项**：沿用 Train2655 组合实验的数据、相机 M 教师（Train2655 第 50 轮 actual raw，在全部 Train2655 相机标注上训练；相机标注是特权一侧，允许使用）、YOLOX-S COCO 初始化、50 轮 × 332 步、按步 cosine LR、声呐训练镜像（全部三臂）、Val885 每 10 轮监测、末轮 actual raw 为主读数。
- **KD 预热**：前 5 轮 KD 权重为 0，第 6 轮起为 1。三臂都执行完整的前向，`none` 臂不构造教师。
- **U 的声呐框**：保留在样本里，只用于审计"教师首位类别与声呐 GT 是否一致"（每轮写 `kd-targets-epochNNN.json`），不进入任何损失；单测 `tests/test_semi_kd_runtime.py` 验证移动或改标 U 框后硬损失不变。
- **已知耦合**：训练态 BatchNorm 的批统计包含 U 图，U 图会经 BN 收到硬损失的间接梯度。这一点三臂相同，也不涉及 U 的标签。

## 执行顺序与闸门

1. 种子 0 三臂预检。核对：采样哈希、镜像数、L 数、硬损失三臂一致（相对误差 ≤ 1e-5）；KD 臂在含 U 的批上 KD 梯度非零；教师无梯度。
2. 训练种子 0 的 `none`。
3. **余量闸门**：全标注 A+镜像 seed 0（`/root/wzl/sonar-2655-combinations/seed-0/a-flip/train/monitor_val_actual_raw_epoch050/metrics.json`）的 Val885 mAP 减 `none` seed 0，必须 ≥ 4 点。不到 4 点说明少标注带来的损失太小，蒸馏没有可补的余量，停止，不发 KD 臂。
4. 种子 0 的 `paired`、`shuffled`，然后种子 1、2 的三臂。
5. `summarize` 产出 `comparison.json`。

预计 GPU 时间：10 次 50 轮训练，单卡顺序执行约 10–11 小时。

## 判据（全部满足才算"稳定的跨模态增益"）

以 Val885 pooled mAP@[.5:.95] 末轮 actual raw 为主：

1. `paired − none` 三个种子全为正；
2. 三种子均值 ≥ +2.0 点；
3. 每个种子里，逐录音 mAP 差为正的录音过半；
4. `shuffled − none` 三种子均值 ≤ +0.5 点；
5. 每个种子 `paired > shuffled`。

同时报告 AP50、AP75、AR@1、逐类结果与 KD 占比曲线，这些不作判据。Test885 在判据出结果前不评分。判据通过后，Test885 只评一次三臂的种子 0–2。

## 不做的事

- 不改 L/U 划分、阈值、权重或预热轮数去追求通过；未通过就如实记录，再诊断。
- 不把本实验的数字和全标注实验的 C−A 混写。全标注 A+镜像只作为闸门和上界参考。

## 入口

- 训练、预检、闸门和汇总：`tools/baselines/run_sonar_semi_kd_2655.py`
- 运行时：`tools/baselines/semi_kd_runtime.py`
- 队列：`tools/baselines/run_sonar_semi_kd_2655.sh`（`.ok` 标记，失败重试一次，第二次失败即停；进度以各臂 `status.json` 为准）
