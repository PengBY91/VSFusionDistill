# 融合侧 F-ign / F-bearing 配置与两处核查发现（2026-11-08）

> 快照：HEAD 079dab9 之上的工作区改动。本机只写代码与配置，不训练；训练与评测在训练机。
> 边界：E11 已过账读数不改；第 1 节的配方差异只作为台账"双流名义代价"的待核替代解释呈报，是否补注台账、是否重解读归用户与指导人。

承接 `2026-11-08-baseline-bottleneck-code-audit.md` 第 6.2 节（融合侧未做）。

---

## 0. 结论

1. E11 的 B2 / B2a / B2b 三个融合臂的训练管线没有声呐尺度抖动，B0 与 B3 有。台账把 Δ_fuse(d0) = −0.075 / −0.090 / −0.100 与非融合头跌幅记为"双流名义代价"，比较的两端在声呐侧配方上并不相同（第 1 节）。
2. 检测器把 mmdet `unpack_gt_instances` 的返回值解包错了顺序，ignore 列表与 metas 对调。对 E11 以来全部读数无影响，但上一提交的 A-ign 两臂（`e13d_b0_ign`、`e13d_kd_xp_ign`）在训练机上第一步就会报错。已修（第 2 节）。
3. 融合侧三条配置已写：dense B2 对照（补上抖动）、F-ign、F-bearing（第 3 节）。

---

## 1. E11 融合臂缺声呐尺度抖动

**事实：**展开配置后的训练管线（`Config.fromfile` 逐项比对，除模型外两端只差这一处）：

| 配置 | 派生链 | `AOSonarScaleJitter` |
|---|---|---|
| `e11_b0_sonar_only_yoloxs` | ← `e09_s0_b0_jitter_yoloxs` | 有（0.6–1.8，prob 1.0） |
| `e11_b2_cross_attn_nominal_yoloxs` | ← `s0_b2_cross_attn_nominal_yoloxs` | 无 |
| `e11_b2a_gamma_fix_yoloxs` / `e11_b2b_sonar_qdrop_yoloxs` | ← `e11_b2` | 无 |
| `e11_b3_degaug_yoloxs` | ← `e10_b3_degaug_yoloxs` | 有 |
| `e13_t_b2s_nominal_yoloxs`（E13 M2 教师） | ← `s0_b2` + 显式重写管线 | 有 |

`s0_b2` 早于 E09b 抖动修复，它重写了 `train_pipeline`，没有抖动这一步；`e11_b2` 只改数据与 schedule，把这一缺口原样继承下来。台账 E11 设置表对 B0 写了"新配方 + 修复后抖动"，对 B2 写的是"双流 cross-attn，名义 D0 训练"，没有提抖动。

**与台账读数的关系（推论，未实测）：**

- E09b 的结论是抖动修好了尺度先验锁死（框高比 1.10），跨录音时表观回波尺寸会漂移，抖动正是针对这一点。B2 系列缺抖动，预期的症状是跨录音掉分，声呐侧两个头同时掉。
- 台账已有读数与这一预期一致。B2 的非融合头从不看相机，但三配置都低于无伤底线（0.170 / 0.173 / 0.182，对比 B0 0.268，判据 6）。另外，降幅集中在单录音 110229（0.584 → 0.005），这与 E07/E08 记录的录音级尺度锁死形态相同。
- 台账的解读是"共享骨干被双流拖累"。另一个同样能解释这些读数的变量是抖动缺失。两个变量（还有两个声呐头各自 0.5 的损失权重）在现有 E11 读数里分不开。

**能分开的读数：**dense 平台上，`e13d_b2_dense`（有抖动）对 `e13d_b0_dense` 的 Δ_fuse(d0) 与非融合头差。这两个读数接近 0，抖动就是主因；仍在 −0.09 附近，台账"双流名义代价"的解读成立。这一读数是第 3 节对照臂的副产物，不另耗卡时。

---

## 2. `_det_loss` 解包顺序 bug

**位置：**`aodet/models/detectors/two_stream_yolox.py` `_det_loss`。mmdet `unpack_gt_instances` 返回 `(gt_instances, gt_instances_ignore, img_metas)`；原代码按 `gts, metas, ignores` 接收，于是 head 收到的 `batch_img_metas` 是 ignore 列表（全 None），`batch_gt_instances_ignore` 是 metas 字典列表。

**对已出读数的影响：**无。核对了 mmdet 3.3 源码：`YOLOXHead.loss_by_feat` 对 `batch_img_metas` 只取 `len()`；`batch_gt_instances_ignore` 逐图传给 `SimOTAAssigner.assign`，后者接收这个参数但函数体从不读取。两个列表长度相同，所以 E01 到 E13 全部训练的损失与梯度都和正确解包一致。

**对新臂的影响：**`AOYOLOXHead` 会读 ignore 的 `.bboxes`，收到字典后报 `AttributeError`。受影响的是 `e13d_b0_ign`、`e13d_kd_xp_ign` 两臂，以及本次新写的两条融合臂。上一提交的 21 项测试直接调用 head 的 `loss_by_feat`，没走检测器路径，所以没测出来。本次新增的检测器端测试（第 4 节）在修复前失败，修复后通过。

---

## 3. 融合侧三条配置

全部用 dense 平台、种子 0 单种子、63 epoch，schedule 与 `e13d_b0_dense` 逐项相同，评测显式 `--split val`。

| 配置 | 相对上一行的唯一改动 | 回答 |
|---|---|---|
| `e13d_b2_dense_yoloxs.py` | 对照：模型与优化器 = `e11_b2a`（γ 初值 0.1、免衰减）；数据与 schedule = `e13d_b0_dense`；管线 = `e13_t_b2s_nominal`（`e11_b2` + 抖动） | 补抖动后的双流名义代价（第 1 节）；融合惰性在 dense 平台是否复现 |
| `e13d_b2_ign_dense_yoloxs.py` | F-ign：融合头与非融合头都换成 `AOYOLOXHead`（margin 24 px），projected 框作 ignore；相机头不变 | 去掉"相机帮忙反被罚"的标签冲突后，融合头是否开始用相机 |
| `e13d_b2_bearing_ign_dense_yoloxs.py` | F-bearing：在 F-ign 上把 `CrossAttnFusion` 换成 `BearingAxialFusion`（γ 0.1，免衰减键 `fusion.gamma` 同样命中） | 标签固定时，"相机列 → 声呐方位"的结构先验是否比全像素注意力更容易用上相机 |

取舍说明：

- 对照取 B2a 而不取 B2。E11-2 中 γ 从 0 起步，被权重衰减压住，门根本没开；E11-4 已证明 B2a 的门能持住。拿门关着的模型做对照，问不出"融合头用不用相机"。
- F-bearing 建在 F-ign 上，不建在对照上。不去掉标签冲突，任何利用相机的结构都会在那 46% 帧上受罚，换结构测到的大半仍是这一冲突本身。F-bearing − F-ign 读的是固定标签下的结构差。代价是：F-ign 若无效，F-bearing 的读数就混入了"ignore 无效"这一条件。
- `BearingAxialFusion` 未接方位表。UXO 的相机方位是逐录音标定的，模块只接受数据集级的表，所以对应关系靠一维方位位置编码学习，与 `s0_bearing_attn_yoloxs` 相同。模块里的 `log_sigma` 只在给了方位表时参与前向，这里没有梯度；单卡训练无影响，若改 DDP 需开 `find_unused_parameters`。

读法（预登记草案，入台账前须用户与指导人确认；σ/阈值沿用 B0 冻结值 0.032 / 0.063）：

| 读数 | 含义 |
|---|---|
| 对照融合头 − `e13d_b0_dense`（d0） | 补抖动后的 Δ_fuse(d0) |
| 各臂融合头 d0 − D∞ | 相机是否进入融合头（惰性判据，同 E11-4） |
| F-ign − 对照（融合头）对比 `e13d_b0_ign` − `e13d_b0_dense` | ignore 在有相机时的增益是否大于无相机时；差值即 ignore 释放出的相机贡献 |
| F-bearing − F-ign（融合头） | 融合结构的贡献 |

逐类必报、bomb 单列，同报 mAP@[.5:.95]、类无关 AP50 与非融合头读数。

---

## 4. 测试

`tests/test_e13d_fusion_arms.py`，9 项：

- 钉住 E11 B2 系列无抖动、B0/B3 有，这是历史事实，测试防止有人顺手"修" E11 配置。
- 对照 = `e11_b2a` 模型 + `e13d_b0_dense` 数据与 schedule，管线声呐侧步骤与 `e13d_b0_dense` 逐项相同，整条管线等于 `e13_t_b2s_nominal`。
- F-ign 只差两个声呐头与 ignore 源，F-bearing 只差融合模块。
- 三条配置可构建，γ 初值 0.1。
- 检测器端（CrossAttn 与 Bearing 各一）：给 ignore 后两个声呐头的 loss_obj 下降但不为 0（正样本保留），相机头 loss 逐位不变，融合 γ 逐层有梯度。修复第 2 节 bug 前，这一项失败。

相关测试 121 项全过：本文件、`test_xp_kd_and_ignore`、`test_two_stream_model`、`test_f2_configs`。

---

## 5. 训练机执行顺序（接第 6.1 节 KD 侧之后）

1. 冒烟（各 1 epoch）：日志里 9 项 loss 齐全；F-ign / F-bearing 的 `fused_sonar/loss_obj` 与 `uncoupled_sonar/loss_obj` 低于对照同步读数；`fusion_gamma` 工具读 γ 仍在 0.1 附近、未衰减。
2. 发车顺序：`e13d_b2_dense` → `e13d_b2_ign_dense` → `e13d_b2_bearing_ign_dense`。双流单 run 约是 B0 的 2 倍卡时，按 E11-2 实测 ~0.40–0.47 s/iter 估，62,685 iter ≈ 7–8 h/run，以首个 run 实测校正。链规则同 E11（`.ok`、重试两次停链、十分钟确认、心跳）。
3. 评测：val d0–D∞ 扫描（惰性判据）、逐录音（单列 110229）、逐类。test 不开封。
4. 第 1 节的结论在对照臂出数后即可判，不必等另外两臂。
