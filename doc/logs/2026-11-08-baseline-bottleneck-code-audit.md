# 声呐 baseline 偏低的代码与配置核查（2026-11-08）

> 快照：HEAD 4e5c61b。本文只核查代码、配置与既有台账读数，不训练、不改任何冻结项；本机无 `data/paired/` 与 `work_dirs/`，需数据的三项核查列在第 4 节待训练机执行。
> 边界：出核查结论与可行性方向即止。新臂发车、主线方向调整（Q7/Q8）归用户与指导人裁定。

---

## 0. 结论

声呐 baseline 偏低（E13-0 val blob AP50 0.376，train 自评 1.0000）的主瓶颈是**跨录音检测**（objectness 不激活、漏报），集中在 bomb，**不是分类**。证据链：

1. 类别移植 oracle（同框换真值类）只比原始高 +0.022（台账 E11-2 判据 7）；bomb 换真值类后仍只有 0.045。
2. 入口文档 P4 的"类无关 0.3805 vs 类感知 0.2696，差 0.111 = 类别混淆独立存在"多半是平均方式造成的假象：类感知按三类等权平均，类无关按全部帧池化，bomb 检不出却占三分之一权重。合成验证见第 2.4 节。
3. 代码层面有两处直接压检测的设置一直没动过：近半数训练帧被当成"无目标"负样本（第 2.1 节），声呐侧没有任何强度类增广（第 2.2 节）。

由此推出：复盘 §3.1 的 H-cls 前提（"声呐定位不难、短板在类别"）来自同分布文献，在本平台跨录音 val 上不成立；相机对声呐的潜在价值更可能在"目标在哪"（objectness），不在类别。仓库已有只传 objectness 的跨模态通道 L_xp，从未被任何配置启用（第 2.5 节）。

---

## 1. 已排除的原因（台账既有证据，不再查）

| 方向 | 排除依据 |
|---|---|
| 评测/管线 bug | E01 复现门 40.30；已知答案测试；oracle 评测 1.0；train 自评 1.0000 ×3 |
| GT 语义/标定 | E04 双尺度、E06 blob-only 训练、E11 `--calib-from` |
| 训练配方 | E09a 判配方非主因 |
| 尺度先验锁死 | E09b 抖动修好（框高比 1.10） |
| 类别与录音绑定 | E11 解绑比值 0.705、逐录音多数类 10/10 ×3 |
| 训练量 | dense 1,650 → 7,960 帧：0.258 → 0.376，但 4 条失败录音不动（`2026-11-05-sonar-failure-session-diagnosis.md`） |
| 教师容量 | E13-T 声呐头 0.396 vs 学生 0.376，约 1.05× |
| 融合 | 惰性（E11-2 / E11-4），双流名义代价 −0.09 ～ −0.10 |
| 训练预算 | train 已记满 1.0（对齐清单 C2 预期小） |

---

## 2. 代码与配置核查

### 2.1 弱回波帧被当成"无目标"训练

位置：`aodet/datasets/paired_dataset.py:115-116`，只保留 `source ∈ sonar_gt_sources` 的框；`configs/_base_/datasets/paired_uxo.py` 设 `sonar_gt_sources=("blob",)`。projected-only 帧因此成为零框样本，SimOTA 在整帧上压 objectness。docstring 自述代价为 "trades label noise for occasional false negatives"。

量级：按 `2026-11-05-projected-label-alignment.md`，dense 平台 train 3,655 / 7,960 帧（约 46%）只有 projected 框。这些帧里目标物理上在场，只是回波未过 blob 门（E06 实测对比度 +0.1 ～ +7，不为 0）。"偶尔"与实际比例不符。

与失败形态吻合：bomb 三条 val 录音有回波帧仅 22–37%，失败模式是"几乎不出框"而非认错类。

对融合的含义（推论，未实测）：这 46% 帧恰是"相机看得见、声呐回波弱"的帧，即融合最该用相机的地方；而融合声呐头在这些帧上被监督为"无目标"。融合头若利用相机特征在此处报出目标，loss 反而上升。E11-4"门开了也不用"的惰性，除"声呐单模态已拟合满"外，可能还有这一层标签设置的直接惩罚。

现状：代码只有"保留框"与"当负样本"两条路径，没有"目标区域忽略、不计损失"的路径。E06 当时选负样本的依据是投影框位置无回波（防止教模型在无回波处生框），这一点仍成立；忽略区域（不计正也不计负）与该依据不冲突。

### 2.2 声呐侧增广只有几何三项

位置：`aodet/datasets/transforms/` 全部变换为 `AOLoadPaired` / `AOPairedResize` / `AOPairedSyncFlip` / `AOSonarScaleJitter`（`paired_geometric.py`）与相机退化（`camera_degradation.py`）。声呐侧无强度、增益、噪声类增广。

- 翻转：`AOPairedSyncFlip(prob=0.0)`（`paired_uxo.py`），注释"前提待复核"至今未复核。另有潜在 bug：`AOPairedSyncFlip` 读样本 dict 里的 `sonar_zero_centred`，而数据集只把它存在 `self` 上、从未写进样本，所以即使 prob > 0 也永远不翻转。现有配置 prob 全为 0，已出读数不受影响；已在第 6 节修复。B0 / E13-0 不读相机，单独对声呐做 bearing 镜像不受同步约束；ARIS 波束表非均匀但需确认是否对称（`aodet/geometry/aris_beam_table`）。
- 采集条件：总报告（`doc/survey-2026-11-06/00_总报告_我方与CMOLD对齐与差距归因.md` §2.6、§3.5）实测 focus 10 档、gain 5 档、量程 3 档，val 录音的（类别, 行数, focus, gain）在 train 中精确匹配仅 0–4 条；该层在总报告中记"未量化"。

train 自评 1.0 而跨录音掉分，是增广应覆盖的典型形态。

### 2.3 声呐图非等比拉伸

位置：`aodet/datasets/converters/uxo_to_paired.py:18,429-432`，原图为 128 列（波束）× 441–780 行；`AOPairedResize(keep_ratio=False)` 拉至 640×640，方位轴 ×5，距离轴随录音 ×0.82–1.45。属设计事实，不判为 bug；E07 观察到的逐录音表观回波尺寸漂移部分来自此处（行数 4 档）。

### 2.4 "类别混淆 0.111"是平均方式假象

位置：`aodet/evaluation/class_transplant.py:19-21` 注释称 oracle "equals the class-agnostic AP of the same boxes when each frame has one target"。该等式只在单类时成立：oracle 走 COCO 类感知 AP（三类等权平均），`collapse_categories`（`aodet/evaluation/per_branch_metric.py:170`）走单类池化。两者在类别不均衡且逐类检出率差异大时不等。

合成验证（仓库 `coco_ap`，同一批框、类别全对，只按 val blob 帧比例 mortar 322 / grenade 131 / bomb 75 设逐类检出率 0.75 / 0.55 / 0.08）：

| 视图 | AP50 |
|---|---|
| oracle（类感知，三类等权） | 0.3182 |
| 类无关（池化） | 0.3781 |

差 0.06 全部来自类别权重，与认错类无关。实测 B0 s0 的 0.2696 → 0.3805 同理；真正的类别混淆代价是 oracle − original = +0.022（台账 E11-2 判据 7）。入口文档 P4 与对齐清单 A2 的对应说法已加注。

复现脚本（`PYTHONPATH=. .venv/bin/python <脚本>`）：

```python
import contextlib, io, random
from aodet.evaluation.per_branch_metric import coco_ap, collapse_categories
random.seed(0)
spec = [(3, 322, 0.75), (2, 131, 0.55), (1, 75, 0.08)]  # (cat, n_frames, p_detect)
imgs, anns, preds, iid = [], [], [], 0
for cat, n, p in spec:
    for _ in range(n):
        iid += 1
        imgs.append(dict(id=iid, width=640, height=640))
        anns.append(dict(id=iid, image_id=iid, category_id=cat,
                         bbox=[100, 100, 30, 30], area=900, iscrowd=0))
        box = [100, 100, 30, 30] if random.random() < p else [400, 400, 30, 30]
        preds.append(dict(image_id=iid, category_id=cat, bbox=box,
                          score=random.random()))
gt = dict(images=imgs, annotations=anns, categories=[
    dict(id=1, name="bomb"), dict(id=2, name="grenade"), dict(id=3, name="mortar")])
with contextlib.redirect_stdout(io.StringIO()):
    oracle = coco_ap(gt, preds)
    agn = coco_ap(*collapse_categories(gt, preds))
print(oracle["AP50"], agn["AP50"])  # 0.3182 0.3781
```

### 2.5 L_xp 已实现、从未启用

位置：`aodet/models/losses/cross_plane_mil.py`。相机检测框经 M₀ 映射到声呐方位窗，多示例方式只传正证据（目标在此方位），不传类别、不传负证据。`grep -r cross_plane configs/` 零命中；更进一步，`CrossPlaneMILLoss` 只在 `aodet/models/losses/__init__.py` 导出，`two_stream_yolox.py` 的 `_kd_losses` 只调用 `branch_kd_losses`（同平面网格对网格路由）与 `feature_kd_loss`，**L_xp 未接入检测器训练路径**。因此到目前为止，仓库里不存在可运行的"相机教师 → 声呐学生"跨模态蒸馏：E10 M3 的路由是 camera←camera 与 sonar←sonar。融合侧另有 `BearingAxialFusion`（`aodet/models/fusion/bearing_attn.py`，相机列 → 声呐方位的几何先验注意力），只在旧 sample 平台配置 `s0_bearing_attn_yoloxs.py` 出现，全量平台从未跑过。

与 2.1 的关系：相机看到目标即在声呐方位窗内上推 objectness，正对"目标在场但被当背景"的那 46% 帧。已知局限（文件内注明）：M₀ 为仿射映射，忽略畸变与基线视差；UXO 有逐帧 π 配对，可做更精确的变体。

### 2.6 dense 平台配置不在仓库

`configs/f2/` 无 `e13_b0_sonar_only_dense_yoloxs.py`（入口文档 P5 确认）。E13-0 的增广按总报告引用推断与 2.2 一致，未能直接核对。

---

## 3. 对主线的含义

1. 类别移植上界小（Q7）与"瓶颈在检测"是同一事实的两面：框检不出，换什么类都没用。E12 预登记形态（类别 KD）的前提在本平台不成立，这一点由 oracle 而非相机来源决定。
2. H-cls 前提（复盘 §3.1）在跨录音 val 上不成立；相机→声呐的候选通道应从类别转向 objectness。CMOLD 增益约 98% 来自 objectness 排序项（`2026-11-06-cmold-alignment-plan.md` C3），方向一致。
3. 以上作为 Q7/Q8 合并重议的输入，不自动执行。

---

## 4. 待训练机执行的核查（不训练，各几分钟）

| # | 核查 | 读法 |
|---|---|---|
| V1 | train 逐类 projected-only 帧比例（dense 与 uxo_full 各一） | bomb 明显偏高则 2.1 对 bomb 失败的解释成立 |
| V2 | `work_dirs/e11_b0_sonar_only_yoloxs_seed0/transplant.bcam_s0.json` 的 pooled `class_agnostic` 与 `oracle` 并列 | 前者 ≈ 0.38、后者 0.28 即 2.4 在实测上坐实 |
| V3 | 训练机上 val 按（行数, focus, gain, 量程）分层的 train/val 覆盖表（总报告 U4） | 决定强度/增益增广的参数范围 |

---

## 5. 候选新臂（方案，待批，不改冻结项）

dense 平台、种子 0 单种子、对照 E13-0，判据 val blob AP50 增幅 ≥ 0.063，逐类必报、bomb 单列，同报 mAP@[.5:.95]，`--val-interval 5` 记 val 曲线：

| 臂 | 改动 | 回答 |
|---|---|---|
| A-ign | projected-only 帧的投影框区域设忽略（不计正负），其余同 E13-0 | 2.1 的负样本压制有多大 |
| A-aug | 声呐强度/增益/斑点增广；翻转待波束表对称性核实后开 | 采集条件域移位能被增广覆盖多少 |
| （重议后）A-xp | E13-0 + L_xp（相机教师 objectness → 声呐方位窗） | 相机"在哪"信息能否进声呐检测；属 Q7/Q8 方向，须先裁定 |

A-ign 需新增"忽略区域"代码路径（数据集 + 头部 loss 掩码），按复盘 §8 第 5 条先冒烟。

---

## 6. 实现（2026-11-08，本机只写代码，训练在训练机）

用户同日批准先在本机实现 KD-xp 与 A-ign（训练机另行发车）。原有路径默认行为不变：新字段与新损失全部默认关闭，`AOYOLOXHead` 无 ignore 框时与 `YOLOXHead` 逐位一致（单元测试）。

代码改动：

| 文件 | 改动 |
|---|---|
| `aodet/datasets/paired_dataset.py` | 新参数 `sonar_ignore_sources`（默认空）、`with_xp_pairs`（默认关）；样本 dict 写入 `sonar_zero_centred`（修 2.2 的翻转 bug） |
| `aodet/datasets/transforms/paired_geometric.py` | ignore 框与 π 配对框随 resize / 同步翻转 / 声呐尺度抖动同步变换；抖动只裁剪不丢弃，两侧列表保持逐项对齐 |
| `aodet/datasets/transforms/pack_paired.py` | ignore 框进 `ignored_instances`，π 配对进声呐样本 metainfo（`xp_sonar_boxes` / `xp_camera_boxes`，xyxy）；数据集不发这些字段时打包结果不变 |
| `aodet/models/heads/ao_yolox_head.py`（新） | `AOYOLOXHead`：ignore 框（外扩 `ignore_margin_px`）内的先验点 objectness 损失权重置 0，正样本永不忽略 |
| `aodet/models/losses/cross_plane_mil.py` | 新函数 `pi_window_mil_loss`、`teacher_box_objectness`；`CrossPlaneMILLoss` 不动 |
| `aodet/models/detectors/two_stream_yolox.py` | `distillation.branch_kd`（默认 True）可关同平面路由；`distillation.xp` 开启 π 方位窗跨模态 objectness 蒸馏；缺 π 配对或教师分支时报错 |
| `aodet/models/teachers/frozen_teacher.py` | 纯相机教师跳过不用的声呐前向（省算力，输出不变） |
| `aodet/evaluation/class_transplant.py` | 只改注释（oracle 不等于池化类无关 AP） |

配置（dense 平台，种子 0 单种子）：

| 配置 | 相对对照的唯一改动 |
|---|---|
| `e13d_b0_dense_yoloxs.py` | 对照：E13-0 的仓库内重建（dense 数据、63 epoch、warmup/尾段保持 E11 绝对迭代数） |
| `e13d_b0_ign_dense_yoloxs.py` | A-ign：projected 框作 ignore，`AOYOLOXHead` margin 24 px |
| `e13d_kd_xp_dense_yoloxs.py` | KD-xp：冻结纯相机教师（E13-cam）看清晰相机，π 方位窗 objectness 蒸馏，列 ±16 px / 行 ±64 px / level 0 / top-4，`branch_kd=False` |
| `e13d_kd_xp_ign_dense_yoloxs.py` | KD-xp + A-ign |

窗口与 margin 参数取自 2026-11-05 投影对齐实测的偏移统计，出数前固定，不在 val 上调。

测试：`tests/test_xp_kd_and_ignore.py` 21 项（head 逐位一致与 ignore 梯度、损失已知答案与单向性、数据/变换/打包对齐、检测器端到端与报错路径、配置"只差所述一项"断言、四个配置可构建）。

### 6.1 训练机执行顺序

前置（不训练）：

1. `diff configs/f2/e13d_b0_dense_yoloxs.py` 与训练机上的 `e13_b0_sonar_only_dense_yoloxs.py`（训练机独有）。有差异时，先跑 `e13d_b0_dense` 对照（约 3.5 h），新臂一律对它比，不对旧 E13-0 比。
2. 找到 E13-cam 的 checkpoint 路径，确认它是纯相机 YOLOX-S（与 `e11_bcam_camera_only_yoloxs.py` 同结构，strict 加载会核对）。
3. 第 4 节 V1（逐类 projected-only 帧比例）。
4. 全量测试一遍（`.venv-gpu`）。

冒烟（每臂 1 epoch，`--cfg-options train_cfg.max_epochs=1`）：确认 `kd/loss_xp_sonar_uncoupled` 有限且非零、`kd/xp_pairs_sonar_uncoupled` 约等于 batch 大小（每帧一个目标）、A-ign 臂 loss_obj 低于对照同步读数。

发车（链规则同 E11：`.ok`、重试两次停链、十分钟确认、心跳）：

```bash
CKPT_CAM=<E13-cam checkpoint>
for ARM in e13d_b0_ign_dense e13d_kd_xp_dense e13d_kd_xp_ign_dense; do
  PYTHONPATH=. .venv-gpu/bin/python tools/train.py configs/f2/${ARM}_yoloxs.py \
    --work-dir work_dirs/${ARM}_seed0 --seed 0 --val-interval 3 \
    --cfg-options model.distillation.teacher_checkpoint=$CKPT_CAM   # A-ign 臂去掉此行
done
# 评测：显式 --split，test 不开封
PYTHONPATH=. .venv-gpu/bin/python tools/test.py configs/f2/<arm>_yoloxs.py \
  work_dirs/<arm>_seed0/epoch_63.pth --split val --levels d0 --out-dir work_dirs/<arm>_seed0/eval_val
```

判据（预登记草案，入台账前须用户与指导人确认；σ/阈值沿用 B0 冻结值）：主读数 val blob AP50（声呐头 d0），同报 mAP@[.5:.95]；增益 > 0.063 记"有效"，±0.063 内记"无可测效应"，落在 0.063 ± 0.02 带内报用户；逐类必报、bomb 单列；同报类无关 AP50 与 oracle 移植（区分增益来自检测还是类别）。读法：A-ign − 对照 = 标签冲突的代价；KD-xp − 对照 = 相机 objectness 的直接贡献；KD-xp+ign − A-ign = 去掉标签冲突后相机的贡献。

### 6.2 未做

> 补记（同日）：融合侧三条配置已写，并修了一个使 A-ign 两臂无法训练的检测器解包 bug（对已出读数无影响），见 `2026-11-08-fusion-arms-and-b2-jitter-gap.md`。下文为当时状态，原文保留。

融合侧（F-ign：B2 双头换 `AOYOLOXHead` + ignore；F-bearing：换 `BearingAxialFusion`）尚未写配置。dense 平台没有 B2 对照臂，融合侧需要"对照 + 处理"两条 run，待 KD 侧出数后再定。
