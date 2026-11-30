# 新录音/时间块划分：camera-M 教师与 A/B 同条件重训

同一 Val1045 的相机教师逐类、定位、分辨率和缩放诊断见 [camera-diagnostics](camera-diagnostics/README.md)。

相机 AP95 的同录音补训、尺度扰动、BN 与排序诊断见 [camera-precision-cause-controls](camera-precision-cause-controls/README.md)。

相机精确定位的独立盲审、录音覆盖清单、输入尺寸预检和高 IoU 风险留出诊断见 [E1–E5 接续](camera-precision-next/README.md)。

相机教师的 L1、几何增广、朝向和亮度后续对照见 [camera-localization-followup](camera-localization-followup/README.md)。

后续同 GPU 的前 10 轮诊断见 [early-ab](early-ab/README.md)，第 11 至 50 轮并行续训见 [resume-ab](resume-ab/README.md)。

同一更新预算的 Train1936 数据量对照见 [half-ab](half-ab/README.md)。

保留全部录音的 Train1800、全量与固定强教师的少标注蒸馏对照见 [sonar-label-budget](sonar-label-budget/README.md)。

日期：2026-11-24。状态：**已按冻结协议完成 A/B Val1045 与 Test973 评价**。A 在本机 RTX 5060 Ti，B 与 camera-M 教师在 5090 D v2；两组均固定第 50 轮 actual raw，B 推理只输入声呐。Test 在 A/B 权重和 Val 读数冻结后才读取，仅作同场次开发对照。预登记见 [`experiment/plans/recording-repartition-kd-ab.md`](../../experiment/plans/recording-repartition-kd-ab.md)。

## 边界

- 数据为冻结的 Train 3,872 / Val 1,045 / Test 973 对，按整条声呐录音和场次内时间块划分。完整 GoPro 母片仍跨集合，所以 Test 仅作**同场次开发对照**，不是独立场次或盲测。
- 新增 11 条录音 / 50 对为助手目视标注，尚无专家复核。
- A 与 B 使用相同 student 初始化、seed 0、batch 8、50 轮 × 484 = 24,200 updates 和优化配方；A 无 KD，B 增加冻结 camera-M 的固定 Top-1 objectness/分类 KD。
- 按用户指定，A 在本机 5060 Ti，B 与教师在 5090 D v2。GPU/部署环境不同，因此 **B−A 不是排除硬件差异的纯 KD 因果估计**。原始研究目录只读。
- 只取第 50 轮 actual raw。Test 必须等 A/B 都 completed、raw 与 Val 指标冻结后才读取。

## 组件与路径

| 组件 | 本机路径 | 5090 路径 | 状态 |
|---|---|---|---|
| 数据副本 | `runs/recording-repartition-5890/data` | `/root/wzl/recording-repartition-5890/runs/recording-repartition-5890/data` | Train/Val 已准备；Test973 在冻结后追加，未改原 ledger |
| A | `runs/recording-repartition-5890/student-a/train` | — | 已完成；末轮 raw SHA `1b97643bac9564bc48fe5985063f45eedd4fac2ef68ba47e9b1f68dd855daeea` |
| camera-M 教师 | — | `/root/wzl/recording-repartition-5890/runs/recording-repartition-5890/camera-teacher/train` | 已完成；raw SHA `51cffed4fd85670567ed5dd2fbd9ad4c8aa15ce72488b24b6f28216b1d986462` |
| B | 仅镜像状态 | `/root/wzl/recording-repartition-5890/runs/recording-repartition-5890/student-b/train` | 已完成；末轮 raw SHA `daf474fb3920224279d37a12e2ff2ed990794960337f93c4f5e6ca318e213098` |

5090 部署根为 `/root/wzl/recording-repartition-5890`，由 Windows 计划任务 `RecordingRepartition5890` 串行执行 teacher preflight → teacher train → B preflight → B train。SSH 使用项目内只读配置 `tools/maintenance/ssh-5090.conf`，不改用户全局 SSH 配置。

## 权重与身份

- student 初始化：COCO YOLOX-S，SHA-256 `4592a793b95f18f62fd73fbb6cfe61dd445f71a8e072366e114e7134d4492760`。
- camera-M 初始化：`runs/recording-repartition-5890/assets/yolox_m_coco_backbone_neck.pth`，SHA-256 `eaab1cad97fa5f3b404db01e75e7cd7931b6d81a21b4c0fbee7be4eefea11488`。来源为本工作区历史部署包中的 YOLOX 作者 COCO 转换权重，不冒称 OpenMMLab M 发布权重。
- 冻结数据入口：`DataSet/paired_scene_coverage_compact/recording-repartition/`。本机 `verify_trainval` 与 Test 追加后的 `verify_test` 均通过。
- A preflight run SHA：`6b5a5e04f7a03ab4b761fa751cf34a85733dcd8adcc178505aaa124fee4ed38a`。
- camera-M 教师 preflight run SHA：`227b42a3d73463ca72c916dbca038dd5e029710b293b698ec1bc5eb300ce8161`，M 初始化、24,200 步、LR 端点、首尾 batch 8、raw/EMA 与设备检查通过。
- A 启动后，流程外修改了 Test 追加和看板路径；A 训练进程未受影响，但当前 `tools/baselines` 源码摘要与 A 启动时记录不同。B preflight 启动后不再改动 `tools/baselines/*.py`。

## A 组 Val1045

第 50 轮 actual raw，纯声呐推理，1,045 图 / 1,045 GT / 1,385 预测。pooled mAP / AP50 / AP75 / AR@100 为 59.05% / 90.10% / 63.59% / 67.22%。逐类 mAP 为炸弹 69.75%、迫击炮 40.08%、燃烧弹 67.34%；逐类 AP75 为 79.65% / 31.69% / 79.43%。独立复跑 `evaluation/val-a/metrics.json` 的 13 个 pooled 字段与 `student-a/train/status.json` 的 `val_pooled` 完全一致。该行不能与旧 Val445 的 33.57% 或旧 Test608 的 79.05% 横向拼接。

## B 组 Val1045 与 A/B 对照

B 于 2026-11-24 05:51:11 完成 50 轮、24,200 updates，末轮 actual raw SHA 为 `daf474fb3920224279d37a12e2ff2ed990794960337f93c4f5e6ca318e213098`。纯声呐推理，1,045 图 / 1,045 GT / 1,731 预测，pooled mAP / AP50 / AP75 / AR100 为 60.58% / 98.84% / 62.87% / 67.35%；逐类 mAP 为炸弹 70.71%、迫击炮 48.40%、燃烧弹 62.61%。独立复跑 `evaluation/val-b/metrics.json`。

| Val1045 pooled | A 无 KD | B 清晰相机 Top-1 KD | B−A |
|---|---:|---:|---:|
| mAP | 59.05% | 60.58% | +1.52 pp |
| AP50 | 90.10% | 98.84% | +8.75 pp |
| AP75 | 63.59% | 62.87% | −0.72 pp |
| 炸弹 AP | 69.75% | 70.71% | +0.96 pp |
| 迫击炮 AP | 40.08% | 48.40% | +8.32 pp |
| 燃烧弹 AP | 67.34% | 62.61% | −4.73 pp |

完整逐类、逐录音与差值为 `evaluation/val-ab-report.md`。该差值同时混入不同 GPU 和部署环境，不能解释为纯 KD 因果效应。

## Test973（冻结后读取，仅同场次开发对照）

A/B 均 completed、权重与 Val 读数冻结后，才由 `tools/maintenance/sync_recording_repartition_test_5090.py` 通过两方 completed 闸门追加 Test 数据。Test 973 对、973 图、973 GT；A 1,522 预测，B 1,903 预测。独立结果分别在 `evaluation/test-a` 与 `evaluation/test-b`，完整逐类、逐录音表在 `evaluation/test-ab-report.md`。

| Test973 pooled | A 无 KD | B 清晰相机 Top-1 KD | B−A |
|---|---:|---:|---:|
| mAP | 56.01% | 53.80% | −2.21 pp |
| AP50 | 84.62% | 83.94% | −0.68 pp |
| AP75 | 62.36% | 62.04% | −0.32 pp |
| 炸弹 AP | 71.26% | 69.63% | −1.63 pp |
| 迫击炮 AP | 47.07% | 42.88% | −4.19 pp |
| 燃烧弹 AP | 49.71% | 48.88% | −0.83 pp |

迫击炮 AP75 由 A 的 53.11% 降到 B 的 48.07%（−5.04 pp）；燃烧弹 AP75 由 54.74% 升到 58.78%（+4.04 pp）。逐录音差异很大：`2023-09-21_101840`（157 GT）B 的 mAP −6.48、AP75 −17.18 pp；`102500` 仅 +1.82；`2023-09-21_162055`（25 GT）B mAP −21.89、AP75 −49.55 pp。Test 的整条声呐录音与场次内时间块不跨集合，但完整 GoPro 母片仍跨 Train/Val，所以此表只作同场次开发对照，不称独立场次或盲测。Val 的 B +1.52 点未迁移到 Test，A/B 排名在冻结 Test 上反转；仍不能把差值归因于纯 KD。

## 纯相机 YOLOX-M 教师 Test973 补测

第 50 轮 actual raw 在 Test973 相机侧的 pooled mAP / AP50 / AP75 / AR100 为 **80.69% / 97.62% / 96.88% / 84.75%**。[总体、逐类、逐录音及复算产物](evaluation/test-teacher-report.md)。

## camera-M 教师完成与 B 预检

教师于 2026-11-24 04:29:10（UTC 2026-11-23 20:29:10）完成 50 轮、24,200 updates；第 50 轮 actual raw SHA 为 `51cffed4fd85670567ed5dd2fbd9ad4c8aa15ce72488b24b6f28216b1d986462`，live-verified checkpoint SHA 为 `4357e8c06b85017f6a1dae8ca1f2e86a276b4bf1702cc857b3bccbbd9eefcf91`。其 camera 模态 Val1045 pooled mAP / AP50 / AP75 / AR100 为 85.18% / 99.67% / 99.29% / 87.58%；这是相机教师读数，不能与声呐 A/B 混合解释。

B 于 04:30:41 自动启动，preflight run SHA `5babc109e7550e06b82716c029ead0a6cff49af0626a69875d789f68aa0fefa1`。检查项包括同 A sampler、同原始 detection loss、strict COCO 初始化、teacher 参数/BN 不变、纯声呐推理、KL/Top-1/padding、LR 首末 `.00125/.0000625`，`expected_val_count=1045`，峰值 4,083.1 MiB；`test_content_read=false`。

## 评价入口

- 通用评价：`tools/baselines/evaluate_recording_repartition.py`。A 在本机；B/教师必须在 5090。固定 score 0.01、NMS 0.65、maxDets 100，输出 pooled、逐类和逐录音。
- Val：A 用 `tools/maintenance/evaluate_local_a.py`，B/教师用 `tools/maintenance/evaluate_remote_5090.py`。
- Test：A/B 完成且权重冻结后，先建立经核验的 B status 镜像，再由 `tools/maintenance/sync_recording_repartition_test_5090.py` 执行两方 completed 闸门、`prepare_test` 和仅 Test 文件上传；本地 A Test 与远端 B Test 随后执行，教师不参与声呐 Test 对比。
- 汇总：`tools/analysis/recording_repartition_report.py` 从 predictions 与冻结 COCO 重算 pooled、逐类、逐录音和 A→B 差值，不运行模型。
- 看板：实验对比页接入 `overview.repartition_results` 的 Val 与 Test 表；A/B Test 独立复算结果同时存在后显示“新划分 · 冻结后 Test973”。

## 看板

本机 <http://127.0.0.1:8770/>，公网 <http://dashboard.example.invalid:8420/>。当前窗口新增 `recording_a`、`recording_b`、`recording_teacher`，旧 A/B/C 历史卡片保留。实验对比页的“新划分 · 同条件 A/B（Val1045）”与“新划分 · 冻结后 Test973”均明确标注 GPU 差异，不把 B−A 写成纯 KD 效应；教师行只作相机读数，不与声呐 A/B 混榜。

## 失败记录

- A 第一次启动的 preflight/train 因运行摘要不一致停在训练前，目录保留为 `student-a/preflight-attempt-1`、`student-a/train-attempt-1`；随后以同一配方重新预检并启动。
- 教师第一次自动预检因远端缺少冻结 `freeze.json` 失败；补齐非 Test release 文件后，第二次又因 `SceneStratifiedLearningRateHook` 未导入失败。两处均已修复并保留 preflight 失败日志。
- Test 上传第一次把图像平铺到数据根目录（tar arcname 只用文件名），远端缺 `camera/`/`sonar/` 路径；修正为相对 `DATA` 的 `as_posix()` 路径后重传。第二次重试曾因 `test-freeze.json` 已存在而跳过上传；改为远端 `verify_test` 实际通过才算已存在，清理平铺文件后重传成功。该故障未影响任何指标。

## 结论边界

本轮按用户指定在 5060 Ti 与 5090 D v2 上分别训练 A/B，因此 A→B 是“设备 + 部署 + KD”的联合差异，不是纯 KD 因果估计。Val1045 上 B 的 mAP 高 1.52 点、AP50 高 8.75 点，但 AP75 低 0.72 点；冻结 Test973 上 B 的 mAP 低 2.21 点，AP75 低 0.32 点，迫击炮 AP 低 4.19 点。B 的 Val 增益没有迁移到 Test。objectness-only 消融尚未启动，需由用户基于此结果决定。

最终 pooled/逐类/逐录音表见 `evaluation/val-ab-report.md` 与 `evaluation/test-ab-report.md`；`experiment/results.md` 保留 Val 冻结与 Test 完成两个条目，不回写旧 A/B/C 分数。
