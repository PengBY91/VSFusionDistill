# 当前运行产物

| 目录 | 用途 |
|---|---|
| [sonar-teacher-cmold-2655](sonar-teacher-cmold-2655/README.md) | Train2655 / Val885 的 T/A/B/C、组合及机制对照，冻结 Test885 和 `110049` 录音留出 |
| [camera-teacher-train2655-val885](camera-teacher-train2655-val885/README.md) | 6:2:2 版相机教师，Train2655 / Val885，50 轮完成 |
| [cmold-topk-4787](cmold-topk-4787/README.md) | Train4787 / Val445，同卡纯声呐与 CMOLD 多候选蒸馏 |
| [recording-paper-scale](recording-paper-scale/README.md) | 论文规模 Train1800 的三种录音筛选，相机教师及声呐 A/B |
| [kd-camera-blur](kd-camera-blur/README.md) | C 组，相机单侧高斯模糊 KD，Train4787 / Val445 |
| [kd-clear](kd-clear/README.md) | B 组，清晰相机 YOLOX-M → 纯声呐 YOLOX-S，Train4787 / Val445 |
| [camera_scale_4787](../ARTIFACTS.md#workflow-local-artifacts) | 第 2 组，纯相机 S/M/L 规模对比，4,787 Train / Val445 |
| [sonar_s_baseline_4787](../ARTIFACTS.md#workflow-local-artifacts) | 第 1 组，纯声呐 YOLOX-S，4,787 Train / Val445，含论文参考表 |
| [cmhd50_camera_grenade_paired_4787](../ARTIFACTS.md#workflow-local-artifacts) | 相机 M，4,787 train，50 轮完成，当前评价采用 Val445 / Test608 |
| [cmhd50_camera_grenade_recordings_4661](../ARTIFACTS.md#workflow-local-artifacts) | 相机 M，4,661 train，50 轮及 Val535 / Test518 测评已完成 |
| [cmhd50_camera_grenade_sweep_fill](../ARTIFACTS.md#workflow-local-artifacts) | #74 燃烧弹扫拍补帧，4,490 train，Val535 / Test518 已完成 |
| [cmhd50_camera_flyby_expanded](../ARTIFACTS.md#workflow-local-artifacts) | 全量补帧版相机教师，3,282 train，50 轮已完成，含 583 Val / 1,609 Test 测评 |
| [cmhd50_camera_scene_stratified](../ARTIFACTS.md#workflow-local-artifacts) | 场景分层主集相机教师，1995 train / 249 val |
| [cmhd50_camera_m_teacher](../ARTIFACTS.md#workflow-local-artifacts) | 50 轮 camera-M 教师，535 张 val |
| [cmhd50_camera_light_affine](../ARTIFACTS.md#workflow-local-artifacts) | 50 轮 camera-M 轻量增广 B 组 |
| [compact_camera_m_teacher](../ARTIFACTS.md#workflow-local-artifacts) | 200 轮 camera-M 对照 |
| [compact_sonar_s_student](../ARTIFACTS.md#workflow-local-artifacts) | 200 轮 sonar-S，无蒸馏 |
| [cmhd50_camera_test518](../ARTIFACTS.md#workflow-local-artifacts) | 50 轮教师对当前 518 张的既有评价 |
| [compact_test518](../ARTIFACTS.md#workflow-local-artifacts) | 200 轮基线对同一 518 张的既有评价 |

[旧运行与审核产物](../ARTIFACTS.md#workflow-local-artifacts) 保留原名称、结果、失败/停止状态、配置、权重身份与日志。各数字的协议边界见 [结果登记](../experiment/results.md)；旧结果不能改名套用新数据划分。整理未执行训练、推理或新测评。
