# 项目维护

路径查询组合两轮迁移；发布准备不会自动执行。一次性整理脚本保存在experiment/archive中。

[返回工具入口](../README.md)

- [add_historical_baseline_release.py](../../ARTIFACTS.md#workflow-local-artifacts)
- [build_paired_gopro_split.py](build_paired_gopro_split.py) · 重建 5254 对 GoPro 母片分组划分
- [build_paired_4787_viewer.py](../../ARTIFACTS.md#workflow-local-artifacts) · 核对当前 4,787 / 445 / 608 双端清单及图像，生成本地浏览索引
- [review_sparse_uxo_pairs.py](review_sparse_uxo_pairs.py) · 按发布映射抽取稀疏录音候选，生成目视审核图
- [survey_sparse_uxo_spans.py](survey_sparse_uxo_spans.py) · 展开配对时间轴并在复核窗口内补帧
- [topup_uxo_recording_pairs.py](topup_uxo_recording_pairs.py) · 从发布源补齐每条录音的可用帧，生成双端审核图和增补清单
- [cap_uxo_recording_pairs.py](cap_uxo_recording_pairs.py) · 按录音等距减量至每条最多 85 对，另可构建配对数 6:2:2 版
- [deploy_camera_teacher_6_2_2.py](deploy_camera_teacher_6_2_2.py) · 在 5090 部署 6:2:2 版相机教师
- [collect_camera_teacher_6_2_2.py](collect_camera_teacher_6_2_2.py) · 检查运行、核验并回收末轮教师和 Val885 结果
- [evaluate_camera_teacher_test885.py](evaluate_camera_teacher_test885.py) · 用冻结末轮权重评估 6:2:2 版的相机 Test885
- [deploy_sonar_students_2655.py](deploy_sonar_students_2655.py) · 部署同卡声呐 A/B、检查预检与进度、评分并回收冻结 Test885
- [deploy_sonar_2655_combinations.py](deploy_sonar_2655_combinations.py) · 部署完整组合、核对队列进度和回收 Val885 对比
- [evaluate_sonar_2655_combinations_test885.py](evaluate_sonar_2655_combinations_test885.py) · 固定组合末轮权重，评价原声呐 Test885 并回收核验
- [deploy_sonar_2655_kd_mechanisms.py](deploy_sonar_2655_kd_mechanisms.py) · 部署与收集 objectness、分类及融合教师机制对照
- [deploy_sonar_recording_holdout.py](deploy_sonar_recording_holdout.py) · 冻结 `110049` 开发留出、查询队列与收集结果
- [build_coverage_first_uxo_pairs.py](build_coverage_first_uxo_pairs.py) · 用审核过的补帧和密集录音等距样本构建、验收 3,893 对版
- [prepare_github_research_release.py](../../ARTIFACTS.md#workflow-local-artifacts)
- [resolve_workspace_path.py](../../ARTIFACTS.md#workflow-local-artifacts)
- [verify_workflow.py](../../ARTIFACTS.md#workflow-local-artifacts)

- [verify_research_navigation.py](../../ARTIFACTS.md#workflow-local-artifacts) 检查文献与复现入口的本地链接和目录覆盖。从工作区根目录运行。
- [deploy_camera_sampling_comparisons_5090.py](deploy_camera_sampling_comparisons_5090.py) 和 [collect_camera_sampling_5090.py](collect_camera_sampling_5090.py) 部署、检查及回收 5090 固定预算相机采样实验。
- [build_equal_recording_pairs.py](build_equal_recording_pairs.py) 从冻结的 UXO 双端清单构建、验收录音等量配对版。
