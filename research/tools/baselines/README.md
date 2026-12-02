# 当前基线代码

保留当前camera-M、sonar-S、CMHD50所需入口、评价器及运行依赖。旧weak/scene模块被当前实现调用。场景分层相机教师使用 [run_scene_stratified_camera_m.py](run_scene_stratified_camera_m.py) 构建仅 train/val 的运行包、顺序预检与训练。

全量补帧版用同一入口的 `prepare --expanded`，读取 `flyby-window-expanded` 的 camera Train 与 `scene-stratified-main/full` 的 camera Val，按冻结样本数计算训练步数。

论文规模使用 [相机三组对照](run_recording_paper_scale_teacher.py) 和 [声呐 A/B](run_recording_repartition_early_ab.py)。相机阶段经 [5090 调度入口](../maintenance/recording_paper_scale_5090.py) 启动，选定教师后由 [声呐调度入口](deploy_recording_paper_scale_sonar.py) 锁定同一训练清单和教师原始权重。[实验协议](../../experiment/plans/recording-paper-scale.md)

迁移改变了代码路径和文件hash；旧run的implementation_sha256保持历史身份，不能更新旧hash绕过检查。若需恢复旧执行环境，先使用历史代码包对应版本；未来新run须重新预检并冻结当前实现。整理后的代码未执行训练或远端部署验收。

[返回工具入口](../README.md)

- [run_sonar_teacher_cmold_2655.py](run_sonar_teacher_cmold_2655.py) · 6:2:2 版声呐 YOLOX 训练，B 使用 [同模态响应 KD](sonar_response_kd_runtime.py)
- [evaluate_sonar_test885.py](evaluate_sonar_test885.py) · 核验末轮 actual raw、复跑 Val885 并评分原冻结声呐 Test885
- [run_sonar_2655_combinations_queue.py](run_sonar_2655_combinations_queue.py) · 镜像、多视图和融合教师的分批训练与同 seed 对照
- [camera_baseline_runtime.py](camera_baseline_runtime.py)
- [cmhd50_runtime.py](cmhd50_runtime.py)
- [evaluate_cmhd50_camera_test518.py](evaluate_cmhd50_camera_test518.py)
- [evaluate_compact_test518.py](evaluate_compact_test518.py)
- [prepare_scene_baselines.py](prepare_scene_baselines.py)
- [run_cmhd50_camera_m_teacher.py](run_cmhd50_camera_m_teacher.py)
- [run_cmhd50_camera_m_teacher_lrfix.py](run_cmhd50_camera_m_teacher_lrfix.py)
- [run_compact_camera_m_teacher.py](run_compact_camera_m_teacher.py)
- [run_compact_sonar_s_student.py](run_compact_sonar_s_student.py)
- [run_sonar_s_baseline_4787.py](run_sonar_s_baseline_4787.py) · 4,787 Train / Val445 的纯声呐 YOLOX-S
- [run_recording_repartition_early_ab.py](run_recording_repartition_early_ab.py) · Train3872 / Val1045 同卡 A/B 的前缀训练及检查点续训
- [run_recording_paper_scale_teacher.py](run_recording_paper_scale_teacher.py) · 三种 Train1800 相机 M 清单同卡比较，Val1045 和固定 Val600；[5090 调度入口](../maintenance/recording_paper_scale_5090.py)
- [per_recording_size_calibration.py](per_recording_size_calibration.py) · 冻结相机预测的逐录音标定，含 2×2 宽高校正及对角对照。[复算入口](../../runs/recording-paper-scale/camera-coverage-controlled/box-calibration/README.md)
- [prepare_camera_frame_spacing.py](prepare_camera_frame_spacing.py) 与 [prepare_camera_recording_coverage.py](prepare_camera_recording_coverage.py) 冻结固定预算的取帧间距及录音覆盖对照。
- [deploy_recording_paper_scale_sonar.py](deploy_recording_paper_scale_sonar.py) · Train1800 声呐 A/B 调度，`uniform --uniform-a` 运行或回收同卡 20 轮纯声呐均匀清单对照。
- [run_rank_kd_4787.py](run_rank_kd_4787.py) · B/C 组训练、预检和末轮 actual raw 导出
- [run_cmold_topk_4787.sh](run_cmold_topk_4787.sh) · Train4787 / Val445 同卡纯声呐与 CMOLD 变长 K 预检、训练和结果汇总
- [evaluate_rank_kd_test608.py](evaluate_rank_kd_test608.py) · B/C 组复跑 Val445 并按 A 的冻结协议补测 Test608
- [deploy_rank_kd_blur_4787.py](deploy_rank_kd_blur_4787.py) · 在 5090 上部署并依次运行 C 组强度诊断、GPU 预检和训练
- [run_camera_scale_4787.py](run_camera_scale_4787.py) · 按当前 M 基线准备相机 S/L 对照并启动预检和训练
- [run_scene_baseline.py](run_scene_baseline.py)
- [run_weak_coverage_camera_teacher.py](run_weak_coverage_camera_teacher.py)
- [run_weak_coverage_sonar_student.py](run_weak_coverage_sonar_student.py)
- [scene_baseline_runtime.py](scene_baseline_runtime.py)
- [weak_coverage_sonar_runtime.py](weak_coverage_sonar_runtime.py)
- [weak_coverage_teacher_runtime.py](weak_coverage_teacher_runtime.py)
