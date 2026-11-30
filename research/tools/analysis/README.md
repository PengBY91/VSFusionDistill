# 当前诊断工具

包括声呐 val 错误分析、燃烧弹标注上下文、既有框比较和相机标定复核。

[返回工具入口](../README.md)

- [diagnose_sonar_2655_views.py](diagnose_sonar_2655_views.py) · 固定权重诊断相机多视图、声呐镜像和对象级后融合
- [evaluate_sonar_2655_pair_fusion.py](evaluate_sonar_2655_pair_fusion.py) · 用原 A/B/C 存档预测复算配对、置换与缺相机回退
- [analyze_compact_sonar_val_errors.py](analyze_compact_sonar_val_errors.py)
- [audit_grenade_label_context.py](audit_grenade_label_context.py)
- [compare_compact_grenade_val_test.py](compare_compact_grenade_val_test.py)
- [review_compact_camera_grenade_boxes.py](review_compact_camera_grenade_boxes.py)
- [audit_camera_box_position.py](audit_camera_box_position.py) 使用冻结相机预测复核宽高校正和置信排序。 [输入与复跑命令](../../runs/recording-paper-scale/camera-coverage-controlled/box-calibration/README.md#位置与排序复核)
- [audit_camera_calibration_transfer.py](audit_camera_calibration_transfer.py) 使用 Val1045 存档预测评估整录音留一的宽高校正。 [测评协议](../../experiment/plans/camera-cross-recording-box-transfer.md)
