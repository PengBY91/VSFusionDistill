# Baseline 对应的数据集与划分

## 近期冻结版本

| 版本 | Train / Val / Test | 清单与证据 |
|---|---:|---|
| 6:2:2，共 4,425 对 | 2,655 / 885 / 885 | 56 条录音，双端 COCO、配对成员、录音表及冻结指纹。部分录音共享 GoPro 母片。 [清单](DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2/README.md) |
| 110049 录音留出 | 2,601 / 885 / 另设 54 对开发留出 | 双端训练移除同一整条录音，Val885 继续监测。留出属于同登记来源组。 [冻结记录](runs/sonar-teacher-cmold-2655/recording-holdout-110049/freeze.json) |
| 每录音 68 对，共 2,652 对 | 1,768 / 476 / 408 | 按可验证配对筛选，保留双端 COCO、成员和来源信息。该版本尚无训练或评分。 [清单](DataSet/paired_scene_coverage_compact/recording-repartition/equal-pairs-68/README.md) |

本页把每组模型成绩对应到当时使用的数据版本。仓库发布成员身份、标签/框元数据、划分协议、文件hash及部分配置；全量图像、视频和模型权重仍保存在本地。本次没有建立这些大文件的下载地址，不能把本仓库称为开箱即用的完整数据集。

| 版本 | baseline模型 | train / val / test | 划分性质与入口 |
|---|---|---|---|
| 5,840 对当前版 | 纯相机 YOLOX-S/M/L、纯声呐 YOLOX-S | 4,787 / 445 / 608 | Train 沿用 4,787 对；Val/Test 整条交换两条炸弹录音，见[冻结摘要与哈希](runs/baseline-progress-2026-11-20.json) |
| 原代码4152帧train+val池 | t_camera_s、t_camera_s_stretch | 3322 / 830 / 本表不迁入原test | train/val共享37录音；[原frame_split](legacy_code_data/frame_split.json)、[原始审计](复现/camera-baseline/results-and-failure-evidence.md) |
| 3000对 | camera YOLOX-S/M 640×384；workstation S两模态 | 1800 / 600 / 600 | 每类6/2/2录音，122608/122855保守同组；[协议](DataSet/paired_recording_split/protocol.json)、[录音表](DataSet/paired_recording_split/recordings.csv)、[完整manifest](DataSet/paired_recording_split/manifest.json.gz) |
| 4081对 | scene camera-M / sonar-S after_pilot | 2472 / 894 / 715 | 37录音、31保守来源组；[协议](DataSet/scene_stratified_mortar_recovered_candidate/protocol.json)、[录音表](DataSet/scene_stratified_mortar_recovered_candidate/recordings.csv)、[完整manifest](DataSet/scene_stratified_mortar_recovered_candidate/manifest.json.gz) |
| 5,229 对历史版 | weak_coverage_camera_m_teacher 阶段快照 | 4138 / 573 / 518 | 42录音、35保守来源组；[协议](DataSet/paired_weak_scene_coverage_pan_split/protocol.json)、[录音表](DataSet/paired_weak_scene_coverage_pan_split/recordings.csv)、[完整manifest](DataSet/paired_weak_scene_coverage_pan_split/manifest.json.gz) |

当前 Val445 的炸弹、迫击炮、燃烧弹分别为 30 / 132 / 283 对，Test608 为 120 / 146 / 342 对。炸弹录音 175506 由 Val 移至 Test，174711 由 Test 移至 Val，Train 和其他类别的集合角色沿用 4,787 版。11 月 23 日，按 UXO 发布的相机对应表回溯 GoPro 母片。冻结划分在录音 ID 层面互斥，但 Val445 的 4 条录音和 Test608 的 4 条录音均与 Train 共母片。Test608 涉及三份共同母片，分别为炸弹 GX020010（120 对）、迫击炮 GX010012（146 对）、燃烧弹 GX010014（342 对）。Test608 覆盖常规左右扫拍且有开发使用史。共母片对指标的影响尚未量化，现有结果用于同协议下的基线对照。

另有按 GoPro 母片隔离的草案，Train / Val / Test 分别为 3,764 / 1,165 / 794 对，对应 29 / 9 / 7 条录音。互斥检查已通过，Val 缺燃烧弹。草案尚未训练或评价，现有基线继续使用原冻结划分。

## 训练与评测使用的标签元数据

- 3000对本地camera S/M：[train COCO压缩副本](DataSet/camera_recording_baseline/train-coco.json.gz)、[val COCO](DataSet/camera_recording_baseline/val-coco.json)、[历史test COCO](DataSet/camera_recording_baseline/test-coco.json)、[准备与身份核验](DataSet/camera_recording_baseline/verification.json)。相机输入640×384，与fixed640工作站分开。
- 3000对工作站相机/声呐：对应[数据目录](DataSet/workstation_baselines/)包含两模态train/val COCO与dataset压缩副本、成员表和文件hash；不含图像。其最终模型结果在本次依据的记录中仍缺失。
- 4081对正式baseline：对应[执行数据目录](DataSet/scene_expanded_baseline_trainval/)包含两模态train/val COCO、dataset、成员表和hash；[train camera COCO](DataSet/scene_expanded_baseline_trainval/camera-train-coco.json.gz)、[val camera COCO](DataSet/scene_expanded_baseline_trainval/camera-val-coco.json)、[val sonar COCO](DataSet/scene_expanded_baseline_trainval/sonar-val-coco.json)。[历史715 test元数据](DataSet/scene_baseline_test715/)另列。
- 历史 5,229 对教师：[相机train/val执行副本元数据](DataSet/camera_weak_coverage_trainval/)、[run冻结](runs/weak_coverage_camera_m_teacher/dataset-freeze.json)。该角色分配用于对应阶段的记录。

3000和4081对版本各自保留train/val/test身份列表。`.json.gz`解压后与发布清单中的源SHA256一致；原始JSON内的本机路径保留用于血缘追溯，换机器时需要准备图像并调整路径。标签由各自数据准备脚本生成，类别编号/名称和几何以相应COCO、dataset与配置为准，不跨版本直接替换。

## 图像、标注来源与历史边界

原始UXO来源：[官方仓库](https://github.com/dfki-ric/uxo-dataset2024) / [Zenodo v1.1](https://zenodo.org/records/13778485)。我方存在时间对应恢复、筛选、声呐可见回波框和助手补标，仅下载原数据不等于得到相同训练集。完整本地位置保存在各版本manifest、准备脚本与[数据演进记录](dataset.md)。

最新新增393对含助手相机标注，不能统称官方原标签或专家GT。原研究的历史声呐blob/projected标签与workflow的可见回波标签要分别标注。旧val/test已用于评价或开发诊断，重划分不能恢复盲测资格；[历史模型结果](BASELINES.md)按原版本列出，禁止用当前划分解释旧分数。

原研究保留test的图像与混合标注没有在此次发布整理中读取或上传。这里的历史600/715 test元数据来自workflow里此前已授权生成的独立产物，没有新推理或评价。
