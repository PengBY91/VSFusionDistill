# UXO 双端配对 · 6:2:2

从 4,593 对版按配对数调整到精确的 **60% / 20% / 20%**。共 **4,425 对、56 条录音**，录音沿用来源版的集合归属。使用 2,655 个 Train 原配对，Val 和 Test 分别等距减 50 和 118 对。 [来源版](../recording-pairs-cap85/README.md) · [取样方案](../../../../experiment/plans/uxo-paired-split-6-2-2.md) · [逐录音对照](recordings.csv)

| 集合 | 比例 | 录音数 | 炸弹 | 迫击炮 | 燃烧弹 | 配对数 | 场景数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Train | 60% | 32 | 935 | 785 | 935 | 2,655 | 8 |
| Val | 20% | 11 | 402 | 161 | 322 | 885 | 4 |
| Test | 20% | 13 | 343 | 297 | 245 | 885 | 5 |

Train 的常规配额为 85 对，两条短飞越取 51、54 对。Val 每条 80 或 81 对。Test 一般每条 74 或 75 对，两条短飞越 `125236` 和 `162055` 各取 22、46 对。各录音取样覆盖来源版首尾位置。这里的 6:2:2 按配对数计算。

| 集合 | 配对 ID | 相机 COCO | 声呐 COCO |
|---|---|---|---|
| Train | [2,655 对](train.txt) | [相机](camera_train_coco.json) | [声呐](sonar_train_coco.json) |
| Val | [885 对](val.txt) | [相机](camera_val_coco.json) | [声呐](sonar_val_coco.json) |
| Test | [885 对](test.txt) | [相机](camera_test_coco.json) | [声呐](sonar_test_coco.json) |

8,850 张图像的文件字节、解码像素、边界框和类别已逐项核验，六份 COCO 均通过 pycocotools 加载。两端的 `sample`、`image_id`、录音和集合一致，`file_name` 相对此目录。三集合的录音、样本和同模态图像指纹互斥。部分录音共享 GoPro 母片，结果适用于同场次录音留出对照。 [逐对索引](pairs.jsonl) · [冻结指纹](freeze.json)

从工作流根目录运行以下命令可复建或验收。 [构建脚本](../../../../tools/maintenance/cap_uxo_recording_pairs.py)

```powershell
python -B tools/maintenance/cap_uxo_recording_pairs.py --split-6-2-2
python -B tools/maintenance/cap_uxo_recording_pairs.py --verify DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-6-2-2
```
