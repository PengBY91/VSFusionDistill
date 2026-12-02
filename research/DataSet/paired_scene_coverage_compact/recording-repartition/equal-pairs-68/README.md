# UXO 等量双端配对 · 每条录音 68 对

从 2026-11-24 的 5,890 对冻结划分独立生成。每条入选录音沿用其原有 Train、Val、Test 角色。只使用已有双端配对原图和原框，沿录音的 ARIS 帧号均匀取最接近的可用帧。每条入选录音恰好 68 对。

在三类于各集合至少留两条录音的条件下，68 对配额保留的有效配对总量最大。最终保留 39 条，排除 19 条。17 条可核验配对数不足，`2023-09-21_121739`、`2023-09-21_123215` 两条的配对来源为推定，整条排除。 [事前规则](../../../../experiment/plans/uxo-equal-recording-pairs.md) · [逐录音取样数和排除原因](recordings.json)

| 集合 | 录音 | 炸弹 | 迫击炮 | 燃烧弹 | 双端配对 |
|---|---:|---:|---:|---:|---:|
| Train | 26 | 680 | 408 | 680 | 1,768 |
| Val | 7 | 136 | 136 | 204 | 476 |
| Test | 6 | 136 | 136 | 136 | 408 |
| 总计 | 39 | 952 | 680 | 1,020 | 2,652 |

两端 COCO 的 `file_name` 都相对本目录。相同集合内相机和声呐使用同一 `sample`、`image_id` 和类别，分别保留各自的原标注。图像为独立复制的原文件，整体约 167 MiB。 [逐对索引](pairs.jsonl) · [冻结清单与哈希](freeze.json)

| 划分 | 样本 ID | 相机 COCO | 声呐 COCO |
|---|---|---|---|
| Train | [Train1768](train.txt) | [相机](camera_train_coco.json) | [声呐](sonar_train_coco.json) |
| Val | [Val476](val.txt) | [相机](camera_val_coco.json) | [声呐](sonar_val_coco.json) |
| Test | [Test408](test.txt) | [相机](camera_test_coco.json) | [声呐](sonar_test_coco.json) |

共 5,304 张图像通过字节、解码像素指纹与尺寸核对，六份 COCO 通过 pycocotools 加载。三个集合的录音、样本及两端图像指纹均互斥。配对依据沿用父数据的来源记录，完整 GoPro 母片仍可跨集合。按 68 对门槛筛选后，Train 缺原来的迫击炮 flyby，Test 缺原来的炸弹贴底 flyby。正式评分应按这个版本实际覆盖的场景描述。

从工作流根目录运行 [构建脚本](../../../../tools/maintenance/build_equal_recording_pairs.py)。脚本默认生成数据包并在发布目录前完整验收，遇到已有输出会停止。仅验收现有包时运行以下命令。

```powershell
python -B tools/maintenance/build_equal_recording_pairs.py --verify DataSet/paired_scene_coverage_compact/recording-repartition/equal-pairs-68
```
