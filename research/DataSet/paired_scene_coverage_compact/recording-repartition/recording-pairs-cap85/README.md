# UXO 双端配对 · 每条录音最多 85 对

后续按用户要求把配对数调到精确的 6:2:2。 [6:2:2 数据版](../recording-pairs-6-2-2/README.md)

把 5,868 对版中 51 条各有 110 对的录音各减 25 对，共减 **1,275 对**。新版仍有 **56 条录音、4,593 对**，其中 **52 条各 85 对**。上限取自短飞越录音 `124735` 已有的 85 对。对超过上限的录音，沿已入库的 ARIS 帧号等距取样，各录音仍覆盖原有的首尾取样位置。 [逐录音原始帧数与减量对照](recordings.csv) · [取样方案](../../../../experiment/plans/uxo-recording-cap85.md) · [来源数据包](../recording-pairs-110-topup/README.md)

| 集合 | 录音数 | 炸弹 | 迫击炮 | 燃烧弹 | 配对数 | 场景数 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 32 | 935 | 785 | 935 | 2,655 | 8 |
| Val | 11 | 425 | 170 | 340 | 935 | 4 |
| Test | 13 | 386 | 340 | 277 | 1,003 | 5 |

4 条短飞越使用各自已核验的成员。`105856` 为 51 对，`110049` 为 54 对，`125236` 为 22 对，`162055` 为 46 对。两条对应相机片段尚未确认的录音继续登记为暂缓。

| 集合 | 样本 ID | 相机 COCO | 声呐 COCO |
|---|---|---|---|
| Train | [2,655 对](train.txt) | [相机](camera_train_coco.json) | [声呐](sonar_train_coco.json) |
| Val | [935 对](val.txt) | [相机](camera_val_coco.json) | [声呐](sonar_val_coco.json) |
| Test | [1,003 对](test.txt) | [相机](camera_test_coco.json) | [声呐](sonar_test_coco.json) |

两端各有 4,593 张图，按同一 `sample` 和 `image_id` 关联。六份 COCO 均通过 pycocotools 加载，`file_name` 相对此目录。逐图核验文件字节、解码像素、图像尺寸、原框坐标和类别。三个集合的录音、样本以及同模态图像指纹互斥。`source_image_id` 指向来源版本的同一配对，原始标注血缘也可沿 `sample` 回查。GoPro 母片仍可跨集合，本版定位为同场次录音留出对照。 [逐对索引](pairs.jsonl) · [冻结指纹](freeze.json)

从工作流根目录运行 [构建脚本](../../../../tools/maintenance/cap_uxo_recording_pairs.py) 可复建。已有输出目录时脚本会停止。独立验收已建数据包时运行以下命令。

```powershell
python -B tools/maintenance/cap_uxo_recording_pairs.py --verify DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-cap85
```
