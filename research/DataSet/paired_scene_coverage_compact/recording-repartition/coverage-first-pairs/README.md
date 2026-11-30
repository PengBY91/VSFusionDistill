# UXO 双端配对 · 补稀疏录音、减密集录音

本页记录首轮 12 个候选的构建。后续按完整重叠时间轴复核，补入 188 对，密集录音上限调至 110。 [逐时段复核版](../span-reviewed-pairs/README.md)

从 5,890 对父版构建，最终收录 **56 条录音、3,893 对**。总配对数减少 1,997 对（33.9%），恢复父版 Train / Val / Test 的 **8 / 4 / 5** 类场景。上次等量版为 39 条、2,652 对，场景为 7 / 4 / 4。

| 集合 | 录音数 | 炸弹（对） | 迫击炮（对） | 燃烧弹（对） | 总配对 | 新增配对 | 场景数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Train | 32 | 916 | 640 | 909 | 2,465 | 58 | 8 |
| Val | 11 | 248 | 180 | 307 | 735 | 24 | 4 |
| Test | 13 | 280 | 209 | 204 | 693 | 72 | 5 |
| 总计 | 56 | 1,444 | 1,029 | 1,420 | 3,893 | 154 | |

在原录音角色内，15 条稀疏录音各抽 12 个未入库候选。180 对中保留 154 对，剔除 13 对回波过弱、7 对无可辨认主体和 6 对目标大部分出画。新增相机框沿用发布框 143 个，`173615` 的 11 个越界发布框由助手目视重画。154 个新增声呐框均由助手目视圈定主体，尚未做专家复核。 [逐对候选、源帧号与文件指纹](../../../../ARTIFACTS.md#workflow-local-artifacts) · [审核决定](../../../../ARTIFACTS.md#workflow-local-artifacts) · [逐录音叠框图](../../../../ARTIFACTS.md#workflow-local-artifacts)

36 条密集录音各留 90 对，沿可用 ARIS 帧范围等距取样，减少 2,034 个已入库配对。`121739` 与 `123215` 的 117 个旧配对所用 GoPro 片段为推定，发布映射为空，本版暂缓收录这两条录音。Train 恢复迫击炮 flyby（72 对），Test 恢复炸弹贴底 flyby（35 对）。 [121739 推定证据](../../../../ARTIFACTS.md#workflow-local-artifacts) · [123215 推定证据](../../../../ARTIFACTS.md#workflow-local-artifacts) · [取样规则](../../../../experiment/plans/uxo-coverage-first-pairs.md)

## 逐录音补帧

其余录音的原始 ARIS 帧数、旧配对、保留、删减和最终数量见[全部 58 条录音的计数表](recordings.csv)和[机器可读记录](recordings.json)。

| 录音 | 集合 | 原始 ARIS 帧 | 旧配对 | 新增 | 最终配对 |
|---|---|---:|---:|---:|---:|
| `2023-09-20_175703` | Train | 917 | 4 | 12 | 16 |
| `2023-09-21_102909` | Train | 931 | 4 | 12 | 16 |
| `2023-09-21_103407` | Train | 946 | 4 | 8 | 12 |
| `2023-09-21_105856` | Train | 842 | 20 | 9 | 29 |
| `2023-09-21_110049` | Train | 773 | 38 | 5 | 43 |
| `2023-09-21_122337` | Train | 918 | 4 | 12 | 16 |
| `2023-09-20_172513` | Val | 992 | 4 | 12 | 16 |
| `2023-09-20_172851` | Val | 1,119 | 4 | 12 | 16 |
| `2023-09-20_173615` | Test | 984 | 12 | 11 | 23 |
| `2023-09-20_174711` | Test | 927 | 30 | 12 | 42 |
| `2023-09-21_102106` | Test | 1,110 | 4 | 12 | 16 |
| `2023-09-21_102700` | Test | 1,014 | 4 | 9 | 13 |
| `2023-09-21_125236` | Test | 764 | 2 | 6 | 8 |
| `2023-09-21_125545` | Test | 986 | 4 | 12 | 16 |
| `2023-09-21_162055` | Test | 758 | 25 | 10 | 35 |

## 数据与核验

| 集合 | 成员 | 相机 COCO | 声呐 COCO |
|---|---|---|---|
| Train | [2,465 对](train.txt) | [相机](camera_train_coco.json) | [声呐](sonar_train_coco.json) |
| Val | [735 对](val.txt) | [相机](camera_val_coco.json) | [声呐](sonar_val_coco.json) |
| Test | [693 对](test.txt) | [相机](camera_test_coco.json) | [声呐](sonar_test_coco.json) |

两个模态共用样本 ID、`image_id`、录音、类别和集合。六份 COCO 均通过 pycocotools 加载，`file_name` 相对此目录，包含 7,786 张图像，图像约 272 MiB。核对了图像文件与解码像素指纹、尺寸和框边界，以及跨集合的录音、样本和同模态图像指纹互斥。新增 154 对均复算发布相机帧号，声呐像素与原始 ARIS 导出一致。每条补帧录音另用一帧单独重解码相机，结果均与包内相机图像像素一致。本版配对核验依据是发布的帧映射和双端共视检查，精确硬件同步误差未知。部分录音来自相同 GoPro 母片，适用于同场次录音留出开发对照。 [独立相机重解码抽查](../../../../ARTIFACTS.md#workflow-local-artifacts) · [逐对索引](pairs.jsonl) · [冻结哈希与场景分布](freeze.json)

在工作流根目录验收现有包。

```powershell
python -B tools/maintenance/build_coverage_first_uxo_pairs.py --verify DataSet/paired_scene_coverage_compact/recording-repartition/coverage-first-pairs
```

复建先用 [抽帧脚本](../../../../tools/maintenance/review_sparse_uxo_pairs.py) 对一个新的临时目录运行 `--decisions` 并传入归档的 `review/review-decisions.json`，再用 [构建脚本](../../../../tools/maintenance/build_coverage_first_uxo_pairs.py) 的 `--staging` 指向该目录。构建脚本在已有输出目录时停止。
