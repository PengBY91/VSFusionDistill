# UXO 双端配对 · 每条录音向 110 对补齐

后续按用户要求把 51 条各有 110 对的录音减至 85 对，共 4,593 对。 [每条最多 85 对版](../recording-pairs-cap85/README.md)

在上一版 4,787 对基础上补入 **1,081 对**，新版共 **5,868 对、56 条录音**。其中 **51 条录音各 110 对**，5 条短飞越按实际可用时刻保留。总量比原父版的 5,890 对少 22 对。Train / Val / Test 仍覆盖原父版的 8 / 4 / 5 种场景。 [补帧方案](../../../../experiment/plans/uxo-recording-110-pair-topup.md) · [全部 58 条录音的补帧对照](../../../../ARTIFACTS.md#workflow-local-artifacts)

| 集合 | 录音 | 炸弹（对） | 迫击炮（对） | 燃烧弹（对） | 配对数 | 本轮新增 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 32 | 1,210 | 985 | 1,185 | 3,380 | 353 |
| Val | 11 | 550 | 220 | 440 | 1,210 | 351 |
| Test | 13 | 486 | 440 | 352 | 1,278 | 377 |

## 还没有到 110 对的录音

| 录音 | 集合 | 场景 | 上一版 | 本轮新增 | 现在 |
|---|---|---|---:|---:|---:|
| `2023-09-21_105856` | Train | 迫击炮飞越 | 39 | 12 | 51 |
| `2023-09-21_110049` | Train | 迫击炮飞越 | 50 | 4 | 54 |
| `2023-09-21_124735` | Train | 燃烧弹飞越 | 83 | 2 | 85 |
| `2023-09-21_125236` | Test | 燃烧弹飞越 | 20 | 2 | 22 |
| `2023-09-21_162055` | Test | 炸弹贴底飞越 | 43 | 3 | 46 |

这五条的双端共视时段短。在原有 4 或 5 个 ARIS 帧的间隔下，审阅了能排开的补帧。`125236` 的可辨主体主要在起始标记后约 13–22 秒。`124735` 原有帧已较密，可补的位置集中在开头，少数回波无法辨认。`121739` 和 `123215` 的对应相机片段仍为推定，暂缓收录。 [短飞越的先前时间轴和审核](../span-reviewed-pairs/README.md)

## 配对和标注

共查看 1,090 个有源帧的候选，1,081 对通过，9 对回波或框的位置难以确认。用发布帧映射复算相机帧，与同一 ARIS 帧的声呐源图组对。新增相机框中 1,006 个沿用发布标注，173615 的 65 个及 180126 的 10 个以相邻已核验框为初值。180126 另重解码了分布在录音前中后的 5 个相机锚点，三通道平均绝对像素差均低于 2.5。新增声呐框也用既有相邻框给初值，两端叠框逐对目视检查，部分框作了调整。新框尚未经专家复核，精确硬件同步误差未知。 [本轮叠框图](../../../../ARTIFACTS.md#workflow-local-artifacts) · [逐对审核决定](../../../../ARTIFACTS.md#workflow-local-artifacts) · [第二轮补查时间窗](../../../../ARTIFACTS.md#workflow-local-artifacts)

## 数据和验收

| 集合 | 样本 ID | 相机 COCO | 声呐 COCO |
|---|---|---|---|
| Train | [3,380 对](train.txt) | [相机](camera_train_coco.json) | [声呐](sonar_train_coco.json) |
| Val | [1,210 对](val.txt) | [相机](camera_val_coco.json) | [声呐](sonar_val_coco.json) |
| Test | [1,278 对](test.txt) | [相机](camera_test_coco.json) | [声呐](sonar_test_coco.json) |

两端图像同一 `sample` 和 `image_id`，COCO 的路径相对此目录。全部 11,736 张图像通过路径、字节、解码像素和尺寸核对，框和类别通过双端校验。跨集合的录音、样本和同模态图像指纹互斥。部分录音仍共享 GoPro 母片，适合相同场次内的录音留出开发对照。 [逐对索引](pairs.jsonl) · [录音清单](recordings.json) · [冻结指纹](freeze.json)

在工作流根目录验收。

```powershell
python -B tools/maintenance/build_coverage_first_uxo_pairs.py --verify DataSet/paired_scene_coverage_compact/recording-repartition/recording-pairs-110-topup
```

复建用 [补帧脚本](../../../../tools/maintenance/topup_uxo_recording_pairs.py) 对新临时目录执行 `--prepare --round 1`。按第一轮候选 ID 从本轮审核决定筛出第一轮决定，以 `--extend` 传入补查时间窗，再以 `--round 2 --decisions` 生成第二轮。`--assemble 2 --decisions` 使用完整决定。构建脚本使用 `--cap 110`，`--retain-from` 指向 4,787 对版，`--output` 指向新目录。
