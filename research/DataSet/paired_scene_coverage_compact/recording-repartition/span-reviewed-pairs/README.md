# UXO 双端配对 · 稀疏录音逐时段复核

新版共 **56 条录音、4,787 对**，较父版 5,890 对减少 1,103 对（18.7%）。保留上一版 3,893 对的图像和框，补回密集录音原有的 706 对，再增加 188 对经过复核的相机–声呐样本。父版的 Train / Val / Test 场景覆盖为 8 / 4 / 5，本版各集合均覆盖相同场景。 [构建规则](../../../../experiment/plans/uxo-sparse-pair-span-review.md)

| 集合 | 录音数 | 炸弹 | 迫击炮 | 燃烧弹 | 配对数 | 本轮新增配对 |
|---|---:|---:|---:|---:|---:|---:|
| Train | 32 | 1,130 | 800 | 1,097 | 3,027 | 76 |
| Val | 11 | 292 | 220 | 347 | 859 | 24 |
| Test | 13 | 360 | 273 | 268 | 901 | 88 |

## 时间轴复核和抽帧

对 15 条稀疏录音按发布映射展开相机和声呐有时间重叠的完整区间。每条看 36 个等距时间点，共 540 个时间点，再在双端可见的区间补采。190 个补采候选逐对看叠框，188 对通过，2 对声呐回波太弱。对 `175703`，36 个抽查点跨约 52 秒，两端目标可辨。`173615` 中段相机目标部分出画，补采避开截断较重的时段。`125236` 的声呐主体在录音起始标记后约 13–22 秒清楚出现，随后相机目标逐渐出画，补采集中在中间有共视的时间段。 [175703 时间轴](../../../../ARTIFACTS.md#workflow-local-artifacts) · [173615 时间轴](../../../../ARTIFACTS.md#workflow-local-artifacts) · [125236 时间轴](../../../../ARTIFACTS.md#workflow-local-artifacts) · [全部取样窗口和间隔](../../../../ARTIFACTS.md#workflow-local-artifacts)

| 录音 | 原父版配对 | 上一版配对 | 本轮新增 | 新版配对 |
|---|---:|---:|---:|---:|
| `172513` | 4 | 16 | 12 | 28 |
| `172851` | 4 | 16 | 12 | 28 |
| `173615` | 12 | 23 | 22 | 45 |
| `174711` | 30 | 42 | 10 | 52 |
| `175703` | 4 | 16 | 24 | 40 |
| `102106` | 4 | 16 | 12 | 28 |
| `102700` | 4 | 13 | 12 | 25 |
| `102909` | 4 | 16 | 12 | 28 |
| `103407` | 4 | 12 | 11 | 23 |
| `105856` | 20 | 29 | 10 | 39 |
| `110049` | 38 | 43 | 7 | 50 |
| `122337` | 4 | 16 | 12 | 28 |
| `125236` | 2 | 8 | 12 | 20 |
| `125545` | 4 | 16 | 12 | 28 |
| `162055` | 25 | 35 | 8 | 43 |

密集录音上限由 90 调至 110，先保留上一版已用的帧，再用原配对填补最大的时间间隔。密集录音共少取 1,328 个父版配对。两条无可确认发布映射的录音 `121739` 和 `123215` 暂缓收录，涉及父版 117 对。逐录音表包含原始 ARIS 帧数、三个版本的配对数、恢复与新增的数量。 [全部 58 条录音的三版对比](recording-comparison.csv)

## 数据和验收

| 集合 | 配对成员 | 相机 COCO | 声呐 COCO |
|---|---|---|---|
| Train | [3,027 对](train.txt) | [相机](camera_train_coco.json) | [声呐](sonar_train_coco.json) |
| Val | [859 对](val.txt) | [相机](camera_val_coco.json) | [声呐](sonar_val_coco.json) |
| Test | [901 对](test.txt) | [相机](camera_test_coco.json) | [声呐](sonar_test_coco.json) |

六份 COCO 均通过 pycocotools 加载，`file_name` 相对此目录。两端共用配对 ID。9,574 张图像通过文件和解码像素指纹以及尺寸、框边界核验，跨集合的录音、样本和同模态图像指纹互斥。上一版全部 3,893 对的图像字节、框坐标和类别逐项核对一致。新增 188 对使用发布帧映射，166 个相机框沿用发布标签。`173615` 的 22 个相机框和全部新增声呐框以既有目视框为初值，经逐对目视检查。新增框尚未经专家复核，精确硬件同步误差未知。 [逐对索引](pairs.jsonl) · [第二轮审核记录](../../../../ARTIFACTS.md#workflow-local-artifacts) · [叠框图](../../../../ARTIFACTS.md#workflow-local-artifacts) · [冻结指纹](freeze.json)

在工作流根目录验收包。

```powershell
python -B tools/maintenance/build_coverage_first_uxo_pairs.py --verify DataSet/paired_scene_coverage_compact/recording-repartition/span-reviewed-pairs
```

复建时先用 [时间轴脚本](../../../../tools/maintenance/survey_sparse_uxo_spans.py) 对一个新临时目录生成时间轴，传入 `--selection` 及 `review/span-selection.json` 抽帧，传入 `--assemble` 及 `review/span-topup-decisions.json` 合并两轮审核。构建脚本使用 `--staging`、`--cap 110`、`--retain-from` 指向上一版和 `--output` 指向新目录。
