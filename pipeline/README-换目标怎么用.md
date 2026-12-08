# 换目标怎么用（一页速查）

换新目标、换新水池或切换纯光学／声光融合模式，**只需改 [run.yaml](file:///root/pby/code/VSFusionDistill/pipeline/run.yaml)**，不用改 `tools/` 下的训练与评测脚本。

---

## 一、数据目录结构（`data.format: paired_coco`）

将新采数据放到 `data.root` 指向的目录下，保持以下最小目录结构：

```text
<data.root>/
├── frame_meta.csv          # 每帧所属段名(recording)、切分(split)、两端图像 ID
├── camera.json             # 光学 COCO 标注（categories 顺序须与 run.yaml 的 classes 一致）
├── sonar.json              # 声呐 COCO 标注（纯光学模式可省略，双流模式必需）
└── images/
    ├── camera/             # 光学图像（.jpg / .png，文件名与 camera.json 对应）
    └── sonar/              # 声呐原始回波图（.pgm / .png，与 sonar.json 对应）
```

- **纯光学换目标**（如 12-14 自采五类水池）：设 `modality.use_sonar: false`，改 `classes` 列表与 `data.root`，执行 `python pipeline/run.py train` 即可转调 `tools/run_5class_pipeline.sh` 完成按段切分、转换与训练。
- **声光双流换目标**：设 `modality.use_sonar: true`、`modality.fusion_mode: echo_gated_bearing`，准备好 `camera.json`、`sonar.json` 与 `frame_meta.csv` 后执行 `python pipeline/run.py train` 与 `eval`。

---

## 二、标注格式要求

1. **光学与声呐标注统一用标准 COCO JSON**：
   - `images`: `[ {"id": 1, "file_name": "images/camera/xxx.jpg", "width": 1920, "height": 1080}, ... ]`
   - `annotations`: `[ {"id": 1, "image_id": 1, "category_id": 1, "bbox": [x, y, w, h], "area": w*h, "iscrowd": 0}, ... ]`
   - `categories`: 类别顺序必须与 `run.yaml` 的 `classes` 严格一一对应；换类别数时 `run.py` 会自动覆盖双流配置里的 `num_classes`（注意：若类别数变了，不能直接复用旧分类头权重）。
2. **声呐标注额外字段**：有真实回波的框在 `annotations` 中标 `"gt_source": "blob"`；空背景/无回波帧保留 `images` 条目但不写 `annotations`（用于统计背景假框率）。
3. **绝对禁止**：不要把声呐坐标系（如 `128×780` 或 `640×640` 拼接图）的标注混进光学 `camera.json`。

---

## 三、按段切分怎么写（严禁同段跨集泄漏）

切分信息统一写在 `<data.root>/frame_meta.csv` 中，至少包含列：

```csv
sample_id,recording,frame_idx,camera_image_id,sonar_image_id,split
seg01_0001,T1-ON-1000-01,1,1,1,train
seg01_0002,T1-ON-1000-01,2,2,2,train
seg08_0001,T1-ON-2000-01,1,501,501,val
```

- **硬规则**：同一个 `recording`（同一段连续录像）下的所有帧必须拥有**相同的 `split`**（全进 `train`、全进 `val` 或全进 `test`），严禁按帧随机打散。
- **测试集封存**：留作最终验收的段标为 `test`（对应 `run.yaml` 中的 `sealed_test_split`），`run.py eval` 默认拒绝读取 `test`，只有最终开封时显式加 `--allow-sealed-test` 才放行。

---

## 四、常用命令

```bash
# 先干跑核对拼出的底层命令与路径（不碰 GPU）
/root/pby/code/VSFusionDistill/.venv-gpu/bin/python pipeline/run.py --dry-run train
/root/pby/code/VSFusionDistill/.venv-gpu/bin/python pipeline/run.py --dry-run eval

# 正式运行训练 / 离线评测
/root/pby/code/VSFusionDistill/.venv-gpu/bin/python pipeline/run.py train
/root/pby/code/VSFusionDistill/.venv-gpu/bin/python pipeline/run.py eval
```

---

## 五、失败先查这三条

1. **报 `FileNotFoundError` / 类别数不匹配 / 权重加载 shape 报错**：
   - 先跑 `--dry-run` 看 `data.root`、`two_stream_config`、`checkpoint` 是否指向真实文件；换了类别数后，确认 `classes` 长度与 `camera.json` / `sonar.json` 的 `categories` 数量一致，且不要把旧 3 类检测头直接硬加载到新 N 类模型。
2. **评测 AP50 异常归零或框严重偏移**：
   - 检查 `camera.json` / `sonar.json` 的 `width / height` 与实际图片尺寸是否一致、是否把 `xyxy` 错写成了 `xywh`、或把四通道拼接图标签当成光学标签；同时检查 `frame_meta.csv` 中 `camera_image_id` / `sonar_image_id` 是否与 JSON 里的 `image_id` 对齐。
3. **显存 OOM 或提示 `NotImplementedError`**：
   - 先用 `/usr/lib/wsl/lib/nvidia-smi` 查是否已有训练占卡（单卡一次只跑一个 GPU 任务），必要时降 `train.batch_size`；若遇 `NotImplementedError`，报错文本已写明当前薄包壳缺失的具体对接环节（如双流在线硬件同步流读入），按提示补齐对应适配器即可。
