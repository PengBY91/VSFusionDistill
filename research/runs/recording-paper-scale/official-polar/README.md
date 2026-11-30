# 官方 polar2 输入与双端清单对照

固定两个模态共同的 Val1045 与其预先冻结的 Val600 子集。扇形实验使用均匀 Train1800 的相同 ID；另补测独立冻结的 27 录音清单 limited-filter 的相机教师与原 raw 声呐。 [预登记](../../../experiment/plans/recording-paper-scale-polar.md)

## 声呐几何与标签

从固定 raw PNG 和逐帧官方元数据重放 DFKI 的 polar2。每种采样配置先用官方绘制顺序生成一个记录原始采样格 ID 的栅格，再由 ID 读取原始灰度；对 144 种配置各一张直接跑官方函数，原生像素逐项一致。以 1,000 px/m 转成原生扇形后等比缩放至 640。原可见回波框按原始像素中心所覆盖的采样格在扇形坐标的支撑区域取包围框。这是二维标注重映射，与三维几何模型投影属于不同标注依据。

已检查 2,845 个有效映射框、同一音像样本的身份和图像哈希，目视抽查 18 张 Train/Val 叠框图，覆盖三类。可重建的扇形 PNG、映射、COCO 和哈希表都存在 `polar-data/`。 [叠框抽查](../../../ARTIFACTS.md#workflow-local-artifacts) · [官方源函数](https://github.com/dfki-ric/uxo-dataset2024/blob/323ac6cf45bb6129806c8e3ed8ec31e22e1a392d/scripts/prep_2_aris_to_polar.py#L140-L207) · [冻结清单](polar-data/freeze.json)

## 训练与计分

三组新训练使用同一 RTX 5090。两次已完成的 raw 均匀组对照分别使用相同 COCO-S 初始化、样本、索引采样与 4,500 步。这两份存档预测统一映射到扇形，其置信分数和类别保持原值。原框与扇形框的主实验比较使用相同扇形 GT。保守清单的相机教师使用同一 COCO-M 起点和 11,250 步日程。

扇形组训练启动前额外复算相机高置信点。第一次探针在建立模型遇到 MMEngine scope 缺失，保留原失败日志；补上原配置作用域后，探针跑遍 Train1800，且未更新教师。修复后启动扇形训练。 [探针计数](grid-probe.json)

[复算与重建脚本](../../../ARTIFACTS.md#workflow-local-artifacts)

## 结果与判定

扇形第 20 轮 Val1045 mAP 为 56.87%，两份已完成的 raw 对照统一映射计分为 61.59% 和 56.90%。两次 raw 的差距为 4.69 点。嵌套 Val600 三者为 58.71%、61.89%、56.59%。扇形未达到预登记改善条件。

27 条录音组在同一相机和声呐 Val 上各完成固定更新步数。教师 mAP 84.21% 比均匀组高 1.23 点，raw 声呐 47.34% 比均匀组低 14.57 点。覆盖组以 84.33% 获得本轮 Train1800 最高教师 mAP，距离 CMOLD 表 3 的数值 11.47 点，对应 raw 声呐第 20 轮为 46.02%。保留均匀清单作为共同对照。训练和复算范围均为 Train/Val。

[总表](joint-report.md) · [逐类、逐录音及嵌套 Val](joint-report.json) · [相机续训与权重身份](camera/continue/status.json) · [保守筛选 raw 声呐](sonar-limited/status.json) · [扇形声呐](sonar-polar/status.json)
