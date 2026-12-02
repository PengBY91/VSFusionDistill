# 工具入口

顶层只放职责明确的目录和本说明，不保留散脚本。一次性脚本不进入常用工具集合。

| 目录 | 用途 |
|---|---|
| [baselines/](baselines/README.md) | 基线训练、镜像与 KD、冻结评价和共用运行代码 |
| [annotation/](annotation/README.md) | 画框、人工审核及坐标工具 |
| [analysis/](analysis/README.md) | 标注、定位、分数融合、val 与录音留出诊断 |
| [maintenance/](maintenance/README.md) | 路径查询、工作流核查和发布准备 |
| [dependencies/](../ARTIFACTS.md#workflow-local-artifacts) | 审核工具实际使用的本地依赖 |
| [sonar_llm_annotation/](../ARTIFACTS.md#workflow-local-artifacts) | 可选的旧声呐候选工具，非当前训练必需 |
| [archive/](../ARTIFACTS.md#workflow-local-artifacts) | 已校验的历史工具压缩包，日常不展开 |

本次将301个历史散文件压缩收存；压缩包同时包含在用代码的迁移前副本，便于恢复当时布局。训练和评价必须按既有协议显式启动，整理不自动执行。
