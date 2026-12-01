# 交办说明：少标注 Train2655 跨模态 KD 的部署、运行与回收

本文件给接手的 Agent 用，分两张任务卡：

- **卡 A**：部署到 5090，并启动队列，确认启动成功。耗时约 1 小时。
- **卡 B**：约 11 小时后回收结果，按预登记判据出结论并写日志。

两张卡分开交办。卡 A 回执为 `DONE` 之后才发卡 B。

## 给用户：交办前要做的事

1. **提交并推送这批文件**：接手方从 git 拉代码，目前这些文件都没提交。要提交的是下表 6 个文件，再加上 `tests/test_semi_kd_runtime.py` 和本文件，记下 commit hash 填进卡 A 的"代码版本"一栏。
2. **选执行环境**：接手方必须能进 5090 所在的 Windows WSL（`Ubuntu-22.04`，root，`/root/wzl/...`）。本机连不到 5090，`tools/maintenance/ssh-5090.conf` 也不在本机。
3. **确认 GPU 空闲**：启动前 5090 上不能有别的训练任务。

冻结文件的 sha256 如下（2026-11-30 本机计算），接手方按此逐个核对：

| 文件 | sha256 |
|---|---|
| `research/tools/baselines/semi_kd_runtime.py` | `46484cda38d01a26500781b93bb72cd4cb6af2a7c0460175b82170bac2919942` |
| `research/tools/baselines/run_sonar_semi_kd_2655.py` | `a316d577c64d9256819acb860bf9ce2175087ddb12b3ed00c0e21d6bfa2b0d52` |
| `research/tools/baselines/sonar_label_split_2655.py` | `20689589efaeac73c72d6dd0421d7a8720128469a40835fafa17a94817483471` |
| `research/tools/baselines/run_sonar_semi_kd_2655.sh` | `c52c2f552d46f82c5d969675cfb57a8bdbc49f25abfd2d548262457df1993990` |
| `research/runs/sonar-2655-label-scarce-kd/split.json` | `0945ea997c20206225b9d53cc0f34c18ddda2618c75d96b476897f59f06e4205` |
| `research/experiment/plans/sonar-2655-label-scarce-kd.md` | `d73fc1c7f7068e3756c869b73c4c5a1d7a85e7f713f326fcace6d1edf4aa496b` |

---

## 卡 A：部署与启动

```
【委派任务卡】少标注 Train2655 跨模态 KD：部署到 5090 并启动队列

代码版本：VSFusionDistill main @ <commit hash，由用户填写>

## 背景（只读，不需要重新论证）
此前在全标注 Train2655 上做的相机→声呐 KD（CMOLD 排序式）没有增益。诊断结论是：KD 只作用在
教师已经拟合的有标注训练图上，KD 目标和硬标签重合，没有新信息可传
（doc/logs/2026-11-29-train2655-kd-null-result-review.md）。
本实验改成少标注设定：
- 只有 12 条录音（989 对）保留声呐标注，记为 L；
- 其余 20 条录音（1666 对）去掉声呐标注，记为 U，只在 U 上做相机教师 KD。
设三臂：
- none：只在 L 上训练，作为基线；
- paired：在 none 之上，在 U 上加配对相机教师的 KD；
- shuffled：同 paired，但每个 U 样本配的是另一条录音的相机图，作为对照。
预登记全文：research/experiment/plans/sonar-2655-label-scarce-kd.md，动手前通读一遍。

## 目标
把队列脚本部署到 5090，在不受终端会话影响的方式下启动，并在启动后 10 分钟内确认队列在正常推进。
本卡不等训练结束。

## 输入（远端路径，取自 research/tools/maintenance/deploy_*.py 的常量）
- ROOT    /root/wzl/sonar-2655-label-scarce-kd        （新建，必须不存在或为空）
- DATA    /root/wzl/sonar-teacher-cmold-2655/data
- CAMERA  /root/wzl/camera-teacher-train2655-val885
- REPO    /root/wzl/workflow_baselines/source
- INIT    /root/wzl/sonar_s_baseline_4787/assets/checkpoints/yolox_s_coco.pth
- ORACLE  /root/wzl/sonar-2655-combinations/seed-0/a-flip/train/monitor_val_actual_raw_epoch050/metrics.json
- PY      /usr/bin/python3
- 依赖库  PYTHONPATH 需含 /root/wzl/envs/site-packages 和 /root/wzl/camera-coverage/tools/baselines
          （与 deploy_sonar_teacher_cmold_2655.py 的 launcher 相同）

## 步骤
1. 本地核对：在仓库根目录运行
   .venv/bin/python -m pytest tests/test_semi_kd_runtime.py tests/test_cmold_kd.py tests/test_xp_kd_and_ignore.py -q
   应为 59 passed。再用 sha256sum 核对 TASK-CARD.md 表中 6 个文件。任何一项不符即 BLOCKED。
2. 核对 ORACLE：文件存在；pooled.mAP 应为 0.6511963204889197
   （本地记录 research/runs/sonar-teacher-cmold-2655/combinations/queue-status.json 的 progress["0/a-flip"]）；
   counts.images 为 885。不符就停下回报，不要换别的文件凑数。
3. 核对 CAMERA 和 DATA：$CAMERA/train/status.json 的 status 为 completed，$CAMERA/train/raw_epoch_50.pth 存在；
   $DATA 下有 Train2655 与 Val885 的 staged 数据。
4. 部署：
   - mkdir $ROOT/scripts；
   - 把本仓库 research/tools/baselines/*.py 和 run_sonar_semi_kd_2655.sh 整目录复制进 $ROOT/scripts；
     新脚本依赖约 20 个同目录模块（rank_kd_runtime、run_sonar_teacher_cmold_2655、
     sonar_2655_combinations_runtime 等），整目录复制可以避免漏文件；
   - 复制 split.json 到 $ROOT/split.json；
   - 复制预登记 md 到 $ROOT/protocol.md。脚本找 protocol.md 用的是相对路径，
     scripts 放在 $ROOT/scripts 时这个相对路径不成立，所以必须事先复制好。
   复制完在远端再做一次 sha256 核对，并写 $ROOT/deployment.json：
   commit hash、6 个文件的 sha256、复制时间。
5. 写 $ROOT/run.sh，内容：
   - cd $ROOT；
   - 检查 nvidia-smi 没有其他计算进程，有则 exit 1；
   - export TMPDIR=$ROOT/worker-tmp
     export PYTHONPATH=$ROOT/scripts:$REPO:/root/wzl/envs/site-packages:/root/wzl/camera-coverage/tools/baselines
     export PYTHONDONTWRITEBYTECODE=1
     export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
   - 导出上面 7 个环境变量；
   - exec bash $ROOT/scripts/run_sonar_semi_kd_2655.sh > $ROOT/launcher.log 2>&1。
   先跑 bash -n $ROOT/run.sh 做语法检查。
6. 启动：沿用组合实验的做法，注册一个 Windows 计划任务，执行
   wsl.exe -d Ubuntu-22.04 -u root -e bash $ROOT/run.sh
   任务名 UXOSonar2655LabelScarceKD，执行时限 3 天。
   参考 research/tools/maintenance/deploy_sonar_2655_combinations.py 的 deploy()，principal 复用已有任务。
   如果无法注册计划任务，可以退而用 setsid nohup，但要在回执里注明，因为 WSL 实例关闭时任务会被杀掉。
7. 启动后 10 分钟内确认：
   - $ROOT/logs/queue.log 出现 "start preflight-s0-none attempt 1"；
   - 随后 seed-0/none/preflight/status.json 变为 preflight_passed；
   - 三臂预检之后 ok/check-s0.ok 出现；
   - 记录 check-s0 打印的三臂显存（reserved_cuda_mib）。
   预检全过约需 10–20 分钟，不足 10 分钟没跑完就继续等到 check-s0.ok 出现或失败。
   之后再看一眼 seed-0/none/train/status.json：status 为 training，updates 在增长（每 20 步写一次）。

## 不要做
- 不 commit、不 push，不改本仓库任何文件；只改远端 $ROOT。
- 不改 split.json、阈值 0.10、KD 权重、预热 5 轮、闸门 4 点、5 条判据、种子集合 {0,1,2}。
  这些都是预登记冻结项，改动属于预数据修订，只能提方案，由用户决定。
- 不在 Test885 上评分，不打开 test 录音。
- 不动其他实验目录（/root/wzl/ 下除 $ROOT 外的一切），不停止、不覆盖别人的任务。
- 预检失败时，只允许修纯工程问题，例如 import 路径、文件缺失、远端路径写错；
  改法要写进回执的"偏离"一栏，并给出 diff。凡是涉及损失、采样、划分、判据的改动，一律 BLOCKED 停下。
- 同一步失败两次，脚本会自己停下，不要手工绕过 .ok 机制强行续跑。

## 完成标准（逐条实际执行并贴输出）
1. 本地 59 passed；6 个文件的 sha256 本地和远端都与表一致。
2. ORACLE 的 mAP 和 images 与上面的期望值一致。
3. 计划任务已注册，状态为 Running；或者已注明退而采用的启动方式。
4. ok/preflight-s0-{none,paired,shuffled}.ok 与 ok/check-s0.ok 都存在。
5. seed-0/none/train/status.json 为 training，两次读数间隔至少 2 分钟，第二次 updates 大于第一次。

## 回执格式
【回执】
状态：DONE / PARTIAL / BLOCKED
代码版本：<commit hash>
做了什么：<3–6 条>
验证：<逐条：命令 + 实际输出摘录；没运行的写"未运行"及原因>
远端状态：计划任务名与状态；queue.log 最后 5 行；三臂预检显存
偏离：<无，或逐条写改了什么、为什么，附 diff>
待决：<需要用户决定的事>
```

---

## 卡 B：回收与判读

在卡 A 回执为 `DONE` 之后发出。最早在启动约 11 小时后执行；闸门没过的话约 1 小时就会结束。

```
【委派任务卡】少标注 Train2655 跨模态 KD：回收结果、按预登记判读、写日志

## 背景
同卡 A。队列在 5090 的 /root/wzl/sonar-2655-label-scarce-kd（下称 $ROOT）运行，
预登记见 research/experiment/plans/sonar-2655-label-scarce-kd.md。

## 目标
判断队列是否结束，回收结果，按预登记的闸门和 5 条判据给出结论，并在仓库写一篇日志。

## 步骤
1. 读 $ROOT/logs/queue.log 的最后几行，按情况分支：
   a. 有 "STOP: gate not passed"：读 $ROOT/gate.json，记录 label_scarce_mAP、full_label_mAP（应为 65.12）
      和 gap。这是合法结局，不是失败：说明少标注损失太小，蒸馏没有余量。
   b. 有 "STOP: <step> failed twice"：读 $ROOT/logs/<step>.log 的末尾，以及该臂 status.json 的 error 字段，
      诊断原因属于工程问题还是数值问题，写进回执。不要重启队列。
   c. ok/summarize.ok 存在：队列正常结束，进入第 2 步。
   d. 以上都没有：读各臂 status.json，报告当前进度和预计剩余时间，状态写 PARTIAL，等下次再执行。
2. 回收：把以下文件拷回本仓库 research/runs/sonar-2655-label-scarce-kd/remote/，不拷权重：
   - $ROOT/comparison.json、gate.json、deployment.json、logs/；
   - 各臂的 preflight/status.json 和 train/status.json；
   - 各臂 train/monitor_val_actual_raw_epoch0{10,20,30,40,50}/metrics.json；
   - KD 臂的 kd-targets-epoch*.json。
3. 判读，按预登记的"判据"一节，只用 Val885、末轮 actual raw：
   - 抄 comparison.json 的 verdict，5 条逐条列出是否满足；
   - 列三臂 × 3 种子的 mAP / AP50 / AP75 / AR1；
   - 列 paired−none、shuffled−none 的逐种子差值、均值，以及逐录音为正的个数；
   - 附报（不作判据）：
     · KD 损失占总损失的比例曲线，从训练日志或 scalars 里取第 6、10、20、50 轮；
     · kd-targets 审计里教师首位类别与 U 声呐 GT 一致的比例；
     · 每 10 轮的 Val 曲线，看是否在 10–20 轮后过拟合。
4. 写日志 doc/logs/<当天日期>-label-scarce-kd-result.md：
   - 第一句写结论：稳定增益成立、不成立，或闸门未过；
   - 然后是表、解读和下一步建议；
   - 不成立时按"感知 / 指标 / 实现 / 方向"四类给出诊断方向，以及继续、调整或终止的建议，只写建议不执行；
   - 在 doc/logs/README.md 的索引里加一行。
5. 起草台账条目：把拟写入 doc/experiments.md 的条目全文放在回执里，自己不写进去。
   该文件由用户和导师共同维护，是否入账由用户决定。
   注意距出数已过多久，台账要求出数后 24 小时内入账。

## 不要做
- 不跑 Test885。判据过了之后才评一次，而且评不评由用户决定。
- 不改判据、不换主读数（例如改用 EMA 或最佳轮）去"救"结果。附报可以写 EMA 和最佳轮，但要标明"非判据"。
- 不重启、不续跑、不加种子，不改 $ROOT 下的已有文件。
- 不 commit、不 push，不改 doc/experiments.md、CLAUDE.md、doc/f2-mainline-questions.md。
- 不往 ~/underwater-wiki 写东西。回执里附一段 wiki log 摘要草稿，由用户决定是否追加。

## 完成标准
1. 回执写明属于第 1 步的哪个分支，并附对应文件的实际内容摘录。
2. 若属于分支 c：5 条判据的真假与 comparison.json 一致；表中每个数都能追溯到 remote/ 下的某个文件。
3. 日志文件和 README 索引行已写好，路径写在回执里。

## 回执格式
【回执】
状态：DONE / PARTIAL / BLOCKED
结局：闸门未过 / 判据通过 / 判据未通过（列出未满足的条） / 队列失败 / 未结束
关键数字：none、paired、shuffled 三种子 mAP 均值；paired−none 和 shuffled−none 的均值与逐种子值
验证：<命令 + 输出摘录>
产物：<日志路径、remote/ 目录清单>
台账草稿：<全文>
wiki 摘要草稿：<3–5 行>
待决：<需要用户决定的事，例如 Test885 评分、下一步实验>
```

---

## 已知风险（写给接手方，也写给用户）

- **GPU 入口没有端到端跑过**：CPU 单测覆盖了损失、掩码、划分和判据，但 mmengine Runner、数据集注册、教师加载这些环节只能在 5090 上验证。卡 A 第 7 步的三臂预检就是为此设的。
- **ORACLE 的路径已核对，远端文件本身没有核对**：目录结构与本地 `combinations/seed-0-comparisons.json` 记录的远端路径一致，期望 mAP 0.6512。按 4 点闸门换算，none 的 seed 0 要不高于 61.12 才会继续跑 KD 臂。
- **BatchNorm 批统计耦合**：U 图会通过 BN 间接影响硬损失。三臂情况相同，也不涉及 U 的标签，已写进预登记，不算偏离。
- **闸门没过是合法结局**：那说明 12 条录音的标注已经接近全标注的效果，蒸馏没有余量可补。下一步要么把 L 缩得更小，要么换路线。这属于预数据修订，要由用户来定。
