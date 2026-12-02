# 固定 74 局的多轮比较

每个策略在 Windows 与 Linux 各跑相同的 74 局。面板包含常规 24 局、历史压力 18 局、压力 24 局和混合 8 局。本轮使用已知种子选择参数，成功数表示这些固定布局上的回归效果。

## 核对基线

当前发布入口读取模型同名的 `vision.controller.json`，其中 `variant=recovery`、`stability=1.0`。上一归档记录的实际入口是显式传入 `--module recovery_control`。当前 `evaluate.py` 的默认入口从 `Controller` 改成 `load_policy`，`acceptance.py` 显式传入该模块时会选择原先的同一个类。历史和本轮仍各自保留源码指纹，正式比较使用本轮重跑的基线。

Windows 基线用 `python` 运行，Python 3.13.5、MuJoCo 3.3.7、ONNX Runtime 1.20.1、NumPy 2.1.3。Windows 的 74 个基线回合与旧归档的地形、每项通过判据、危险事件完全一致。逐局时间、机械功、指令变化、回报、目标进度和累计里程的最大差均为 0。

从实验包的上一级目录执行以下命令，其中 `RELEASE` 指包含冻结控制代码及权重的包目录。

```bash
python -m lite3_terrain.acceptance run --label baseline --policy-root "$RELEASE" --module recovery_control --model "$RELEASE/vision.onnx" --out linux/baseline --workers 8
python -m lite3_terrain.release_compare audit-replay --archived "$ARCHIVE/linux/recovery/report.json" --replay linux/baseline/report.json --out linux/baseline_equivalence.json
```

第二条命令专门核查历史运行的复现情况。本轮候选使用自身的冻结模块、权重、参数文件分别调用 `acceptance run`，每个标签对应一个独立输出目录。

## 多轮横向对照

```bash
python -m lite3_terrain.release_compare host --baseline linux/baseline/report.json --candidates linux/round1/report.json linux/round2/report.json --affected affected.json --out linux/comparison
python -m lite3_terrain.release_compare host --baseline windows/baseline/report.json --candidates windows/round1/report.json windows/round2/report.json --affected affected.json --out windows/comparison
python -m lite3_terrain.release_compare cross --hosts windows/comparison/summary.json linux/comparison/summary.json --out final_comparison.json
```

`host` 调用原验收配对检查完整回合、种子、运行库、判据、地形与传感器指纹。它还逐时间点核对实际执行的前进速度、偏航速度与抬腿量，列出与基线有变化的回合。每个平台分别报告全体 74 局、基线实际进入支撑恢复的固定子集（Windows 4 局、Linux 3 局）、实测控制指令改变的回合以及后者超出固定子集的编号。若归档仅有汇总，显式的 `--summary-only` 可以比较终端指标，其输出会标记未核验原始指令。

`cross` 检查两平台的策略模块、权重、配置和源码。两端分别 74/74、零危险、零跌倒和零碰撞的候选进入效率比较。时间使用仿真秒，机械功使用绝对关节机械功积分 J，指令变化量使用冻结的三维一阶绝对差归一化求和。所有回合的合计及所有共同成功回合的配对均值差分开列出，新完成回合单独标识。多个合格候选在两端全套及固定支撑子集上的三项效率指标具有取舍时，工具列出非劣候选，保留各项原值供选择。