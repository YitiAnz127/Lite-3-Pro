# Lite3 Pro 室内外地形感知行走

基于 MuJoCo 的云深处绝影 Lite3 Pro 四足机器人仿真。机器人接收目标相对机身的方位和距离，用前置深度观测识别家具、行人、上行路缘和下落边缘，再调整前进速度、转向与摆腿高度。仓库附带视觉网络及官方低层步态的 ONNX 权重，CPU 即可运行演示。

[![Linux 上同一低摩擦路缘的新旧控制对比](docs/curb-comparison.jpg)](支撑与通行优化_20261202/Linux_路缘前后对照.mp4)

上图来自同一个 Linux 场景。路缘高度约 10.01 cm、摩擦系数约 0.454。旧版卡步倒滑后在 7.87 秒跌倒，当前版本在 18.68 秒到达目标。[对比录像](支撑与通行优化_20261202/Linux_路缘前后对照.mp4) · [逐步遥测](支撑与通行优化_20261202/复盘数据)

## 快速开始

推荐使用 Python 3.12 和独立虚拟环境。从终端克隆仓库：

```bash
git clone https://github.com/YitiAnz127/Lite-3-Pro.git
cd Lite-3-Pro
python -m venv .venv
```

在 Windows PowerShell 中激活环境：

```powershell
.\.venv\Scripts\Activate.ps1
```

在 Linux 中激活环境：

```bash
source .venv/bin/activate
```

安装依赖并启动人行道场景：

```bash
python -m pip install -r requirements.txt
python -m lite3_terrain.demo --case sidewalk
```

Windows 也可在安装依赖后双击 [启动仿真.cmd](启动仿真.cmd) 选择场景。服务器或无图形界面的机器可直接复现上图的高路缘回合：

```bash
python -m lite3_terrain.demo --case curb --seed 9100067 --stress --headless
```

终端会输出动作切换、速度及抬脚指令，结束时打印 `reached`、`fallen` 和 `collision`。常规场景还包括 `indoor`（家具）、`threshold`（门槛）、`ramp`（缓坡）、`pedestrian`（行人横穿）、`edge`（临边停车）和 `depth_loss`（失深停车与恢复）。

## 从深度图到迈步

1. **观察前方地形。** 机身前置 D435i 使用 24×12 稀疏射线近似深度，模拟安装俯角为 20°。视觉网络结合深度、像素有效性和机身横滚/俯仰，预测前方五个方向的可通行程度、抬脚需求、下落风险及行人风险。
2. **选择行走指令。** 控制器约每 108 ms 更新速度、偏航和额外抬脚量。行人进入路线时让行，深度整帧失效时停车，有效深度恢复后重新判断。遇到路缘卡步时，控制器根据实际进展和姿态调整支撑动作。
3. **由关节驱动机身。** 官方 Lite3 步态网络每 12 ms 接收本体状态与速度指令，输出十二个关节目标。MuJoCo 以 1 ms 步长计算力矩、足地接触和浮动机身的运动。默认动力学质量为 12.7 kg，配重位置采用仿真假设。[模型与资产说明](lite3_terrain/assets/SOURCES.md)

## 固定场景验收

| 场景组 | Windows | Linux |
|---|---:|---:|
| 八类常规任务 | 24/24 | 24/24 |
| 第一组压力任务 | 18/18 | 18/18 |
| 第二组压力任务 | 24/24 | 24/24 |
| 行人后跨门槛、失深后临边停车 | 8/8 | 8/8 |
| **合计** | **74/74** | **74/74** |

两端使用相同权重与参数，均记录到 0 次跌倒、0 次危险障碍碰撞。这 74 个固定布局参与了后期调参，结果表示这些布局上的仿真回归表现。目标相对定位由模拟器提供；真实相机标定、负载和实机通行能力仍待验证。[Windows 逐局结果](支撑与通行优化_20261202/验收/windows/finish04/report.json) · [Linux 逐局结果](支撑与通行优化_20261202/验收/linux/finish04/report.json)

运行相机几何测试和完整验收：

```bash
python -m unittest lite3_terrain.test_camera -v
python -m lite3_terrain.acceptance run --label finish04 --policy-root lite3_terrain --module finish_control --model lite3_terrain/vision.onnx --out runs/acceptance_finish04 --workers 4
```

`--out` 需要新目录。报告中的实测环境为 MuJoCo 3.3.7、ONNX Runtime 1.20.1；Windows 使用 Python 3.13.5 / NumPy 2.1.3，Linux 使用 Python 3.12.12 / NumPy 1.26.4。

## 训练与复现

视觉训练新增 **141,569 帧、672 个独立训练布局**，其中 31,745 帧来自 256 条闭环物理仿真轨迹。验证和感知测试分别使用另外 104 个布局。三轮训练共 64 个 epoch（28、18、18），固定验证集的复合 loss 从 0.10906 降至 0.06630。后续在 CPU 物理回合中按任务完成、安全、耗时、绝对机械功和指令变化选择高层参数。[训练数据](多轮训练_20261202/数据) · [训练曲线](多轮训练_20261202/收敛曲线.png) · [训练与测试报告](多轮训练_20261202/训练与结果.md)

重新训练需要 NVIDIA GPU、匹配驱动的 PyTorch 和 `onnx==1.17.0`；上述演示与验收使用 ONNX Runtime。原训练使用 PyTorch 2.5.1 的 CUDA 12.4 构建。下例从仓库内的上一阶段检查点启动第一轮；先执行 `nvidia-smi`，把 `--physical-gpu` 的示例值 `0` 改为实际选定的物理卡号：

```bash
python -m lite3_terrain.multi_fit --stage 1 --physical-gpu 0 --expanded "多轮训练_20261202/数据" --old-static "结果/训练数据" --old-rollout "调优实验_20261201/数据" --init "调优实验_20261201/训练/微调/best.pt" --out runs/round1
```

第 2、3 轮将 `--stage` 依次改为 `2`、`3`，`--init` 指向上一轮的 `best.pt`，并为每轮选择新的输出目录。训练、验证和测试的种子清单随对应数据归档。

## 仓库导航

| 目录 | 内容 |
|---|---|
| [lite3_terrain](lite3_terrain/) | 当前演示、感知与行走控制代码、训练入口、评估器及运行权重 |
| [结果](结果/) | 初始训练数据、模型、场景回放与验收记录 |
| [调优实验_20261201](调优实验_20261201/) | 旧策略的闭环数据聚合、微调与压力测试 |
| [多轮训练_20261202](多轮训练_20261202/) | 扩展数据、三轮视觉训练、回报搜索、检查点与跨平台对照 |
| [支撑与通行优化_20261202](支撑与通行优化_20261202/) | 当前默认版的支撑动作搜索、六种候选的配对结果及最终录像 |

机器人模型和网格来自云深处 `deep_robotics_model`，底层步态 ONNX 来自 `Lite3_rl_deploy`。两组资产的固定提交与 BSD-3-Clause 许可证随仓库提供。[上游来源](lite3_terrain/assets/SOURCES.md) · [模型许可证](lite3_terrain/assets/LICENSE-model.txt) · [步态许可证](lite3_terrain/assets/LICENSE-policy.txt) · [论文、公开项目与训练参数对照](调优实验_20261201/公开项目、论文与训练参数.md)

