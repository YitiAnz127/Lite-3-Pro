# Lite3 MotionSDK 与本项目的接口对应

云深处的 Lite3_MotionSDK 说明了从实机读取运动状态和下发关节命令的接口。本文以提交 `b30a3ec09619e1dd0f3cfa6c49a50eb59670f141` 为准。项目当前执行的是 MuJoCo 仿真，未连接实机。上游的站立示例会尝试初始化关节并获得控制权，即使其循环中发送目标命令的代码默认被注释，也不应作为只读采集程序运行。[官方仓库中文文档](https://github.com/DeepRoboticsLab/Lite3_MotionSDK/blob/b30a3ec09619e1dd0f3cfa6c49a50eb59670f141/README_ZH.md) · [示例入口](https://github.com/DeepRoboticsLab/Lite3_MotionSDK/blob/b30a3ec09619e1dd0f3cfa6c49a50eb59670f141/main.cpp#L34-L75)

| 接口 | SDK 约定 | 对当前项目的意义 |
|---|---|---|
| 关节数组 | FL、FR、HL、HR，依次对应左前、右前、左后、右后，每腿顺序为 HipX、HipY、Knee。 | 与 `lite3_terrain/robot.py` 中的 `JOINTS` 名称顺序一致。真机仍须核对方向、零位与固件。 |
| 关节反馈 | `JointData.position` 为 rad，`velocity` 为 rad/s，`torque` 为 N·m，另有温度。 | 可用于对齐关节状态、估计绝对机械功、观察温度与轨迹误差。关节角无需再由度转弧度。 |
| IMU | `ImuData.timestamp` 注释为毫秒；姿态角为度，角速度为度/秒，加速度为 m/s²。 | 现有视觉/步态接口采用弧度与弧度/秒；从该结构读出的 IMU 角量须先乘 π/180。相机和 IMU 的时间基与帧坐标系另行校准。 |
| 足端反馈 | 结构体为四足各三轴的接触力字段。 | 先确认具体实机上字段有效，再与仿真的足地接触阈值和摆腿时序比较。 |
| 关节控制 | `JointCmd` 包含目标位置、速度、力矩、kp、kd。 | 上层输出的前进速度、偏航速度、额外抬腿量须经过低层步态生成目标关节运动，不能当关节命令直接发送。 |
| 周期 | 官方示例调用 `TimeInit(1)`，参数单位为毫秒。 | 本项目的 1 ms 物理步、12 ms 低层步态策略更新与 108 ms 感知/导航更新承担不同功能。示例时钟不能证明真实网络和固件可稳定达到相应频率。 |

结构与量纲见[官方头文件](https://github.com/DeepRoboticsLab/Lite3_MotionSDK/blob/b30a3ec09619e1dd0f3cfa6c49a50eb59670f141/include/robot_types.h#L15-L112)，关节顺序见[中文手册接口章节](https://github.com/DeepRoboticsLab/Lite3_MotionSDK/blob/b30a3ec09619e1dd0f3cfa6c49a50eb59670f141/README_ZH.md#L324-L355)。这个仓库提供硬件接口规范；本轮的训练样本、地形标签和通过率均来自仿真。若后续取得带时间戳的实机 IMU、编码器、控制指令和同步深度记录，可据此检查时延/零位差，再估计更贴近实机的训练扰动。
