# Lite3 资产来源

模型、四个 STL 网格来自云深处 DeepRoboticsLab/deep_robotics_model，版本 d1a3900e7faf7eda9e28f20715b42e871dbfd295，路径 Lite3/mjcf/。模型和网格保留官方原件。对应许可见 LICENSE-model.txt。

- https://github.com/DeepRoboticsLab/deep_robotics_model/tree/d1a3900e7faf7eda9e28f20715b42e871dbfd295/Lite3/mjcf

步态策略 lite3_gait.onnx 来自 DeepRoboticsLab/Lite3_rl_deploy，版本 1c4a8f14c9c531903fa5a26783e3f9b99d1039d9，原文件 policy/ppo/policy.onnx。对应许可见 LICENSE-policy.txt。官方控制程序的观测顺序、比例、位置增益及动作缩放用于本项目的仿真移植。

- https://github.com/DeepRoboticsLab/Lite3_rl_deploy/tree/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/policy/ppo
- https://github.com/DeepRoboticsLab/Lite3_rl_deploy/blob/1c4a8f14c9c531903fa5a26783e3f9b99d1039d9/run_policy/lite3_test_policy_runner_onnx.cpp

场景几何、机身初始站立、摆动腿额外抬高度和上层视觉策略属于本项目仿真设置。本项目使用 MuJoCo 关节力矩及接触动力学，不包括实机驱动。

## Lite3 Pro 质量标定

默认采用《绝影 Lite3 Pro 用户手册》V1.0.7-0 第 1.4 节的 12.7 kg 含电池规格。该版站姿外形为 610 × 370 × 445 mm。美国官方商店另列 12.9 kg、610 × 370 × 450 mm 的 Pro 规格。[原版手册](https://www.deeprobotics.us/wp-content/uploads/2025/08/Jueying-Lite3-Pro-User-Manual-V1.0.7-0.pdf#page=7) · [含电池净重对照表](https://deep-website.oss-cn-hangzhou.aliyuncs.com/file/Jueying%20Lite3.pdf#page=1) · [现售 Pro 规格](https://shop.deeprobotics.us/products/lite-3)

官方 MJCF 的机器人惯性质量合计为 11.9376 kg。构建仿真时，将差额 0.7624 kg 作为刚性负载固定在 TORSO 坐标 (0, 0, 0.06) m。以 0.20 × 0.12 × 0.06 m 的均匀长方体近似转动惯量。位置、尺寸与质量分布均为本项目的建模假设。此等效负载只参与惯性计算，摄像头安装位姿与碰撞外形沿用官方模型。

默认总质量只对应所选 Pro 本体与电池。若实机带机械臂或其他外设，可将称重后的整机质量传入 Lite3Robot(scene, total_mass_kg=实测值)。此参数只调整固定负载质量，机械臂关节运动和随姿态改变的质心需要单独建模。
