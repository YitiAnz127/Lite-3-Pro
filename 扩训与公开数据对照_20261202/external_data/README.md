# GrandTour 实景深度与 Lite3 v3 验证输入

在三个真实户外任务抽取的 24 帧中，**共同视场内 63.73% 的射线具有 0.20–4.00 m 的有效深度，有效距离中位数为 1.178 m**。v3 的三套仿真验证输入覆盖率与之相差 −2.13 至 +0.86 个百分点，距离中位数均短约 0.25–0.34 m。真实样本量较小，校园、森林和雪地之间的覆盖差异明显；这些统计衡量输入分布，无法据此计算模型预测正确率或实机通行率。

| 数据 | 帧数 | 布局或任务数 | 有效射线率 | 有效距离中位数 | 中央下方有效率 |
|---|---:|---:|---:|---:|---:|
| GrandTour 实景 | 24 | 3 次任务 | 63.73% | 1.178 m | 91.20% |
| v3 静态姿态验证 | 15,360 | 96 个布局 | 61.81% | 0.930 m | 88.63% |
| v3 闭环回放验证 | 5,850 | 48 个布局 | 64.59% | 0.840 m | 90.61% |
| v3 延迟观测验证 | 1,622 | 15 个布局 | 61.60% | 0.847 m | 90.39% |

各数据均使用同一视野和分母。以发布的相机内外参将 Lite3 向下 20° 的 24×12 网格旋转投影到 ANYmal D 上的前上方 RealSense D435i。实机画幅覆盖 264/288 条虚拟射线，中央下方覆盖 36/48 条；其余射线从实景与模拟统计的分母一同剔除。距离按虚拟相机光轴计量。各数据流分别统计，闭环模拟状态与真实相机帧没有逐帧对应关系。v3 仅读取三个 `val.npz` 的深度输入及分组信息。

## 可复现文件

- [实地抽帧与标定说明](真实深度域差诊断.md)记录 3 个 mission、逐任务结果、传感器、Topic、几何换算和抽样局限。该文件里的“归档验证”指前一版本。
- [实地样本统计](grandtour_stats.json)保留文件编号、校准矩阵、图像哈希和汇总计数。原始图像未随附。
- [v3 三套验证统计](v3_validation_comparison.json)含数据集哈希、布局种子范围、有效深度分位数及与真实样本的差值。
- [复现脚本](grandtour_depth.py)支持按区间读取公共数据及完全离线的模拟对照。

从包含 `external_data/` 和 `v3_data/` 的工作目录运行。输入为 `v3_data/{static,rollout,latency}/val.npz`，输出须使用新文件名。

```bash
python -m pip install requests numpy Pillow PyYAML
python external_data/grandtour_depth.py --saved-real external_data/grandtour_stats.json --sim-val-root v3_data --out runs/grandtour_v3_validation.json
```

重新抽取真实帧时运行 `python external_data/grandtour_depth.py --out runs/grandtour_resample.json`。脚本固定数据修订与时间段目录，每个 mission 在八个预设 TAR 字节位置附近取第一张完整 PNG。一次下载约 18.9 MB；区间请求失败时脚本不会退回整包下载。只有显式传入 `--private-cache` 才会在用户指定的目录保留 HTTP 响应内容，公开仓库无需包含此缓存。

## 来源与许可

数据采集方为 ETH Zürich Robotic Systems Lab 等，数据论文作者为 Jonas Frey、Turcan Tuna 等。公开使用的 Hugging Face 修订为 `af6b6dd6f91696f8ec8c98134e195514834911b2`；上游 GitHub 示例修订为 `ef8df8ab3a9452087ee02e0016a58f8a3db6da49`。实地单位来自作者的毫米转米示例，外参方向与其高程图代码一致。[固定版本数据](https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/tree/af6b6dd6f91696f8ec8c98134e195514834911b2) · [标定及单位示例](https://github.com/leggedrobotics/grand_tour_dataset/blob/ef8df8ab3a9452087ee02e0016a58f8a3db6da49/examples_hugging_face/scripts/generate_elevation_maps.py#L273) · [原始传感器与话题表](https://arxiv.org/html/2602.18164v1)

官方项目主页将**数据标为 CC BY-SA 4.0、软件标为 MIT**；Hugging Face 卡片使用 MIT 元数据标签。本文按作者区分的数据许可说明进行署名，公开材料仅含来源链接、复现脚本和统计。计划另行分发原图或逐像素衍生物时可核对数据许可正文及署名要求。[作者数据许可说明](https://grand-tour.leggedrobotics.com/#copyright-and-citation) · [Hugging Face 数据卡固定修订](https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/blob/af6b6dd6f91696f8ec8c98134e195514834911b2/README.md) · [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
