# M4：冻结方法的三维重建评测

## 评测状态

- 状态：`completed_mixed_result`
- split：冻结的 `test`；3 个 TUM RGB-D 序列，共 275 个采样帧。
- 方法：`all-points`、`raw-confidence`、`raw-percentile`、`tta-only`、
  `isotonic-raw`、`proposed-logistic`。
- coverage：每帧固定保留 `1.0 / 0.9 / 0.8 / 0.7 / 0.5`；
  `all-points` 只定义在 1.0。
- 几何协议：同一相机内参、TUM ground-truth pose、世界坐标融合、2 cm voxel。
- 指标：预测点云与 GT 点云的双向最近邻 Precision / Recall / F-score，阈值 5 cm。
- 冻结约束：只读取 Day 22 已冻结预测和方法；没有重新推理、重新拟合或重跑二维 test 比较。

## 主比较：proposed@80% 对 all-points@100%

| 序列 | 方法 | 实际 coverage | Precision | Recall | F-score | 融合点数 |
|---|---|---:|---:|---:|---:|---:|
| long office | all@100 | 1.000000 | 0.446370 | 0.586461 | 0.506915 | 2,157,738 |
| long office | proposed@80 | 0.800002 | 0.576724 | 0.451533 | 0.506507 | 1,126,617 |
| sitting static | all@100 | 1.000000 | 0.260062 | 0.586890 | 0.360417 | 696,056 |
| sitting static | proposed@80 | 0.800002 | 0.572271 | 0.339514 | 0.426184 | 258,189 |
| walking xyz | all@100 | 1.000000 | 0.263861 | 0.657019 | 0.376514 | 1,402,164 |
| walking xyz | proposed@80 | 0.800002 | 0.309088 | 0.460851 | 0.370013 | 867,096 |
| macro mean | all@100 | 1.000000 | 0.323431 | 0.610123 | 0.414615 | 1,418,652.7 |
| macro mean | proposed@80 | 0.800002 | 0.486028 | 0.417299 | 0.434235 | 750,634.0 |

Macro proposed@80 相对 all@100：Precision `+0.162596`，Recall `-0.192824`，
F-score `+0.019620`，平均融合点数减少 `47.09%`。Precision 在三个序列均提高；
Recall 在三个序列均降低。F-score 只在 sitting static 提高 `+0.065767`，在 long
office 和 walking xyz 分别降低 `-0.000407`、`-0.006501`。因此主结果是明确的
精度—召回权衡，而不是逐序列一致的全面改进。

## 同 coverage 方法比较

在 80% coverage，macro proposed 相对：

| 基线 | Δ Precision | Δ Recall | Δ F-score |
|---|---:|---:|---:|
| raw-confidence@80 | +0.065007 | -0.012965 | +0.026177 |
| tta-only@80 | +0.018370 | -0.018575 | -0.005102 |

Proposed@80 的 Precision 是该 coverage 六个已定义结果中最高的 `0.486028`，
但 TTA-only@80 取得更高 Recall `0.435874` 和 F-score `0.439336`。在 walking xyz，
proposed@80 相对 TTA-only@80 的 Precision 也下降 `0.016510`。这些负结果均保留，
没有按序列或指标筛选。

## Coverage 曲线摘要

| coverage | proposed Precision | proposed Recall | proposed F-score | 当档最高 F-score（方法） |
|---:|---:|---:|---:|---:|
| 0.9 | 0.441627 | 0.450069 | 0.434750 | 0.434750（proposed） |
| 0.8 | 0.486028 | 0.417299 | 0.434235 | 0.439336（TTA-only） |
| 0.7 | 0.496688 | 0.382515 | 0.414973 | 0.434804（TTA-only） |
| 0.5 | 0.489843 | 0.307991 | 0.358652 | 0.421684（TTA-only） |

Proposed 的 Precision 从 100% 到 70% 随筛选增强而上升，但 Recall 持续下降；
50% 时 Precision 也不再上升。这个曲线不支持“coverage 越低越好”的结论。

## 与 Day 23 单帧证据的一致性

Day 23 的三个预先选定中位时间帧上，proposed@80 均降低相机坐标 mean 3D error。
Day 25 融合结果同样在三个序列都提高了相对 all@100 的 Precision，因此“删除部分
离群点”方向一致；但融合 F-score 只在 sitting static 提高。long office 与 walking
xyz 的召回损失抵消了 Precision 收益，说明单帧误差改善不能替代全序列融合评测。

## 产物与可复现性

- 重建清单：`artifacts/pointclouds/test/manifest.json`，81 条记录，SHA-256
  `23f1555eb2bad9a5cd1de05341aa5e9565da9cbeb3b6b6dbeef984f13497867f`。
- 指标表：`artifacts/metrics/test-pointclouds.csv`，104 行，SHA-256
  `01e723e305b7dbad4763171796a6c94e11e9375bd982a76446334c012f4c38eb`。
- 四张 coverage 曲线图位于 `artifacts/figures/day25/`，每张为 `2160×672`。
- Day 25 source manifest SHA-256：
  `12a9ea82371aaace1d00e496aa23a22a719e0a6da978f4d2435cd67fdc29ff0c`。
- pre-test model manifest SHA-256：
  `0bf58004e5e149e6e4d20d0f9b9a55cbf233f1fc00bee76fde45e592729b9d2b`。
- 独立验收重算了全部 81 个 PLY SHA，并核对 binary little-endian 头、vertex
  count、15-byte record 文件长度、侧车 JSON、coverage ceil 容差、有限指标、宏平均和图像有效性。
- 最大实际 coverage 超额 `2.2881e-6`；最大点云单轴跨度 `20.170708 m`，低于 50 m 防发散门槛。

## M4 结论

工程和可复现性门槛通过；科学结果为 `MIXED`。冻结方法在 80% coverage 显著提高
点云 Precision 并减少点数，但付出 Recall 成本，且没有在所有序列或相对 TTA-only
基线上提高 F-score。后续工作应保留这一完整结论，不得回看 test 后重新拟合。
