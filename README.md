# 第二届石油和化工行业人工智能创新大赛 · 算子赛道（Top 8 最终版 14 题代码）

本仓库整理收录了「第二届石油和化工行业人工智能创新大赛 - 算子赛道」（Ascend C / 昇腾 910B）**最终总榜第 8 名（Top 8）** 的全部 14 道赛题最终版完整工程与算子核函数实现。

## 算子目录一览

每道赛题均包含完整可独立编译运行的工程文件（`kernel.asc`、`main.asc`、`CMakeLists.txt`、`run.sh`、`sample.py`、`reference.py`、`requirements.txt`、`README.md`）：

| 编号 | 目录 | 算子名称 | 赛题类别 |
| :---: | :--- | :--- | :--- |
| 01 | `01_neighborlistpbcfixedk` | `NeighborListPbcFixedK` | 科学计算 / 周期性边界固定 K 近邻 |
| 02 | `02_meshedgemessagepassing` | `MeshEdgeMessagePassing` | 科学计算 / 网格边消息传递 |
| 03 | `03_sphericalharmonicsylm` | `SphericalHarmonicsYlm` | 科学计算 / 球谐函数 $Y_l^m$ |
| 04 | `04_radialbasisbatch` | `RadialBasisBatch` | 科学计算 / 径向基函数批处理 |
| 05 | `05_cgtensorproduct` | `CGTensorProduct` | 科学计算 / Clebsch-Gordan 张量积 |
| 06 | `06_revinnorm` | `RevINNorm` | 时序基础 / 可逆实例归一化 |
| 07 | `07_bucketpackmask` | `BucketPackMask` | 工业数据 / 分桶打包与掩码生成 |
| 08 | `08_patchembedoverlap` | `PatchEmbedOverlap` | 工业数据 / 重叠分块嵌入打包 |
| 09 | `09_slidingwindowgather` | `SlidingWindowGather` | 时序基础 / 滑动窗口收集 |
| 10 | `10_bodysliceextract` | `BodySliceExtract` | 工业数据 / 体切片提取 |
| 11 | `11_sgemmfp16cube` | `SgemmFp16Cube` | 矩阵计算 / FP16 Cube 矩阵乘法 |
| 12 | `12_quantscalecalib` | `QuantScaleCalib` | 精度与量化 / 量化缩放校准 |
| 13 | `13_fft3dbatchcomplex` | `FFT3DBatchComplex` | 科学计算 / 3D 批量复数快速傅里叶变换 |
| 14 | `14_edgeindexcoalesce` | `EdgeIndexCoalesce` | 图计算 / 边索引归并去重 |

## 核心优化思路概述

- **单 Die 核群与异构调度**：针对 Ascend 910B 单 Die 架构（`<= 10 MIX_AIC_1_2` / `<= 20 AIV`）进行轻量级发射与零跨 Die 同步设计，消除多波次串行开销。
- **I-Cache 4KB 零跨页紧凑布局**：对高频小中核采用紧凑 ELF `.text` 分页排布与叶核内联，显著降低冷态指令缓存缺失。
- **UB Bank 零冲突与多槽流水线**：结合异步 `MTE2 -> V/Cube -> MTE3` 双缓冲/多槽循环队列、对齐突发搬运（`copy_gm_to_ubuf_align_*`）与低开销同步事件（`EVENT_ID0..3`），充分隐藏访存与计算延迟。
- **高精度向量与 Cube 融合**：在矩阵乘法、张量积、FFT 及球谐/径向基计算中结合 FMA / `vmla` / 数值稳定规约与 Cube-AIV 流水线协同，兼顾端到端性能与精度。

## 编译与运行

在已配置 CANN 环境的昇腾 910B 机器上，进入任意算子目录执行：

```bash
cd 01_neighborlistpbcfixedk
bash run.sh
```
