# 基于组内残差模式的样本动态加权设计

本文档用于记录下一轮 LightGBM 训练框架的样本权重设计。当前阶段只讨论论文 DoubleEnsemble 启发下的 **Easy / Hard / Noisy 三类残差模式**，并结合题目给出的 Normal / Extreme 先验标签进行组内比较。

本阶段暂不考虑 Normal 与 Extreme 之间的整体权重分配，也不构建 Normal 模型与 Extreme 模型。

## 1. 设计目标

比赛最终要求对每一行输出两个收益预测信号：

```text
Ret5 signal
Ret60 signal
```

并分别在四个子集上评估 IC：

```text
normal  × Ret5
normal  × Ret60
extreme × Ret5
extreme × Ret60
```

因此，当前模型结构仍采用统一模型：

```text
LightGBM_Ret5  : factors -> Ret5 signal
LightGBM_Ret60 : factors -> Ret60 signal
```

Normal / Extreme 标签只在训练阶段使用，用于辅助判断样本残差模式；预测阶段不依赖真实 Normal / Extreme 标签。

## 2. 核心问题

如果直接用全局残差划分样本难度，会出现系统性偏差：

```text
Extreme 样本的收益和残差天然更大
Normal 样本的收益和残差天然更小
```

因此，全局残差分桶容易误判：

```text
Extreme -> 高残差 -> 被误认为 Noisy
Normal  -> 低残差 -> 被误认为 Easy
```

这会导致模型错误地降低 Extreme 样本权重，同时忽略 Normal 中真正有信息量的困难样本。

解决方法是：在每个 regime 内部独立比较残差。

```text
Normal 内部划分 Easy / Hard / Noisy
Extreme 内部划分 Easy / Hard / Noisy
```

## 3. 样本象限

当前训练样本被划分为 2 × 3 结构：

```text
Normal  × Easy
Normal  × Hard
Normal  × Noisy
Extreme × Easy
Extreme × Hard
Extreme × Noisy
```

其中 Normal / Extreme 来自题目提供的 `extreme_intervals`：

```text
若样本 index 落入任意 extreme interval 闭区间，则为 Extreme
否则为 Normal
```

Easy / Hard / Noisy 来自第一阶段模型的样本残差，但必须在同一 regime 内部分位比较。

## 4. 残差信号来源

不建议直接使用模型在训练集上的 in-sample 残差，因为这会混入训练拟合程度，容易过拟合。

推荐使用时间外推残差：

```text
用较早时间段训练第一阶段模型
预测较晚时间段
用预测误差计算 residual
```

更完整的版本可以使用 walk-forward / OOF 残差：

```text
fold 1: 用第 1 段训练，预测第 2 段
fold 2: 用第 1-2 段训练，预测第 3 段
fold 3: 用第 1-3 段训练，预测第 4 段
...
```

残差定义：

```text
residual = abs(prediction - target)
```

Ret5 和 Ret60 应分别计算残差与权重，因为两个预测周期的噪声结构不同。

## 5. 分组粒度

样本难度分桶建议按以下粒度独立计算：

```text
dataset × target × regime
```

也就是说：

```text
dataset1 的 Ret5 Normal 样本单独分桶
dataset1 的 Ret5 Extreme 样本单独分桶
dataset1 的 Ret60 Normal 样本单独分桶
dataset1 的 Ret60 Extreme 样本单独分桶
dataset2 同理
...
```

这样可以避免不同 dataset、不同预测周期、不同 regime 的残差尺度互相污染。

## 6. 三类残差模式

### 6.1 Easy 样本

组内残差最低的一部分样本。

含义：

```text
模型已经较容易拟合，继续提高权重的边际价值较低。
```

处理：

```text
适度降权
```

注意：Easy 不等于无用。特别是在 Extreme 内部，Easy 样本可能代表清晰趋势行情，因此不应大幅降权。

### 6.2 Hard 样本

组内残差中等偏高，但不是极端最高的一部分样本。

含义：

```text
模型尚未充分拟合，但可能存在可学习结构。
```

处理：

```text
适度升权
```

这是 DoubleEnsemble 思想中最重要的一类样本。模型应重点关注“难但可学习”的样本，而不是所有高残差样本。

### 6.3 Noisy 样本

组内残差最高的一小部分样本。

含义：

```text
可能是突发事件、标签噪声、不可预测扰动，继续拟合容易过拟合。
```

处理：

```text
明显降权
```

注意：Noisy 只能是候选判断，不应假设所有最高残差样本都必然是噪声。因此权重要保守，不能降到接近 0。

## 7. 初始分桶规则

推荐使用组内残差分位数进行分桶：

```text
0%   - 20%   : Easy
20%  - 80%   : Middle
80%  - 95%   : Hard
95%  - 100%  : Noisy
```

其中 Middle 样本保持原权重。

采用四段而不是三段，是为了避免把所有高残差样本都归为 Noisy。金融数据里，中高残差样本可能正是有价值的复杂结构。

## 8. 初始权重建议

当前阶段使用保守权重，不做激进调整。

Normal 组内：

```text
Easy   : 0.75
Middle : 1.00
Hard   : 1.15
Noisy  : 0.60
```

Extreme 组内：

```text
Easy   : 0.90
Middle : 1.00
Hard   : 1.25
Noisy  : 0.55
```

Extreme Hard 权重略高，是因为极端行情下的可学习困难样本可能对 extreme IC 更关键。

Extreme Easy 不大幅降权，是因为清晰趋势型 extreme 样本仍可能提供有效信号。

最终权重建议做裁剪：

```text
final_weight = clip(final_weight, 0.5, 1.4)
```

这样即使残差分桶存在误判，也不会严重破坏训练分布。

由于当前阶段暂不调整 Normal 与 Extreme 的组间有效权重，每个 `dataset × target × regime` 分组内部的 Easy / Middle / Hard / Noisy 权重会先归一化到组内均值约为 1，然后再做全局裁剪。

## 9. 与组间权重的关系

当前版本暂不调整 Normal 与 Extreme 的整体有效比例。

也就是说，本设计只改变组内权重形状：

```text
Normal 内部：Easy / Middle / Hard / Noisy 相对调整
Extreme 内部：Easy / Middle / Hard / Noisy 相对调整
```

不做：

```text
强制 normal : extreme = 某个比例
```

这可以隔离变量，方便判断“三类残差模式加权”本身是否有效。

## 10. 训练流程建议

第一阶段：

```text
训练当前统一 LightGBM baseline
获得时间外推预测
计算 residual
```

第二阶段：

```text
按 dataset × target × regime 分组
在每组内部按 residual 分位数划分 Easy / Middle / Hard / Noisy
生成 Ret5 权重与 Ret60 权重
分别训练第二阶段 Ret5 / Ret60 LightGBM
```

最终可选两种输出方式：

```text
方案 A：只使用第二阶段模型
方案 B：第一阶段模型与第二阶段模型平均
```

初始建议使用方案 B：

```text
final_pred = 0.5 * pred_stage1 + 0.5 * pred_stage2
```

原因是第二阶段权重存在误判风险，模型平均更稳。

## 11. 验证指标

每次实验必须报告：

```text
normal_Ret5_IC
normal_Ret60_IC
extreme_Ret5_IC
extreme_Ret60_IC
```

同时报告：

```text
mean_ic = 四项 IC 均值
min_ic  = 四项 IC 最小值
```

如果 mean_ic 上升但 min_ic 明显下降，说明模型可能牺牲了某类行情，不应直接接受。

重点关注：

```text
normal_Ret60_IC 是否改善
extreme_Ret5_IC / extreme_Ret60_IC 是否没有明显坍塌
```

## 12. 风险与约束

主要风险：

```text
残差分桶本身可能不稳定
第一阶段模型偏差会传递到第二阶段权重
固定验证集可能被调参过拟合
Extreme 样本较少时，组内分位数可能波动较大
```

对应约束：

```text
使用时间外推残差，避免 in-sample 残差
权重调整幅度保守
每个分组样本数过少时回退为 Middle 权重
只根据四项 IC 和 min_ic 决定是否保留
```

## 13. 暂不实现的内容

当前阶段不实现：

```text
Normal / Extreme 两个专家模型
预测阶段的 regime gating
Normal 与 Extreme 组间目标比例调权
完整 DoubleEnsemble 的多轮 loss trajectory 记录
基于真实 extreme 标签的线上硬切换
```

这些内容可以作为后续进阶方向，但不纳入本轮代码重构。

## 14. 当前结论

本方案的核心是：

```text
利用题目给出的 Normal / Extreme 标签做组内尺度校准；
利用第一阶段模型的时间外推残差识别 Easy / Hard / Noisy；
通过保守权重调整，让模型更关注可学习的困难样本，减少对纯噪声和冗余样本的拟合。
```

它既利用了比赛提供的 extreme 标签，又不依赖线上不可获得的真实 regime 标签，因此符合最终提交约束。
