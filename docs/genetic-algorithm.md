# 遗传算法训练说明

这份文档专门说明当前 Pong 工程里的遗传算法版本是怎么工作的、怎么训练、怎么加载结果，以及后续应该怎么继续迭代。

## 目标

当前遗传算法的目标不是直接训练一个神经网络，而是优化一组“参数化规则策略”的参数，让左侧球拍在对抗固定右侧基线时表现更好。

这条路线很适合学习：

- 什么是 fitness
- 什么是种群、选择、交叉、变异
- 为什么 reward / fitness 设计会决定 agent 学到什么
- 为什么“平均表现提升”不一定等于“稳定赢球”

## 当前工程结构

- `src/agents/ruleBasedAgent.ts`
  - `RuleBasedAgent`: 固定规则基线
  - `ParameterizedRuleAgent`: 带可训练基因参数的策略
- `src/trainers/genetic/trainer.ts`
  - 种群初始化
  - 个体评估
  - 锦标赛选择
  - 交叉与变异
- `src/trainers/genetic/model.ts`
  - 模型参数保存格式
  - 模型参数解析
- `scripts/train-genetic.ts`
  - Node 侧后台训练入口
- `src/app.ts`
  - 页面中的训练按钮和模型加载入口

## 基因定义

当前每个个体由下面 5 个参数组成：

- `deadZone`
  - 死区阈值。目标偏差很小的时候不移动，减少抖动。
- `trackingWeight`
  - 追球位置误差的权重。值越大，越积极追着球跑。
- `velocityWeight`
  - 对球纵向速度的补偿。值越大，越会“预判”球的移动趋势。
- `homeBias`
  - 当球远离自己时，回到预设站位的倾向。
- `homeTarget`
  - 回中目标位置，范围是归一化后的球场高度比例。

这些参数定义在 `ParameterizedRuleAgent` 里，训练本质上就是在搜索一组更优的参数。

## 算法流程

每一代训练都会做这几步：

1. 随机生成或继承一批候选体
2. 让每个候选体和固定基线对手对战若干场
3. 计算每个候选体的 fitness
4. 直接保留最好的精英个体
5. 对剩余位置执行：
   - 锦标赛选择
   - 交叉
   - 变异
6. 形成下一代，继续迭代

当前实现采用的是：

- 精英保留
- 3 选 1 锦标赛选择
- 均匀交叉
- 连续值随机扰动变异

## Fitness 组成

当前个体适应度主要由几部分组成：

- 环境逐步 reward
- 成功击球奖励
- 丢分 / 得分影响
- 最终分差
- 回合长度奖励
- 获胜 bonus

这意味着当前策略可能学到：

- 更会接球
- 更会拖长回合
- 更少犯错

但未必立刻学到“稳定赢球”。

如果你看到：

```txt
wins=0/5
bestFitness=20+
```

这并不矛盾。它通常说明当前 fitness 更奖励“活得久、能回球”，而不是“把对手打死”。

## 前端训练

页面里可以直接点 `Train GA`。

作用：

- 在浏览器里跑一版较轻量的遗传算法
- 实时显示每代结果
- 训练结束后自动把最佳个体挂到左侧策略

这个模式适合：

- 观察算法是否在进化
- 快速验证 fitness 是否合理
- 感受参数变化对策略行为的影响

它不适合长时间重训练，因为浏览器主线程仍然要兼顾渲染。

## 后台训练

推荐正式训练使用 Node 侧脚本：

```bash
npm run train:genetic
```

这个脚本会：

- 在后台 headless 环境里训练
- 按默认配置运行较多代数和评估局数
- 把最佳模型保存到磁盘

默认输出：

- `artifacts/genetic/latest.json`
- `public/models/genetic-latest.json`

其中：

- `artifacts/` 用于保留训练产物
- `public/models/` 用于页面直接加载

## 后台训练参数

可以通过环境变量覆盖默认训练参数：

```bash
GENETIC_POPULATION=32 \
GENETIC_ELITE=8 \
GENETIC_MATCHES=30 \
GENETIC_GENERATIONS=40 \
npm run train:genetic
```

支持的变量：

- `GENETIC_POPULATION`
- `GENETIC_ELITE`
- `GENETIC_MUTATION_RATE`
- `GENETIC_MUTATION_SCALE`
- `GENETIC_MATCHES`
- `GENETIC_GENERATIONS`
- `GENETIC_MAX_STEPS`

## 模型文件格式

训练结果保存为 JSON，结构大致如下：

```json
{
  "algorithm": "genetic-rule-agent",
  "version": 1,
  "createdAt": "2026-03-18T18:08:00.483Z",
  "genome": {
    "deadZone": 0.01,
    "trackingWeight": 1.8,
    "velocityWeight": 0.2,
    "homeBias": 0.1,
    "homeTarget": 0.5
  },
  "config": {
    "populationSize": 24,
    "eliteCount": 6,
    "mutationRate": 0.35,
    "mutationScale": 0.16,
    "evaluationMatches": 20,
    "generations": 30,
    "maxStepsPerMatch": 3600
  },
  "report": {
    "generation": 30,
    "bestFitness": 25.1,
    "averageFitness": 14.8,
    "wins": 9,
    "averageRally": 22.4
  }
}
```

前端加载时只需要 `genome`，其余字段主要用于记录训练背景和结果。

## 页面加载训练结果

当前页面支持两种方式：

1. `Load Latest Model`
   - 直接读取 `public/models/genetic-latest.json`
2. `Import Model JSON`
   - 手动导入任意保存过的模型文件

加载成功后，左侧策略会自动切到 `Genetic best`。

## 参数调优建议

如果你想先看到更明显的“赢球”提升，推荐优先调这些：

- 增大 `GENETIC_MATCHES`
  - 降低单次评估偶然性
- 增大 `GENETIC_GENERATIONS`
  - 给搜索更多迭代空间
- 适当增加 `GENETIC_POPULATION`
  - 增加搜索多样性

如果你想避免策略抖动或发疯：

- 降低 `mutationScale`
- 降低 `mutationRate`
- 收紧基因范围

如果你想让目标更偏向“赢球”而不是“拖回合”：

- 调整 fitness 设计
- 降低回合长度奖励
- 提高胜利 bonus
- 提高分差权重

## 常见现象

### `wins=0/5` 但 `bestFitness` 是正数

说明当前 fitness 仍然更奖励“会接球”和“少失误”，不一定代表稳定赢球。

### 训练结果每次都差很多

遗传算法本身带随机性。可以：

- 提高 `evaluationMatches`
- 固定随机种子
- 增加代数

### 浏览器里训练时页面卡顿

这是正常的。浏览器模式主要用于演示和调试；正式训练请优先使用后台脚本。

## 下一步推荐

如果你想继续把这个工程做扎实，建议按这个顺序推进：

1. 给 fitness 增加更明确的“赢球导向”
2. 输出每代日志到 `json/csv`
3. 增加 benchmark 脚本
4. 支持多个基线对手
5. 固定随机种子，提升实验可复现性

这样你就不只是“能跑 GA”，而是在逐步搭一个真正可以做实验的训练框架。
