# 遗传算法训练说明

这份文档专门说明当前 Pong 工程里的遗传算法版本是怎么工作的、怎么训练、怎么加载结果，以及后续应该怎么继续迭代。

如果你要看当前新增的强化学习版本，另见 `docs/q-learning.md`。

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

当前每个个体由下面 9 个参数组成：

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
- `attackBias`
  - 当球已经接近己方球拍时，主动制造进攻击球角度的倾向强度。
- `attackWindow`
  - 在球离自己多近时，开始切换到“打角度”模式。
- `attackOffsetScale`
  - 希望把球打向上下角时，相对球中心偏移多少去触球。
- `attackOffsetBias`
  - 额外的固定偏移，用来让个体偏向上路或下路。

前 5 个参数更偏向防守和站位，后 4 个参数更偏向进攻和制造角度。

这些参数定义在 `ParameterizedRuleAgent` 里，训练本质上就是在搜索一组更优的参数。

## Baseline 难度

右侧 baseline 现在支持三档：

- `easy`
  - 更慢的球拍速度
  - 更大的死区
  - 更弱的速度预判
- `medium`
  - 默认难度
- `hard`
  - 更快的球拍速度
  - 更小的死区
  - 更强的速度预判

不是只靠速度区分难度。只调速度当然也能拉开差距，但差异会比较单薄；现在同时调了速度、追踪权重、死区和回中习惯，所以对手行为会更自然。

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

当前个体适应度已经改成明确的“赢球导向”，不再因为拖长回合而拿高分。

需要注意两件事：

- `PongEnv.step()` / `applyStep()` 返回的是单步 `reward`
  - 这个 reward 是按左侧策略视角定义的即时反馈
- `GeneticTrainer.evaluateGenome()` 最终比较的是整场比赛聚合后的 `fitness`
  - 它不是简单把每一步 reward 直接相加，而是额外加入胜负、分差和步数效率这类终局指标

主要由这几部分组成：

- 获胜奖励
  - 赢球大幅加分，输球大幅扣分
- 分差奖励
  - 赢得越多，加分越高
- 得失分奖励
  - 自己得分越多越好，对手得分越多惩罚越重
- 步数惩罚
  - 用越多步结束比赛，惩罚越大

核心目标现在是：

1. 先赢球
2. 再追求更大的分差
3. 再追求更少的比赛步数

这会让策略更接近“高效拿下比赛”，而不是“尽量把球打久”。

可以把两者理解成：

- `reward`
  - 环境每走一步时给出的局部反馈，适合 RL 之类按 step 学习的算法
- `fitness`
  - 遗传算法评估一个个体整场表现时用的总评分，适合比较“这一套参数整体强不强”

## 前端训练

页面里可以直接点 `Train Left GA`。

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

可以通过环境变量覆盖默认训练参数。现在脚本已经接入 `dotenv`，推荐做法是：

1. 复制 `.env.example` 为 `.env`
2. 在 `.env` 里修改训练参数
3. 直接运行 `npm run train:genetic`

例如：

```bash
cp .env.example .env
```

然后编辑 `.env`：

```bash
GENETIC_POPULATION=32
GENETIC_ELITE=8
GENETIC_MATCHES=30
GENETIC_GENERATIONS=40
GENETIC_OPPONENT=hard
```

如果你只是临时跑一次，也仍然可以直接在命令前面写环境变量：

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
- `GENETIC_OPPONENT`

其中 `GENETIC_OPPONENT` 支持：

- `easy`
- `medium`
- `hard`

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
    "averageRally": 22.4,
    "averageSteps": 812.6
  }
}
```

前端加载时只需要 `genome`，其余字段主要用于记录训练背景和结果。

## 页面加载训练结果

当前页面支持两种方式：

1. `Load Latest`
   - 当前选择 `Genetic model` 时，会读取 `public/models/genetic-latest.json`
2. `Import JSON`
   - 手动导入任意保存过的模型文件

导入逻辑现在会自动识别 GA 模型还是 Q-learning 模型。
如果加载的是 GA 结果，策略会自动切到 `Genetic model`。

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

如果你想让目标更偏向“快速碾压对手”：

- 提高胜利 bonus
- 提高分差权重
- 提高步数惩罚
- 提高对手得分惩罚

## 常见现象

### `wins` 很低但 fitness 还不错

这通常意味着它虽然没有稳定赢球，但分差、失分控制或比赛效率比其他个体略好。现在这类情况会比旧版少很多，因为胜负本身已经被大幅加权。

### 训练结果每次都差很多

遗传算法本身带随机性。可以：

- 提高 `evaluationMatches`
- 固定随机种子
- 增加代数

### 浏览器里训练时页面卡顿

这是正常的。浏览器模式主要用于演示和调试；正式训练请优先使用后台脚本。

## 下一步推荐

如果你想继续把这个工程做扎实，建议按这个顺序推进：

1. 输出每代日志到 `json/csv`
2. 增加 benchmark 脚本
3. 固定随机种子
4. 支持多个基线对手
5. 固定随机种子，提升实验可复现性

这样你就不只是“能跑 GA”，而是在逐步搭一个真正可以做实验的训练框架。
