# Q-learning 训练说明

这份文档说明当前 Pong 工程里的强化学习版本怎么工作、怎么训练、怎么保存模型，以及这条路线适合做到哪一步。

## 目标

当前实现的不是 DQN，而是离散状态的 `tabular Q-learning`。

它的目标不是直接追求最强表现，而是先验证三件事：

- `PongEnv` 的 `reset()` / `step()` 接口是否适合 RL
- 当前 reward 设计是否能驱动出正确行为
- 模型训练、保存、加载的闭环是否完整

如果这三件事成立，再往 DQN 或 PPO 升级才有意义。

## 当前工程结构

- `src/agents/qLearningAgent.ts`
  - `QLearningAgent`: 基于 Q-table 贪心选动作
  - `encodeObservation()`: 把连续观测离散成状态 key
- `src/trainers/qLearning/trainer.ts`
  - episode 训练循环
  - epsilon-greedy 探索
  - Q 值更新
- `src/trainers/qLearning/model.ts`
  - 模型保存格式
  - 模型解析
- `scripts/train-q-learning.ts`
  - Node 侧后台训练入口
- `src/app.ts`
  - 页面中的 `Train Left RL`
  - 页面中的 RL 模型加载和导入

## 状态与动作

动作空间沿用当前环境的离散动作：

- `-1`
  - 向上移动
- `0`
  - 保持不动
- `1`
  - 向下移动

状态来自 `PongObservation`，但不会直接拿连续值做 key，而是先做分桶：

- `selfY`
- `opponentY`
- `ballX`
- `ballY`
- `ballVx`
- `ballVy`
- `speedMultiplier`

默认 bucket 配置定义在 `QLearningTrainer` 里：

```ts
{
  selfY: 6,
  opponentY: 6,
  ballX: 10,
  ballY: 10,
  ballVx: 4,
  ballVy: 4,
  speedMultiplier: 3
}
```

分桶越细，状态空间越大，学习更慢但表达更丰富；分桶越粗，训练更快，但策略上限会更低。

## 算法流程

每个 episode 的流程是：

1. 重置环境
2. 读取左侧观测并离散化成状态
3. 用 epsilon-greedy 选择动作
4. 让右侧 baseline 同步行动
5. 调用 `env.step(leftAction, rightAction)`
6. 用单步 reward 更新 Q 值
7. 直到比赛结束或达到最大步数
8. 降低 epsilon，进入下一局

当前更新公式是标准 Q-learning：

```ts
Q(s, a) = Q(s, a) + lr * (reward + gamma * max_a' Q(s', a') - Q(s, a))
```

其中：

- `lr`
  - 学习率
- `gamma`
  - 折扣因子
- `epsilon`
  - 探索概率

## Reward 来源

Q-learning 直接使用 `PongEnv.step()` 返回的单步 `reward`。

当前默认 reward 是：

- 左侧得分：`+5`
- 左侧失分：`-5`
- 左侧击球：`+1`
- 每步轻微惩罚：`-0.001`

这和遗传算法不一样：

- RL 直接学习 step reward
- GA 比较整局聚合后的 fitness

所以一个常见现象是：

- reward 看起来在改善
- 但赢球率不一定马上同步上升

这通常说明 reward shaping 还有继续调整空间。

## 前端训练

页面里可以直接点 `Train Left RL`。

作用：

- 在浏览器主线程里跑一版较轻量的 Q-learning
- 实时显示 episode、epsilon、平均 reward、状态数
- 训练结束后自动把左侧策略切到 `RL model`

这个模式适合：

- 检查 reward 是否大致合理
- 快速确认 Q-table 是否在增长
- 观察模型导入导出是否通

它不适合正式长训，因为浏览器线程还要负责渲染。

## 后台训练

推荐正式训练使用 Node 侧脚本：

```bash
npm run train:q-learning
```

默认输出：

- `artifacts/q-learning/latest.json`
- `public/models/q-learning-latest.json`

其中：

- `artifacts/` 用来保留实验结果
- `public/models/` 让前端可以直接加载 latest

如果你的目标不是“先能跑通”，而是“至少打赢 medium，最好逼近 hard”，更推荐使用课程训练：

1. 先对 `easy` 学会基本接球和得分
2. 再把已有 Q-table 接着拿去打 `medium`
3. 最后再继续训练 `hard`

## 后台训练参数

可以通过环境变量覆盖默认配置，例如：

```bash
Q_LEARNING_EPISODES=8000 \
Q_LEARNING_LR=0.1 \
Q_LEARNING_GAMMA=0.98 \
Q_LEARNING_EPSILON_START=0.95 \
Q_LEARNING_EPSILON_END=0.03 \
Q_LEARNING_EPSILON_DECAY=0.9994 \
Q_LEARNING_WINNING_SCORE=7 \
Q_LEARNING_HIT_SPEED_GAIN=0.045 \
Q_LEARNING_OPPONENT_SEQUENCE=easy,medium,hard \
Q_LEARNING_STAGE_EPISODES=4000 \
npm run train:q-learning
```

支持的变量：

- `Q_LEARNING_EPISODES`
- `Q_LEARNING_LR`
- `Q_LEARNING_GAMMA`
- `Q_LEARNING_EPSILON_START`
- `Q_LEARNING_EPSILON_END`
- `Q_LEARNING_EPSILON_DECAY`
- `Q_LEARNING_MAX_STEPS`
- `Q_LEARNING_REPORT_INTERVAL`
- `Q_LEARNING_WINNING_SCORE`
- `Q_LEARNING_HIT_SPEED_GAIN`
- `Q_LEARNING_OPPONENT`
- `Q_LEARNING_OPPONENT_SEQUENCE`
- `Q_LEARNING_STAGE_EPISODES`

其中 `Q_LEARNING_OPPONENT` 支持：

- `easy`
- `medium`
- `hard`

`Q_LEARNING_OPPONENT_SEQUENCE` 使用逗号分隔，例如：

```bash
Q_LEARNING_OPPONENT_SEQUENCE=easy,medium,hard
```

如果设置了这个变量，脚本会按阶段训练，并把上一阶段得到的 Q-table 继续用于下一阶段。

如果你的目标是“至少赢 medium，再去碰 hard”，更实用的默认序列是：

```bash
Q_LEARNING_OPPONENT_SEQUENCE=easy,easy,medium,medium,hard
```

这样前两段先把基本接球和站位学稳，中间两段再把 medium 的节奏打熟，最后才尝试 hard。

除了训练局数，bucket 粒度也很关键。脚本现在支持通过环境变量覆盖：

- `Q_LEARNING_BUCKET_SELF_Y`
- `Q_LEARNING_BUCKET_OPPONENT_Y`
- `Q_LEARNING_BUCKET_BALL_X`
- `Q_LEARNING_BUCKET_BALL_Y`
- `Q_LEARNING_BUCKET_BALL_VX`
- `Q_LEARNING_BUCKET_BALL_VY`
- `Q_LEARNING_BUCKET_SPEED_MULTIPLIER`

对当前这类 tabular Q-learning 来说，先用更粗的 bucket 往往比盲目加 episode 更有效，因为状态更容易重复命中。

## 模型文件格式

训练结果保存为 JSON，结构大致如下：

```json
{
  "algorithm": "tabular-q-learning",
  "version": 1,
  "createdAt": "2026-03-19T03:15:00.000Z",
  "buckets": {
    "selfY": 6,
    "opponentY": 6,
    "ballX": 10,
    "ballY": 10,
    "ballVx": 4,
    "ballVy": 4,
    "speedMultiplier": 3
  },
  "qTable": {
    "5|6|7|9|2|4|1": [0.12, 0.03, -0.08]
  },
  "config": {
    "episodes": 18000,
    "learningRate": 0.08,
    "discountFactor": 0.985
  },
  "report": {
    "episode": 6000,
    "averageReward": 1.7,
    "averageSteps": 1240.4,
    "wins": 61,
    "losses": 39,
    "qStates": 18234
  }
}
```

前端加载时主要用到：

- `buckets`
- `qTable`

## 页面加载训练结果

当前页面支持两种方式：

1. `Load Latest`
   - 如果当前选中的是 `RL model`，会读取 `public/models/q-learning-latest.json`
2. `Import JSON`
   - 手动导入任意保存过的 RL 模型文件

导入逻辑会自动识别是 GA 模型还是 Q-learning 模型。

## 当前局限

这版 Q-learning 是刻意做成“最小可运行”的，所以有几个明显边界：

- 状态是离散分桶，不是神经网络
- 只能处理固定设计好的特征
- bucket 稍微变细，状态数就会快速膨胀
- 对高难度对手的泛化能力有限

所以它更像是：

- RL 工程骨架
- reward 调试器
- DQN 前的过渡基线

而不是最终方案。

## 调参建议

如果训练几乎没有进步，优先看这些：

- 降低对手难度到 `easy`
- 增加 `Q_LEARNING_EPISODES`
- 放慢 epsilon 衰减，让探索持续更久
- 减少 bucket 数量，先让状态更容易重复命中

如果策略明显发抖或来回乱动：

- 调低 `learningRate`
- 调粗 `selfY` / `ballY` 的分桶
- 重新审视 `idleStep` 惩罚是否过强

如果 reward 提升但赢球率不升：

- 说明 reward shaping 还不够贴近“赢比赛”
- 可以考虑提高得失分项权重，弱化无意义长回合奖励

## 下一步推荐

如果你要继续推进 RL，这个顺序最合理：

1. 先把 tabular Q-learning 跑到能稳定打过 `easy`
2. 加 benchmark 脚本，对不同模型统一评估
3. 固定随机种子，提高复现性
4. 再切到 DQN

这样你升级到 DQN 时，问题会更容易定位：是环境问题、reward 问题，还是模型问题。
