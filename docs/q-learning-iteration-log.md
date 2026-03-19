# Q-learning 迭代记录

这份文档记录当前 Pong 工程里第一版 `tabular Q-learning` 的实际尝试过程，重点不是“它应该怎么工作”，而是“这次实验里遇到了哪些阻碍、做了哪些修正、最后得到什么结论”。

## 目标

这轮工作的目标原本是：

1. 先让左侧 Q-learning agent 能稳定打赢 `easy`
2. 再尝试至少打赢 `medium`
3. 如果可能，再继续逼近 `hard`

最终结果没有达到第 2 步，所以这份记录也会明确写下失败点。

## 过程概览

这轮迭代依次做了这些事：

1. 增加最小可运行的 `tabular Q-learning` 训练器、模型格式和前端入口
2. 增加 Node 侧训练脚本 `scripts/train-q-learning.ts`
3. 增加 benchmark 脚本 `scripts/benchmark-q-learning.ts`
4. 把训练参数接入 `.env`
5. 把固定对手训练改成课程训练 `easy -> medium -> hard`
6. 调粗状态分桶，降低状态空间爆炸
7. 增加 reward shaping，让 agent 更积极对准来球
8. 重新训练并做 benchmark

## 遇到的阻碍与处理

### 1. 命令行环境变量没有生效

问题：

- 训练脚本最初使用 `loadDotenv({ override: true })`
- 这会导致命令行传入的环境变量被 `.env` 里的值反向覆盖
- 结果就是临时调参看起来“能传”，实际没生效

处理：

- 把 `scripts/train-q-learning.ts` 和 `scripts/train-genetic.ts` 都改成 `loadDotenv()`
- 让命令行变量优先，`.env` 只提供默认值

结果：

- 后续临时改 `Q_LEARNING_STAGE_EPISODES`、`Q_LEARNING_OPPONENT_SEQUENCE` 时都能正确生效

### 2. 从 `medium` 或 `hard` 直接起训效果很差

问题：

- tabular Q-learning 从随机策略直接面对 `medium` / `hard` 时，前期几乎只能持续失分
- reward 大多是负值，学习信号太弱

处理：

- 增加 `Q_LEARNING_OPPONENT_SEQUENCE`
- 增加 `Q_LEARNING_STAGE_EPISODES`
- 默认改成课程训练：

```bash
Q_LEARNING_OPPONENT_SEQUENCE=easy,easy,medium,medium,hard
Q_LEARNING_STAGE_EPISODES=4500
```

结果：

- agent 至少学会了更稳定地接球
- 在 `medium` / `hard` 上，后期开始大量出现“拖满步数”的对局

### 3. 状态空间太大，Q-table 很难重复命中

问题：

- 最早的 bucket 比较细
- 状态 key 过多，导致大量状态只访问少数几次
- Q 值难以形成稳定偏好

处理：

- 把默认 bucket 调粗
- 同时把 bucket 粒度接到 `.env`，方便继续实验

当前默认 bucket：

```bash
Q_LEARNING_BUCKET_SELF_Y=6
Q_LEARNING_BUCKET_OPPONENT_Y=6
Q_LEARNING_BUCKET_BALL_X=10
Q_LEARNING_BUCKET_BALL_Y=10
Q_LEARNING_BUCKET_BALL_VX=4
Q_LEARNING_BUCKET_BALL_VY=4
Q_LEARNING_BUCKET_SPEED_MULTIPLIER=3
```

结果：

- 状态重复命中率提升
- easy 阶段的学习速度比初版更好

### 4. agent 学会了防守，但不会转化成得分

问题：

- 训练中期开始，agent 明显更会接球了
- 但 benchmark 显示它主要是在把比赛拖成平局，而不是稳定赢球
- 说明它学会了“活下去”，但没有学会“制造有效进攻”

处理：

- 在 `src/trainers/qLearning/trainer.ts` 增加 reward shaping
- 对来球阶段加入“拍子中心更接近球”时的额外奖励
- 对危险区内距离过大加入轻度惩罚
- 对终局胜负增加额外 bonus / penalty

结果：

- easy 阶段更早出现胜场
- `medium` 和 `hard` 上从“持续输掉”变成“多数对局拖满最大步数”
- 但仍然没有转化成稳定得分

### 5. 缺少统一 benchmark，难以知道“到底有没有变强”

问题：

- 只看训练日志，很容易误判
- 平均 reward 变好，不代表胜率变好

处理：

- 新增 `scripts/benchmark-q-learning.ts`
- 直接对 `easy / medium / hard` 跑固定场次 benchmark

结果：

- 终于能把“看起来学到了”与“真的能赢球”区分开

## 本轮最终 benchmark

基于这轮完整训练产出的模型：

- 模型文件：`artifacts/q-learning/latest.json`
- benchmark 场次：每档 100 场

结果：

- `easy`
  - `wins=2 losses=7 draws=91`
  - `winRate=2.0%`
  - `avgScore=3.10-3.77`
- `medium`
  - `wins=0 losses=0 draws=100`
  - `winRate=0.0%`
  - `avgScore=0.62-2.45`
- `hard`
  - `wins=0 losses=0 draws=100`
  - `winRate=0.0%`
  - `avgScore=0.03-2.88`

## 结论

这轮实验的结论不是“Q-learning 不工作”，而是：

- 它已经足够验证工程闭环
- 也足够验证环境接口、模型导出和 benchmark 流程
- 但这版 `tabular Q-learning` 不足以在当前 Pong 环境里稳定打赢 `medium`

它当前做到的是：

- 会接更多球
- 会拖长回合
- 会减少快速失分

它没有做到的是：

- 主动制造高质量进攻
- 稳定把防守转成得分
- 在 `medium / hard` 上形成可持续胜率

## 为什么决定转向 DQN

继续堆 tabular Q-learning，大概率只会得到：

- 更高的平局率
- 更低的失误率
- 但不一定得到更高的胜率

原因是当前环境的状态组合已经偏复杂，而 tabular 方法对：

- 状态泛化
- 稀疏得分信号
- 更复杂的对抗节奏

都不够强。

因此，当前更合理的下一步是：

1. 保留这轮 Q-learning 代码、脚本和 benchmark
2. 把它作为 RL 基线
3. 在此基础上开始做 DQN

这样后续如果 DQN 表现也不理想，就能快速判断问题到底出在：

- 环境
- reward
- benchmark
- 还是模型本身
