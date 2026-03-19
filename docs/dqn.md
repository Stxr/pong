# DQN 训练说明

这份文档说明当前 Pong 工程里的 DQN 版本做了什么、现在到什么阶段、以及为什么它还没有达到最终目标。

## 当前目标

当前 DQN 目标不是“先跑通一个网络”，而是：

1. 至少打赢 `medium`
2. 尽量稳定打赢 `hard`

目前第一版实现已经完成了：

- 两层 MLP Q-network
- experience replay
- target network
- epsilon-greedy
- headless 训练脚本
- benchmark 脚本
- genetic teacher 预训练
- DAgger 风格的 teacher 纠偏

但截至目前，仍然没有达到“稳定赢 hard”。

## 当前工程结构

- `src/agents/dqnAgent.ts`
  - DQN 模型推理
  - 观测向量化与归一化
- `src/trainers/dqn/trainer.ts`
  - DQN 训练循环
  - replay buffer
  - target network
  - Adam 更新
  - teacher behavior cloning
  - teacher DAgger
- `src/trainers/dqn/model.ts`
  - DQN 模型保存格式
  - DQN 模型解析
- `scripts/train-dqn.ts`
  - DQN 训练入口
- `scripts/benchmark-dqn.ts`
  - DQN benchmark 入口

## 网络结构

当前网络是一个最小可运行的 MLP：

- 输入维度：`9`
- 隐层宽度：默认可配，当前实验常用 `32` 或 `128`
- 输出维度：`3`

输出动作对应：

- `0 -> -1`
- `1 -> 0`
- `2 -> 1`

## 训练参数

当前 `.env` 里已经接入了 DQN 相关参数，包括：

- `DQN_EPISODES`
- `DQN_LR`
- `DQN_GAMMA`
- `DQN_EPSILON_START`
- `DQN_EPSILON_END`
- `DQN_EPSILON_DECAY`
- `DQN_MAX_STEPS`
- `DQN_REPORT_INTERVAL`
- `DQN_REPLAY_CAPACITY`
- `DQN_BATCH_SIZE`
- `DQN_WARMUP_STEPS`
- `DQN_TRAIN_INTERVAL`
- `DQN_TARGET_SYNC_INTERVAL`
- `DQN_HIDDEN_SIZE`
- `DQN_WINNING_SCORE`
- `DQN_HIT_SPEED_GAIN`
- `DQN_OPPONENT`
- `DQN_OPPONENT_SEQUENCE`
- `DQN_STAGE_EPISODES`

teacher 预训练相关：

- `DQN_TEACHER_MODEL`
- `DQN_TEACHER_EPISODES`
- `DQN_TEACHER_MAX_STEPS`
- `DQN_TEACHER_EPOCHS`
- `DQN_TEACHER_BATCH_SIZE`
- `DQN_TEACHER_LR`
- `DQN_TEACHER_OPPONENT`
- `DQN_TEACHER_DAGGER_ITERATIONS`
- `DQN_TEACHER_DAGGER_EPISODES`
- `DQN_TEACHER_DAGGER_EPOCHS`

benchmark 相关：

- `DQN_BENCHMARK_MATCHES`
- `DQN_BENCHMARK_MAX_STEPS`
- `DQN_BENCHMARK_DIFFICULTIES`

## 当前结论

截至当前版本：

- 纯 DQN 从零训练，会逐渐学会延长回合
- 但还没有形成稳定得分能力
- teacher 蒸馏能够提高动作一致率
- 但当前 teacher 本身也还没有稳定碾压 `hard`
- 即使 teacher agreement 提升到 `68%+`，student 在闭环对局里仍然会明显退化

所以当前 DQN 更像是：

- 已经接好完整工程链路
- 已经验证了训练与评估流程
- 但还没有解决闭环行为漂移和 hard 难度下的进攻转换

## 运行

训练：

```bash
npm run train:dqn
```

benchmark：

```bash
npm run benchmark:dqn
```

## 建议的下一步

如果继续推进 DQN，优先顺序建议是：

1. 引入更强 teacher 或更强 teacher 数据策略
2. 明确区分防守 reward 和得分 reward 的权重
3. 继续强化 imitation + RL 的混合训练
4. 如果仍然不稳定，考虑改成 Double DQN / n-step return

本轮更具体的实验过程和阻碍，见 `docs/dqn-iteration-log.md`。
