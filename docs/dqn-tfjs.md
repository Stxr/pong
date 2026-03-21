# tfjs Double DQN 训练说明

这是一条和现有手写 DQN 并行存在的对比实现。

当前目标：

- 保留现有 TypeScript 环境与 `PongEnv`
- 引入 `TensorFlow.js` 作为数值和模型运行时
- 做一版独立的 `Double DQN` 训练、benchmark 和前端加载链路

这版实现特点：

- 独立目录：`src/trainers/dqnTfjs/`
- 独立模型格式：`algorithm = dqn-tfjs-pong-agent`
- 独立产物路径：`artifacts/dqn-tfjs/latest.json`、`public/models/dqn-tfjs-latest.json`
- 独立命令：`npm run train:dqn-tfjs`、`npm run benchmark:dqn-tfjs`

默认实现包含：

- online network / target network
- Double DQN target
- replay buffer
- epsilon-greedy
- Huber loss
- soft target update

训练：

```bash
npm run train:dqn-tfjs
```

benchmark：

```bash
npm run benchmark:dqn-tfjs
```

常用环境变量：

- `DQN_TFJS_EPISODES`
- `DQN_TFJS_LR`
- `DQN_TFJS_GAMMA`
- `DQN_TFJS_EPSILON_START`
- `DQN_TFJS_EPSILON_END`
- `DQN_TFJS_EPSILON_DECAY`
- `DQN_TFJS_MAX_STEPS`
- `DQN_TFJS_REPORT_INTERVAL`
- `DQN_TFJS_REPLAY_CAPACITY`
- `DQN_TFJS_BATCH_SIZE`
- `DQN_TFJS_WARMUP_STEPS`
- `DQN_TFJS_TRAIN_INTERVAL`
- `DQN_TFJS_HIDDEN_SIZE`
- `DQN_TFJS_TAU`
- `DQN_TFJS_WINNING_SCORE`
- `DQN_TFJS_HIT_SPEED_GAIN`
- `DQN_TFJS_OPPONENT`
- `DQN_TFJS_BENCHMARK_MATCHES`
- `DQN_TFJS_BENCHMARK_MAX_STEPS`
- `DQN_TFJS_BENCHMARK_DIFFICULTIES`
