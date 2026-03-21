# PPO tfjs 训练说明

这是一条和现有 Q-learning / DQN / Genetic 并行存在的 PPO 实现。

当前目标：

- 保留现有 TypeScript 与 `PongEnv`
- 用 `TensorFlow.js` 实现一版可训练、可 benchmark、可前端加载的 `categorical PPO`

目录与产物：

- 训练器：`src/trainers/ppoTfjs/`
- 命令：`npm run train:ppo-tfjs`、`npm run benchmark:ppo-tfjs`
- 模型：`artifacts/ppo-tfjs/latest.json`、`public/models/ppo-tfjs-latest.json`

当前实现包含：

- actor / critic MLP
- GAE
- clipped PPO objective
- entropy bonus
- value loss
- headless training
- benchmark 脚本

训练：

```bash
npm run train:ppo-tfjs
```

benchmark：

```bash
npm run benchmark:ppo-tfjs
```

常用环境变量：

- `PPO_TFJS_EPISODES`
- `PPO_TFJS_ROLLOUT_EPISODES`
- `PPO_TFJS_EPOCHS_PER_UPDATE`
- `PPO_TFJS_MINIBATCH_SIZE`
- `PPO_TFJS_LR`
- `PPO_TFJS_GAMMA`
- `PPO_TFJS_GAE_LAMBDA`
- `PPO_TFJS_CLIP_RATIO`
- `PPO_TFJS_ENTROPY_COEF`
- `PPO_TFJS_VALUE_COEF`
- `PPO_TFJS_MAX_STEPS`
- `PPO_TFJS_REPORT_INTERVAL`
- `PPO_TFJS_HIDDEN_SIZE`
- `PPO_TFJS_WINNING_SCORE`
- `PPO_TFJS_HIT_SPEED_GAIN`
- `PPO_TFJS_OPPONENT`
- `PPO_TFJS_BENCHMARK_MATCHES`
- `PPO_TFJS_BENCHMARK_MAX_STEPS`
- `PPO_TFJS_BENCHMARK_DIFFICULTIES`
