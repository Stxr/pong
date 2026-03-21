# Pong Lab

一个适合学习强化学习、遗传算法和策略优化的 TypeScript Pong 工程骨架。

## 文档

- [遗传算法训练说明](./docs/genetic-algorithm.md)
- [Q-learning 训练说明](./docs/q-learning.md)
- [Q-learning 迭代记录](./docs/q-learning-iteration-log.md)
- [DQN 训练说明](./docs/dqn.md)
- [tfjs Double DQN 训练说明](./docs/dqn-tfjs.md)
- [PPO tfjs 训练说明](./docs/ppo-tfjs.md)
- [DQN 迭代记录](./docs/dqn-iteration-log.md)

## 为什么这次改造值得做

原项目把 UI、物理、输入和对手 AI 都写在一个 `index.html` 里，不利于继续做训练实验。现在已经拆成下面几层：

- `src/core/pongEnv.ts`: 训练环境核心，暴露 `reset()`、`step()`、`getObservation()`、`getSnapshot()`
- `src/core/renderer.ts`: 纯渲染层，只消费快照
- `src/agents/`: 放不同算法的策略包装器
- `src/trainers/genetic/`: 遗传算法训练器、种群评估和进化逻辑
- `src/trainers/qLearning/`: 基于离散状态的 tabular Q-learning 训练器和模型序列化
- `src/app.ts`: 浏览器演示入口，用于手玩和观察 agent 行为

## 为什么可以继续用 TypeScript

可以，而且很适合。

- 如果你的目标是理解算法和工程结构，TS 足够完成大部分实验
- 简单版 DQN、进化策略、遗传算法都可以先在 TS 里跑
- 等你想接成熟 RL 生态时，再把环境桥接到 Python 也不迟

建议顺序：

1. 先用 TS 写 `Rule-based` 和 `Random` baseline
2. 再写遗传算法，优化一组简单参数
3. 先实现一个离散状态版 Q-learning baseline
4. 最后如果你想用 Stable-Baselines3，再做 Python bridge

## 环境接口

左侧 agent 的标准训练流程：

```ts
const env = new PongEnv();
let observation = env.reset();

while (true) {
  const action = policy(observation);
  const enemyAction = enemyPolicy(env.getObservation('right'));
  const result = env.step(action, enemyAction);
  observation = result.observation;

  if (result.done) break;
}
```

默认奖励设计：

- 左侧得分：`+5`
- 左侧丢分：`-5`
- 左侧成功击球：`+1`
- 每步轻微惩罚：`-0.001`

## 下一步推荐

### 强化学习

- 当前已补一版最小可运行的 `tabular Q-learning`
- 状态来自 `PongObservation` 的离散分桶
- 动作为 `[-1, 0, 1]`
- 页面入口：点击 `Train Left RL`
- 后台训练：运行 `npm run train:q-learning`
- 模型产物：`artifacts/q-learning/latest.json` 与 `public/models/q-learning-latest.json`
- `.env` 默认走课程训练：`easy -> easy -> medium -> medium -> hard`
- 这版适合先验证 reward、状态设计和训练闭环；如果效果稳定，再往 DQN 升级
- DQN 第一版也已接入，但当前迭代记录显示它还没有稳定打赢 `hard`
- 新增一版独立的 `tfjs Double DQN` 对比实现，训练命令是 `npm run train:dqn-tfjs`
- 现在又新增了一条并行的 `tfjs PPO` 主线，训练命令是 `npm run train:ppo-tfjs`

### 遗传算法

- 定义一个参数化策略，例如 `targetBias`、`reactionWindow`、`deadZone`
- 每轮生成一批个体
- 用多局对战积分做 fitness
- 选择、交叉、变异后进入下一代
- 完整使用文档见 [docs/genetic-algorithm.md](./docs/genetic-algorithm.md)

当前已经补了一版最小可运行实现：

- 参数化策略基因：`deadZone`、`trackingWeight`、`velocityWeight`、`homeBias`、`homeTarget`
- 训练器：`GeneticTrainer`
- 页面入口：点击 `Train GA`，训练完成后可直接让左侧使用最佳基因策略
- 后台训练：运行 `npm run train:genetic`，会把最佳模型保存到 `artifacts/genetic/latest.json`
- 页面加载：可点击 `Load Latest Model` 加载 `public/models/genetic-latest.json`，也可手动导入 JSON 模型文件

前端现在支持两类模型：

- `Genetic model`
- `RL model`

`Load Latest` 会根据当前选中的模型类型加载对应的 latest 文件；`Import JSON` 会自动识别 GA 或 Q-learning 模型。

### 工程化

- 增加 `src/trainers/` 目录
- 增加训练日志和模型参数导出
- 增加 headless 模式，脱离 canvas 提高训练速度

## 运行

```bash
npm install
npm run dev
```

后台训练：

```bash
npm run train:genetic
npm run train:q-learning
npm run train:dqn-tfjs
npm run train:ppo-tfjs
```

也可以通过 `.env` 配置遗传训练参数：

```bash
cp .env.example .env
npm run train:genetic
```
