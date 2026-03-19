# DQN 迭代记录

这份文档记录当前 Pong 工程里第一版 DQN 的实际尝试过程，重点记录遇到的阻碍、调整过什么、哪些判断已经被证伪。

## 目标

目标非常明确：

- 不只是做一个“能跑”的 DQN
- 而是尽量把它推到能稳定赢 `hard`

截至当前，这个目标没有完成。

## 第一个阻碍：训练吞吐太低

最早版本的问题是：

- 每一步都执行一次 batch 更新
- batch 也偏大
- replay capacity 也比较大

结果：

- 训练日志很久都刷不出第一条
- 很难做快速迭代

处理：

- 增加 `trainInterval`
- 把更新频率改成“每 4 步一次”
- 缩小 replay 和 batch
- 缩短 warmup

结果：

- 训练吞吐显著改善
- 可以进入可迭代状态

## 第二个阻碍：`3600` 的步数上限会把长局硬截断

这个问题一开始没有完全显式化，但后面验证后基本确认了：

- `medium / hard` 下很多局不是分不出胜负
- 而是被 `maxSteps=3600` 截成了平局

验证方式：

- 把 benchmark 的 `maxSteps` 提高到 `12000 / 24000 / 48000`
- 观察 genetic teacher 的胜负变化

结果：

- 现有 genetic 模型在 `hard` 上：
  - `12000` 步时大多仍然平局
  - `24000` 步时可以出现真实胜负
  - `48000` 步时基本能打完一局

结论：

- DQN 和 benchmark 的 `maxSteps` 不能再用 `3600`
- 否则很多对局结果不可信

## 第三个阻碍：纯 DQN 从零探索时主要学会了“防守拖局”

纯 RL 训练时出现了和 tabular Q-learning 类似的问题：

- 平均 reward 会改善
- 快速失分会减少
- 但得分能力不明显

表现为：

- easy 阶段有时能出现少量胜场
- 但后期经常退化
- medium/hard 常常只是从“快速输掉”变成“拖得更久”

这说明它学会的是：

- 更好地对准来球
- 更少地送分

而不是：

- 更主动地制造得分

## 第四个阻碍：teacher 不够强，student 更弱

为了突破纯 RL 的慢探索问题，后面引入了 teacher 预训练。

teacher 选择：

- 继续训练后的 genetic model
- 目标是让 teacher 至少在 `hard` 上接近优势

teacher 实测：

- 在 `hard` 上，`maxSteps=24000` 时大约能达到：
  - `8 胜 / 4 负 / 38 平`（50 场）
- 说明它比最早版本更强
- 但还远没有达到“稳定碾压 hard”

这直接带来一个结论：

- teacher 最多只能给 DQN 一个“接近 hard 五五开”的上限起点
- 不能指望 student 靠蒸馏就直接稳定赢 hard

## 第五个阻碍：离线蒸馏存在明显闭环退化

后面加入了 behavior cloning 预训练：

- teacher 生成状态-动作数据
- student 用监督学习拟合 teacher 动作

做过的关键改动：

- 从朴素 SGD 改成 Adam
- 提高 hidden size
- 大幅增加 teacher epochs

观测到的现象：

- teacher agreement 从最早大约 `38%` 提升到：
  - `42%`
  - `55.8%`
  - `68.2%`
  - 更大网络下到过 `71.8%`

但 benchmark 结果仍然很差：

- 即使 agreement 接近 `70%`
- student 在闭环对局里仍然会快速退化
- 远远达不到 teacher 本身的水平

结论：

- 当前问题已经不只是“能不能把 teacher 动作分类对”
- 而是明显存在 covariate shift
- student 一旦在闭环里犯一点错，后续状态就偏离 teacher 数据分布，表现迅速崩掉

## 第六个阻碍：DAgger 也没有立刻解决闭环偏移

为了缓解闭环偏移，又加了 DAgger 风格的训练：

- 让 student 自己跑轨迹
- teacher 对 student 访问到的状态重新打标签
- 再继续做监督更新

结果：

- 这一步没有带来预期中的跃升
- 当前实验里，DAgger 的 agreement 甚至没有稳定超过“纯 teacher 蒸馏”的最好结果
- 说明当前 teacher、网络和监督目标的组合还不够强

## 当前 benchmark 结果

当前保存的 DQN 模型 benchmark 结果：

- benchmark 配置：
  - `matches=30`
  - `maxSteps=24000`

结果：

- `easy`
  - `wins=0 losses=30 draws=0`
  - `avgScore=2.33-7.00`
- `medium`
  - `wins=0 losses=30 draws=0`
  - `avgScore=0.00-7.00`
- `hard`
  - `wins=0 losses=30 draws=0`
  - `avgScore=0.00-7.00`

这说明：

- 当前 DQN 第一版还没有达到可交付水平
- 它也没有达到 teacher 水平

## 当前判断

到这里，已经可以比较明确地下判断：

1. 当前环境和评估脚本是能支撑 DQN 实验的
2. `maxSteps` 是真实影响结论的重要因素
3. 纯 RL 不够快
4. teacher imitation 有必要，但当前还不够
5. 当前最大的技术问题是闭环行为漂移，不是单纯的分类精度不够

## 下一步建议

如果继续把 DQN 推下去，最值得做的事情不是继续盲目加 episode，而是：

1. 继续增强 teacher
2. 对 teacher 做更强的 sequence-level imitation，而不是只做单步动作分类
3. 调整 reward，让“得分能力”比“单纯活下去”更重要
4. 尝试 Double DQN 或 n-step return
5. 如果还是不稳定，考虑直接做 imitation-first 的策略网络，而不是继续把所有目标都压在当前 DQN 上

## 当前状态

结论很直接：

- DQN 基础工程链路已经搭好
- 训练、保存、加载、benchmark 都已就位
- 也已经记录清楚主要阻碍
- 但“稳定赢 hard”这个目标，目前还没有完成
