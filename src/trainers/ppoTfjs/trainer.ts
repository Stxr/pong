import * as tf from '@tensorflow/tfjs';
import {
  PpoTfjsAgent,
  RuleBasedAgent,
  getBaselineProfile,
  normalizeObservation,
  type BaselineDifficulty,
  type DqnTfjsNetworkWeights
} from '../../agents';
import { PongEnv } from '../../core/pongEnv';
import type { Agent, PongAction, PongObservation } from '../../core/types';

const ACTIONS: PongAction[] = [-1, 0, 1];
const OBSERVATION_MEAN = [0.5, 0.5, 0.5, 0.5, 0, 0, 0.5, 0, 0];
const OBSERVATION_SCALE = [0.5, 0.5, 0.5, 0.5, 1, 1, 0.5, 0.5, 0.5];

interface RolloutItem {
  observation: number[];
  actionIndex: number;
  logProbability: number;
  reward: number;
  value: number;
  done: boolean;
  nextValue: number;
}

export interface PpoTfjsTrainingConfig {
  episodes: number;
  rolloutEpisodes: number;
  epochsPerUpdate: number;
  minibatchSize: number;
  learningRate: number;
  discountFactor: number;
  gaeLambda: number;
  clipRatio: number;
  entropyCoefficient: number;
  valueCoefficient: number;
  maxStepsPerEpisode: number;
  reportInterval: number;
  hiddenSize: number;
  winningScore: number;
  hitSpeedGain: number;
  opponentDifficulty: BaselineDifficulty;
}

export interface PpoTfjsEpisodeReport {
  episode: number;
  averageReward: number;
  averageSteps: number;
  wins: number;
  losses: number;
  updates: number;
}

export interface PpoTfjsTrainingResult extends PpoTfjsEpisodeReport {
  policy: {
    observationMean: number[];
    observationScale: number[];
    actor: DqnTfjsNetworkWeights;
    critic: DqnTfjsNetworkWeights;
  };
}

const DEFAULT_CONFIG: PpoTfjsTrainingConfig = {
  episodes: 12000,
  rolloutEpisodes: 24,
  epochsPerUpdate: 4,
  minibatchSize: 128,
  learningRate: 0.0003,
  discountFactor: 0.99,
  gaeLambda: 0.95,
  clipRatio: 0.2,
  entropyCoefficient: 0.01,
  valueCoefficient: 0.5,
  maxStepsPerEpisode: 24000,
  reportInterval: 96,
  hiddenSize: 128,
  winningScore: 7,
  hitSpeedGain: 0.0451,
  opponentDifficulty: 'hard'
};

export class PpoTfjsTrainer {
  readonly config: PpoTfjsTrainingConfig;
  private readonly opponent: Agent;
  private readonly actorNetwork: tf.Sequential;
  private readonly criticNetwork: tf.Sequential;
  private readonly actorOptimizer: tf.Optimizer;
  private readonly criticOptimizer: tf.Optimizer;
  private updateCount = 0;

  constructor(config: Partial<PpoTfjsTrainingConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    const baselineProfile = getBaselineProfile(this.config.opponentDifficulty);
    this.opponent = new RuleBasedAgent(baselineProfile.label, baselineProfile.agentOptions);
    this.actorNetwork = createNetwork(OBSERVATION_MEAN.length, this.config.hiddenSize, ACTIONS.length);
    this.criticNetwork = createNetwork(OBSERVATION_MEAN.length, this.config.hiddenSize, 1);
    this.actorOptimizer = tf.train.adam(this.config.learningRate);
    this.criticOptimizer = tf.train.adam(this.config.learningRate);
  }

  async train(onReport?: (report: PpoTfjsEpisodeReport) => void): Promise<PpoTfjsTrainingResult> {
    let episode = 0;
    let rewardAccumulator = 0;
    let stepAccumulator = 0;
    let wins = 0;
    let losses = 0;
    let windowEpisodes = 0;
    let latestReport: PpoTfjsEpisodeReport | null = null;

    while (episode < this.config.episodes) {
      const rollout = this.collectRollout();
      episode += rollout.episodes;
      rewardAccumulator += rollout.totalReward;
      stepAccumulator += rollout.totalSteps;
      wins += rollout.wins;
      losses += rollout.losses;
      windowEpisodes += rollout.episodes;

      this.optimizeRollout(rollout.items);
      this.updateCount += 1;

      const shouldReport = episode % this.config.reportInterval === 0 || episode >= this.config.episodes;
      if (shouldReport) {
        latestReport = {
          episode,
          averageReward: rewardAccumulator / windowEpisodes,
          averageSteps: stepAccumulator / windowEpisodes,
          wins,
          losses,
          updates: this.updateCount
        };
        onReport?.(latestReport);
        rewardAccumulator = 0;
        stepAccumulator = 0;
        wins = 0;
        losses = 0;
        windowEpisodes = 0;
        await yieldControl();
      }
    }

    if (!latestReport) throw new Error('PPO trainer produced no report');

    return {
      ...latestReport,
      policy: {
        observationMean: OBSERVATION_MEAN,
        observationScale: OBSERVATION_SCALE,
        actor: exportWeights(this.actorNetwork, this.config.hiddenSize, ACTIONS.length),
        critic: exportWeights(this.criticNetwork, this.config.hiddenSize, 1)
      }
    };
  }

  createAgent(name?: string): PpoTfjsAgent {
    return new PpoTfjsAgent({
      observationMean: OBSERVATION_MEAN,
      observationScale: OBSERVATION_SCALE,
      actor: exportWeights(this.actorNetwork, this.config.hiddenSize, ACTIONS.length)
    }, name);
  }

  loadPolicy(policy: { actor: DqnTfjsNetworkWeights; critic: DqnTfjsNetworkWeights }): void {
    setNetworkWeights(this.actorNetwork, policy.actor);
    setNetworkWeights(this.criticNetwork, policy.critic);
  }

  private collectRollout(): {
    items: RolloutItem[];
    episodes: number;
    totalReward: number;
    totalSteps: number;
    wins: number;
    losses: number;
  } {
    const items: RolloutItem[] = [];
    let episodes = 0;
    let totalReward = 0;
    let totalSteps = 0;
    let wins = 0;
    let losses = 0;

    while (episodes < this.config.rolloutEpisodes) {
      const env = new PongEnv({
        winningScore: this.config.winningScore,
        hitSpeedGain: this.config.hitSpeedGain
      });
      const baselineProfile = getBaselineProfile(this.config.opponentDifficulty);
      env.setPaddleSpeed('right', env.config.maxPaddleSpeed * baselineProfile.speedScale);
      this.opponent.reset?.();

      let observation = env.reset();
      let steps = 0;

      while (!env.getSnapshot().finished && steps < this.config.maxStepsPerEpisode) {
        const normalized = normalizeObservation(observation, OBSERVATION_MEAN, OBSERVATION_SCALE);
        const { actionIndex, logProbability, value } = this.sampleAction(normalized);
        const action = ACTIONS[actionIndex];
        const rightAction = this.opponent.act(env.getObservation('right'));
        const result = env.step(action, rightAction);
        const nextNormalized = normalizeObservation(result.observation, OBSERVATION_MEAN, OBSERVATION_SCALE);
        const nextValue = result.done ? 0 : this.predictValue(nextNormalized);
        const shapedReward = shapeReward(observation, result.observation, result.reward, result.info.scorer);

        items.push({
          observation: normalized,
          actionIndex,
          logProbability,
          reward: shapedReward,
          value,
          done: result.done,
          nextValue
        });

        totalReward += result.reward;
        observation = result.observation;
        steps += 1;
        totalSteps += 1;
      }

      const snapshot = env.getSnapshot();
      if (snapshot.winner === 'left') wins += 1;
      if (snapshot.winner === 'right') losses += 1;
      episodes += 1;
    }

    return { items, episodes, totalReward, totalSteps, wins, losses };
  }

  private sampleAction(normalizedObservation: number[]): { actionIndex: number; logProbability: number; value: number } {
    return tf.tidy(() => {
      const inputs = tf.tensor2d([normalizedObservation], [1, OBSERVATION_MEAN.length], 'float32');
      const logits = asTensor2D(this.actorNetwork.predict(inputs));
      const probabilities = tf.softmax(logits).dataSync();
      const sample = Math.random();
      let cumulative = 0;
      let actionIndex = probabilities.length - 1;

      for (let index = 0; index < probabilities.length; index += 1) {
        cumulative += probabilities[index];
        if (sample <= cumulative) {
          actionIndex = index;
          break;
        }
      }

      const valueTensor = asTensor2D(this.criticNetwork.predict(inputs));
      return {
        actionIndex,
        logProbability: Math.log(Math.max(probabilities[actionIndex], 1e-8)),
        value: valueTensor.dataSync()[0]
      };
    });
  }

  private predictValue(normalizedObservation: number[]): number {
    return tf.tidy(() => {
      const inputs = tf.tensor2d([normalizedObservation], [1, OBSERVATION_MEAN.length], 'float32');
      const value = asTensor2D(this.criticNetwork.predict(inputs));
      return value.dataSync()[0];
    });
  }

  private optimizeRollout(rollout: RolloutItem[]): void {
    const { advantages, returns } = computeAdvantages(rollout, this.config.discountFactor, this.config.gaeLambda);
    const normalizedAdvantages = normalizeAdvantages(advantages);
    const indices = [...rollout.keys()];

    for (let epoch = 0; epoch < this.config.epochsPerUpdate; epoch += 1) {
      shuffleInPlace(indices);
      for (let start = 0; start < indices.length; start += this.config.minibatchSize) {
        const batchIndices = indices.slice(start, start + this.config.minibatchSize);
        const batch = batchIndices.map((index) => rollout[index]);
        const batchAdvantages = batchIndices.map((index) => normalizedAdvantages[index]);
        const batchReturns = batchIndices.map((index) => returns[index]);

        tf.tidy(() => {
          const observations = tf.tensor2d(batch.map((item) => item.observation), [batch.length, OBSERVATION_MEAN.length], 'float32');
          const actions = tf.tensor1d(batch.map((item) => item.actionIndex), 'int32');
          const oldLogProbs = tf.tensor1d(batch.map((item) => item.logProbability), 'float32');
          const advantageTensor = tf.tensor1d(batchAdvantages, 'float32');
          const returnTensor = tf.tensor1d(batchReturns, 'float32');
          const actionMask = tf.tensor2d(batch.map((item) => toActionMask(item.actionIndex)), [batch.length, ACTIONS.length], 'float32');

          this.actorOptimizer.minimize(() => {
            const logits = asTensor2D(this.actorNetwork.predict(observations));
            const logProbabilities = tf.logSoftmax(logits);
            const chosenLogProbs = logProbabilities.mul(actionMask).sum(1);
            const ratio = chosenLogProbs.sub(oldLogProbs).exp();
            const unclipped = ratio.mul(advantageTensor);
            const clipped = ratio.clipByValue(1 - this.config.clipRatio, 1 + this.config.clipRatio).mul(advantageTensor);
            const entropy = tf.softmax(logits).mul(logProbabilities).sum(1).mean().neg();
            return tf.minimum(unclipped, clipped).mean().neg().sub(entropy.mul(this.config.entropyCoefficient)) as tf.Scalar;
          }, false);

          this.criticOptimizer.minimize(() => {
            const values = asTensor2D(this.criticNetwork.predict(observations)).reshape([batch.length]);
            return tf.losses.huberLoss(returnTensor, values).mean().mul(this.config.valueCoefficient) as tf.Scalar;
          }, false);

          actions.dispose();
        });
      }
    }
  }
}

function createNetwork(inputSize: number, hiddenSize: number, outputSize: number): tf.Sequential {
  return tf.sequential({
    layers: [
      tf.layers.dense({
        units: hiddenSize,
        inputShape: [inputSize],
        activation: 'relu',
        kernelInitializer: 'glorotUniform',
        biasInitializer: 'zeros'
      }),
      tf.layers.dense({
        units: outputSize,
        kernelInitializer: 'glorotUniform',
        biasInitializer: 'zeros'
      })
    ]
  });
}

function computeAdvantages(rollout: RolloutItem[], gamma: number, lambda: number): {
  advantages: number[];
  returns: number[];
} {
  const advantages = new Array<number>(rollout.length).fill(0);
  const returns = new Array<number>(rollout.length).fill(0);
  let gae = 0;

  for (let index = rollout.length - 1; index >= 0; index -= 1) {
    const item = rollout[index];
    const delta = item.reward + gamma * item.nextValue - item.value;
    gae = delta + gamma * lambda * (item.done ? 0 : gae);
    advantages[index] = gae;
    returns[index] = gae + item.value;
  }

  return { advantages, returns };
}

function normalizeAdvantages(values: number[]): number[] {
  const mean = values.reduce((sum, value) => sum + value, 0) / Math.max(1, values.length);
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / Math.max(1, values.length);
  const scale = Math.sqrt(variance + 1e-8);
  return values.map((value) => (value - mean) / scale);
}

function exportWeights(network: tf.Sequential, hiddenSize: number, outputSize: number): DqnTfjsNetworkWeights {
  const [hiddenKernel, hiddenBias, outputKernel, outputBias] = network.getWeights();

  return {
    inputSize: OBSERVATION_MEAN.length,
    hiddenSize,
    outputSize,
    hidden: {
      kernel: tensorToMatrix(hiddenKernel, OBSERVATION_MEAN.length, hiddenSize),
      bias: Array.from(hiddenBias.dataSync())
    },
    output: {
      kernel: tensorToMatrix(outputKernel, hiddenSize, outputSize),
      bias: Array.from(outputBias.dataSync())
    }
  };
}

function setNetworkWeights(network: tf.Sequential, weights: DqnTfjsNetworkWeights): void {
  network.setWeights([
    tf.tensor2d(flattenMatrix(weights.hidden.kernel), [weights.inputSize, weights.hiddenSize], 'float32'),
    tf.tensor1d(weights.hidden.bias, 'float32'),
    tf.tensor2d(flattenMatrix(weights.output.kernel), [weights.hiddenSize, weights.outputSize], 'float32'),
    tf.tensor1d(weights.output.bias, 'float32')
  ]);
}

function tensorToMatrix(tensor: tf.Tensor, rows: number, columns: number): number[][] {
  const values = Array.from(tensor.dataSync());
  return Array.from({ length: rows }, (_, rowIndex) =>
    values.slice(rowIndex * columns, (rowIndex + 1) * columns)
  );
}

function flattenMatrix(matrix: number[][]): number[] {
  return matrix.flatMap((row) => row);
}

function toActionMask(actionIndex: number): [number, number, number] {
  return [
    actionIndex === 0 ? 1 : 0,
    actionIndex === 1 ? 1 : 0,
    actionIndex === 2 ? 1 : 0
  ];
}

function shuffleInPlace<T>(values: T[]): void {
  for (let index = values.length - 1; index > 0; index -= 1) {
    const swapIndex = Math.floor(Math.random() * (index + 1));
    [values[index], values[swapIndex]] = [values[swapIndex], values[index]];
  }
}

function asTensor2D(value: tf.Tensor | tf.Tensor[]): tf.Tensor2D {
  if (Array.isArray(value)) throw new Error('Unexpected tensor array output');
  return value as tf.Tensor2D;
}

function yieldControl(): Promise<void> {
  return new Promise((resolve) => {
    if (typeof globalThis.requestAnimationFrame === 'function') {
      globalThis.requestAnimationFrame(() => resolve());
      return;
    }

    setTimeout(resolve, 0);
  });
}

function shapeReward(
  observation: PongObservation,
  nextObservation: PongObservation,
  baseReward: number,
  winner: 'left' | 'right' | null
): number {
  const beforeDistance = Math.abs(getPaddleCenter(observation) - observation.ballY);
  const afterDistance = Math.abs(getPaddleCenter(nextObservation) - nextObservation.ballY);
  const incoming = observation.ballVx < 0;
  const dangerBall = observation.ballX < 0.42;
  let shapedReward = baseReward;

  if (incoming) {
    shapedReward += (beforeDistance - afterDistance) * (dangerBall ? 2.5 : 1.3);
    if (afterDistance < 0.05) shapedReward += 0.08;
    if (dangerBall && afterDistance > 0.18) shapedReward -= 0.1;
  } else {
    const attackLaneBonus = observation.ballX > 0.55 ? Math.abs(nextObservation.ballY - 0.5) : 0;
    shapedReward += attackLaneBonus * 0.02;
  }

  if (winner === 'left') shapedReward += 8;
  if (winner === 'right') shapedReward -= 8;

  return shapedReward;
}

function getPaddleCenter(observation: PongObservation): number {
  const paddleHeightRatio = 124 / 720;
  return observation.selfY + paddleHeightRatio / 2;
}
