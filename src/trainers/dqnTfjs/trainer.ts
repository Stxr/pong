import * as tf from '@tensorflow/tfjs';
import {
  DqnTfjsAgent,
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

interface ReplayItem {
  observation: PongObservation;
  actionIndex: number;
  reward: number;
  nextObservation: PongObservation;
  done: boolean;
}

export interface DqnTfjsTrainingConfig {
  episodes: number;
  learningRate: number;
  discountFactor: number;
  epsilonStart: number;
  epsilonEnd: number;
  epsilonDecay: number;
  maxStepsPerEpisode: number;
  reportInterval: number;
  replayCapacity: number;
  batchSize: number;
  warmupSteps: number;
  trainInterval: number;
  hiddenSize: number;
  tau: number;
  winningScore: number;
  hitSpeedGain: number;
  opponentDifficulty: BaselineDifficulty;
}

export interface DqnTfjsEpisodeReport {
  episode: number;
  epsilon: number;
  totalReward: number;
  averageReward: number;
  averageSteps: number;
  wins: number;
  losses: number;
  replaySize: number;
}

export interface DqnTfjsTrainingResult extends DqnTfjsEpisodeReport {
  policy: {
    observationMean: number[];
    observationScale: number[];
    weights: DqnTfjsNetworkWeights;
  };
}

const DEFAULT_CONFIG: DqnTfjsTrainingConfig = {
  episodes: 12000,
  learningRate: 0.00035,
  discountFactor: 0.99,
  epsilonStart: 1,
  epsilonEnd: 0.05,
  epsilonDecay: 0.9996,
  maxStepsPerEpisode: 24000,
  reportInterval: 100,
  replayCapacity: 50000,
  batchSize: 128,
  warmupSteps: 3000,
  trainInterval: 4,
  hiddenSize: 128,
  tau: 0.01,
  winningScore: 7,
  hitSpeedGain: 0.045,
  opponentDifficulty: 'easy'
};

export class DqnTfjsTrainer {
  readonly config: DqnTfjsTrainingConfig;
  private readonly opponent: Agent;
  private readonly onlineNetwork: tf.Sequential;
  private readonly targetNetwork: tf.Sequential;
  private readonly optimizer: tf.Optimizer;
  private readonly replay: ReplayItem[] = [];
  private replayIndex = 0;
  private totalSteps = 0;

  constructor(config: Partial<DqnTfjsTrainingConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    const baselineProfile = getBaselineProfile(this.config.opponentDifficulty);
    this.opponent = new RuleBasedAgent(baselineProfile.label, baselineProfile.agentOptions);
    this.onlineNetwork = createNetwork(OBSERVATION_MEAN.length, this.config.hiddenSize, ACTIONS.length);
    this.targetNetwork = createNetwork(OBSERVATION_MEAN.length, this.config.hiddenSize, ACTIONS.length);
    this.targetNetwork.setWeights(this.onlineNetwork.getWeights().map((weight) => weight.clone()));
    this.optimizer = tf.train.adam(this.config.learningRate);
  }

  async train(onReport?: (report: DqnTfjsEpisodeReport) => void): Promise<DqnTfjsTrainingResult> {
    let epsilon = this.config.epsilonStart;
    let rewardAccumulator = 0;
    let stepAccumulator = 0;
    let wins = 0;
    let losses = 0;
    let windowEpisodes = 0;
    let latestReport: DqnTfjsEpisodeReport | null = null;

    for (let episode = 1; episode <= this.config.episodes; episode += 1) {
      const env = new PongEnv({
        winningScore: this.config.winningScore,
        hitSpeedGain: this.config.hitSpeedGain
      });
      const baselineProfile = getBaselineProfile(this.config.opponentDifficulty);
      env.setPaddleSpeed('right', env.config.maxPaddleSpeed * baselineProfile.speedScale);
      this.opponent.reset?.();

      let observation = env.reset();
      let totalReward = 0;
      let steps = 0;

      while (!env.getSnapshot().finished && steps < this.config.maxStepsPerEpisode) {
        const actionIndex = this.selectActionIndex(observation, epsilon);
        const action = ACTIONS[actionIndex];
        const rightAction = this.opponent.act(env.getObservation('right'));
        const result = env.step(action, rightAction);
        const shapedReward = shapeReward(observation, result.observation, result.reward, result.info.scorer);

        this.pushReplay({
          observation,
          actionIndex,
          reward: shapedReward,
          nextObservation: result.observation,
          done: result.done
        });

        totalReward += result.reward;
        observation = result.observation;
        steps += 1;
        this.totalSteps += 1;

        if (
          this.replay.length >= this.config.batchSize &&
          this.totalSteps >= this.config.warmupSteps &&
          this.totalSteps % this.config.trainInterval === 0
        ) {
          this.trainBatch();
          this.softUpdateTargetNetwork();
        }
      }

      const snapshot = env.getSnapshot();
      if (snapshot.winner === 'left') wins += 1;
      if (snapshot.winner === 'right') losses += 1;
      rewardAccumulator += totalReward;
      stepAccumulator += steps;
      windowEpisodes += 1;
      epsilon = Math.max(this.config.epsilonEnd, epsilon * this.config.epsilonDecay);

      const shouldReport = episode % this.config.reportInterval === 0 || episode === this.config.episodes;
      if (shouldReport) {
        latestReport = {
          episode,
          epsilon,
          totalReward,
          averageReward: rewardAccumulator / windowEpisodes,
          averageSteps: stepAccumulator / windowEpisodes,
          wins,
          losses,
          replaySize: this.replay.length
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

    if (!latestReport) {
      throw new Error('tfjs DQN trainer produced no report');
    }

    return {
      ...latestReport,
      policy: {
        observationMean: OBSERVATION_MEAN,
        observationScale: OBSERVATION_SCALE,
        weights: exportWeights(this.onlineNetwork, this.config.hiddenSize)
      }
    };
  }

  createAgent(name?: string): DqnTfjsAgent {
    return new DqnTfjsAgent({
      observationMean: OBSERVATION_MEAN,
      observationScale: OBSERVATION_SCALE,
      weights: exportWeights(this.onlineNetwork, this.config.hiddenSize)
    }, name);
  }

  loadPolicy(policy: { weights: DqnTfjsNetworkWeights }): void {
    setNetworkWeights(this.onlineNetwork, policy.weights);
    setNetworkWeights(this.targetNetwork, policy.weights);
  }

  private selectActionIndex(observation: PongObservation, epsilon: number): number {
    if (Math.random() < epsilon) {
      return Math.floor(Math.random() * ACTIONS.length);
    }

    const normalized = normalizeObservation(observation, OBSERVATION_MEAN, OBSERVATION_SCALE);
    const qValues = tf.tidy(() => {
      const inputs = tf.tensor2d([normalized], [1, OBSERVATION_MEAN.length], 'float32');
      const prediction = this.onlineNetwork.predict(inputs);
      const output = asTensor2D(prediction);
      return Array.from(output.dataSync());
    });

    let bestIndex = 0;
    for (let index = 1; index < qValues.length; index += 1) {
      if (qValues[index] > qValues[bestIndex]) bestIndex = index;
    }
    return bestIndex;
  }

  private pushReplay(item: ReplayItem): void {
    if (this.replay.length < this.config.replayCapacity) {
      this.replay.push(item);
      return;
    }

    this.replay[this.replayIndex] = item;
    this.replayIndex = (this.replayIndex + 1) % this.config.replayCapacity;
  }

  private trainBatch(): void {
    const batch = sampleReplay(this.replay, this.config.batchSize);
    const inputs = batch.map((item) => normalizeObservation(item.observation, OBSERVATION_MEAN, OBSERVATION_SCALE));
    const nextInputs = batch.map((item) => normalizeObservation(item.nextObservation, OBSERVATION_MEAN, OBSERVATION_SCALE));
    const actions = batch.map((item) => item.actionIndex);
    const rewards = batch.map((item) => item.reward);
    const dones = batch.map((item) => (item.done ? 1 : 0));

    tf.tidy(() => {
      const inputTensor = tf.tensor2d(inputs, [batch.length, OBSERVATION_MEAN.length], 'float32');
      const nextInputTensor = tf.tensor2d(nextInputs, [batch.length, OBSERVATION_MEAN.length], 'float32');
      const rewardTensor = tf.tensor1d(rewards, 'float32');
      const doneTensor = tf.tensor1d(dones, 'float32');
      const actionMask = tf.tensor2d(actions.map((actionIndex) => toActionMask(actionIndex)), [batch.length, ACTIONS.length], 'float32');

      const nextOnline = asTensor2D(this.onlineNetwork.predict(nextInputTensor));
      const nextActionIndices = Array.from(nextOnline.argMax(1).dataSync());
      const nextActionMask = tf.tensor2d(
        nextActionIndices.map((actionIndex) => toActionMask(actionIndex)),
        [batch.length, ACTIONS.length],
        'float32'
      );
      const nextTarget = asTensor2D(this.targetNetwork.predict(nextInputTensor));
      const nextTargetQ = nextTarget.mul(nextActionMask).sum(1);
      const targets = rewardTensor.add(
        tf.scalar(this.config.discountFactor).mul(tf.scalar(1).sub(doneTensor)).mul(nextTargetQ)
      );

      this.optimizer.minimize(() => {
        const predicted = asTensor2D(this.onlineNetwork.predict(inputTensor));
        const chosenQ = predicted.mul(actionMask).sum(1);
        return tf.losses.huberLoss(targets, chosenQ).mean() as tf.Scalar;
      }, false);
    });
  }

  private softUpdateTargetNetwork(): void {
    const tau = this.config.tau;
    const onlineWeights = this.onlineNetwork.getWeights();
    const targetWeights = this.targetNetwork.getWeights();
    const updated = onlineWeights.map((weight, index) =>
      tf.tidy(() => weight.mul(tau).add(targetWeights[index].mul(1 - tau)))
    );

    this.targetNetwork.setWeights(updated);
    updated.forEach((weight) => weight.dispose());
  }
}

function createNetwork(inputSize: number, hiddenSize: number, outputSize: number): tf.Sequential {
  const model = tf.sequential({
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

  return model;
}

function exportWeights(network: tf.Sequential, hiddenSize: number): DqnTfjsNetworkWeights {
  const [hiddenKernel, hiddenBias, outputKernel, outputBias] = network.getWeights();

  return {
    inputSize: OBSERVATION_MEAN.length,
    hiddenSize,
    outputSize: ACTIONS.length,
    hidden: {
      kernel: tensorToMatrix(hiddenKernel, OBSERVATION_MEAN.length, hiddenSize),
      bias: Array.from(hiddenBias.dataSync())
    },
    output: {
      kernel: tensorToMatrix(outputKernel, hiddenSize, ACTIONS.length),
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

function sampleReplay(replay: ReplayItem[], batchSize: number): ReplayItem[] {
  return Array.from({ length: batchSize }, () => replay[Math.floor(Math.random() * replay.length)]);
}

function toActionMask(actionIndex: number): [number, number, number] {
  return [
    actionIndex === 0 ? 1 : 0,
    actionIndex === 1 ? 1 : 0,
    actionIndex === 2 ? 1 : 0
  ];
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

function asTensor2D(value: tf.Tensor | tf.Tensor[]): tf.Tensor2D {
  if (Array.isArray(value)) {
    throw new Error('Unexpected tensor array output');
  }
  return value as tf.Tensor2D;
}
