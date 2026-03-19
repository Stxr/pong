import {
  DqnAgent,
  RuleBasedAgent,
  getBaselineProfile,
  normalizeObservation,
  predictQValues,
  type BaselineDifficulty,
  type DqnNetworkWeights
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

export interface DqnTrainingConfig {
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
  targetSyncInterval: number;
  hiddenSize: number;
  winningScore: number;
  hitSpeedGain: number;
  opponentDifficulty: BaselineDifficulty;
}

export interface DqnEpisodeReport {
  episode: number;
  epsilon: number;
  totalReward: number;
  averageReward: number;
  averageSteps: number;
  wins: number;
  losses: number;
  replaySize: number;
}

export interface DqnTrainingResult extends DqnEpisodeReport {
  policy: {
    observationMean: number[];
    observationScale: number[];
    weights: DqnNetworkWeights;
  };
}

export interface DqnBehaviorCloningOptions {
  episodes: number;
  maxStepsPerEpisode: number;
  epochs: number;
  batchSize: number;
  learningRate: number;
  opponentDifficulty: BaselineDifficulty;
  winningScore: number;
  hitSpeedGain: number;
}

export interface DqnDaggerOptions {
  iterations: number;
  episodesPerIteration: number;
  maxStepsPerEpisode: number;
  epochsPerIteration: number;
  batchSize: number;
  learningRate: number;
  opponentDifficulty: BaselineDifficulty;
  winningScore: number;
  hitSpeedGain: number;
}

const DEFAULT_CONFIG: DqnTrainingConfig = {
  episodes: 12000,
  learningRate: 0.0009,
  discountFactor: 0.99,
  epsilonStart: 1,
  epsilonEnd: 0.05,
  epsilonDecay: 0.9996,
  maxStepsPerEpisode: 3600,
  reportInterval: 100,
  replayCapacity: 30000,
  batchSize: 64,
  warmupSteps: 1500,
  trainInterval: 4,
  targetSyncInterval: 400,
  hiddenSize: 32,
  winningScore: 7,
  hitSpeedGain: 0.045,
  opponentDifficulty: 'easy'
};

export class DqnTrainer {
  readonly config: DqnTrainingConfig;
  private readonly opponent: Agent;
  private onlineWeights: DqnNetworkWeights;
  private targetWeights: DqnNetworkWeights;
  private optimizerState: AdamState;
  private readonly replay: ReplayItem[] = [];
  private replayIndex = 0;
  private totalSteps = 0;
  private optimizationStep = 0;

  constructor(config: Partial<DqnTrainingConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    const baselineProfile = getBaselineProfile(this.config.opponentDifficulty);
    this.opponent = new RuleBasedAgent(baselineProfile.label, baselineProfile.agentOptions);
    this.onlineWeights = createNetwork(OBSERVATION_MEAN.length, this.config.hiddenSize, ACTIONS.length);
    this.targetWeights = cloneNetwork(this.onlineWeights);
    this.optimizerState = createAdamState(this.onlineWeights);
  }

  async train(onReport?: (report: DqnEpisodeReport) => void): Promise<DqnTrainingResult> {
    let epsilon = this.config.epsilonStart;
    let rewardAccumulator = 0;
    let stepAccumulator = 0;
    let wins = 0;
    let losses = 0;
    let windowEpisodes = 0;
    let latestReport: DqnEpisodeReport | null = null;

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
          if (this.totalSteps % this.config.targetSyncInterval === 0) {
            this.targetWeights = cloneNetwork(this.onlineWeights);
          }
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
      throw new Error('DQN trainer produced no report');
    }

    return {
      ...latestReport,
      policy: {
        observationMean: OBSERVATION_MEAN,
        observationScale: OBSERVATION_SCALE,
        weights: cloneNetwork(this.onlineWeights)
      }
    };
  }

  createAgent(name?: string): DqnAgent {
    return new DqnAgent({
      observationMean: OBSERVATION_MEAN,
      observationScale: OBSERVATION_SCALE,
      weights: cloneNetwork(this.onlineWeights)
    }, name);
  }

  loadPolicy(policy: { weights: DqnNetworkWeights }): void {
    this.onlineWeights = cloneNetwork(policy.weights);
    this.targetWeights = cloneNetwork(policy.weights);
    this.optimizerState = createAdamState(this.onlineWeights);
    this.optimizationStep = 0;
  }

  async pretrainWithTeacher(teacher: Agent, options: DqnBehaviorCloningOptions): Promise<{
    datasetSize: number;
    averageActionAgreement: number;
  }> {
    const dataset: Array<{ observation: PongObservation; actionIndex: number }> = [];
    const profile = getBaselineProfile(options.opponentDifficulty);
    const opponent = new RuleBasedAgent(profile.label, profile.agentOptions);

    for (let episode = 0; episode < options.episodes; episode += 1) {
      const env = new PongEnv({
        winningScore: options.winningScore,
        hitSpeedGain: options.hitSpeedGain
      });
      env.setPaddleSpeed('right', env.config.maxPaddleSpeed * profile.speedScale);
      teacher.reset?.();
      env.reset();

      let steps = 0;
      while (!env.getSnapshot().finished && steps < options.maxStepsPerEpisode) {
        const observation = env.getObservation('left');
        const teacherAction = teacher.act(observation);
        dataset.push({
          observation,
          actionIndex: actionToIndex(teacherAction)
        });
        env.step(teacherAction, opponent.act(env.getObservation('right')));
        steps += 1;
      }
    }

    for (let epoch = 0; epoch < options.epochs; epoch += 1) {
      const batch = sampleSupervised(dataset, options.batchSize);
      const gradients = zeroGradients(this.onlineWeights);

      for (const item of batch) {
        const input = normalizeObservation(item.observation, OBSERVATION_MEAN, OBSERVATION_SCALE);
        backwardClassification(this.onlineWeights, input, item.actionIndex, gradients);
      }

      this.optimizationStep += 1;
      applyAdamGradients(
        this.onlineWeights,
        gradients,
        this.optimizerState,
        options.learningRate / batch.length,
        this.optimizationStep
      );
      await yieldControl();
    }

    this.targetWeights = cloneNetwork(this.onlineWeights);

    let matches = 0;
    for (const item of sampleSupervised(dataset, Math.min(2000, dataset.length))) {
      const predicted = this.selectActionIndex(item.observation, 0);
      if (predicted === item.actionIndex) matches += 1;
    }

    return {
      datasetSize: dataset.length,
      averageActionAgreement: dataset.length === 0 ? 0 : matches / Math.min(2000, dataset.length)
    };
  }

  async daggerWithTeacher(teacher: Agent, options: DqnDaggerOptions): Promise<{
    datasetSize: number;
    averageActionAgreement: number;
  }> {
    const dataset: Array<{ observation: PongObservation; actionIndex: number }> = [];
    const profile = getBaselineProfile(options.opponentDifficulty);
    const opponent = new RuleBasedAgent(profile.label, profile.agentOptions);

    for (let iteration = 0; iteration < options.iterations; iteration += 1) {
      for (let episode = 0; episode < options.episodesPerIteration; episode += 1) {
        const env = new PongEnv({
          winningScore: options.winningScore,
          hitSpeedGain: options.hitSpeedGain
        });
        env.setPaddleSpeed('right', env.config.maxPaddleSpeed * profile.speedScale);
        teacher.reset?.();
        env.reset();

        let steps = 0;
        while (!env.getSnapshot().finished && steps < options.maxStepsPerEpisode) {
          const observation = env.getObservation('left');
          dataset.push({
            observation,
            actionIndex: actionToIndex(teacher.act(observation))
          });
          env.step(ACTIONS[this.selectActionIndex(observation, 0)], opponent.act(env.getObservation('right')));
          steps += 1;
        }
      }

      for (let epoch = 0; epoch < options.epochsPerIteration; epoch += 1) {
        const batch = sampleSupervised(dataset, options.batchSize);
        const gradients = zeroGradients(this.onlineWeights);

        for (const item of batch) {
          const input = normalizeObservation(item.observation, OBSERVATION_MEAN, OBSERVATION_SCALE);
          backwardClassification(this.onlineWeights, input, item.actionIndex, gradients);
        }

        this.optimizationStep += 1;
        applyAdamGradients(
          this.onlineWeights,
          gradients,
          this.optimizerState,
          options.learningRate / batch.length,
          this.optimizationStep
        );
      }

      await yieldControl();
    }

    this.targetWeights = cloneNetwork(this.onlineWeights);

    let matches = 0;
    for (const item of sampleSupervised(dataset, Math.min(2000, dataset.length))) {
      const predicted = this.selectActionIndex(item.observation, 0);
      if (predicted === item.actionIndex) matches += 1;
    }

    return {
      datasetSize: dataset.length,
      averageActionAgreement: dataset.length === 0 ? 0 : matches / Math.min(2000, dataset.length)
    };
  }

  private selectActionIndex(observation: PongObservation, epsilon: number): number {
    if (Math.random() < epsilon) {
      return Math.floor(Math.random() * ACTIONS.length);
    }

    const normalized = normalizeObservation(observation, OBSERVATION_MEAN, OBSERVATION_SCALE);
    const qValues = predictQValues(normalized, this.onlineWeights);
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
    const gradients = zeroGradients(this.onlineWeights);
    const batch = sampleReplay(this.replay, this.config.batchSize);

    for (const item of batch) {
      const input = normalizeObservation(item.observation, OBSERVATION_MEAN, OBSERVATION_SCALE);
      const nextInput = normalizeObservation(item.nextObservation, OBSERVATION_MEAN, OBSERVATION_SCALE);
      const targetQ = item.done
        ? item.reward
        : item.reward + this.config.discountFactor * Math.max(...predictQValues(nextInput, this.targetWeights));

      backward(this.onlineWeights, input, item.actionIndex, targetQ, gradients);
    }

    this.optimizationStep += 1;
    applyAdamGradients(
      this.onlineWeights,
      gradients,
      this.optimizerState,
      this.config.learningRate / batch.length,
      this.optimizationStep
    );
  }
}

function createNetwork(inputSize: number, hiddenSize: number, outputSize: number): DqnNetworkWeights {
  return {
    inputSize,
    hiddenSize,
    outputSize,
    w1: createMatrix(hiddenSize, inputSize),
    b1: new Array(hiddenSize).fill(0),
    w2: createMatrix(outputSize, hiddenSize),
    b2: new Array(outputSize).fill(0)
  };
}

function createMatrix(rows: number, columns: number): number[][] {
  const scale = 1 / Math.sqrt(columns);
  return Array.from({ length: rows }, () =>
    Array.from({ length: columns }, () => randomInRange(-scale, scale))
  );
}

function cloneNetwork(weights: DqnNetworkWeights): DqnNetworkWeights {
  return {
    inputSize: weights.inputSize,
    hiddenSize: weights.hiddenSize,
    outputSize: weights.outputSize,
    w1: weights.w1.map((row) => [...row]),
    b1: [...weights.b1],
    w2: weights.w2.map((row) => [...row]),
    b2: [...weights.b2]
  };
}

function zeroGradients(weights: DqnNetworkWeights): DqnNetworkWeights {
  return {
    inputSize: weights.inputSize,
    hiddenSize: weights.hiddenSize,
    outputSize: weights.outputSize,
    w1: weights.w1.map((row) => row.map(() => 0)),
    b1: weights.b1.map(() => 0),
    w2: weights.w2.map((row) => row.map(() => 0)),
    b2: weights.b2.map(() => 0)
  };
}

interface AdamState {
  mw1: number[][];
  vw1: number[][];
  mb1: number[];
  vb1: number[];
  mw2: number[][];
  vw2: number[][];
  mb2: number[];
  vb2: number[];
}

function createAdamState(weights: DqnNetworkWeights): AdamState {
  return {
    mw1: weights.w1.map((row) => row.map(() => 0)),
    vw1: weights.w1.map((row) => row.map(() => 0)),
    mb1: weights.b1.map(() => 0),
    vb1: weights.b1.map(() => 0),
    mw2: weights.w2.map((row) => row.map(() => 0)),
    vw2: weights.w2.map((row) => row.map(() => 0)),
    mb2: weights.b2.map(() => 0),
    vb2: weights.b2.map(() => 0)
  };
}

function backward(
  weights: DqnNetworkWeights,
  input: number[],
  actionIndex: number,
  targetQ: number,
  gradients: DqnNetworkWeights
): void {
  const hiddenPre = new Array(weights.hiddenSize).fill(0);
  const hidden = new Array(weights.hiddenSize).fill(0);

  for (let row = 0; row < weights.hiddenSize; row += 1) {
    let total = weights.b1[row];
    for (let column = 0; column < weights.inputSize; column += 1) {
      total += weights.w1[row][column] * input[column];
    }
    hiddenPre[row] = total;
    hidden[row] = total > 0 ? total : 0;
  }

  const output = new Array(weights.outputSize).fill(0);
  for (let row = 0; row < weights.outputSize; row += 1) {
    let total = weights.b2[row];
    for (let column = 0; column < weights.hiddenSize; column += 1) {
      total += weights.w2[row][column] * hidden[column];
    }
    output[row] = total;
  }

  const outputDelta = new Array(weights.outputSize).fill(0);
  outputDelta[actionIndex] = output[actionIndex] - targetQ;

  for (let row = 0; row < weights.outputSize; row += 1) {
    gradients.b2[row] += outputDelta[row];
    for (let column = 0; column < weights.hiddenSize; column += 1) {
      gradients.w2[row][column] += outputDelta[row] * hidden[column];
    }
  }

  for (let hiddenIndex = 0; hiddenIndex < weights.hiddenSize; hiddenIndex += 1) {
    let hiddenDelta = 0;
    for (let outputIndex = 0; outputIndex < weights.outputSize; outputIndex += 1) {
      hiddenDelta += outputDelta[outputIndex] * weights.w2[outputIndex][hiddenIndex];
    }
    if (hiddenPre[hiddenIndex] <= 0) hiddenDelta = 0;

    gradients.b1[hiddenIndex] += hiddenDelta;
    for (let inputIndex = 0; inputIndex < weights.inputSize; inputIndex += 1) {
      gradients.w1[hiddenIndex][inputIndex] += hiddenDelta * input[inputIndex];
    }
  }
}

function backwardClassification(
  weights: DqnNetworkWeights,
  input: number[],
  actionIndex: number,
  gradients: DqnNetworkWeights
): void {
  const hiddenPre = new Array(weights.hiddenSize).fill(0);
  const hidden = new Array(weights.hiddenSize).fill(0);

  for (let row = 0; row < weights.hiddenSize; row += 1) {
    let total = weights.b1[row];
    for (let column = 0; column < weights.inputSize; column += 1) {
      total += weights.w1[row][column] * input[column];
    }
    hiddenPre[row] = total;
    hidden[row] = total > 0 ? total : 0;
  }

  const logits = new Array(weights.outputSize).fill(0);
  for (let row = 0; row < weights.outputSize; row += 1) {
    let total = weights.b2[row];
    for (let column = 0; column < weights.hiddenSize; column += 1) {
      total += weights.w2[row][column] * hidden[column];
    }
    logits[row] = total;
  }

  const probabilities = softmax(logits);
  const outputDelta = probabilities.map((value, index) => value - (index === actionIndex ? 1 : 0));

  for (let row = 0; row < weights.outputSize; row += 1) {
    gradients.b2[row] += outputDelta[row];
    for (let column = 0; column < weights.hiddenSize; column += 1) {
      gradients.w2[row][column] += outputDelta[row] * hidden[column];
    }
  }

  for (let hiddenIndex = 0; hiddenIndex < weights.hiddenSize; hiddenIndex += 1) {
    let hiddenDelta = 0;
    for (let outputIndex = 0; outputIndex < weights.outputSize; outputIndex += 1) {
      hiddenDelta += outputDelta[outputIndex] * weights.w2[outputIndex][hiddenIndex];
    }
    if (hiddenPre[hiddenIndex] <= 0) hiddenDelta = 0;

    gradients.b1[hiddenIndex] += hiddenDelta;
    for (let inputIndex = 0; inputIndex < weights.inputSize; inputIndex += 1) {
      gradients.w1[hiddenIndex][inputIndex] += hiddenDelta * input[inputIndex];
    }
  }
}

function applyAdamGradients(
  weights: DqnNetworkWeights,
  gradients: DqnNetworkWeights,
  state: AdamState,
  learningRate: number,
  step: number
): void {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const epsilon = 1e-8;

  for (let row = 0; row < weights.hiddenSize; row += 1) {
    updateAdamScalar(weights.b1, state.mb1, state.vb1, row, gradients.b1[row], learningRate, step, beta1, beta2, epsilon);
    for (let column = 0; column < weights.inputSize; column += 1) {
      updateAdamScalarMatrix(
        weights.w1,
        state.mw1,
        state.vw1,
        row,
        column,
        gradients.w1[row][column],
        learningRate,
        step,
        beta1,
        beta2,
        epsilon
      );
    }
  }

  for (let row = 0; row < weights.outputSize; row += 1) {
    updateAdamScalar(weights.b2, state.mb2, state.vb2, row, gradients.b2[row], learningRate, step, beta1, beta2, epsilon);
    for (let column = 0; column < weights.hiddenSize; column += 1) {
      updateAdamScalarMatrix(
        weights.w2,
        state.mw2,
        state.vw2,
        row,
        column,
        gradients.w2[row][column],
        learningRate,
        step,
        beta1,
        beta2,
        epsilon
      );
    }
  }
}

function updateAdamScalar(
  values: number[],
  mean: number[],
  variance: number[],
  index: number,
  gradient: number,
  learningRate: number,
  step: number,
  beta1: number,
  beta2: number,
  epsilon: number
): void {
  mean[index] = beta1 * mean[index] + (1 - beta1) * gradient;
  variance[index] = beta2 * variance[index] + (1 - beta2) * gradient * gradient;
  const meanHat = mean[index] / (1 - Math.pow(beta1, step));
  const varianceHat = variance[index] / (1 - Math.pow(beta2, step));
  values[index] -= learningRate * meanHat / (Math.sqrt(varianceHat) + epsilon);
}

function updateAdamScalarMatrix(
  values: number[][],
  mean: number[][],
  variance: number[][],
  row: number,
  column: number,
  gradient: number,
  learningRate: number,
  step: number,
  beta1: number,
  beta2: number,
  epsilon: number
): void {
  mean[row][column] = beta1 * mean[row][column] + (1 - beta1) * gradient;
  variance[row][column] = beta2 * variance[row][column] + (1 - beta2) * gradient * gradient;
  const meanHat = mean[row][column] / (1 - Math.pow(beta1, step));
  const varianceHat = variance[row][column] / (1 - Math.pow(beta2, step));
  values[row][column] -= learningRate * meanHat / (Math.sqrt(varianceHat) + epsilon);
}

function sampleReplay(replay: ReplayItem[], batchSize: number): ReplayItem[] {
  return Array.from({ length: batchSize }, () => replay[Math.floor(Math.random() * replay.length)]);
}

function sampleSupervised<T>(dataset: T[], batchSize: number): T[] {
  return Array.from({ length: batchSize }, () => dataset[Math.floor(Math.random() * dataset.length)]);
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

function randomInRange(min: number, max: number): number {
  return min + Math.random() * (max - min);
}

function actionToIndex(action: PongAction): number {
  if (action === -1) return 0;
  if (action === 0) return 1;
  return 2;
}

function softmax(values: number[]): number[] {
  const maxValue = Math.max(...values);
  const exps = values.map((value) => Math.exp(value - maxValue));
  const total = exps.reduce((sum, value) => sum + value, 0);
  return exps.map((value) => value / total);
}
