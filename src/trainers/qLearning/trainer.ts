import { QLearningAgent, RuleBasedAgent, encodeObservation, getBaselineProfile, type BaselineDifficulty, type QLearningBuckets } from '../../agents';
import { PongEnv } from '../../core/pongEnv';
import type { Agent, PongAction } from '../../core/types';

const ACTIONS: PongAction[] = [-1, 0, 1];

export interface QLearningTrainingConfig {
  episodes: number;
  learningRate: number;
  discountFactor: number;
  epsilonStart: number;
  epsilonEnd: number;
  epsilonDecay: number;
  maxStepsPerEpisode: number;
  reportInterval: number;
  winningScore: number;
  hitSpeedGain: number;
  opponentDifficulty: BaselineDifficulty;
  buckets: QLearningBuckets;
}

export interface QLearningEpisodeReport {
  episode: number;
  epsilon: number;
  totalReward: number;
  averageReward: number;
  averageSteps: number;
  wins: number;
  losses: number;
  qStates: number;
}

export interface QLearningTrainingResult extends QLearningEpisodeReport {
  policy: {
    buckets: QLearningBuckets;
    qTable: Record<string, [number, number, number]>;
  };
}

const DEFAULT_BUCKETS: QLearningBuckets = {
  selfY: 6,
  opponentY: 6,
  ballX: 10,
  ballY: 10,
  ballVx: 4,
  ballVy: 4,
  speedMultiplier: 3
};

const DEFAULT_CONFIG: QLearningTrainingConfig = {
  episodes: 6000,
  learningRate: 0.1,
  discountFactor: 0.985,
  epsilonStart: 1,
  epsilonEnd: 0.02,
  epsilonDecay: 0.9994,
  maxStepsPerEpisode: 3600,
  reportInterval: 100,
  winningScore: 7,
  hitSpeedGain: 0.045,
  opponentDifficulty: 'easy',
  buckets: DEFAULT_BUCKETS
};

export class QLearningTrainer {
  readonly config: QLearningTrainingConfig;
  private readonly opponent: Agent;
  private readonly qTable = new Map<string, [number, number, number]>();

  constructor(config: Partial<QLearningTrainingConfig> = {}) {
    this.config = {
      ...DEFAULT_CONFIG,
      ...config,
      buckets: {
        ...DEFAULT_BUCKETS,
        ...config.buckets
      }
    };
    const baselineProfile = getBaselineProfile(this.config.opponentDifficulty);
    this.opponent = new RuleBasedAgent(baselineProfile.label, baselineProfile.agentOptions);
  }

  async train(onReport?: (report: QLearningEpisodeReport) => void): Promise<QLearningTrainingResult> {
    let epsilon = this.config.epsilonStart;
    let rewardAccumulator = 0;
    let stepAccumulator = 0;
    let wins = 0;
    let losses = 0;
    let windowEpisodes = 0;
    let latestReport: QLearningEpisodeReport | null = null;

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
        const stateKey = encodeObservation(observation, this.config.buckets);
        const actionIndex = this.selectActionIndex(stateKey, epsilon);
        const action = ACTIONS[actionIndex];
        const rightAction = this.opponent.act(env.getObservation('right'));
        const result = env.step(action, rightAction);
        const nextStateKey = encodeObservation(result.observation, this.config.buckets);
        const shapedReward = shapeReward(observation, result.observation, result.reward, result.info.scorer);

        this.updateQValue(stateKey, actionIndex, shapedReward, nextStateKey, result.done);

        totalReward += result.reward;
        observation = result.observation;
        steps += 1;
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
          qStates: this.qTable.size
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
      throw new Error('Q-learning trainer produced no report');
    }

    return {
      ...latestReport,
      policy: {
        buckets: this.config.buckets,
        qTable: Object.fromEntries(this.qTable.entries())
      }
    };
  }

  createAgent(name?: string): QLearningAgent {
    return new QLearningAgent({
      buckets: this.config.buckets,
      qTable: Object.fromEntries(this.qTable.entries())
    }, name);
  }

  loadPolicy(policy: { buckets: QLearningBuckets; qTable: Record<string, [number, number, number]> }): void {
    this.qTable.clear();
    for (const [key, value] of Object.entries(policy.qTable)) {
      this.qTable.set(key, value);
    }
  }

  private selectActionIndex(stateKey: string, epsilon: number): number {
    if (Math.random() < epsilon) {
      return Math.floor(Math.random() * ACTIONS.length);
    }

    const qValues = this.getOrCreateState(stateKey);
    let bestIndex = 0;
    for (let index = 1; index < qValues.length; index += 1) {
      if (qValues[index] > qValues[bestIndex]) {
        bestIndex = index;
      }
    }
    return bestIndex;
  }

  private updateQValue(
    stateKey: string,
    actionIndex: number,
    reward: number,
    nextStateKey: string,
    done: boolean
  ): void {
    const qValues = this.getOrCreateState(stateKey);
    const nextQValues = this.getOrCreateState(nextStateKey);
    const bestNextValue = done ? 0 : Math.max(...nextQValues);
    const target = reward + this.config.discountFactor * bestNextValue;

    qValues[actionIndex] += this.config.learningRate * (target - qValues[actionIndex]);
  }

  private getOrCreateState(stateKey: string): [number, number, number] {
    const existing = this.qTable.get(stateKey);
    if (existing) return existing;

    const initial: [number, number, number] = [0, 0, 0];
    this.qTable.set(stateKey, initial);
    return initial;
  }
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
  observation: ReturnType<PongEnv['getObservation']>,
  nextObservation: ReturnType<PongEnv['getObservation']>,
  baseReward: number,
  winner: 'left' | 'right' | null
): number {
  const beforeDistance = Math.abs(getPaddleCenter(observation) - observation.ballY);
  const afterDistance = Math.abs(getPaddleCenter(nextObservation) - nextObservation.ballY);
  const incoming = observation.ballVx < 0;
  const dangerBall = observation.ballX < 0.42;
  let shapedReward = baseReward;

  if (incoming) {
    shapedReward += (beforeDistance - afterDistance) * (dangerBall ? 2.4 : 1.2);
    if (afterDistance < 0.05) shapedReward += 0.06;
    if (dangerBall && afterDistance > 0.18) shapedReward -= 0.08;
  } else {
    const homeDistance = Math.abs(getPaddleCenter(nextObservation) - 0.5);
    shapedReward -= homeDistance * 0.01;
  }

  if (winner === 'left') shapedReward += 6;
  if (winner === 'right') shapedReward -= 6;

  return shapedReward;
}

function getPaddleCenter(observation: ReturnType<PongEnv['getObservation']>): number {
  const paddleHeightRatio = 124 / 720;
  return observation.selfY + paddleHeightRatio / 2;
}
