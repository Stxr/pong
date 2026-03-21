import type { DqnTfjsNetworkWeights } from '../../agents';
import type { DqnTfjsTrainingConfig, DqnTfjsTrainingResult } from './trainer';

export interface SavedDqnTfjsModel {
  algorithm: 'dqn-tfjs-pong-agent';
  version: 1;
  createdAt: string;
  observationMean: number[];
  observationScale: number[];
  weights: DqnTfjsNetworkWeights;
  config: DqnTfjsTrainingConfig;
  report: {
    episode: number;
    epsilon: number;
    totalReward: number;
    averageReward: number;
    averageSteps: number;
    wins: number;
    losses: number;
    replaySize: number;
  };
}

export function buildSavedDqnTfjsModel(
  result: DqnTfjsTrainingResult,
  config: DqnTfjsTrainingConfig
): SavedDqnTfjsModel {
  return {
    algorithm: 'dqn-tfjs-pong-agent',
    version: 1,
    createdAt: new Date().toISOString(),
    observationMean: result.policy.observationMean,
    observationScale: result.policy.observationScale,
    weights: result.policy.weights,
    config,
    report: {
      episode: result.episode,
      epsilon: result.epsilon,
      totalReward: result.totalReward,
      averageReward: result.averageReward,
      averageSteps: result.averageSteps,
      wins: result.wins,
      losses: result.losses,
      replaySize: result.replaySize
    }
  };
}

export function parseSavedDqnTfjsModel(input: string): SavedDqnTfjsModel {
  const parsed = JSON.parse(input) as Partial<SavedDqnTfjsModel>;

  if (
    parsed.algorithm !== 'dqn-tfjs-pong-agent' ||
    parsed.version !== 1 ||
    !parsed.observationMean ||
    !parsed.observationScale ||
    !parsed.weights ||
    !parsed.config ||
    !parsed.report
  ) {
    throw new Error('Invalid tfjs DQN model file');
  }

  return parsed as SavedDqnTfjsModel;
}
