import type { DqnNetworkWeights } from '../../agents';
import type { DqnTrainingConfig, DqnTrainingResult } from './trainer';

export interface SavedDqnModel {
  algorithm: 'dqn-pong-agent';
  version: 1;
  createdAt: string;
  observationMean: number[];
  observationScale: number[];
  weights: DqnNetworkWeights;
  config: DqnTrainingConfig;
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

export function buildSavedDqnModel(result: DqnTrainingResult, config: DqnTrainingConfig): SavedDqnModel {
  return {
    algorithm: 'dqn-pong-agent',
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

export function parseSavedDqnModel(input: string): SavedDqnModel {
  const parsed = JSON.parse(input) as Partial<SavedDqnModel>;

  if (
    parsed.algorithm !== 'dqn-pong-agent' ||
    parsed.version !== 1 ||
    !parsed.observationMean ||
    !parsed.observationScale ||
    !parsed.weights ||
    !parsed.config ||
    !parsed.report
  ) {
    throw new Error('Invalid DQN model file');
  }

  return parsed as SavedDqnModel;
}
