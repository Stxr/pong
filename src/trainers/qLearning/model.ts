import type { QLearningBuckets } from '../../agents';
import type { QLearningTrainingConfig, QLearningTrainingResult } from './trainer';

export interface SavedQLearningModel {
  algorithm: 'tabular-q-learning';
  version: 1;
  createdAt: string;
  buckets: QLearningBuckets;
  qTable: Record<string, [number, number, number]>;
  config: QLearningTrainingConfig;
  report: {
    episode: number;
    epsilon: number;
    totalReward: number;
    averageReward: number;
    averageSteps: number;
    wins: number;
    losses: number;
    qStates: number;
  };
}

export function buildSavedQLearningModel(
  result: QLearningTrainingResult,
  config: QLearningTrainingConfig
): SavedQLearningModel {
  return {
    algorithm: 'tabular-q-learning',
    version: 1,
    createdAt: new Date().toISOString(),
    buckets: result.policy.buckets,
    qTable: result.policy.qTable,
    config,
    report: {
      episode: result.episode,
      epsilon: result.epsilon,
      totalReward: result.totalReward,
      averageReward: result.averageReward,
      averageSteps: result.averageSteps,
      wins: result.wins,
      losses: result.losses,
      qStates: result.qStates
    }
  };
}

export function parseSavedQLearningModel(input: string): SavedQLearningModel {
  const parsed = JSON.parse(input) as Partial<SavedQLearningModel>;

  if (
    parsed.algorithm !== 'tabular-q-learning' ||
    parsed.version !== 1 ||
    !parsed.buckets ||
    !parsed.qTable ||
    !parsed.config ||
    !parsed.report
  ) {
    throw new Error('Invalid Q-learning model file');
  }

  return parsed as SavedQLearningModel;
}
