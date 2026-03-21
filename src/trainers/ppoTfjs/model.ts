import type { DqnTfjsNetworkWeights } from '../../agents';
import type { PpoTfjsTrainingConfig, PpoTfjsTrainingResult } from './trainer';

export interface SavedPpoTfjsModel {
  algorithm: 'ppo-tfjs-pong-agent';
  version: 1;
  createdAt: string;
  observationMean: number[];
  observationScale: number[];
  actor: DqnTfjsNetworkWeights;
  critic: DqnTfjsNetworkWeights;
  config: PpoTfjsTrainingConfig;
  report: {
    episode: number;
    averageReward: number;
    averageSteps: number;
    wins: number;
    losses: number;
    updates: number;
  };
}

export function buildSavedPpoTfjsModel(
  result: PpoTfjsTrainingResult,
  config: PpoTfjsTrainingConfig
): SavedPpoTfjsModel {
  return {
    algorithm: 'ppo-tfjs-pong-agent',
    version: 1,
    createdAt: new Date().toISOString(),
    observationMean: result.policy.observationMean,
    observationScale: result.policy.observationScale,
    actor: result.policy.actor,
    critic: result.policy.critic,
    config,
    report: {
      episode: result.episode,
      averageReward: result.averageReward,
      averageSteps: result.averageSteps,
      wins: result.wins,
      losses: result.losses,
      updates: result.updates
    }
  };
}

export function parseSavedPpoTfjsModel(input: string): SavedPpoTfjsModel {
  const parsed = JSON.parse(input) as Partial<SavedPpoTfjsModel>;

  if (
    parsed.algorithm !== 'ppo-tfjs-pong-agent' ||
    parsed.version !== 1 ||
    !parsed.observationMean ||
    !parsed.observationScale ||
    !parsed.actor ||
    !parsed.critic ||
    !parsed.config ||
    !parsed.report
  ) {
    throw new Error('Invalid tfjs PPO model file');
  }

  return parsed as SavedPpoTfjsModel;
}
