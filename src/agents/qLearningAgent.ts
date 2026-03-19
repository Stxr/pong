import type { Agent, PongAction, PongObservation } from '../core/types';

export interface QLearningBuckets {
  selfY: number;
  opponentY: number;
  ballX: number;
  ballY: number;
  ballVx: number;
  ballVy: number;
  speedMultiplier: number;
}

export interface QLearningPolicy {
  buckets: QLearningBuckets;
  qTable: Record<string, [number, number, number]>;
}

const ACTIONS: PongAction[] = [-1, 0, 1];

export class QLearningAgent implements Agent {
  readonly name: string;

  constructor(
    readonly policy: QLearningPolicy,
    name = 'Q-learning policy'
  ) {
    this.name = name;
  }

  act(observation: PongObservation): PongAction {
    const stateKey = encodeObservation(observation, this.policy.buckets);
    const qValues = this.policy.qTable[stateKey];

    if (!qValues) return 0;

    let bestIndex = 0;
    for (let index = 1; index < qValues.length; index += 1) {
      if (qValues[index] > qValues[bestIndex]) {
        bestIndex = index;
      }
    }

    return ACTIONS[bestIndex];
  }
}

export function encodeObservation(observation: PongObservation, buckets: QLearningBuckets): string {
  return [
    quantize(observation.selfY, buckets.selfY),
    quantize(observation.opponentY, buckets.opponentY),
    quantize(observation.ballX, buckets.ballX),
    quantize(observation.ballY, buckets.ballY),
    quantizeSigned(observation.ballVx, buckets.ballVx),
    quantizeSigned(observation.ballVy, buckets.ballVy),
    quantize(observation.speedMultiplier, buckets.speedMultiplier)
  ].join('|');
}

function quantize(value: number, bucketCount: number): number {
  const clamped = Math.max(0, Math.min(0.999999, value));
  return Math.floor(clamped * bucketCount);
}

function quantizeSigned(value: number, bucketCount: number): number {
  const normalized = (Math.max(-1, Math.min(1, value)) + 1) / 2;
  return quantize(normalized, bucketCount);
}
