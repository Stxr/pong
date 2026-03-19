import type { Agent, PongAction, PongObservation } from '../core/types';

export interface DqnNetworkWeights {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  w1: number[][];
  b1: number[];
  w2: number[][];
  b2: number[];
}

export interface DqnPolicy {
  observationMean: number[];
  observationScale: number[];
  weights: DqnNetworkWeights;
}

const ACTIONS: PongAction[] = [-1, 0, 1];

export class DqnAgent implements Agent {
  readonly name: string;

  constructor(
    readonly policy: DqnPolicy,
    name = 'DQN policy'
  ) {
    this.name = name;
  }

  act(observation: PongObservation): PongAction {
    const qValues = predictQValues(normalizeObservation(observation, this.policy.observationMean, this.policy.observationScale), this.policy.weights);
    let bestIndex = 0;

    for (let index = 1; index < qValues.length; index += 1) {
      if (qValues[index] > qValues[bestIndex]) bestIndex = index;
    }

    return ACTIONS[bestIndex];
  }
}

export function observationToVector(observation: PongObservation): number[] {
  const paddleCenter = observation.selfY + 124 / 720 / 2;
  const ballDistanceY = observation.ballY - paddleCenter;
  const homeOffset = 0.5 - paddleCenter;

  return [
    observation.selfY,
    observation.opponentY,
    observation.ballX,
    observation.ballY,
    observation.ballVx,
    observation.ballVy,
    observation.speedMultiplier,
    ballDistanceY,
    homeOffset
  ];
}

export function normalizeObservation(
  observation: PongObservation,
  mean: number[],
  scale: number[]
): number[] {
  const vector = observationToVector(observation);
  return vector.map((value, index) => (value - mean[index]) / scale[index]);
}

export function predictQValues(input: number[], weights: DqnNetworkWeights): number[] {
  const hiddenPre = matVec(weights.w1, input, weights.b1);
  const hidden = hiddenPre.map(relu);
  return matVec(weights.w2, hidden, weights.b2);
}

function matVec(matrix: number[][], vector: number[], bias: number[]): number[] {
  return matrix.map((row, rowIndex) => {
    let total = bias[rowIndex];
    for (let column = 0; column < row.length; column += 1) {
      total += row[column] * vector[column];
    }
    return total;
  });
}

function relu(value: number): number {
  return value > 0 ? value : 0;
}
