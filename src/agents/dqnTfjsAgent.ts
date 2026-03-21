import * as tf from '@tensorflow/tfjs';
import type { Agent, PongAction, PongObservation } from '../core/types';
import { normalizeObservation } from './dqnAgent';

export interface DqnTfjsDenseLayerWeights {
  kernel: number[][];
  bias: number[];
}

export interface DqnTfjsNetworkWeights {
  inputSize: number;
  hiddenSize: number;
  outputSize: number;
  hidden: DqnTfjsDenseLayerWeights;
  output: DqnTfjsDenseLayerWeights;
}

export interface DqnTfjsPolicy {
  observationMean: number[];
  observationScale: number[];
  weights: DqnTfjsNetworkWeights;
}

const ACTIONS: PongAction[] = [-1, 0, 1];

export class DqnTfjsAgent implements Agent {
  readonly name: string;

  constructor(
    readonly policy: DqnTfjsPolicy,
    name = 'tfjs Double DQN policy'
  ) {
    this.name = name;
  }

  act(observation: PongObservation): PongAction {
    const qValues = predictTfjsQValues(
      normalizeObservation(observation, this.policy.observationMean, this.policy.observationScale),
      this.policy.weights
    );
    let bestIndex = 0;

    for (let index = 1; index < qValues.length; index += 1) {
      if (qValues[index] > qValues[bestIndex]) bestIndex = index;
    }

    return ACTIONS[bestIndex];
  }
}

export function predictTfjsQValues(input: number[], weights: DqnTfjsNetworkWeights): number[] {
  return tf.tidy(() => {
    const inputTensor = tf.tensor2d([input], [1, weights.inputSize], 'float32');
    const hiddenKernel = tf.tensor2d(flattenMatrix(weights.hidden.kernel), [weights.inputSize, weights.hiddenSize], 'float32');
    const hiddenBias = tf.tensor1d(weights.hidden.bias, 'float32');
    const outputKernel = tf.tensor2d(flattenMatrix(weights.output.kernel), [weights.hiddenSize, weights.outputSize], 'float32');
    const outputBias = tf.tensor1d(weights.output.bias, 'float32');
    const hidden = inputTensor.matMul(hiddenKernel).add(hiddenBias).relu();
    const output = hidden.matMul(outputKernel).add(outputBias);
    return Array.from(output.dataSync());
  });
}

function flattenMatrix(matrix: number[][]): number[] {
  return matrix.flatMap((row) => row);
}
