import * as tf from '@tensorflow/tfjs';
import type { Agent, PongAction, PongObservation } from '../core/types';
import { normalizeObservation } from './dqnAgent';
import type { DqnTfjsNetworkWeights } from './dqnTfjsAgent';

export interface PpoTfjsPolicy {
  observationMean: number[];
  observationScale: number[];
  actor: DqnTfjsNetworkWeights;
}

const ACTIONS: PongAction[] = [-1, 0, 1];

export class PpoTfjsAgent implements Agent {
  readonly name: string;

  constructor(
    readonly policy: PpoTfjsPolicy,
    name = 'tfjs PPO policy'
  ) {
    this.name = name;
  }

  act(observation: PongObservation): PongAction {
    const logits = predictPpoLogits(
      normalizeObservation(observation, this.policy.observationMean, this.policy.observationScale),
      this.policy.actor
    );
    let bestIndex = 0;

    for (let index = 1; index < logits.length; index += 1) {
      if (logits[index] > logits[bestIndex]) bestIndex = index;
    }

    return ACTIONS[bestIndex];
  }
}

export function predictPpoLogits(input: number[], weights: DqnTfjsNetworkWeights): number[] {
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
