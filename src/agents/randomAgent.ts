import type { Agent, PongAction, PongObservation } from '../core/types';

const ACTIONS: PongAction[] = [-1, 0, 1];

export class RandomAgent implements Agent {
  readonly name = 'Random';

  act(_observation: PongObservation): PongAction {
    const index = Math.floor(Math.random() * ACTIONS.length);
    return ACTIONS[index];
  }
}
