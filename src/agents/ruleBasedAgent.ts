import type { Agent, PongAction, PongObservation } from '../core/types';

export class RuleBasedAgent implements Agent {
  readonly name: string;

  constructor(name = 'Rule-based', private readonly deadZone = 0.02) {
    this.name = name;
  }

  act(observation: PongObservation): PongAction {
    const paddleCenter = observation.selfY + 124 / 720 / 2;
    const delta = observation.ballY - paddleCenter;

    if (Math.abs(delta) < this.deadZone) return 0;
    return delta > 0 ? 1 : -1;
  }
}
