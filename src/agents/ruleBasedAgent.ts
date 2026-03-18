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

export interface RuleGenome {
  deadZone: number;
  trackingWeight: number;
  velocityWeight: number;
  homeBias: number;
  homeTarget: number;
}

export class ParameterizedRuleAgent implements Agent {
  readonly name: string;

  constructor(
    readonly genome: RuleGenome,
    name = 'Genetic policy'
  ) {
    this.name = name;
  }

  act(observation: PongObservation): PongAction {
    const paddleCenter = observation.selfY + 124 / 720 / 2;
    const ballMovingAway = observation.ballVx < 0;
    const homeTerm = ballMovingAway ? (this.genome.homeTarget - paddleCenter) * this.genome.homeBias : 0;
    const targetDelta =
      (observation.ballY - paddleCenter) * this.genome.trackingWeight +
      observation.ballVy * this.genome.velocityWeight +
      homeTerm;

    if (Math.abs(targetDelta) < this.genome.deadZone) return 0;
    return targetDelta > 0 ? 1 : -1;
  }
}
