import type { Agent, PongAction, PongObservation } from '../core/types';

export type BaselineDifficulty = 'easy' | 'medium' | 'hard';

interface RuleBasedAgentOptions {
  deadZone?: number;
  trackingWeight?: number;
  velocityWeight?: number;
  homeBias?: number;
  homeTarget?: number;
}

const PADDLE_HEIGHT_RATIO = 124 / 720;

export class RuleBasedAgent implements Agent {
  readonly name: string;
  private readonly deadZone: number;
  private readonly trackingWeight: number;
  private readonly velocityWeight: number;
  private readonly homeBias: number;
  private readonly homeTarget: number;

  constructor(name = 'Rule-based', options: RuleBasedAgentOptions = {}) {
    this.name = name;
    this.deadZone = options.deadZone ?? 0.02;
    this.trackingWeight = options.trackingWeight ?? 1;
    this.velocityWeight = options.velocityWeight ?? 0;
    this.homeBias = options.homeBias ?? 0;
    this.homeTarget = options.homeTarget ?? 0.5;
  }

  act(observation: PongObservation): PongAction {
    const paddleCenter = observation.selfY + PADDLE_HEIGHT_RATIO / 2;
    const ballIncoming = observation.ballVx < 0;
    const homeTerm = ballIncoming ? 0 : (this.homeTarget - paddleCenter) * this.homeBias;
    const delta =
      (observation.ballY - paddleCenter) * this.trackingWeight +
      observation.ballVy * this.velocityWeight +
      homeTerm;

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
  attackBias: number;
  attackWindow: number;
  attackOffsetScale: number;
  attackOffsetBias: number;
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
    const paddleCenter = observation.selfY + PADDLE_HEIGHT_RATIO / 2;
    const ballIncoming = observation.ballVx < 0;
    const homeTerm = ballIncoming ? 0 : (this.genome.homeTarget - paddleCenter) * this.genome.homeBias;
    const attackIntent = this.computeAttackIntent(observation, paddleCenter);
    const targetDelta =
      (observation.ballY - paddleCenter) * this.genome.trackingWeight +
      observation.ballVy * this.genome.velocityWeight +
      attackIntent +
      homeTerm;

    if (Math.abs(targetDelta) < this.genome.deadZone) return 0;
    return targetDelta > 0 ? 1 : -1;
  }

  private computeAttackIntent(observation: PongObservation, paddleCenter: number): number {
    const ballIncoming = observation.ballVx < 0;
    if (!ballIncoming || observation.ballX > this.genome.attackWindow) return 0;

    const proximity = 1 - observation.ballX / Math.max(this.genome.attackWindow, 0.001);
    const attackDirection = observation.ballY > 0.5 ? -1 : 1;
    const preferredOffset =
      attackDirection * this.genome.attackOffsetScale * (0.55 + proximity * 0.9) +
      this.genome.attackOffsetBias +
      observation.ballVy * 0.08;
    const targetHitPoint = observation.ballY + preferredOffset;
    const attackStrength = this.genome.attackBias * (0.45 + proximity * 0.95);
    return (targetHitPoint - paddleCenter) * attackStrength;
  }
}

export function getBaselineProfile(difficulty: BaselineDifficulty): {
  speedScale: number;
  agentOptions: RuleBasedAgentOptions;
  label: string;
} {
  switch (difficulty) {
    case 'easy':
      return {
        speedScale: 0.57,
        label: 'Easy baseline',
        agentOptions: {
          deadZone: 0.075,
          trackingWeight: 0.74,
          velocityWeight: -0.02,
          homeBias: 0.22,
          homeTarget: 0.55
        }
      };
    case 'hard':
      return {
        speedScale: 1.2,
        label: 'Hard baseline',
        agentOptions: {
          deadZone: 0.01,
          trackingWeight: 1.18,
          velocityWeight: 0.22,
          homeBias: 0.04,
          homeTarget: 0.5
        }
      };
    case 'medium':
    default:
      return {
        speedScale: 1,
        label: 'Medium baseline',
        agentOptions: {
          deadZone: 0.028,
          trackingWeight: 0.96,
          velocityWeight: 0.08,
          homeBias: 0.08,
          homeTarget: 0.5
        }
      };
  }
}
