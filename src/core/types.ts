export type PaddleSide = 'left' | 'right';

export type PongAction = -1 | 0 | 1;

export interface Vec2 {
  x: number;
  y: number;
}

export interface PaddleState {
  x: number;
  y: number;
  width: number;
  height: number;
  speed: number;
}

export interface BallState extends Vec2 {
  radius: number;
  vx: number;
  vy: number;
}

export interface PongObservation {
  selfY: number;
  opponentY: number;
  ballX: number;
  ballY: number;
  ballVx: number;
  ballVy: number;
  speedMultiplier: number;
}

export interface PongStepResult {
  observation: PongObservation;
  reward: number;
  done: boolean;
  info: {
    scorer: PaddleSide | null;
    rallyHits: number;
    leftScore: number;
    rightScore: number;
  };
}

export interface PongSnapshot {
  width: number;
  height: number;
  running: boolean;
  finished: boolean;
  winner: PaddleSide | null;
  winningScore: number;
  speedMultiplier: number;
  flashTimer: number;
  leftScore: number;
  rightScore: number;
  rallyHits: number;
  left: PaddleState;
  right: PaddleState;
  ball: BallState;
  trail: Vec2[];
}

export interface RewardConfig {
  scorePoint: number;
  losePoint: number;
  hitBall: number;
  idleStep: number;
}

export interface PongEnvConfig {
  width: number;
  height: number;
  winningScore: number;
  fixedDt: number;
  maxBallSpeed: number;
  reward: RewardConfig;
}

export interface Agent {
  readonly name: string;
  act(observation: PongObservation): PongAction;
  reset?(): void;
}
