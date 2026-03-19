// 球拍所在的左右半场。
export type PaddleSide = 'left' | 'right';

// 离散动作：上移、停留、下移。
export type PongAction = -1 | 0 | 1;

// 通用二维坐标。
export interface Vec2 {
  x: number;
  y: number;
}

// 球拍的实时状态。
export interface PaddleState {
  x: number;
  y: number;
  width: number;
  height: number;
  speed: number;
}

// 球的实时状态，包含位置、半径和速度。
export interface BallState extends Vec2 {
  radius: number;
  vx: number;
  vy: number;
}

// 提供给智能体的归一化观测，默认从“自己在左边”的视角表达。
export interface PongObservation {
  selfY: number;
  opponentY: number;
  ballX: number;
  ballY: number;
  ballVx: number;
  ballVy: number;
  speedMultiplier: number;
}

// 单步推进环境后的返回结果。
export interface PongStepResult {
  // 供左侧策略继续决策的下一帧观测。
  observation: PongObservation;
  // 左侧策略在这一步获得的 reward。
  reward: number;
  // 整局比赛是否已经结束。
  done: boolean;
  // 额外调试信息，方便 UI 或训练代码读取比赛进展。
  info: {
    scorer: PaddleSide | null;
    rallyHits: number;
    totalHits: number;
    leftMovement: number;
    rightMovement: number;
    leftInterceptAdjustment: number;
    leftIntercepts: number;
    leftPostHitMovement: number;
    leftPostHitWindows: number;
    leftScore: number;
    rightScore: number;
  };
}

// 渲染层使用的完整快照。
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
  totalHits: number;
  leftMovement: number;
  rightMovement: number;
  leftInterceptAdjustment: number;
  leftIntercepts: number;
  leftPostHitMovement: number;
  leftPostHitWindows: number;
  left: PaddleState;
  right: PaddleState;
  ball: BallState;
  trail: Vec2[];
}

// reward 的组成项。
export interface RewardConfig {
  scorePoint: number;
  losePoint: number;
  hitBall: number;
  idleStep: number;
}

// Pong 环境的可配置参数。
export interface PongEnvConfig {
  width: number;
  height: number;
  winningScore: number;
  fixedDt: number;
  maxBallSpeed: number;
  maxPaddleSpeed: number;
  hitSpeedGain: number;
  reward: RewardConfig;
}

// 策略接口，环境与不同 agent 通过它解耦。
export interface Agent {
  readonly name: string;
  act(observation: PongObservation): PongAction;
  reset?(): void;
}
