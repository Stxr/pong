import type {
  BallState,
  PaddleSide,
  PaddleState,
  PongAction,
  PongEnvConfig,
  PongObservation,
  PongSnapshot,
  PongStepResult,
  RewardConfig,
  Vec2
} from './types';

const DEFAULT_REWARD: RewardConfig = {
  scorePoint: 5,
  losePoint: -5,
  hitBall: 1,
  idleStep: -0.001
};

const DEFAULT_CONFIG: PongEnvConfig = {
  width: 1280,
  height: 720,
  winningScore: 7,
  fixedDt: 1 / 60,
  maxBallSpeed: 1100,
  reward: DEFAULT_REWARD
};

interface InternalState {
  leftScore: number;
  rightScore: number;
  speedMultiplier: number;
  flashTimer: number;
  running: boolean;
  finished: boolean;
  winner: PaddleSide | null;
  rallyHits: number;
  left: PaddleState;
  right: PaddleState;
  ball: BallState;
  trail: Vec2[];
}

export class PongEnv {
  readonly config: PongEnvConfig;
  private readonly state: InternalState;

  constructor(config: Partial<PongEnvConfig> = {}) {
    this.config = {
      ...DEFAULT_CONFIG,
      ...config,
      reward: {
        ...DEFAULT_REWARD,
        ...config.reward
      }
    };

    this.state = {
      leftScore: 0,
      rightScore: 0,
      speedMultiplier: 1,
      flashTimer: 0,
      running: false,
      finished: false,
      winner: null,
      rallyHits: 0,
      left: { x: 46, y: 0, width: 18, height: 124, speed: 620 },
      right: { x: this.config.width - 64, y: 0, width: 18, height: 124, speed: 620 },
      ball: { x: 0, y: 0, radius: 12, vx: 440, vy: 180 },
      trail: []
    };

    this.reset();
  }

  reset(direction: PongAction = Math.random() > 0.5 ? 1 : -1): PongObservation {
    this.state.leftScore = 0;
    this.state.rightScore = 0;
    this.state.speedMultiplier = 1;
    this.state.flashTimer = 0;
    this.state.running = true;
    this.state.finished = false;
    this.state.winner = null;
    this.state.rallyHits = 0;
    this.state.left.y = this.config.height / 2 - this.state.left.height / 2;
    this.state.right.y = this.config.height / 2 - this.state.right.height / 2;
    this.resetBall(direction);
    return this.getObservation('left');
  }

  getObservation(side: PaddleSide): PongObservation {
    const self = side === 'left' ? this.state.left : this.state.right;
    const opponent = side === 'left' ? this.state.right : this.state.left;
    const vx = side === 'left' ? this.state.ball.vx : -this.state.ball.vx;

    return {
      selfY: self.y / this.config.height,
      opponentY: opponent.y / this.config.height,
      ballX: (side === 'left' ? this.state.ball.x : this.config.width - this.state.ball.x) / this.config.width,
      ballY: this.state.ball.y / this.config.height,
      ballVx: vx / this.config.maxBallSpeed,
      ballVy: this.state.ball.vy / this.config.maxBallSpeed,
      speedMultiplier: this.state.speedMultiplier / 2.5
    };
  }

  step(leftAction: PongAction, rightAction: PongAction): PongStepResult {
    if (!this.state.running) {
      return {
        observation: this.getObservation('left'),
        reward: 0,
        done: this.state.finished,
        info: {
          scorer: null,
          rallyHits: this.state.rallyHits,
          leftScore: this.state.leftScore,
          rightScore: this.state.rightScore
        }
      };
    }

    const reward = this.applyStep(leftAction, rightAction);

    return {
      observation: this.getObservation('left'),
      reward,
      done: this.state.finished,
      info: {
        scorer: this.state.finished ? this.state.winner : null,
        rallyHits: this.state.rallyHits,
        leftScore: this.state.leftScore,
        rightScore: this.state.rightScore
      }
    };
  }

  getSnapshot(): PongSnapshot {
    return {
      width: this.config.width,
      height: this.config.height,
      running: this.state.running,
      finished: this.state.finished,
      winner: this.state.winner,
      winningScore: this.config.winningScore,
      speedMultiplier: this.state.speedMultiplier,
      flashTimer: this.state.flashTimer,
      leftScore: this.state.leftScore,
      rightScore: this.state.rightScore,
      rallyHits: this.state.rallyHits,
      left: { ...this.state.left },
      right: { ...this.state.right },
      ball: { ...this.state.ball },
      trail: this.state.trail.map((point) => ({ ...point }))
    };
  }

  tickVisual(leftAction: PongAction, rightAction: PongAction, dt: number): void {
    if (!this.state.running) return;

    const chunks = Math.max(1, Math.ceil(dt / this.config.fixedDt));
    const stepDt = dt / chunks;
    for (let index = 0; index < chunks; index += 1) {
      this.applyStep(leftAction, rightAction, stepDt);
      if (this.state.finished) break;
    }
  }

  private applyStep(leftAction: PongAction, rightAction: PongAction, dt = this.config.fixedDt): number {
    const { left, right, ball } = this.state;
    let reward = this.config.reward.idleStep;
    let scorer: PaddleSide | null = null;

    left.y += left.speed * dt * leftAction;
    right.y += right.speed * dt * rightAction;
    left.y = this.clamp(left.y, 18, this.config.height - left.height - 18);
    right.y = this.clamp(right.y, 18, this.config.height - right.height - 18);

    this.state.trail.push({ x: ball.x, y: ball.y });
    if (this.state.trail.length > 12) this.state.trail.shift();

    ball.x += ball.vx * dt;
    ball.y += ball.vy * dt;

    if (ball.y - ball.radius <= 16) {
      ball.y = 16 + ball.radius;
      ball.vy *= -1;
    }

    if (ball.y + ball.radius >= this.config.height - 16) {
      ball.y = this.config.height - 16 - ball.radius;
      ball.vy *= -1;
    }

    reward += this.handlePaddleBounce(left, 'left');
    this.handlePaddleBounce(right, 'right');

    if (ball.x + ball.radius < 0) scorer = 'right';
    if (ball.x - ball.radius > this.config.width) scorer = 'left';

    if (scorer !== null) {
      this.handleScore(scorer);
      reward += scorer === 'left' ? this.config.reward.scorePoint : this.config.reward.losePoint;
    }

    if (this.state.flashTimer > 0) {
      this.state.flashTimer = Math.max(0, this.state.flashTimer - dt);
    }

    return reward;
  }

  private handlePaddleBounce(paddle: PaddleState, side: PaddleSide): number {
    const ball = this.state.ball;
    if (
      ball.x + ball.radius > paddle.x &&
      ball.x - ball.radius < paddle.x + paddle.width &&
      ball.y + ball.radius > paddle.y &&
      ball.y - ball.radius < paddle.y + paddle.height
    ) {
      const relativeIntersect = (ball.y - (paddle.y + paddle.height / 2)) / (paddle.height / 2);
      const bounceAngle = relativeIntersect * 1.05;
      const baseSpeed = Math.min(Math.hypot(ball.vx, ball.vy) * 1.045, this.config.maxBallSpeed);
      const direction = side === 'left' ? 1 : -1;

      ball.vx = Math.cos(bounceAngle) * baseSpeed * direction;
      ball.vy = Math.sin(bounceAngle) * baseSpeed;
      ball.x = side === 'left' ? paddle.x + paddle.width + ball.radius : paddle.x - ball.radius;

      this.state.speedMultiplier = Math.min(baseSpeed / 440, 2.5);
      this.state.rallyHits += 1;

      return side === 'left' ? this.config.reward.hitBall : 0;
    }

    return 0;
  }

  private handleScore(scorer: PaddleSide): void {
    if (scorer === 'left') this.state.leftScore += 1;
    if (scorer === 'right') this.state.rightScore += 1;

    this.state.flashTimer = 0.18;
    this.state.rallyHits = 0;

    if (this.state.leftScore >= this.config.winningScore || this.state.rightScore >= this.config.winningScore) {
      this.state.finished = true;
      this.state.running = false;
      this.state.winner = this.state.leftScore >= this.config.winningScore ? 'left' : 'right';
      return;
    }

    this.resetBall(scorer === 'left' ? -1 : 1);
  }

  private resetBall(direction: PongAction): void {
    this.state.ball.x = this.config.width / 2;
    this.state.ball.y = this.config.height / 2;
    this.state.ball.vx = 440 * direction;
    this.state.ball.vy = (Math.random() * 280 - 140) || 120;
    this.state.speedMultiplier = 1;
    this.state.trail = [];
  }

  private clamp(value: number, min: number, max: number): number {
    return Math.max(min, Math.min(max, value));
  }
}
