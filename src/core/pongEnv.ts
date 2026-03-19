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

// 默认 reward 设计为“鼓励左侧赢球并持续击球，惩罚空转和失分”。
const DEFAULT_REWARD: RewardConfig = {
  scorePoint: 5,
  losePoint: -5,
  hitBall: 1,
  idleStep: -0.001
};

const INITIAL_BALL_SPEED = 520;
const INITIAL_VERTICAL_SPEED_RANGE = 360;
const DANGER_ZONE_X_RATIO = 0.25;

// 环境默认配置。
const DEFAULT_CONFIG: PongEnvConfig = {
  width: 1280,
  height: 720,
  winningScore: 7,
  fixedDt: 1 / 60,
  maxBallSpeed: 2250,
  maxPaddleSpeed: 500,
  hitSpeedGain: 0.045,
  reward: DEFAULT_REWARD
};

// 环境内部的完整可变状态。
interface InternalState {
  leftScore: number;
  rightScore: number;
  speedMultiplier: number;
  flashTimer: number;
  running: boolean;
  finished: boolean;
  winner: PaddleSide | null;
  rallyHits: number;
  totalHits: number;
  leftMovement: number;
  rightMovement: number;
  leftLateAdjustmentMovement: number;
  rightLateAdjustmentMovement: number;
  leftLateAdjustmentActive: boolean;
  rightLateAdjustmentActive: boolean;
  leftInterceptAdjustment: number;
  rightInterceptAdjustment: number;
  leftIntercepts: number;
  rightIntercepts: number;
  leftPostHitMovement: number;
  rightPostHitMovement: number;
  leftPostHitCurrentMovement: number;
  rightPostHitCurrentMovement: number;
  leftPostHitActive: boolean;
  rightPostHitActive: boolean;
  leftPostHitWindows: number;
  rightPostHitWindows: number;
  left: PaddleState;
  right: PaddleState;
  ball: BallState;
  trail: Vec2[];
}

// 训练与渲染共享的 Pong 环境。
export class PongEnv {
  readonly config: PongEnvConfig;
  private readonly state: InternalState;

  constructor(config: Partial<PongEnvConfig> = {}) {
    // 对 reward 做一层深合并，允许只覆盖其中几个字段。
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
      totalHits: 0,
      leftMovement: 0,
      rightMovement: 0,
      leftLateAdjustmentMovement: 0,
      rightLateAdjustmentMovement: 0,
      leftLateAdjustmentActive: false,
      rightLateAdjustmentActive: false,
      leftInterceptAdjustment: 0,
      rightInterceptAdjustment: 0,
      leftIntercepts: 0,
      rightIntercepts: 0,
      leftPostHitMovement: 0,
      rightPostHitMovement: 0,
      leftPostHitCurrentMovement: 0,
      rightPostHitCurrentMovement: 0,
      leftPostHitActive: false,
      rightPostHitActive: false,
      leftPostHitWindows: 0,
      rightPostHitWindows: 0,
      left: { x: 46, y: 0, width: 18, height: 124, speed: this.config.maxPaddleSpeed },
      right: { x: this.config.width - 64, y: 0, width: 18, height: 124, speed: this.config.maxPaddleSpeed },
      ball: { x: 0, y: 0, radius: 12, vx: INITIAL_BALL_SPEED, vy: 220 },
      trail: []
    };

    this.reset();
  }

  // 重置整局比赛，并返回左侧初始观测。
  reset(direction: PongAction = Math.random() > 0.5 ? 1 : -1): PongObservation {
    this.state.leftScore = 0;
    this.state.rightScore = 0;
    this.state.speedMultiplier = 1;
    this.state.flashTimer = 0;
    this.state.running = true;
    this.state.finished = false;
    this.state.winner = null;
    this.state.rallyHits = 0;
    this.state.totalHits = 0;
    this.state.leftMovement = 0;
    this.state.rightMovement = 0;
    this.state.leftLateAdjustmentMovement = 0;
    this.state.rightLateAdjustmentMovement = 0;
    this.state.leftLateAdjustmentActive = false;
    this.state.rightLateAdjustmentActive = false;
    this.state.leftInterceptAdjustment = 0;
    this.state.rightInterceptAdjustment = 0;
    this.state.leftIntercepts = 0;
    this.state.rightIntercepts = 0;
    this.state.leftPostHitMovement = 0;
    this.state.rightPostHitMovement = 0;
    this.state.leftPostHitCurrentMovement = 0;
    this.state.rightPostHitCurrentMovement = 0;
    this.state.leftPostHitActive = false;
    this.state.rightPostHitActive = false;
    this.state.leftPostHitWindows = 0;
    this.state.rightPostHitWindows = 0;
    this.state.left.y = this.config.height / 2 - this.state.left.height / 2;
    this.state.right.y = this.config.height / 2 - this.state.right.height / 2;
    this.resetBall(direction);
    return this.getObservation('left');
  }

  // 以指定一侧的视角生成归一化观测。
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

  // 训练接口：推进一个固定时间步，并返回左侧视角的 step 结果。
  step(leftAction: PongAction, rightAction: PongAction): PongStepResult {
    if (!this.state.running) {
      return {
        observation: this.getObservation('left'),
        reward: 0,
        done: this.state.finished,
        info: {
          scorer: null,
          rallyHits: this.state.rallyHits,
          totalHits: this.state.totalHits,
          leftMovement: this.state.leftMovement,
          rightMovement: this.state.rightMovement,
          leftInterceptAdjustment: this.state.leftInterceptAdjustment,
          leftIntercepts: this.state.leftIntercepts,
          leftPostHitMovement: this.state.leftPostHitMovement,
          leftPostHitWindows: this.state.leftPostHitWindows,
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
        totalHits: this.state.totalHits,
        leftMovement: this.state.leftMovement,
        rightMovement: this.state.rightMovement,
        leftInterceptAdjustment: this.state.leftInterceptAdjustment,
        leftIntercepts: this.state.leftIntercepts,
        leftPostHitMovement: this.state.leftPostHitMovement,
        leftPostHitWindows: this.state.leftPostHitWindows,
        leftScore: this.state.leftScore,
        rightScore: this.state.rightScore
      }
    };
  }

  // 导出当前完整状态，供渲染层直接使用。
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
      totalHits: this.state.totalHits,
      leftMovement: this.state.leftMovement,
      rightMovement: this.state.rightMovement,
      leftInterceptAdjustment: this.state.leftInterceptAdjustment,
      leftIntercepts: this.state.leftIntercepts,
      leftPostHitMovement: this.state.leftPostHitMovement,
      leftPostHitWindows: this.state.leftPostHitWindows,
      left: { ...this.state.left },
      right: { ...this.state.right },
      ball: { ...this.state.ball },
      trail: this.state.trail.map((point) => ({ ...point }))
    };
  }

  setPaddleSpeed(side: PaddleSide, speed: number): void {
    if (side === 'left') this.state.left.speed = speed;
    if (side === 'right') this.state.right.speed = speed;
  }

  // 渲染接口：按真实帧间隔推进，并切成多个小步保证碰撞稳定。
  tickVisual(leftAction: PongAction, rightAction: PongAction, dt: number): void {
    if (!this.state.running) return;

    const chunks = Math.max(1, Math.ceil(dt / this.config.fixedDt));
    const stepDt = dt / chunks;
    for (let index = 0; index < chunks; index += 1) {
      this.applyStep(leftAction, rightAction, stepDt);
      if (this.state.finished) break;
    }
  }

  // 推进一个时间步，返回这一小步给左侧策略的 reward。
  private applyStep(leftAction: PongAction, rightAction: PongAction, dt = this.config.fixedDt): number {
    const { left, right, ball } = this.state;
    // reward 以左侧为主视角：空转先给微小惩罚，后面再叠加击球/得分结果。
    let reward = this.config.reward.idleStep;
    let scorer: PaddleSide | null = null;
    const previousLeftY = left.y;
    const previousRightY = right.y;

    // 先根据动作更新球拍位置，并限制在场地内。
    left.y += left.speed * dt * leftAction;
    right.y += right.speed * dt * rightAction;
    left.y = this.clamp(left.y, 18, this.config.height - left.height - 18);
    right.y = this.clamp(right.y, 18, this.config.height - right.height - 18);
    const leftStepMovement = Math.abs(left.y - previousLeftY);
    const rightStepMovement = Math.abs(right.y - previousRightY);
    this.state.leftMovement += leftStepMovement;
    this.state.rightMovement += rightStepMovement;
    if (this.state.leftPostHitActive) this.state.leftPostHitCurrentMovement += leftStepMovement;
    if (this.state.rightPostHitActive) this.state.rightPostHitCurrentMovement += rightStepMovement;

    // 记录残影轨迹，仅用于渲染表现。
    this.state.trail.push({ x: ball.x, y: ball.y });
    if (this.state.trail.length > 12) this.state.trail.shift();

    // 更新球的位置。
    ball.x += ball.vx * dt;
    ball.y += ball.vy * dt;

    // 只在球进入靠近球拍的危险区后，才统计“最后补救移动”。
    if (ball.vx < 0 && ball.x / this.config.width < DANGER_ZONE_X_RATIO) {
      this.state.leftLateAdjustmentActive = true;
    }
    if (ball.vx > 0 && (this.config.width - ball.x) / this.config.width < DANGER_ZONE_X_RATIO) {
      this.state.rightLateAdjustmentActive = true;
    }
    if (this.state.leftLateAdjustmentActive && ball.vx < 0) {
      this.state.leftLateAdjustmentMovement += leftStepMovement;
    }
    if (this.state.rightLateAdjustmentActive && ball.vx > 0) {
      this.state.rightLateAdjustmentMovement += rightStepMovement;
    }

    // 上下边界反弹。
    if (ball.y - ball.radius <= 16) {
      ball.y = 16 + ball.radius;
      ball.vy *= -1;
    }

    if (ball.y + ball.radius >= this.config.height - 16) {
      ball.y = this.config.height - 16 - ball.radius;
      ball.vy *= -1;
    }

    // 只有左侧击球会被计入 reward；右侧碰撞只更新物理状态。
    reward += this.handlePaddleBounce(left, 'left');
    this.handlePaddleBounce(right, 'right');

    // 判断哪一侧得分。
    if (ball.x + ball.radius < 0) scorer = 'right';
    if (ball.x - ball.radius > this.config.width) scorer = 'left';

    if (scorer !== null) {
      this.handleScore(scorer);
      // 左侧得分加分，右侧得分则视为左侧失分惩罚。
      reward += scorer === 'left' ? this.config.reward.scorePoint : this.config.reward.losePoint;
    }

    if (this.state.flashTimer > 0) {
      this.state.flashTimer = Math.max(0, this.state.flashTimer - dt);
    }

    return reward;
  }

  // 处理球与球拍的碰撞，并在左侧成功击球时返回奖励。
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
      const baseSpeed = Math.min(
        Math.hypot(ball.vx, ball.vy) * (1 + this.config.hitSpeedGain),
        this.config.maxBallSpeed
      );
      const direction = side === 'left' ? 1 : -1;

      // 击中球拍不同位置会产生不同反弹角度，并逐渐加快球速。
      ball.vx = Math.cos(bounceAngle) * baseSpeed * direction;
      ball.vy = Math.sin(bounceAngle) * baseSpeed;
      ball.x = side === 'left' ? paddle.x + paddle.width + ball.radius : paddle.x - ball.radius;

      this.state.speedMultiplier = Math.min(baseSpeed / INITIAL_BALL_SPEED, 2.5);
      this.state.rallyHits += 1;
      this.state.totalHits += 1;
      if (side === 'left') {
        this.state.leftInterceptAdjustment += this.state.leftLateAdjustmentMovement;
        this.state.leftIntercepts += 1;
        this.state.leftPostHitCurrentMovement = 0;
        this.state.leftPostHitActive = true;
        this.state.leftPostHitWindows += 1;
        if (this.state.rightPostHitActive) {
          this.state.rightPostHitMovement += this.state.rightPostHitCurrentMovement;
        }
        this.state.rightPostHitCurrentMovement = 0;
        this.state.rightPostHitActive = false;
        this.state.leftLateAdjustmentMovement = 0;
        this.state.rightLateAdjustmentMovement = 0;
        this.state.leftLateAdjustmentActive = false;
        this.state.rightLateAdjustmentActive = false;
      } else {
        this.state.rightInterceptAdjustment += this.state.rightLateAdjustmentMovement;
        this.state.rightIntercepts += 1;
        this.state.rightPostHitCurrentMovement = 0;
        this.state.rightPostHitActive = true;
        this.state.rightPostHitWindows += 1;
        if (this.state.leftPostHitActive) {
          this.state.leftPostHitMovement += this.state.leftPostHitCurrentMovement;
        }
        this.state.leftPostHitCurrentMovement = 0;
        this.state.leftPostHitActive = false;
        this.state.leftLateAdjustmentMovement = 0;
        this.state.rightLateAdjustmentMovement = 0;
        this.state.leftLateAdjustmentActive = false;
        this.state.rightLateAdjustmentActive = false;
      }

      return side === 'left' ? this.config.reward.hitBall : 0;
    }

    return 0;
  }

  // 处理得分、终局判断以及下一球发球方向。
  private handleScore(scorer: PaddleSide): void {
    this.finishPostHitWindows();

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

  // 把球重置到中场，并朝失分方重新发球。
  private resetBall(direction: PongAction): void {
    this.state.ball.x = this.config.width / 2;
    this.state.ball.y = this.config.height / 2;
    this.state.ball.vx = INITIAL_BALL_SPEED * direction;
    this.state.ball.vy = (Math.random() * INITIAL_VERTICAL_SPEED_RANGE - INITIAL_VERTICAL_SPEED_RANGE / 2) || 140;
    this.state.speedMultiplier = 1;
    this.state.leftLateAdjustmentMovement = 0;
    this.state.rightLateAdjustmentMovement = 0;
    this.state.leftLateAdjustmentActive = false;
    this.state.rightLateAdjustmentActive = false;
    this.state.leftPostHitCurrentMovement = 0;
    this.state.rightPostHitCurrentMovement = 0;
    this.state.leftPostHitActive = false;
    this.state.rightPostHitActive = false;
    this.state.trail = [];
  }

  private finishPostHitWindows(): void {
    if (this.state.leftPostHitActive) {
      this.state.leftPostHitMovement += this.state.leftPostHitCurrentMovement;
    }
    if (this.state.rightPostHitActive) {
      this.state.rightPostHitMovement += this.state.rightPostHitCurrentMovement;
    }
    this.state.leftPostHitCurrentMovement = 0;
    this.state.rightPostHitCurrentMovement = 0;
    this.state.leftPostHitActive = false;
    this.state.rightPostHitActive = false;
  }

  private clamp(value: number, min: number, max: number): number {
    // 通用区间裁剪。
    return Math.max(min, Math.min(max, value));
  }
}
