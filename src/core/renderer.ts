import type { PongSnapshot, PaddleState } from './types';

// 纯渲染器：只接收环境快照，不参与任何游戏逻辑或训练逻辑。
export class PongRenderer {
  private readonly ctx: CanvasRenderingContext2D;

  constructor(private readonly canvas: HTMLCanvasElement) {
    const context = this.canvas.getContext('2d');
    if (!context) throw new Error('Canvas 2D context unavailable');
    this.ctx = context;
  }

  // 根据当前快照完整绘制一帧画面。
  render(snapshot: PongSnapshot): void {
    this.canvas.width = snapshot.width;
    this.canvas.height = snapshot.height;

    this.drawCourt(snapshot);
    this.drawScoreGhost(snapshot);
    this.drawPaddle(snapshot.left, ['#5ee7ff', '#98faff']);
    this.drawPaddle(snapshot.right, ['#ff68c5', '#ff9adb']);
    this.drawBall(snapshot);

    if (snapshot.finished && snapshot.winner) {
      this.drawCenterText(snapshot.winner === 'left' ? '左侧胜利' : '右侧胜利', '按 Restart 再来一局');
    }
  }

  // 绘制球场背景、边框和中线装饰。
  private drawCourt(snapshot: PongSnapshot): void {
    const { ctx } = this;
    ctx.clearRect(0, 0, snapshot.width, snapshot.height);

    const gradient = ctx.createLinearGradient(0, 0, 0, snapshot.height);
    gradient.addColorStop(0, '#081020');
    gradient.addColorStop(1, '#0a1730');
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, snapshot.width, snapshot.height);

    if (snapshot.flashTimer > 0) {
      ctx.fillStyle = `rgba(255,255,255,${snapshot.flashTimer * 0.28})`;
      ctx.fillRect(0, 0, snapshot.width, snapshot.height);
    }

    for (let index = 0; index < 14; index += 1) {
      ctx.fillStyle = index % 2 === 0 ? 'rgba(255,255,255,0.055)' : 'rgba(94,231,255,0.025)';
      ctx.fillRect(snapshot.width / 2 - 4, 24 + index * 48, 8, 28);
    }

    ctx.strokeStyle = 'rgba(255,255,255,0.08)';
    ctx.lineWidth = 2;
    ctx.strokeRect(16, 16, snapshot.width - 32, snapshot.height - 32);

    ctx.beginPath();
    ctx.arc(snapshot.width / 2, snapshot.height / 2, 108, 0, Math.PI * 2);
    ctx.stroke();
  }

  // 绘制带发光渐变的球拍。
  private drawPaddle(paddle: PaddleState, colors: [string, string]): void {
    const { ctx } = this;
    const gradient = ctx.createLinearGradient(paddle.x, paddle.y, paddle.x + paddle.width, paddle.y + paddle.height);
    gradient.addColorStop(0, colors[0]);
    gradient.addColorStop(1, colors[1]);

    ctx.save();
    ctx.shadowBlur = 24;
    ctx.shadowColor = colors[0];
    ctx.fillStyle = gradient;
    this.roundRect(paddle.x, paddle.y, paddle.width, paddle.height, 12);
    ctx.restore();
  }

  // 绘制球体和拖尾残影。
  private drawBall(snapshot: PongSnapshot): void {
    const { ctx } = this;

    for (let index = 0; index < snapshot.trail.length; index += 1) {
      const point = snapshot.trail[index];
      const alpha = ((index + 1) / snapshot.trail.length) * 0.18;
      ctx.beginPath();
      ctx.fillStyle = `rgba(94,231,255,${alpha})`;
      ctx.arc(
        point.x,
        point.y,
        snapshot.ball.radius * (0.45 + (index / Math.max(1, snapshot.trail.length)) * 0.35),
        0,
        Math.PI * 2
      );
      ctx.fill();
    }

    ctx.save();
    ctx.shadowBlur = 30;
    ctx.shadowColor = '#9ef7ff';
    const radial = ctx.createRadialGradient(
      snapshot.ball.x - 3,
      snapshot.ball.y - 3,
      2,
      snapshot.ball.x,
      snapshot.ball.y,
      snapshot.ball.radius + 6
    );
    radial.addColorStop(0, '#ffffff');
    radial.addColorStop(0.45, '#bafaff');
    radial.addColorStop(1, '#4be2ff');
    ctx.fillStyle = radial;
    ctx.beginPath();
    ctx.arc(snapshot.ball.x, snapshot.ball.y, snapshot.ball.radius, 0, Math.PI * 2);
    ctx.fill();
    ctx.restore();
  }

  // 绘制半透明的大比分数字。
  private drawScoreGhost(snapshot: PongSnapshot): void {
    const { ctx } = this;
    ctx.save();
    ctx.font = '900 170px Inter, "PingFang SC", sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = 'rgba(255,255,255,0.045)';
    ctx.fillText(String(snapshot.leftScore), snapshot.width * 0.25, snapshot.height * 0.18);
    ctx.fillText(String(snapshot.rightScore), snapshot.width * 0.75, snapshot.height * 0.18);
    ctx.restore();
  }

  // 比赛结束时绘制居中的提示文案。
  private drawCenterText(title: string, subtitle: string): void {
    const { ctx } = this;
    ctx.save();
    ctx.textAlign = 'center';
    ctx.fillStyle = 'rgba(255,255,255,0.9)';
    ctx.font = '700 42px Inter, "PingFang SC", sans-serif';
    ctx.fillText(title, this.canvas.width / 2, this.canvas.height / 2);
    ctx.font = '500 20px Inter, "PingFang SC", sans-serif';
    ctx.fillStyle = 'rgba(255,255,255,0.65)';
    ctx.fillText(subtitle, this.canvas.width / 2, this.canvas.height / 2 + 34);
    ctx.restore();
  }

  // 手写圆角矩形，方便兼容不同 Canvas 环境。
  private roundRect(x: number, y: number, width: number, height: number, radius: number): void {
    const { ctx } = this;
    ctx.beginPath();
    ctx.moveTo(x + radius, y);
    ctx.arcTo(x + width, y, x + width, y + height, radius);
    ctx.arcTo(x + width, y + height, x, y + height, radius);
    ctx.arcTo(x, y + height, x, y, radius);
    ctx.arcTo(x, y, x + width, y, radius);
    ctx.closePath();
    ctx.fill();
  }
}
