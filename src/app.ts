import { RuleBasedAgent } from './agents';
import { PongEnv } from './core/pongEnv';
import { PongRenderer } from './core/renderer';
import type { Agent, PongAction } from './core/types';

type ControlMode = 'human-vs-agent' | 'agent-vs-agent';

export function createApp(root: HTMLElement): void {
  root.innerHTML = `
    <div class="bg-grid"></div>
    <div class="bg-glow"></div>
    <main class="shell">
      <section class="topbar">
        <div class="title-wrap">
          <h1>NEON PONG LAB</h1>
          <p>TypeScript 环境拆分完成，下一步可以直接接 RL / 遗传算法 / 模仿学习。</p>
        </div>
        <div class="hud">
          <div class="score-card"><span>左侧</span><strong data-score="left">0</strong></div>
          <div class="meta-card"><span>速度</span><strong data-speed>1.0x</strong></div>
          <div class="score-card"><span>右侧</span><strong data-score="right">0</strong></div>
        </div>
      </section>

      <section class="panel-strip">
        <label class="field">
          <span>模式</span>
          <select data-mode>
            <option value="human-vs-agent">Human vs Agent</option>
            <option value="agent-vs-agent">Agent vs Agent</option>
          </select>
        </label>
        <label class="field">
          <span>左侧策略</span>
          <select data-left-agent>
            <option value="human">Human</option>
            <option value="rule">Rule-based</option>
          </select>
        </label>
        <label class="field">
          <span>右侧策略</span>
          <select data-right-agent>
            <option value="rule">Rule-based</option>
          </select>
        </label>
        <button class="primary" data-action="restart">Restart</button>
      </section>

      <section class="arena-wrap">
        <canvas data-canvas width="1280" height="720"></canvas>
      </section>

      <section class="footer">
        <div>手动控制：<b>W / S</b> 或 <b>↑ / ↓</b></div>
        <div>训练友好：环境核心和渲染分离</div>
        <div>后续可接：<b>DQN / PPO / Genetic / NEAT</b></div>
      </section>

      <section class="lab-notes">
        <h2>工程改造重点</h2>
        <ul>
          <li><code>PongEnv</code> 提供 <code>reset()</code> / <code>step()</code> / <code>getObservation()</code>。</li>
          <li><code>agents/</code> 用来放策略、进化个体和训练后的模型包装器。</li>
          <li>浏览器界面只是演示层，训练逻辑可以继续留在 TypeScript。</li>
        </ul>
      </section>
    </main>
  `;

  const canvas = root.querySelector<HTMLCanvasElement>('[data-canvas]');
  const leftScoreEl = root.querySelector<HTMLElement>('[data-score="left"]');
  const rightScoreEl = root.querySelector<HTMLElement>('[data-score="right"]');
  const speedEl = root.querySelector<HTMLElement>('[data-speed]');
  const modeSelect = root.querySelector<HTMLSelectElement>('[data-mode]');
  const leftAgentSelect = root.querySelector<HTMLSelectElement>('[data-left-agent]');
  const rightAgentSelect = root.querySelector<HTMLSelectElement>('[data-right-agent]');
  const restartButton = root.querySelector<HTMLButtonElement>('[data-action="restart"]');

  if (!canvas || !leftScoreEl || !rightScoreEl || !speedEl || !modeSelect || !leftAgentSelect || !rightAgentSelect || !restartButton) {
    throw new Error('UI bootstrap failed');
  }

  const env = new PongEnv();
  const renderer = new PongRenderer(canvas);
  const defaultAgent = new RuleBasedAgent();
  const keys = new Set<string>();
  let mode: ControlMode = 'human-vs-agent';

  const resolveAgent = (side: 'left' | 'right'): Agent | null => {
    const selected = side === 'left' ? leftAgentSelect.value : rightAgentSelect.value;
    if (selected === 'human') return null;
    return defaultAgent;
  };

  const humanAction = (): PongAction => {
    if (keys.has('w') || keys.has('arrowup')) return -1;
    if (keys.has('s') || keys.has('arrowdown')) return 1;
    return 0;
  };

  const syncHud = (): void => {
    const snapshot = env.getSnapshot();
    leftScoreEl.textContent = String(snapshot.leftScore);
    rightScoreEl.textContent = String(snapshot.rightScore);
    speedEl.textContent = `${snapshot.speedMultiplier.toFixed(1)}x`;
  };

  const restart = (): void => {
    env.reset();
    syncHud();
    renderer.render(env.getSnapshot());
  };

  modeSelect.addEventListener('change', () => {
    mode = modeSelect.value as ControlMode;
    leftAgentSelect.value = mode === 'agent-vs-agent' ? 'rule' : 'human';
    leftAgentSelect.disabled = mode === 'agent-vs-agent';
    restart();
  });

  restartButton.addEventListener('click', restart);

  window.addEventListener('keydown', (event) => {
    const key = event.key.toLowerCase();
    if (['w', 's', 'arrowup', 'arrowdown'].includes(key)) event.preventDefault();
    keys.add(key);
  });

  window.addEventListener('keyup', (event) => {
    keys.delete(event.key.toLowerCase());
  });

  let lastTime = performance.now();
  const frame = (now: number): void => {
    const dt = Math.min((now - lastTime) / 1000 || 0, 0.018);
    lastTime = now;

    const leftAgent = resolveAgent('left');
    const rightAgent = resolveAgent('right');

    const leftAction = leftAgent ? leftAgent.act(env.getObservation('left')) : humanAction();
    const rightAction = rightAgent ? rightAgent.act(env.getObservation('right')) : 0;

    env.tickVisual(leftAction, rightAction, dt);
    syncHud();
    renderer.render(env.getSnapshot());
    requestAnimationFrame(frame);
  };

  restart();
  requestAnimationFrame(frame);
}
