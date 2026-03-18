import { ParameterizedRuleAgent, RuleBasedAgent, type RuleGenome } from './agents';
import { PongEnv } from './core/pongEnv';
import { PongRenderer } from './core/renderer';
import type { Agent, PongAction } from './core/types';
import { GeneticTrainer, parseSavedGeneticModel } from './trainers/genetic';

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
            <option value="genetic">Genetic best</option>
          </select>
        </label>
        <label class="field">
          <span>右侧策略</span>
          <select data-right-agent>
            <option value="rule">Rule-based</option>
          </select>
        </label>
        <button class="primary" data-action="restart">Restart</button>
        <button class="secondary" data-action="train-genetic">Train GA</button>
        <button class="secondary" data-action="load-latest-model">Load Latest Model</button>
        <button class="secondary" data-action="import-model">Import Model JSON</button>
        <input data-model-file type="file" accept="application/json" hidden />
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
        <div class="training-card">
          <div class="training-head">
            <strong>Genetic Baseline</strong>
            <span data-train-status>Idle</span>
          </div>
          <pre data-train-output>点击 "Train GA" 运行 6 代遗传算法，训练左侧参数化策略去对抗右侧规则基线。</pre>
        </div>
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
  const trainButton = root.querySelector<HTMLButtonElement>('[data-action="train-genetic"]');
  const loadLatestButton = root.querySelector<HTMLButtonElement>('[data-action="load-latest-model"]');
  const importModelButton = root.querySelector<HTMLButtonElement>('[data-action="import-model"]');
  const modelFileInput = root.querySelector<HTMLInputElement>('[data-model-file]');
  const trainingStatusEl = root.querySelector<HTMLElement>('[data-train-status]');
  const trainingOutputEl = root.querySelector<HTMLElement>('[data-train-output]');

  if (
    !canvas ||
    !leftScoreEl ||
    !rightScoreEl ||
    !speedEl ||
    !modeSelect ||
    !leftAgentSelect ||
    !rightAgentSelect ||
    !restartButton ||
    !trainButton ||
    !loadLatestButton ||
    !importModelButton ||
    !modelFileInput ||
    !trainingStatusEl ||
    !trainingOutputEl
  ) {
    throw new Error('UI bootstrap failed');
  }

  const env = new PongEnv();
  const renderer = new PongRenderer(canvas);
  const defaultAgent = new RuleBasedAgent();
  const trainer = new GeneticTrainer();
  const keys = new Set<string>();
  let mode: ControlMode = 'human-vs-agent';
  let bestGenome: RuleGenome | null = null;
  let bestGeneticAgent: Agent | null = null;
  let training = false;

  const resolveAgent = (side: 'left' | 'right'): Agent | null => {
    const selected = side === 'left' ? leftAgentSelect.value : rightAgentSelect.value;
    if (selected === 'human') return null;
    if (selected === 'genetic') return bestGeneticAgent;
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

  const renderGenomeSummary = (genome: RuleGenome): string => {
    return [
      `deadZone=${genome.deadZone.toFixed(3)}`,
      `trackingWeight=${genome.trackingWeight.toFixed(3)}`,
      `velocityWeight=${genome.velocityWeight.toFixed(3)}`,
      `homeBias=${genome.homeBias.toFixed(3)}`,
      `homeTarget=${genome.homeTarget.toFixed(3)}`
    ].join('\n');
  };

  const applyLoadedGenome = (genome: RuleGenome, source: string): void => {
    bestGenome = genome;
    bestGeneticAgent = new ParameterizedRuleAgent(genome, 'Genetic best');
    leftAgentSelect.value = 'genetic';
    trainingStatusEl.textContent = `Loaded (${source})`;
    trainingOutputEl.textContent = `已加载训练参数。\n\n${renderGenomeSummary(genome)}`;
    restart();
  };

  modeSelect.addEventListener('change', () => {
    mode = modeSelect.value as ControlMode;
    leftAgentSelect.value = mode === 'agent-vs-agent' ? 'rule' : 'human';
    leftAgentSelect.disabled = mode === 'agent-vs-agent';
    restart();
  });

  restartButton.addEventListener('click', restart);
  trainButton.addEventListener('click', async () => {
    if (training) return;

    training = true;
    trainButton.disabled = true;
    trainingStatusEl.textContent = 'Training';
    trainingOutputEl.textContent = '初始化种群并开始评估...\n';

    const report = await trainer.train((generationReport) => {
      trainingOutputEl.textContent =
        `generation=${generationReport.generation}\n` +
        `bestFitness=${generationReport.best.fitness.toFixed(3)}\n` +
        `averageFitness=${generationReport.averageFitness.toFixed(3)}\n` +
        `wins=${generationReport.best.wins}/${trainer.config.evaluationMatches}\n` +
        `averageRally=${generationReport.best.averageRally.toFixed(2)}\n` +
        `averageSteps=${generationReport.best.averageSteps.toFixed(1)}\n\n` +
        renderGenomeSummary(generationReport.best.genome);
    });

    bestGenome = report.best.genome;
    bestGeneticAgent = new ParameterizedRuleAgent(bestGenome, 'Genetic best');
    leftAgentSelect.value = 'genetic';
    trainingStatusEl.textContent = `Done (Gen ${report.generation})`;
    trainingOutputEl.textContent =
      `训练完成，已把最佳个体挂到左侧策略。\n\n` +
      `bestFitness=${report.best.fitness.toFixed(3)}\n` +
      `averageFitness=${report.averageFitness.toFixed(3)}\n` +
      `wins=${report.best.wins}/${trainer.config.evaluationMatches}\n` +
      `averageRally=${report.best.averageRally.toFixed(2)}\n` +
      `averageSteps=${report.best.averageSteps.toFixed(1)}\n\n` +
      renderGenomeSummary(report.best.genome);
    training = false;
    trainButton.disabled = false;
    restart();
  });
  loadLatestButton.addEventListener('click', async () => {
    loadLatestButton.disabled = true;
    try {
      const response = await fetch('/models/genetic-latest.json', { cache: 'no-store' });
      if (!response.ok) {
        throw new Error('Latest model not found. Run `npm run train:genetic` first.');
      }

      const model = parseSavedGeneticModel(await response.text());
      applyLoadedGenome(model.genome, 'latest');
    } catch (error) {
      trainingStatusEl.textContent = 'Load failed';
      trainingOutputEl.textContent = error instanceof Error ? error.message : '加载模型失败';
    } finally {
      loadLatestButton.disabled = false;
    }
  });
  importModelButton.addEventListener('click', () => {
    modelFileInput.click();
  });
  modelFileInput.addEventListener('change', async () => {
    const file = modelFileInput.files?.[0];
    if (!file) return;

    try {
      const model = parseSavedGeneticModel(await file.text());
      applyLoadedGenome(model.genome, file.name);
    } catch (error) {
      trainingStatusEl.textContent = 'Import failed';
      trainingOutputEl.textContent = error instanceof Error ? error.message : '导入模型失败';
    } finally {
      modelFileInput.value = '';
    }
  });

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
