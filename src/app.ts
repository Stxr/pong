import {
  ParameterizedRuleAgent,
  RuleBasedAgent,
  getBaselineProfile,
  type BaselineDifficulty,
  type RuleGenome
} from './agents';
import { PongEnv } from './core/pongEnv';
import { PongRenderer } from './core/renderer';
import type { Agent, PongAction } from './core/types';
import { GeneticTrainer, parseSavedGeneticModel } from './trainers/genetic';

type ControlMode = 'human-vs-agent' | 'agent-vs-agent';

function getConfiguredWinningScore(): number {
  return Number.isFinite(__GENETIC_WINNING_SCORE__) ? __GENETIC_WINNING_SCORE__ : 7;
}

function getConfiguredHitSpeedGain(): number {
  return Number.isFinite(__GENETIC_HIT_SPEED_GAIN__) ? __GENETIC_HIT_SPEED_GAIN__ : 0.045;
}

// 浏览器端演示入口：负责拼装 UI、环境、渲染器、控制和训练按钮。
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

      <section class="control-board">
        <section class="side-panel side-panel-left">
          <div class="side-panel-head">
            <strong>左侧控制</strong>
            <span>Player A</span>
          </div>
          <label class="field">
            <span>左侧策略</span>
            <select data-left-agent>
              <option value="human">Human</option>
              <option value="rule">Rule-based</option>
              <option value="genetic">Genetic model</option>
            </select>
          </label>
          <div class="side-actions">
            <button class="secondary" data-action="load-latest-model-left">Load Latest</button>
            <button class="secondary" data-action="import-model-left">Import JSON</button>
          </div>
          <input data-model-file-left type="file" accept="application/json" hidden />
        </section>

        <section class="action-panel">
          <label class="field">
            <span>模式</span>
            <select data-mode>
              <option value="human-vs-agent">Human vs Agent</option>
              <option value="agent-vs-agent">Agent vs Agent</option>
            </select>
          </label>
          <button class="primary" data-action="restart">Restart</button>
          <button class="secondary" data-action="train-genetic">Train Left GA</button>
        </section>

        <section class="side-panel side-panel-right">
          <div class="side-panel-head">
            <strong>右侧控制</strong>
            <span>Player B</span>
          </div>
          <label class="field">
            <span>右侧策略</span>
            <select data-right-agent>
              <option value="rule">Rule-based</option>
              <option value="genetic">Genetic model</option>
            </select>
          </label>
          <label class="field">
            <span>规则难度</span>
            <select data-difficulty>
              <option value="easy">Easy</option>
              <option value="medium" selected>Medium</option>
              <option value="hard">Hard</option>
            </select>
          </label>
          <div class="side-actions">
            <button class="secondary" data-action="load-latest-model-right">Load Latest</button>
            <button class="secondary" data-action="import-model-right">Import JSON</button>
          </div>
          <input data-model-file-right type="file" accept="application/json" hidden />
        </section>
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
  const difficultySelect = root.querySelector<HTMLSelectElement>('[data-difficulty]');
  const restartButton = root.querySelector<HTMLButtonElement>('[data-action="restart"]');
  const trainButton = root.querySelector<HTMLButtonElement>('[data-action="train-genetic"]');
  const leftLoadLatestButton = root.querySelector<HTMLButtonElement>('[data-action="load-latest-model-left"]');
  const rightLoadLatestButton = root.querySelector<HTMLButtonElement>('[data-action="load-latest-model-right"]');
  const leftImportModelButton = root.querySelector<HTMLButtonElement>('[data-action="import-model-left"]');
  const rightImportModelButton = root.querySelector<HTMLButtonElement>('[data-action="import-model-right"]');
  const leftModelFileInput = root.querySelector<HTMLInputElement>('[data-model-file-left]');
  const rightModelFileInput = root.querySelector<HTMLInputElement>('[data-model-file-right]');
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
    !difficultySelect ||
    !restartButton ||
    !trainButton ||
    !leftLoadLatestButton ||
    !rightLoadLatestButton ||
    !leftImportModelButton ||
    !rightImportModelButton ||
    !leftModelFileInput ||
    !rightModelFileInput ||
    !trainingStatusEl ||
    !trainingOutputEl
  ) {
    throw new Error('UI bootstrap failed');
  }

  const winningScore = getConfiguredWinningScore();
  const hitSpeedGain = getConfiguredHitSpeedGain();
  const env = new PongEnv({ winningScore, hitSpeedGain });
  const renderer = new PongRenderer(canvas);
  const keys = new Set<string>();
  let mode: ControlMode = 'human-vs-agent';
  let baselineDifficulty: BaselineDifficulty = 'medium';
  let defaultAgent = createBaselineAgent(baselineDifficulty);
  let trainer = new GeneticTrainer({ opponentDifficulty: baselineDifficulty, winningScore, hitSpeedGain });
  let leftGeneticAgent: Agent | null = null;
  let rightGeneticAgent: Agent | null = null;
  let training = false;

  // 根据 UI 选择器，解析某一侧当前应该使用的人类或智能体控制。
  const resolveAgent = (side: 'left' | 'right'): Agent | null => {
    const selected = side === 'left' ? leftAgentSelect.value : rightAgentSelect.value;
    if (selected === 'human') return null;
    if (selected === 'genetic') return side === 'left' ? leftGeneticAgent : rightGeneticAgent;
    return defaultAgent;
  };

  // 把键盘输入映射成左侧球拍动作。
  const humanAction = (): PongAction => {
    if (keys.has('w') || keys.has('arrowup')) return -1;
    if (keys.has('s') || keys.has('arrowdown')) return 1;
    return 0;
  };

  // 把环境状态同步到顶部 HUD。
  const syncHud = (): void => {
    const snapshot = env.getSnapshot();
    leftScoreEl.textContent = String(snapshot.leftScore);
    rightScoreEl.textContent = String(snapshot.rightScore);
    speedEl.textContent = `${snapshot.speedMultiplier.toFixed(1)}x`;
  };

  // 重开一局，并立刻刷新画面。
  const restart = (): void => {
    applyBaselineDifficulty(baselineDifficulty);
    env.reset();
    syncHud();
    renderer.render(env.getSnapshot());
  };

  // 把基因参数格式化成便于展示的文本。
  const renderGenomeSummary = (genome: RuleGenome): string => {
    return [
      `deadZone=${genome.deadZone.toFixed(3)}`,
      `trackingWeight=${genome.trackingWeight.toFixed(3)}`,
      `velocityWeight=${genome.velocityWeight.toFixed(3)}`,
      `homeBias=${genome.homeBias.toFixed(3)}`,
      `homeTarget=${genome.homeTarget.toFixed(3)}`,
      `attackBias=${genome.attackBias.toFixed(3)}`,
      `attackWindow=${genome.attackWindow.toFixed(3)}`,
      `attackOffsetScale=${genome.attackOffsetScale.toFixed(3)}`,
      `attackOffsetBias=${genome.attackOffsetBias.toFixed(3)}`
    ].join('\n');
  };

  const applyBaselineDifficulty = (difficulty: BaselineDifficulty): void => {
    const profile = getBaselineProfile(difficulty);
    env.setPaddleSpeed('right', env.config.maxPaddleSpeed * profile.speedScale);
    defaultAgent = new RuleBasedAgent(profile.label, profile.agentOptions);
  };

  const rebuildTrainer = (): void => {
    trainer = new GeneticTrainer({ opponentDifficulty: baselineDifficulty, winningScore, hitSpeedGain });
  };

  const syncDifficultyControl = (): void => {
    difficultySelect.disabled = rightAgentSelect.value !== 'rule';
  };

  // 把加载或训练得到的基因挂到指定一侧策略上。
  const applyLoadedGenome = (side: 'left' | 'right', genome: RuleGenome, source: string): void => {
    if (side === 'left') {
      leftGeneticAgent = new ParameterizedRuleAgent(genome, 'Left genetic');
      leftAgentSelect.value = 'genetic';
    } else {
      rightGeneticAgent = new ParameterizedRuleAgent(genome, 'Right genetic');
      rightAgentSelect.value = 'genetic';
      syncDifficultyControl();
    }

    trainingStatusEl.textContent = `Loaded (${source} -> ${side === 'left' ? 'left' : 'right'})`;
    trainingOutputEl.textContent = `已加载 ${side === 'left' ? '左侧' : '右侧'} 训练参数。\n\n${renderGenomeSummary(genome)}`;
    restart();
  };

  const loadLatestModelTo = async (side: 'left' | 'right'): Promise<void> => {
    const button = side === 'left' ? leftLoadLatestButton : rightLoadLatestButton;
    button.disabled = true;
    try {
      const response = await fetch('/models/genetic-latest.json', { cache: 'no-store' });
      if (!response.ok) {
        throw new Error('Latest model not found. Run `npm run train:genetic` first.');
      }

      const model = parseSavedGeneticModel(await response.text());
      applyLoadedGenome(side, model.genome, 'latest');
    } catch (error) {
      trainingStatusEl.textContent = 'Load failed';
      trainingOutputEl.textContent = error instanceof Error ? error.message : '加载模型失败';
    } finally {
      button.disabled = false;
    }
  };

  const importModelTo = async (side: 'left' | 'right', file: File): Promise<void> => {
    try {
      const model = parseSavedGeneticModel(await file.text());
      applyLoadedGenome(side, model.genome, file.name);
    } catch (error) {
      trainingStatusEl.textContent = 'Import failed';
      trainingOutputEl.textContent = error instanceof Error ? error.message : '导入模型失败';
    }
  };

  modeSelect.addEventListener('change', () => {
    mode = modeSelect.value as ControlMode;
    leftAgentSelect.value = mode === 'agent-vs-agent' ? 'rule' : 'human';
    leftAgentSelect.disabled = mode === 'agent-vs-agent';
    restart();
  });
  difficultySelect.addEventListener('change', () => {
    baselineDifficulty = difficultySelect.value as BaselineDifficulty;
    applyBaselineDifficulty(baselineDifficulty);
    rebuildTrainer();
    restart();
  });
  rightAgentSelect.addEventListener('change', () => {
    syncDifficultyControl();
    restart();
  });

  restartButton.addEventListener('click', restart);
  trainButton.addEventListener('click', async () => {
    if (training) return;

    // 在前端线程里运行一个小规模遗传算法演示。
    training = true;
    trainButton.disabled = true;
    trainingStatusEl.textContent = 'Training';
    trainingOutputEl.textContent = '初始化种群并开始评估...\n';
    rebuildTrainer();

    const report = await trainer.train((generationReport) => {
      trainingOutputEl.textContent =
        `generation=${generationReport.generation}\n` +
        `bestFitness=${generationReport.best.fitness.toFixed(3)}\n` +
        `averageFitness=${generationReport.averageFitness.toFixed(3)}\n` +
        `record=${generationReport.best.wins}-${generationReport.best.draws}-${generationReport.best.losses}\n` +
        `averageHits=${generationReport.best.averageHits.toFixed(1)}\n` +
        `averageSteps=${generationReport.best.averageSteps.toFixed(1)}\n\n` +
        renderGenomeSummary(generationReport.best.genome);
    });

    leftGeneticAgent = new ParameterizedRuleAgent(report.best.genome, 'Left genetic');
    leftAgentSelect.value = 'genetic';
    trainingStatusEl.textContent = `Done (Gen ${report.generation})`;
    trainingOutputEl.textContent =
      `训练完成，已把最佳个体挂到左侧策略。\n\n` +
      `bestFitness=${report.best.fitness.toFixed(3)}\n` +
      `averageFitness=${report.averageFitness.toFixed(3)}\n` +
      `record=${report.best.wins}-${report.best.draws}-${report.best.losses}\n` +
      `averageHits=${report.best.averageHits.toFixed(1)}\n` +
      `averageSteps=${report.best.averageSteps.toFixed(1)}\n\n` +
      renderGenomeSummary(report.best.genome);
    training = false;
    trainButton.disabled = false;
    restart();
  });
  leftLoadLatestButton.addEventListener('click', () => {
    void loadLatestModelTo('left');
  });
  rightLoadLatestButton.addEventListener('click', () => {
    void loadLatestModelTo('right');
  });
  leftImportModelButton.addEventListener('click', () => {
    leftModelFileInput.click();
  });
  rightImportModelButton.addEventListener('click', () => {
    rightModelFileInput.click();
  });
  leftModelFileInput.addEventListener('change', async () => {
    const file = leftModelFileInput.files?.[0];
    if (!file) return;

    await importModelTo('left', file);
    leftModelFileInput.value = '';
  });
  rightModelFileInput.addEventListener('change', async () => {
    const file = rightModelFileInput.files?.[0];
    if (!file) return;

    await importModelTo('right', file);
    rightModelFileInput.value = '';
  });

  // 记录当前按下的控制键。
  window.addEventListener('keydown', (event) => {
    const key = event.key.toLowerCase();
    if (['w', 's', 'arrowup', 'arrowdown'].includes(key)) event.preventDefault();
    keys.add(key);
  });

  window.addEventListener('keyup', (event) => {
    keys.delete(event.key.toLowerCase());
  });

  let lastTime = performance.now();
  // 主循环：采样动作、推进环境、同步 HUD、重绘画面。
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

  syncDifficultyControl();
  restart();
  requestAnimationFrame(frame);
}

function createBaselineAgent(difficulty: BaselineDifficulty): RuleBasedAgent {
  const profile = getBaselineProfile(difficulty);
  return new RuleBasedAgent(profile.label, profile.agentOptions);
}
