import {
  DqnAgent,
  DqnTfjsAgent,
  ParameterizedRuleAgent,
  PpoTfjsAgent,
  QLearningAgent,
  RuleBasedAgent,
  getBaselineProfile,
  type BaselineDifficulty,
  type DqnPolicy,
  type DqnTfjsPolicy,
  type PpoTfjsPolicy,
  type QLearningPolicy,
  type RuleGenome
} from './agents';
import { PongEnv } from './core/pongEnv';
import { PongRenderer } from './core/renderer';
import type { Agent, PongAction } from './core/types';
import { parseSavedDqnModel } from './trainers/dqn';
import { parseSavedDqnTfjsModel } from './trainers/dqnTfjs';
import { GeneticTrainer, parseSavedGeneticModel } from './trainers/genetic';
import { parseSavedPpoTfjsModel } from './trainers/ppoTfjs';
import { QLearningTrainer, parseSavedQLearningModel } from './trainers/qLearning';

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
              <option value="rl">Q-learning model</option>
              <option value="dqn">DQN model</option>
              <option value="dqn-tfjs">tfjs Double DQN</option>
              <option value="ppo-tfjs">tfjs PPO</option>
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
          <button class="secondary" data-action="train-q-learning">Train Left RL</button>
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
              <option value="rl">Q-learning model</option>
              <option value="dqn">DQN model</option>
              <option value="dqn-tfjs">tfjs Double DQN</option>
              <option value="ppo-tfjs">tfjs PPO</option>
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
            <strong>Training Lab</strong>
            <span data-train-status>Idle</span>
          </div>
          <pre data-train-output>点击 "Train Left GA" 或 "Train Left RL"。当前训练按钮仍然对应 GA / tabular Q-learning；新的 tfjs Double DQN / PPO 通过脚本离线训练后，可在这里 Load Latest 或 Import JSON 做对比。</pre>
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
  const trainRlButton = root.querySelector<HTMLButtonElement>('[data-action="train-q-learning"]');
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
    !trainRlButton ||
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
  let qLearningTrainer = new QLearningTrainer({
    opponentDifficulty: baselineDifficulty,
    winningScore,
    hitSpeedGain,
    episodes: 800,
    reportInterval: 50
  });
  let leftGeneticAgent: Agent | null = null;
  let rightGeneticAgent: Agent | null = null;
  let leftRlAgent: Agent | null = null;
  let rightRlAgent: Agent | null = null;
  let leftDqnAgent: Agent | null = null;
  let rightDqnAgent: Agent | null = null;
  let leftDqnTfjsAgent: Agent | null = null;
  let rightDqnTfjsAgent: Agent | null = null;
  let leftPpoTfjsAgent: Agent | null = null;
  let rightPpoTfjsAgent: Agent | null = null;
  let training = false;

  // 根据 UI 选择器，解析某一侧当前应该使用的人类或智能体控制。
  const resolveAgent = (side: 'left' | 'right'): Agent | null => {
    const selected = side === 'left' ? leftAgentSelect.value : rightAgentSelect.value;
    if (selected === 'human') return null;
    if (selected === 'genetic') return side === 'left' ? leftGeneticAgent : rightGeneticAgent;
    if (selected === 'rl') return side === 'left' ? leftRlAgent : rightRlAgent;
    if (selected === 'dqn') return side === 'left' ? leftDqnAgent : rightDqnAgent;
    if (selected === 'dqn-tfjs') return side === 'left' ? leftDqnTfjsAgent : rightDqnTfjsAgent;
    if (selected === 'ppo-tfjs') return side === 'left' ? leftPpoTfjsAgent : rightPpoTfjsAgent;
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
    qLearningTrainer = new QLearningTrainer({
      opponentDifficulty: baselineDifficulty,
      winningScore,
      hitSpeedGain,
      episodes: 800,
      reportInterval: 50
    });
  };

  const syncDifficultyControl = (): void => {
    difficultySelect.disabled = !['rule', 'rl'].includes(rightAgentSelect.value);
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

  const applyLoadedQPolicy = (side: 'left' | 'right', policy: QLearningPolicy, source: string): void => {
    if (side === 'left') {
      leftRlAgent = new QLearningAgent(policy, 'Left Q-learning');
      leftAgentSelect.value = 'rl';
    } else {
      rightRlAgent = new QLearningAgent(policy, 'Right Q-learning');
      rightAgentSelect.value = 'rl';
      syncDifficultyControl();
    }

    trainingStatusEl.textContent = `Loaded (${source} -> ${side === 'left' ? 'left' : 'right'})`;
    trainingOutputEl.textContent =
      `已加载 ${side === 'left' ? '左侧' : '右侧'} Q-learning 模型。\n\n` +
      `states=${Object.keys(policy.qTable).length}\n` +
      `buckets=${Object.values(policy.buckets).join('/')}`;
    restart();
  };

  const applyLoadedDqnPolicy = (side: 'left' | 'right', policy: DqnPolicy, source: string): void => {
    if (side === 'left') {
      leftDqnAgent = new DqnAgent(policy, 'Left DQN');
      leftAgentSelect.value = 'dqn';
    } else {
      rightDqnAgent = new DqnAgent(policy, 'Right DQN');
      rightAgentSelect.value = 'dqn';
      syncDifficultyControl();
    }

    trainingStatusEl.textContent = `Loaded (${source} -> ${side === 'left' ? 'left' : 'right'})`;
    trainingOutputEl.textContent =
      `已加载 ${side === 'left' ? '左侧' : '右侧'} 旧版 DQN 模型。\n\n` +
      `hidden=${policy.weights.hiddenSize}\n` +
      `input=${policy.weights.inputSize}\n` +
      `output=${policy.weights.outputSize}`;
    restart();
  };

  const applyLoadedDqnTfjsPolicy = (side: 'left' | 'right', policy: DqnTfjsPolicy, source: string): void => {
    if (side === 'left') {
      leftDqnTfjsAgent = new DqnTfjsAgent(policy, 'Left tfjs Double DQN');
      leftAgentSelect.value = 'dqn-tfjs';
    } else {
      rightDqnTfjsAgent = new DqnTfjsAgent(policy, 'Right tfjs Double DQN');
      rightAgentSelect.value = 'dqn-tfjs';
      syncDifficultyControl();
    }

    trainingStatusEl.textContent = `Loaded (${source} -> ${side === 'left' ? 'left' : 'right'})`;
    trainingOutputEl.textContent =
      `已加载 ${side === 'left' ? '左侧' : '右侧'} tfjs Double DQN 模型。\n\n` +
      `hidden=${policy.weights.hiddenSize}\n` +
      `input=${policy.weights.inputSize}\n` +
      `output=${policy.weights.outputSize}`;
    restart();
  };

  const applyLoadedPpoTfjsPolicy = (side: 'left' | 'right', policy: PpoTfjsPolicy, source: string): void => {
    if (side === 'left') {
      leftPpoTfjsAgent = new PpoTfjsAgent(policy, 'Left tfjs PPO');
      leftAgentSelect.value = 'ppo-tfjs';
    } else {
      rightPpoTfjsAgent = new PpoTfjsAgent(policy, 'Right tfjs PPO');
      rightAgentSelect.value = 'ppo-tfjs';
      syncDifficultyControl();
    }

    trainingStatusEl.textContent = `Loaded (${source} -> ${side === 'left' ? 'left' : 'right'})`;
    trainingOutputEl.textContent =
      `已加载 ${side === 'left' ? '左侧' : '右侧'} tfjs PPO 模型。\n\n` +
      `hidden=${policy.actor.hiddenSize}\n` +
      `input=${policy.actor.inputSize}\n` +
      `output=${policy.actor.outputSize}`;
    restart();
  };

  const parseAndApplyModel = (side: 'left' | 'right', input: string, source: string): void => {
    try {
      const geneticModel = parseSavedGeneticModel(input);
      applyLoadedGenome(side, geneticModel.genome, source);
      return;
    } catch {}

    try {
      const qLearningModel = parseSavedQLearningModel(input);
      applyLoadedQPolicy(side, {
        buckets: qLearningModel.buckets,
        qTable: qLearningModel.qTable
      }, source);
      return;
    } catch {}

    try {
      const dqnModel = parseSavedDqnModel(input);
      applyLoadedDqnPolicy(side, {
        observationMean: dqnModel.observationMean,
        observationScale: dqnModel.observationScale,
        weights: dqnModel.weights
      }, source);
      return;
    } catch {}

    try {
      const dqnTfjsModel = parseSavedDqnTfjsModel(input);
      applyLoadedDqnTfjsPolicy(side, {
        observationMean: dqnTfjsModel.observationMean,
        observationScale: dqnTfjsModel.observationScale,
        weights: dqnTfjsModel.weights
      }, source);
      return;
    } catch {}

    const ppoTfjsModel = parseSavedPpoTfjsModel(input);
    applyLoadedPpoTfjsPolicy(side, {
      observationMean: ppoTfjsModel.observationMean,
      observationScale: ppoTfjsModel.observationScale,
      actor: ppoTfjsModel.actor
    }, source);
  };

  const loadLatestModelTo = async (side: 'left' | 'right'): Promise<void> => {
    const button = side === 'left' ? leftLoadLatestButton : rightLoadLatestButton;
    const selected = side === 'left' ? leftAgentSelect.value : rightAgentSelect.value;
    const latestPath =
      selected === 'rl'
        ? '/models/q-learning-latest.json'
        : selected === 'dqn'
          ? '/models/dqn-latest.json'
          : selected === 'dqn-tfjs'
            ? '/models/dqn-tfjs-latest.json'
            : selected === 'ppo-tfjs'
              ? '/models/ppo-tfjs-latest.json'
            : '/models/genetic-latest.json';
    button.disabled = true;
    try {
      const response = await fetch(latestPath, { cache: 'no-store' });
      if (!response.ok) {
        throw new Error(
          selected === 'rl'
            ? 'Latest RL model not found. Run `npm run train:q-learning` first.'
            : selected === 'dqn'
              ? 'Latest DQN model not found. Run `npm run train:dqn` first.'
              : selected === 'dqn-tfjs'
                ? 'Latest tfjs Double DQN model not found. Run `npm run train:dqn-tfjs` first.'
                : selected === 'ppo-tfjs'
                  ? 'Latest tfjs PPO model not found. Run `npm run train:ppo-tfjs` first.'
            : 'Latest genetic model not found. Run `npm run train:genetic` first.'
        );
      }

      parseAndApplyModel(side, await response.text(), 'latest');
    } catch (error) {
      trainingStatusEl.textContent = 'Load failed';
      trainingOutputEl.textContent = error instanceof Error ? error.message : '加载模型失败';
    } finally {
      button.disabled = false;
    }
  };

  const importModelTo = async (side: 'left' | 'right', file: File): Promise<void> => {
    try {
      parseAndApplyModel(side, await file.text(), file.name);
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
    trainRlButton.disabled = true;
    trainingStatusEl.textContent = 'Training';
    trainingOutputEl.textContent = '初始化种群并开始评估...\n';
    rebuildTrainer();

    try {
      const report = await trainer.train((generationReport) => {
        trainingOutputEl.textContent =
          `generation=${generationReport.generation}\n` +
          `bestFitness=${generationReport.best.fitness.toFixed(3)}\n` +
          `averageFitness=${generationReport.averageFitness.toFixed(3)}\n` +
          `record=${generationReport.best.wins}-${generationReport.best.draws}-${generationReport.best.losses}\n` +
          `averageHits=${generationReport.best.averageHits.toFixed(1)}\n` +
          `averageMovement=${generationReport.best.averageMovement.toFixed(1)}\n` +
          `averageLateAdjustment=${generationReport.best.averageInterceptAdjustment.toFixed(1)}\n` +
          `averagePostHitMovement=${generationReport.best.averagePostHitMovement.toFixed(1)}\n` +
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
        `averageMovement=${report.best.averageMovement.toFixed(1)}\n` +
        `averageLateAdjustment=${report.best.averageInterceptAdjustment.toFixed(1)}\n` +
        `averagePostHitMovement=${report.best.averagePostHitMovement.toFixed(1)}\n` +
        `averageSteps=${report.best.averageSteps.toFixed(1)}\n\n` +
        renderGenomeSummary(report.best.genome);
      restart();
    } catch (error) {
      trainingStatusEl.textContent = 'Training failed';
      trainingOutputEl.textContent = error instanceof Error ? error.message : '遗传算法训练失败';
    } finally {
      training = false;
      trainButton.disabled = false;
      trainRlButton.disabled = false;
    }
  });
  trainRlButton.addEventListener('click', async () => {
    if (training) return;

    training = true;
    trainButton.disabled = true;
    trainRlButton.disabled = true;
    trainingStatusEl.textContent = 'Training';
    trainingOutputEl.textContent = '初始化 Q-table 并开始训练...\n';
    rebuildTrainer();

    try {
      const result = await qLearningTrainer.train((report) => {
        trainingOutputEl.textContent =
          `episode=${report.episode}\n` +
          `epsilon=${report.epsilon.toFixed(3)}\n` +
          `averageReward=${report.averageReward.toFixed(3)}\n` +
          `averageSteps=${report.averageSteps.toFixed(1)}\n` +
          `wins=${report.wins}\n` +
          `losses=${report.losses}\n` +
          `qStates=${report.qStates}\n` +
          `buckets=${Object.values(qLearningTrainer.config.buckets).join('/')}`;
      });

      leftRlAgent = new QLearningAgent(result.policy, 'Left Q-learning');
      leftAgentSelect.value = 'rl';
      trainingStatusEl.textContent = `Done (Ep ${result.episode})`;
      trainingOutputEl.textContent =
        `Q-learning 训练完成，已把策略挂到左侧。\n\n` +
        `epsilon=${result.epsilon.toFixed(3)}\n` +
        `averageReward=${result.averageReward.toFixed(3)}\n` +
        `averageSteps=${result.averageSteps.toFixed(1)}\n` +
        `wins=${result.wins}\n` +
        `losses=${result.losses}\n` +
        `qStates=${result.qStates}\n` +
        `buckets=${Object.values(result.policy.buckets).join('/')}`;
      restart();
    } catch (error) {
      trainingStatusEl.textContent = 'Training failed';
      trainingOutputEl.textContent = error instanceof Error ? error.message : 'Q-learning 训练失败';
    } finally {
      training = false;
      trainButton.disabled = false;
      trainRlButton.disabled = false;
    }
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
