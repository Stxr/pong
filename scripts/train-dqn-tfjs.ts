import * as tf from '@tensorflow/tfjs';
import { config as loadDotenv } from 'dotenv';
import { readFile } from 'node:fs/promises';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { DqnTfjsTrainer, buildSavedDqnTfjsModel, parseSavedDqnTfjsModel } from '../src/trainers/dqnTfjs/index.ts';
import type { BaselineDifficulty } from '../src/agents/index.ts';

loadDotenv();

async function main(): Promise<void> {
  await initializeTfjsBackend();

  let config = {
    episodes: readNumberEnv('DQN_TFJS_EPISODES', 12000),
    learningRate: readNumberEnv('DQN_TFJS_LR', 0.00035),
    discountFactor: readNumberEnv('DQN_TFJS_GAMMA', 0.99),
    epsilonStart: readNumberEnv('DQN_TFJS_EPSILON_START', 1),
    epsilonEnd: readNumberEnv('DQN_TFJS_EPSILON_END', 0.05),
    epsilonDecay: readNumberEnv('DQN_TFJS_EPSILON_DECAY', 0.9996),
    maxStepsPerEpisode: readNumberEnv('DQN_TFJS_MAX_STEPS', 24000),
    reportInterval: readNumberEnv('DQN_TFJS_REPORT_INTERVAL', 100),
    replayCapacity: readNumberEnv('DQN_TFJS_REPLAY_CAPACITY', 50000),
    batchSize: readNumberEnv('DQN_TFJS_BATCH_SIZE', 128),
    warmupSteps: readNumberEnv('DQN_TFJS_WARMUP_STEPS', 3000),
    trainInterval: readNumberEnv('DQN_TFJS_TRAIN_INTERVAL', 4),
    hiddenSize: readNumberEnv('DQN_TFJS_HIDDEN_SIZE', 128),
    tau: readNumberEnv('DQN_TFJS_TAU', 0.01),
    winningScore: readNumberEnv('DQN_TFJS_WINNING_SCORE', 7),
    hitSpeedGain: readNumberEnv('DQN_TFJS_HIT_SPEED_GAIN', 0.045),
    opponentDifficulty: readDifficultyEnv('DQN_TFJS_OPPONENT', 'easy')
  } satisfies ConstructorParameters<typeof DqnTfjsTrainer>[0];
  const initModelPath = readStringEnv('DQN_TFJS_INIT_MODEL');

  let carriedWeights: ReturnType<DqnTfjsTrainer['createAgent']>['policy']['weights'] | null = null;
  if (initModelPath) {
    const resolved = resolve(process.cwd(), initModelPath);
    const model = parseSavedDqnTfjsModel(await readFile(resolved, 'utf8'));
    config = {
      ...config,
      hiddenSize: model.config.hiddenSize
    };
    carriedWeights = model.weights;
    console.log(`Loaded init model: ${resolved}`);
    if (model.config.hiddenSize !== readNumberEnv('DQN_TFJS_HIDDEN_SIZE', 128)) {
      console.log(`Using hiddenSize=${model.config.hiddenSize} from init model`);
    }
  }

  console.log('Starting headless tfjs Double DQN training...');
  console.log(JSON.stringify(config, null, 2));

  const trainer = new DqnTfjsTrainer(config);
  if (carriedWeights) {
    trainer.loadPolicy({ weights: carriedWeights });
  }
  const result = await trainer.train((report) => {
    console.log(
      `episode=${report.episode} epsilon=${report.epsilon.toFixed(3)} avgReward=${report.averageReward.toFixed(3)} avgSteps=${report.averageSteps.toFixed(1)} wins=${report.wins} losses=${report.losses} replay=${report.replaySize}`
    );
  });

  const model = buildSavedDqnTfjsModel(result, trainer.config);
  const serialized = `${JSON.stringify(model, null, 2)}\n`;
  const artifactPath = resolve(process.cwd(), 'artifacts/dqn-tfjs/latest.json');
  const publicPath = resolve(process.cwd(), 'public/models/dqn-tfjs-latest.json');

  await mkdir(dirname(artifactPath), { recursive: true });
  await mkdir(dirname(publicPath), { recursive: true });
  await writeFile(artifactPath, serialized, 'utf8');
  await writeFile(publicPath, serialized, 'utf8');

  console.log(`Saved artifact model: ${artifactPath}`);
  console.log(`Saved public model: ${publicPath}`);
}

async function initializeTfjsBackend(): Promise<void> {
  try {
    await import('@tensorflow/tfjs-node');
  } catch {}

  const backend = process.env.DQN_TFJS_BACKEND?.trim() || 'cpu';
  await tf.setBackend(backend);
  await tf.ready();
  console.log(`tfjs backend=${tf.getBackend()}`);
}

function readNumberEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

function readDifficultyEnv(name: string, fallback: BaselineDifficulty): BaselineDifficulty {
  const raw = process.env[name];
  if (raw === 'easy' || raw === 'medium' || raw === 'hard') return raw;
  return fallback;
}

function readStringEnv(name: string): string | undefined {
  const raw = process.env[name]?.trim();
  return raw ? raw : undefined;
}

void main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
