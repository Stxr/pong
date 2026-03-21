import * as tf from '@tensorflow/tfjs';
import { config as loadDotenv } from 'dotenv';
import { mkdir, readFile, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { PpoTfjsTrainer, buildSavedPpoTfjsModel, parseSavedPpoTfjsModel } from '../src/trainers/ppoTfjs/index.ts';
import type { BaselineDifficulty } from '../src/agents/index.ts';

loadDotenv();

async function main(): Promise<void> {
  await initializeTfjsBackend();

  let config = {
    episodes: readNumberEnv('PPO_TFJS_EPISODES', 12000),
    rolloutEpisodes: readNumberEnv('PPO_TFJS_ROLLOUT_EPISODES', 24),
    epochsPerUpdate: readNumberEnv('PPO_TFJS_EPOCHS_PER_UPDATE', 4),
    minibatchSize: readNumberEnv('PPO_TFJS_MINIBATCH_SIZE', 128),
    learningRate: readNumberEnv('PPO_TFJS_LR', 0.0003),
    discountFactor: readNumberEnv('PPO_TFJS_GAMMA', 0.99),
    gaeLambda: readNumberEnv('PPO_TFJS_GAE_LAMBDA', 0.95),
    clipRatio: readNumberEnv('PPO_TFJS_CLIP_RATIO', 0.2),
    entropyCoefficient: readNumberEnv('PPO_TFJS_ENTROPY_COEF', 0.01),
    valueCoefficient: readNumberEnv('PPO_TFJS_VALUE_COEF', 0.5),
    maxStepsPerEpisode: readNumberEnv('PPO_TFJS_MAX_STEPS', 24000),
    reportInterval: readNumberEnv('PPO_TFJS_REPORT_INTERVAL', 96),
    hiddenSize: readNumberEnv('PPO_TFJS_HIDDEN_SIZE', 128),
    winningScore: readNumberEnv('PPO_TFJS_WINNING_SCORE', 7),
    hitSpeedGain: readNumberEnv('PPO_TFJS_HIT_SPEED_GAIN', 0.045),
    opponentDifficulty: readDifficultyEnv('PPO_TFJS_OPPONENT', 'hard')
  } satisfies ConstructorParameters<typeof PpoTfjsTrainer>[0];
  const opponentSequence = readDifficultyListEnv('PPO_TFJS_OPPONENT_SEQUENCE');
  const stageEpisodes = readNumberEnv('PPO_TFJS_STAGE_EPISODES', 256);

  console.log('Starting headless tfjs PPO training...');
  console.log(JSON.stringify(config, null, 2));

  const initModelPath = process.env.PPO_TFJS_INIT_MODEL?.trim();
  let carriedPolicy: { actor: typeof import('../src/agents/index.ts').DqnTfjsNetworkWeights; critic: typeof import('../src/agents/index.ts').DqnTfjsNetworkWeights } | null =
    null;

  if (initModelPath) {
    const model = parseSavedPpoTfjsModel(await readFile(resolve(process.cwd(), initModelPath), 'utf8'));
    config = {
      ...config,
      hiddenSize: model.config.hiddenSize
    };
    carriedPolicy = { actor: model.actor, critic: model.critic };
    console.log(`Loaded init model: ${resolve(process.cwd(), initModelPath)}`);
    if (model.config.hiddenSize !== readNumberEnv('PPO_TFJS_HIDDEN_SIZE', 128)) {
      console.log(`Using hiddenSize=${model.config.hiddenSize} from init model`);
    }
  }

  let finalTrainer: PpoTfjsTrainer;
  let result;

  if (opponentSequence.length === 0) {
    finalTrainer = new PpoTfjsTrainer(config);
    if (carriedPolicy) {
      finalTrainer.loadPolicy(carriedPolicy);
    }
    result = await runTrainingStage(finalTrainer, finalTrainer.config.opponentDifficulty);
  } else {
    console.log(`curriculum=${opponentSequence.join(' -> ')} stageEpisodes=${stageEpisodes}`);
    let latestResult: Awaited<ReturnType<typeof runTrainingStage>> | null = null;
    let latestTrainer: PpoTfjsTrainer | null = null;

    for (const difficulty of opponentSequence) {
      const trainer = new PpoTfjsTrainer({
        ...config,
        episodes: stageEpisodes,
        opponentDifficulty: difficulty
      });
      if (carriedPolicy) {
        trainer.loadPolicy(carriedPolicy);
      }

      latestResult = await runTrainingStage(trainer, difficulty);
      carriedPolicy = {
        actor: latestResult.policy.actor,
        critic: latestResult.policy.critic
      };
      latestTrainer = trainer;
    }

    if (!latestResult || !latestTrainer) {
      throw new Error('PPO curriculum produced no result');
    }

    finalTrainer = latestTrainer;
    result = latestResult;
  }

  const model = buildSavedPpoTfjsModel(result, finalTrainer.config);
  const serialized = `${JSON.stringify(model, null, 2)}\n`;
  const artifactPath = resolve(process.cwd(), 'artifacts/ppo-tfjs/latest.json');
  const publicPath = resolve(process.cwd(), 'public/models/ppo-tfjs-latest.json');

  await mkdir(dirname(artifactPath), { recursive: true });
  await mkdir(dirname(publicPath), { recursive: true });
  await writeFile(artifactPath, serialized, 'utf8');
  await writeFile(publicPath, serialized, 'utf8');

  console.log(`Saved artifact model: ${artifactPath}`);
  console.log(`Saved public model: ${publicPath}`);
}

async function runTrainingStage(trainer: PpoTfjsTrainer, difficulty: BaselineDifficulty) {
  console.log(`stage=${difficulty} episodes=${trainer.config.episodes}`);

  return trainer.train((report) => {
    console.log(
      [
        `stage=${difficulty}`,
        `ep=${report.episode}`,
        `avgReward=${report.averageReward.toFixed(3)}`,
        `avgSteps=${report.averageSteps.toFixed(1)}`,
        `wins=${report.wins}`,
        `losses=${report.losses}`,
        `updates=${report.updates}`
      ].join(' ')
    );
  });
}

async function initializeTfjsBackend(): Promise<void> {
  try {
    await import('@tensorflow/tfjs-node');
  } catch {}

  const backend = process.env.PPO_TFJS_BACKEND?.trim() || 'cpu';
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

function readDifficultyListEnv(name: string): BaselineDifficulty[] {
  const raw = process.env[name]?.trim();
  if (!raw) return [];

  return raw
    .split(',')
    .map((item) => item.trim())
    .filter((item): item is BaselineDifficulty => item === 'easy' || item === 'medium' || item === 'hard');
}

void main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
