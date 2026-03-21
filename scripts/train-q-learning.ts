import { config as loadDotenv } from 'dotenv';
import { readFile } from 'node:fs/promises';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import type { BaselineDifficulty } from '../src/agents/index.ts';
import { QLearningTrainer, buildSavedQLearningModel, parseSavedQLearningModel } from '../src/trainers/qLearning/index.ts';

loadDotenv();

async function main(): Promise<void> {
  let baseConfig = {
    episodes: readNumberEnv('Q_LEARNING_EPISODES', 12000),
    learningRate: readNumberEnv('Q_LEARNING_LR', 0.1),
    discountFactor: readNumberEnv('Q_LEARNING_GAMMA', 0.985),
    epsilonStart: readNumberEnv('Q_LEARNING_EPSILON_START', 1),
    epsilonEnd: readNumberEnv('Q_LEARNING_EPSILON_END', 0.02),
    epsilonDecay: readNumberEnv('Q_LEARNING_EPSILON_DECAY', 0.9995),
    maxStepsPerEpisode: readNumberEnv('Q_LEARNING_MAX_STEPS', 3600),
    reportInterval: readNumberEnv('Q_LEARNING_REPORT_INTERVAL', 100),
    winningScore: readNumberEnv('Q_LEARNING_WINNING_SCORE', 7),
    hitSpeedGain: readNumberEnv('Q_LEARNING_HIT_SPEED_GAIN', 0.045),
    opponentDifficulty: readDifficultyEnv('Q_LEARNING_OPPONENT', 'easy'),
    buckets: {
      selfY: readNumberEnv('Q_LEARNING_BUCKET_SELF_Y', 6),
      opponentY: readNumberEnv('Q_LEARNING_BUCKET_OPPONENT_Y', 6),
      ballX: readNumberEnv('Q_LEARNING_BUCKET_BALL_X', 10),
      ballY: readNumberEnv('Q_LEARNING_BUCKET_BALL_Y', 10),
      ballVx: readNumberEnv('Q_LEARNING_BUCKET_BALL_VX', 4),
      ballVy: readNumberEnv('Q_LEARNING_BUCKET_BALL_VY', 4),
      speedMultiplier: readNumberEnv('Q_LEARNING_BUCKET_SPEED_MULTIPLIER', 3)
    }
  } satisfies ConstructorParameters<typeof QLearningTrainer>[0];
  const opponentSequence = readDifficultyListEnv('Q_LEARNING_OPPONENT_SEQUENCE');
  const stageEpisodes = readNumberEnv('Q_LEARNING_STAGE_EPISODES', 4000);
  const initModelPath = readStringEnv('Q_LEARNING_INIT_MODEL');

  let carriedPolicy: ReturnType<QLearningTrainer['createAgent']>['policy'] | null = null;
  if (initModelPath) {
    const resolved = resolve(process.cwd(), initModelPath);
    const model = parseSavedQLearningModel(await readFile(resolved, 'utf8'));
    baseConfig = {
      ...baseConfig,
      buckets: model.buckets
    };
    carriedPolicy = {
      buckets: model.buckets,
      qTable: model.qTable
    };
    console.log(`Loaded init model: ${resolved}`);
  }

  console.log('Starting headless Q-learning training...');
  console.log(
    `episodes=${baseConfig.episodes} lr=${baseConfig.learningRate} gamma=${baseConfig.discountFactor} epsilonStart=${baseConfig.epsilonStart} epsilonEnd=${baseConfig.epsilonEnd} decay=${baseConfig.epsilonDecay} opponent=${baseConfig.opponentDifficulty}`
  );

  let finalTrainer: QLearningTrainer;
  let result;

  if (opponentSequence.length === 0) {
    finalTrainer = new QLearningTrainer(baseConfig);
    if (carriedPolicy) {
      finalTrainer.loadPolicy(carriedPolicy);
    }
    result = await runTrainingStage(finalTrainer, finalTrainer.config.opponentDifficulty);
  } else {
    console.log(`curriculum=${opponentSequence.join(' -> ')} stageEpisodes=${stageEpisodes}`);
    let latestResult = null;
    let latestTrainer: QLearningTrainer | null = null;

    for (const difficulty of opponentSequence) {
      const trainer = new QLearningTrainer({
        ...baseConfig,
        episodes: stageEpisodes,
        opponentDifficulty: difficulty
      });
      if (carriedPolicy) {
        trainer.loadPolicy(carriedPolicy);
      }

      latestResult = await runTrainingStage(trainer, difficulty);
      carriedPolicy = latestResult.policy;
      latestTrainer = trainer;
    }

    if (!latestResult || !latestTrainer) {
      throw new Error('Q-learning curriculum produced no result');
    }

    finalTrainer = latestTrainer;
    result = latestResult;
  }

  const model = buildSavedQLearningModel(result, finalTrainer.config);
  const json = `${JSON.stringify(model, null, 2)}\n`;
  const artifactPath = resolve(process.cwd(), 'artifacts/q-learning/latest.json');
  const publicPath = resolve(process.cwd(), 'public/models/q-learning-latest.json');

  await ensureParentDir(artifactPath);
  await ensureParentDir(publicPath);
  await writeFile(artifactPath, json, 'utf8');
  await writeFile(publicPath, json, 'utf8');

  console.log('');
  console.log(`Completed at episode ${result.episode}`);
  console.log(`Saved artifact: ${artifactPath}`);
  console.log(`Saved public model: ${publicPath}`);
}

async function runTrainingStage(trainer: QLearningTrainer, difficulty: BaselineDifficulty) {
  console.log(`stage=${difficulty} episodes=${trainer.config.episodes}`);

  return trainer.train((report) => {
    console.log(
      [
        `stage=${difficulty}`,
        `ep=${report.episode}`,
        `epsilon=${report.epsilon.toFixed(3)}`,
        `avgReward=${report.averageReward.toFixed(3)}`,
        `avgSteps=${report.averageSteps.toFixed(1)}`,
        `wins=${report.wins}`,
        `losses=${report.losses}`,
        `qStates=${report.qStates}`
      ].join(' ')
    );
  });
}

async function ensureParentDir(pathname: string): Promise<void> {
  await mkdir(dirname(pathname), { recursive: true });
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

function readStringEnv(name: string): string | undefined {
  const raw = process.env[name]?.trim();
  return raw ? raw : undefined;
}

void main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
