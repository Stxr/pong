import { config as loadDotenv } from 'dotenv';
import { readFile } from 'node:fs/promises';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { ParameterizedRuleAgent, type BaselineDifficulty } from '../src/agents/index.ts';
import { DqnTrainer, buildSavedDqnModel, parseSavedDqnModel } from '../src/trainers/dqn/index.ts';
import { parseSavedGeneticModel } from '../src/trainers/genetic/index.ts';

loadDotenv();

async function main(): Promise<void> {
  let baseConfig = {
    episodes: readNumberEnv('DQN_EPISODES', 15000),
    learningRate: readNumberEnv('DQN_LR', 0.0009),
    discountFactor: readNumberEnv('DQN_GAMMA', 0.99),
    epsilonStart: readNumberEnv('DQN_EPSILON_START', 1),
    epsilonEnd: readNumberEnv('DQN_EPSILON_END', 0.05),
    epsilonDecay: readNumberEnv('DQN_EPSILON_DECAY', 0.9996),
    maxStepsPerEpisode: readNumberEnv('DQN_MAX_STEPS', 24000),
    reportInterval: readNumberEnv('DQN_REPORT_INTERVAL', 100),
    replayCapacity: readNumberEnv('DQN_REPLAY_CAPACITY', 30000),
    batchSize: readNumberEnv('DQN_BATCH_SIZE', 64),
    warmupSteps: readNumberEnv('DQN_WARMUP_STEPS', 1500),
    trainInterval: readNumberEnv('DQN_TRAIN_INTERVAL', 4),
    targetSyncInterval: readNumberEnv('DQN_TARGET_SYNC_INTERVAL', 400),
    hiddenSize: readNumberEnv('DQN_HIDDEN_SIZE', 32),
    winningScore: readNumberEnv('DQN_WINNING_SCORE', 7),
    hitSpeedGain: readNumberEnv('DQN_HIT_SPEED_GAIN', 0.045),
    opponentDifficulty: readDifficultyEnv('DQN_OPPONENT', 'easy')
  } satisfies ConstructorParameters<typeof DqnTrainer>[0];
  const opponentSequence = readDifficultyListEnv('DQN_OPPONENT_SEQUENCE');
  const stageEpisodes = readNumberEnv('DQN_STAGE_EPISODES', 5000);
  const teacherModelPath = readStringEnv('DQN_TEACHER_MODEL');
  const initModelPath = readStringEnv('DQN_INIT_MODEL');

  let carriedWeights: ReturnType<DqnTrainer['createAgent']>['policy']['weights'] | null = null;
  if (initModelPath) {
    const resolved = resolve(process.cwd(), initModelPath);
    const model = parseSavedDqnModel(await readFile(resolved, 'utf8'));
    baseConfig = {
      ...baseConfig,
      hiddenSize: model.config.hiddenSize
    };
    carriedWeights = model.weights;
    console.log(`Loaded init model: ${resolved}`);
    if (model.config.hiddenSize !== readNumberEnv('DQN_HIDDEN_SIZE', 32)) {
      console.log(`Using hiddenSize=${model.config.hiddenSize} from init model`);
    }
  }

  console.log('Starting headless DQN training...');
  console.log(
    `episodes=${baseConfig.episodes} lr=${baseConfig.learningRate} gamma=${baseConfig.discountFactor} epsilonStart=${baseConfig.epsilonStart} epsilonEnd=${baseConfig.epsilonEnd} decay=${baseConfig.epsilonDecay} opponent=${baseConfig.opponentDifficulty}`
  );

  let finalTrainer: DqnTrainer;
  let result;

  if (opponentSequence.length === 0) {
    finalTrainer = new DqnTrainer(baseConfig);
    if (carriedWeights) {
      finalTrainer.loadPolicy({ weights: carriedWeights });
    } else {
      await maybePretrainTeacher(finalTrainer, teacherModelPath, baseConfig);
    }
    result = await runTrainingStage(finalTrainer, finalTrainer.config.opponentDifficulty);
  } else {
    console.log(`curriculum=${opponentSequence.join(' -> ')} stageEpisodes=${stageEpisodes}`);
    let latestResult = null;
    let latestTrainer: DqnTrainer | null = null;

    for (const difficulty of opponentSequence) {
      const trainer = new DqnTrainer({
        ...baseConfig,
        episodes: stageEpisodes,
        opponentDifficulty: difficulty
      });
      if (carriedWeights) {
        trainer.loadPolicy({ weights: carriedWeights });
      } else {
        await maybePretrainTeacher(trainer, teacherModelPath, baseConfig);
      }

      latestResult = await runTrainingStage(trainer, difficulty);
      carriedWeights = latestResult.policy.weights;
      latestTrainer = trainer;
    }

    if (!latestResult || !latestTrainer) {
      throw new Error('DQN curriculum produced no result');
    }

    finalTrainer = latestTrainer;
    result = latestResult;
  }

  const model = buildSavedDqnModel(result, finalTrainer.config);
  const json = `${JSON.stringify(model, null, 2)}\n`;
  const artifactPath = resolve(process.cwd(), 'artifacts/dqn/latest.json');
  const publicPath = resolve(process.cwd(), 'public/models/dqn-latest.json');

  await ensureParentDir(artifactPath);
  await ensureParentDir(publicPath);
  await writeFile(artifactPath, json, 'utf8');
  await writeFile(publicPath, json, 'utf8');

  console.log('');
  console.log(`Completed at episode ${result.episode}`);
  console.log(`Saved artifact: ${artifactPath}`);
  console.log(`Saved public model: ${publicPath}`);
}

async function maybePretrainTeacher(
  trainer: DqnTrainer,
  teacherModelPath: string | undefined,
  config: ConstructorParameters<typeof DqnTrainer>[0]
): Promise<void> {
  if (!teacherModelPath) return;

  const resolved = resolve(process.cwd(), teacherModelPath);
  const content = await readFile(resolved, 'utf8');
  const teacherModel = parseSavedGeneticModel(content);
  const teacher = new ParameterizedRuleAgent(teacherModel.genome, 'Teacher genetic');
  const report = await trainer.pretrainWithTeacher(teacher, {
    episodes: readNumberEnv('DQN_TEACHER_EPISODES', 24),
    maxStepsPerEpisode: readNumberEnv('DQN_TEACHER_MAX_STEPS', 24000),
    epochs: readNumberEnv('DQN_TEACHER_EPOCHS', 1500),
    batchSize: readNumberEnv('DQN_TEACHER_BATCH_SIZE', 64),
    learningRate: readNumberEnv('DQN_TEACHER_LR', 0.0008),
    opponentDifficulty: readDifficultyEnv('DQN_TEACHER_OPPONENT', 'hard'),
    winningScore: config.winningScore ?? 7,
    hitSpeedGain: config.hitSpeedGain ?? 0.045
  });

  console.log(
    `teacherPretrain dataset=${report.datasetSize} agreement=${(report.averageActionAgreement * 100).toFixed(1)}% model=${resolved}`
  );

  const daggerIterations = readNumberEnv('DQN_TEACHER_DAGGER_ITERATIONS', 0);
  if (daggerIterations <= 0) return;

  const daggerReport = await trainer.daggerWithTeacher(teacher, {
    iterations: daggerIterations,
    episodesPerIteration: readNumberEnv('DQN_TEACHER_DAGGER_EPISODES', 4),
    maxStepsPerEpisode: readNumberEnv('DQN_TEACHER_MAX_STEPS', 24000),
    epochsPerIteration: readNumberEnv('DQN_TEACHER_DAGGER_EPOCHS', 400),
    batchSize: readNumberEnv('DQN_TEACHER_BATCH_SIZE', 64),
    learningRate: readNumberEnv('DQN_TEACHER_LR', 0.0008),
    opponentDifficulty: readDifficultyEnv('DQN_TEACHER_OPPONENT', 'hard'),
    winningScore: config.winningScore ?? 7,
    hitSpeedGain: config.hitSpeedGain ?? 0.045
  });

  console.log(
    `teacherDagger dataset=${daggerReport.datasetSize} agreement=${(daggerReport.averageActionAgreement * 100).toFixed(1)}%`
  );
}

async function runTrainingStage(trainer: DqnTrainer, difficulty: BaselineDifficulty) {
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
        `replay=${report.replaySize}`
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
