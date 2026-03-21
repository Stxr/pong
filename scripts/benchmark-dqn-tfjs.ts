import * as tf from '@tensorflow/tfjs';
import { config as loadDotenv } from 'dotenv';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { DqnTfjsAgent, type BaselineDifficulty } from '../src/agents/index.ts';
import { PongEnv } from '../src/core/pongEnv.ts';
import { RuleBasedAgent, getBaselineProfile } from '../src/agents/index.ts';
import { parseSavedDqnTfjsModel } from '../src/trainers/dqnTfjs/index.ts';

loadDotenv();

async function main(): Promise<void> {
  await initializeTfjsBackend();

  const modelPath = resolve(process.cwd(), process.env.DQN_TFJS_MODEL_PATH ?? 'public/models/dqn-tfjs-latest.json');
  const matches = readNumberEnv('DQN_TFJS_BENCHMARK_MATCHES', 100);
  const winningScore = readNumberEnv('DQN_TFJS_WINNING_SCORE', 7);
  const hitSpeedGain = readNumberEnv('DQN_TFJS_HIT_SPEED_GAIN', 0.045);
  const maxSteps = readNumberEnv('DQN_TFJS_BENCHMARK_MAX_STEPS', 24000);
  const difficulties = readDifficultyListEnv('DQN_TFJS_BENCHMARK_DIFFICULTIES', ['easy', 'medium', 'hard']);
  const model = parseSavedDqnTfjsModel(await readFile(modelPath, 'utf8'));
  const agent = new DqnTfjsAgent({
    observationMean: model.observationMean,
    observationScale: model.observationScale,
    weights: model.weights
  }, 'Benchmarked tfjs Double DQN');

  console.log(`Benchmark model=${modelPath}`);
  console.log(`matches=${matches} winningScore=${winningScore} hitSpeedGain=${hitSpeedGain} maxSteps=${maxSteps}`);

  for (const difficulty of difficulties) {
    const result = benchmarkDifficulty(agent, difficulty, matches, winningScore, hitSpeedGain, maxSteps);
    console.log(
      [
        `difficulty=${difficulty}`,
        `wins=${result.wins}`,
        `losses=${result.losses}`,
        `draws=${result.draws}`,
        `winRate=${(result.wins / matches * 100).toFixed(1)}%`,
        `avgHits=${result.averageHits.toFixed(1)}`,
        `avgSteps=${result.averageSteps.toFixed(1)}`
      ].join(' ')
    );
  }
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

function benchmarkDifficulty(
  agent: DqnTfjsAgent,
  difficulty: BaselineDifficulty,
  matches: number,
  winningScore: number,
  hitSpeedGain: number,
  maxSteps: number
): {
  wins: number;
  losses: number;
  draws: number;
  averageHits: number;
  averageSteps: number;
} {
  const profile = getBaselineProfile(difficulty);
  const opponent = new RuleBasedAgent(profile.label, profile.agentOptions);
  let wins = 0;
  let losses = 0;
  let draws = 0;
  let totalHits = 0;
  let totalSteps = 0;

  for (let match = 0; match < matches; match += 1) {
    const env = new PongEnv({ winningScore, hitSpeedGain });
    env.setPaddleSpeed('right', env.config.maxPaddleSpeed * profile.speedScale);
    opponent.reset?.();
    env.reset();

    let steps = 0;
    while (!env.getSnapshot().finished && steps < maxSteps) {
      const leftAction = agent.act(env.getObservation('left'));
      const rightAction = opponent.act(env.getObservation('right'));
      env.step(leftAction, rightAction);
      steps += 1;
    }

    const snapshot = env.getSnapshot();
    totalHits += snapshot.totalHits;
    totalSteps += steps;
    if (snapshot.winner === 'left') wins += 1;
    else if (snapshot.winner === 'right') losses += 1;
    else draws += 1;
  }

  return {
    wins,
    losses,
    draws,
    averageHits: totalHits / matches,
    averageSteps: totalSteps / matches
  };
}

function readNumberEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

function readDifficultyListEnv(name: string, fallback: BaselineDifficulty[]): BaselineDifficulty[] {
  const raw = process.env[name];
  if (!raw) return fallback;
  return raw
    .split(',')
    .map((item) => item.trim())
    .filter((item): item is BaselineDifficulty => item === 'easy' || item === 'medium' || item === 'hard');
}

void main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
