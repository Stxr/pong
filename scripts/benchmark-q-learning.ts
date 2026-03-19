import { config as loadDotenv } from 'dotenv';
import { readFile } from 'node:fs/promises';
import { resolve } from 'node:path';
import { QLearningAgent, RuleBasedAgent, getBaselineProfile, type BaselineDifficulty } from '../src/agents/index.ts';
import { PongEnv } from '../src/core/pongEnv.ts';
import { parseSavedQLearningModel } from '../src/trainers/qLearning/index.ts';

loadDotenv();

async function main(): Promise<void> {
  const modelPath = resolve(process.cwd(), process.env.Q_LEARNING_BENCHMARK_MODEL ?? 'artifacts/q-learning/latest.json');
  const matches = readNumberEnv('Q_LEARNING_BENCHMARK_MATCHES', 100);
  const winningScore = readNumberEnv('Q_LEARNING_WINNING_SCORE', 7);
  const hitSpeedGain = readNumberEnv('Q_LEARNING_HIT_SPEED_GAIN', 0.045);
  const difficulties = readDifficultyListEnv('Q_LEARNING_BENCHMARK_DIFFICULTIES', ['easy', 'medium', 'hard']);
  const model = parseSavedQLearningModel(await readFile(modelPath, 'utf8'));
  const agent = new QLearningAgent({
    buckets: model.buckets,
    qTable: model.qTable
  }, 'Benchmarked Q-learning');

  console.log(`Benchmark model=${modelPath}`);
  console.log(`matches=${matches} winningScore=${winningScore} hitSpeedGain=${hitSpeedGain}`);

  for (const difficulty of difficulties) {
    const result = benchmarkDifficulty(agent, difficulty, matches, winningScore, hitSpeedGain);
    console.log(
      [
        `difficulty=${difficulty}`,
        `wins=${result.wins}`,
        `losses=${result.losses}`,
        `draws=${result.draws}`,
        `winRate=${(result.wins / matches * 100).toFixed(1)}%`,
        `avgScore=${result.averageLeftScore.toFixed(2)}-${result.averageRightScore.toFixed(2)}`,
        `avgSteps=${result.averageSteps.toFixed(1)}`
      ].join(' ')
    );
  }
}

function benchmarkDifficulty(
  agent: QLearningAgent,
  difficulty: BaselineDifficulty,
  matches: number,
  winningScore: number,
  hitSpeedGain: number
): {
  wins: number;
  losses: number;
  draws: number;
  averageLeftScore: number;
  averageRightScore: number;
  averageSteps: number;
} {
  let wins = 0;
  let losses = 0;
  let draws = 0;
  let leftScoreTotal = 0;
  let rightScoreTotal = 0;
  let stepTotal = 0;
  const profile = getBaselineProfile(difficulty);
  const opponent = new RuleBasedAgent(profile.label, profile.agentOptions);

  for (let match = 0; match < matches; match += 1) {
    const env = new PongEnv({ winningScore, hitSpeedGain });
    env.setPaddleSpeed('right', env.config.maxPaddleSpeed * profile.speedScale);
    opponent.reset?.();
    env.reset();

    let steps = 0;
    while (!env.getSnapshot().finished && steps < 3600) {
      const leftAction = agent.act(env.getObservation('left'));
      const rightAction = opponent.act(env.getObservation('right'));
      env.step(leftAction, rightAction);
      steps += 1;
    }

    const snapshot = env.getSnapshot();
    leftScoreTotal += snapshot.leftScore;
    rightScoreTotal += snapshot.rightScore;
    stepTotal += steps;

    if (snapshot.winner === 'left') wins += 1;
    else if (snapshot.winner === 'right') losses += 1;
    else draws += 1;
  }

  return {
    wins,
    losses,
    draws,
    averageLeftScore: leftScoreTotal / matches,
    averageRightScore: rightScoreTotal / matches,
    averageSteps: stepTotal / matches
  };
}

function readNumberEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;

  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

function readDifficultyListEnv(name: string, fallback: BaselineDifficulty[]): BaselineDifficulty[] {
  const raw = process.env[name]?.trim();
  if (!raw) return fallback;

  const parsed = raw
    .split(',')
    .map((item) => item.trim())
    .filter((item): item is BaselineDifficulty => item === 'easy' || item === 'medium' || item === 'hard');

  return parsed.length > 0 ? parsed : fallback;
}

void main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
