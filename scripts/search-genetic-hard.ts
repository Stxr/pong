import { config as loadDotenv } from 'dotenv';
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { ParameterizedRuleAgent, RuleBasedAgent, getBaselineProfile, type RuleGenome } from '../src/agents/index.ts';
import { PongEnv } from '../src/core/pongEnv.ts';
import { parseSavedGeneticModel, type SavedGeneticModel } from '../src/trainers/genetic/index.ts';
import { mutateGenome } from '../src/trainers/genetic/trainer.ts';

loadDotenv();

interface SearchStats {
  wins: number;
  losses: number;
  draws: number;
  averageLeftScore: number;
  averageRightScore: number;
  averageSteps: number;
}

async function main(): Promise<void> {
  const seedPath = resolve(process.cwd(), process.env.GENETIC_SEARCH_INIT_MODEL ?? 'artifacts/genetic/hard-specialist-round1.json');
  const searchRounds = readNumberEnv('GENETIC_SEARCH_ROUNDS', 4);
  const candidatesPerRound = readNumberEnv('GENETIC_SEARCH_CANDIDATES', 80);
  const coarseMatches = readNumberEnv('GENETIC_SEARCH_COARSE_MATCHES', 12);
  const evaluationMatches = readNumberEnv('GENETIC_SEARCH_MATCHES', 48);
  const shortlistSize = readNumberEnv('GENETIC_SEARCH_SHORTLIST', 10);
  const finalMatches = readNumberEnv('GENETIC_SEARCH_FINAL_MATCHES', 120);
  const hitSpeedGain = readNumberEnv('GENETIC_HIT_SPEED_GAIN', 0.06);
  const winningScore = readNumberEnv('GENETIC_WINNING_SCORE', 7);
  const maxSteps = readNumberEnv('GENETIC_MAX_STEPS', 24000);
  const mutationRate = readNumberEnv('GENETIC_SEARCH_MUTATION_RATE', 0.35);
  const mutationScale = readNumberEnv('GENETIC_SEARCH_MUTATION_SCALE', 0.055);

  const seedModel = parseSavedGeneticModel(await readFile(seedPath, 'utf8'));
  let bestGenome = seedModel.genome;
  let bestStats = evaluateGenome(bestGenome, evaluationMatches, winningScore, hitSpeedGain, maxSteps);
  let bestScore = scoreStats(bestStats);

  console.log(`seed=${seedPath}`);
  console.log(`seedStats ${formatStats(bestStats)}`);

  for (let round = 1; round <= searchRounds; round += 1) {
    let roundBestGenome = bestGenome;
    let roundBestStats = bestStats;
    let roundBestScore = bestScore;
    const shortlist: Array<{ genome: RuleGenome; stats: SearchStats; score: number }> = [];

    for (let candidateIndex = 0; candidateIndex < candidatesPerRound; candidateIndex += 1) {
      const scaleMultiplier = candidateIndex < candidatesPerRound / 3 ? 0.6 : candidateIndex < (candidatesPerRound * 2) / 3 ? 1 : 1.6;
      const candidate = mutateGenome(bestGenome, mutationRate, mutationScale * scaleMultiplier);
      const candidateStats = evaluateGenome(candidate, coarseMatches, winningScore, hitSpeedGain, maxSteps);
      const candidateScore = scoreStats(candidateStats);
      shortlist.push({ genome: candidate, stats: candidateStats, score: candidateScore });
      shortlist.sort((left, right) => right.score - left.score);
      if (shortlist.length > shortlistSize) shortlist.pop();
    }

    for (const candidate of shortlist) {
      const refinedStats = evaluateGenome(candidate.genome, evaluationMatches, winningScore, hitSpeedGain, maxSteps);
      const refinedScore = scoreStats(refinedStats);
      if (refinedScore > roundBestScore) {
        roundBestGenome = candidate.genome;
        roundBestStats = refinedStats;
        roundBestScore = refinedScore;
      }
    }

    bestGenome = roundBestGenome;
    bestStats = roundBestStats;
    bestScore = roundBestScore;
    console.log(`round=${round} ${formatStats(bestStats)} score=${bestScore.toFixed(3)}`);
  }

  const finalStats = evaluateGenome(bestGenome, finalMatches, winningScore, hitSpeedGain, maxSteps);
  console.log(`final ${formatStats(finalStats)}`);

  const saved: SavedGeneticModel = {
    ...seedModel,
    createdAt: new Date().toISOString(),
    genome: bestGenome,
    config: {
      ...seedModel.config,
      evaluationMatches,
      hitSpeedGain,
      maxStepsPerMatch: maxSteps,
      winningScore,
      opponentDifficulty: 'hard'
    },
    report: {
      generation: searchRounds,
      bestFitness: scoreStats(finalStats),
      averageFitness: scoreStats(bestStats),
      wins: finalStats.wins,
      draws: finalStats.draws,
      losses: finalStats.losses,
      averageRally: 0,
      averageHits: 0,
      averageMovement: 0,
      averageInterceptAdjustment: 0,
      averagePostHitMovement: 0,
      averageSteps: finalStats.averageSteps
    }
  };

  const artifactPath = resolve(process.cwd(), 'artifacts/genetic/hard-search-latest.json');
  const publicPath = resolve(process.cwd(), 'public/models/genetic-hard-search-latest.json');
  await mkdir(dirname(artifactPath), { recursive: true });
  await mkdir(dirname(publicPath), { recursive: true });
  await writeFile(artifactPath, `${JSON.stringify(saved, null, 2)}\n`, 'utf8');
  await writeFile(publicPath, `${JSON.stringify(saved, null, 2)}\n`, 'utf8');
  console.log(`saved=${artifactPath}`);
}

function evaluateGenome(
  genome: RuleGenome,
  matches: number,
  winningScore: number,
  hitSpeedGain: number,
  maxSteps: number
): SearchStats {
  const profile = getBaselineProfile('hard');
  const opponent = new RuleBasedAgent(profile.label, profile.agentOptions);
  const agent = new ParameterizedRuleAgent(genome, 'Search candidate');
  let wins = 0;
  let losses = 0;
  let draws = 0;
  let totalLeftScore = 0;
  let totalRightScore = 0;
  let totalSteps = 0;

  for (let match = 0; match < matches; match += 1) {
    const env = new PongEnv({ winningScore, hitSpeedGain });
    env.setPaddleSpeed('right', env.config.maxPaddleSpeed * profile.speedScale);
    opponent.reset?.();
    env.reset();
    let steps = 0;

    while (!env.getSnapshot().finished && steps < maxSteps) {
      env.step(agent.act(env.getObservation('left')), opponent.act(env.getObservation('right')));
      steps += 1;
    }

    const snapshot = env.getSnapshot();
    totalLeftScore += snapshot.leftScore;
    totalRightScore += snapshot.rightScore;
    totalSteps += steps;
    if (snapshot.winner === 'left') wins += 1;
    else if (snapshot.winner === 'right') losses += 1;
    else draws += 1;
  }

  return {
    wins,
    losses,
    draws,
    averageLeftScore: totalLeftScore / matches,
    averageRightScore: totalRightScore / matches,
    averageSteps: totalSteps / matches
  };
}

function scoreStats(stats: SearchStats): number {
  const winRate = stats.wins / Math.max(1, stats.wins + stats.losses + stats.draws);
  const scoreDelta = stats.averageLeftScore - stats.averageRightScore;
  return winRate * 1000 + scoreDelta * 60 - stats.draws * 0.2 - stats.averageSteps * 0.0025;
}

function formatStats(stats: SearchStats): string {
  const total = stats.wins + stats.losses + stats.draws;
  return `wins=${stats.wins} losses=${stats.losses} draws=${stats.draws} winRate=${(stats.wins / total * 100).toFixed(1)}% avgScore=${stats.averageLeftScore.toFixed(2)}-${stats.averageRightScore.toFixed(2)} avgSteps=${stats.averageSteps.toFixed(1)}`;
}

function readNumberEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;
  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

void main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
