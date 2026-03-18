import { ParameterizedRuleAgent, RuleBasedAgent, type RuleGenome } from '../../agents';
import { PongEnv } from '../../core/pongEnv';
import type { Agent } from '../../core/types';

export interface GeneticTrainingConfig {
  populationSize: number;
  eliteCount: number;
  mutationRate: number;
  mutationScale: number;
  evaluationMatches: number;
  generations: number;
  maxStepsPerMatch: number;
}

export interface GeneticCandidate {
  genome: RuleGenome;
  fitness: number;
  wins: number;
  averageRally: number;
}

export interface GenerationReport {
  generation: number;
  best: GeneticCandidate;
  averageFitness: number;
}

const DEFAULT_CONFIG: GeneticTrainingConfig = {
  populationSize: 18,
  eliteCount: 4,
  mutationRate: 0.35,
  mutationScale: 0.18,
  evaluationMatches: 5,
  generations: 6,
  maxStepsPerMatch: 3600
};

const GENOME_LIMITS: Record<keyof RuleGenome, [number, number]> = {
  deadZone: [0.002, 0.08],
  trackingWeight: [0.4, 2.4],
  velocityWeight: [-0.8, 0.8],
  homeBias: [0, 1.2],
  homeTarget: [0.15, 0.85]
};

export class GeneticTrainer {
  readonly config: GeneticTrainingConfig;
  private population: RuleGenome[];
  private readonly opponent: Agent = new RuleBasedAgent('Baseline');

  constructor(config: Partial<GeneticTrainingConfig> = {}) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.population = Array.from({ length: this.config.populationSize }, () => createRandomGenome());
  }

  async train(onGeneration?: (report: GenerationReport) => void): Promise<GenerationReport> {
    let latestReport: GenerationReport | null = null;

    for (let generation = 1; generation <= this.config.generations; generation += 1) {
      const evaluated = this.population.map((genome) => evaluateGenome(genome, this.opponent, this.config));
      evaluated.sort((left, right) => right.fitness - left.fitness);

      latestReport = {
        generation,
        best: evaluated[0],
        averageFitness: evaluated.reduce((sum, candidate) => sum + candidate.fitness, 0) / evaluated.length
      };

      onGeneration?.(latestReport);
      this.population = evolvePopulation(evaluated, this.config);
      await waitForFrame();
    }

    if (!latestReport) {
      throw new Error('Genetic trainer produced no generations');
    }

    return latestReport;
  }

  getBestGenome(): RuleGenome | null {
    const evaluated = this.population.map((genome) => evaluateGenome(genome, this.opponent, this.config));
    evaluated.sort((left, right) => right.fitness - left.fitness);
    return evaluated[0]?.genome ?? null;
  }
}

function evaluateGenome(
  genome: RuleGenome,
  opponent: Agent,
  config: GeneticTrainingConfig
): GeneticCandidate {
  let totalFitness = 0;
  let wins = 0;
  let rallyTotal = 0;

  for (let match = 0; match < config.evaluationMatches; match += 1) {
    const env = new PongEnv();
    const leftAgent = new ParameterizedRuleAgent(genome);
    opponent.reset?.();
    let steps = 0;

    while (!env.getSnapshot().finished && steps < config.maxStepsPerMatch) {
      const leftAction = leftAgent.act(env.getObservation('left'));
      const rightAction = opponent.act(env.getObservation('right'));
      const result = env.step(leftAction, rightAction);
      totalFitness += result.reward;
      steps += 1;
    }

    const snapshot = env.getSnapshot();
    const scoreDelta = snapshot.leftScore - snapshot.rightScore;
    const rallyScore = snapshot.rallyHits * 0.05;
    const winBonus = snapshot.winner === 'left' ? 3 : 0;

    if (snapshot.winner === 'left') wins += 1;
    rallyTotal += snapshot.rallyHits;
    totalFitness += scoreDelta * 2 + rallyScore + winBonus;
  }

  return {
    genome,
    fitness: totalFitness / config.evaluationMatches,
    wins,
    averageRally: rallyTotal / config.evaluationMatches
  };
}

function evolvePopulation(evaluated: GeneticCandidate[], config: GeneticTrainingConfig): RuleGenome[] {
  const nextPopulation = evaluated.slice(0, config.eliteCount).map((candidate) => candidate.genome);

  while (nextPopulation.length < config.populationSize) {
    const parentA = tournamentSelect(evaluated);
    const parentB = tournamentSelect(evaluated);
    const child = mutateGenome(crossoverGenome(parentA.genome, parentB.genome), config.mutationRate, config.mutationScale);
    nextPopulation.push(child);
  }

  return nextPopulation;
}

function tournamentSelect(evaluated: GeneticCandidate[]): GeneticCandidate {
  const pool = [
    evaluated[randomIndex(evaluated.length)],
    evaluated[randomIndex(evaluated.length)],
    evaluated[randomIndex(evaluated.length)]
  ];
  pool.sort((left, right) => right.fitness - left.fitness);
  return pool[0];
}

export function createRandomGenome(): RuleGenome {
  return {
    deadZone: randomInRange(...GENOME_LIMITS.deadZone),
    trackingWeight: randomInRange(...GENOME_LIMITS.trackingWeight),
    velocityWeight: randomInRange(...GENOME_LIMITS.velocityWeight),
    homeBias: randomInRange(...GENOME_LIMITS.homeBias),
    homeTarget: randomInRange(...GENOME_LIMITS.homeTarget)
  };
}

export function crossoverGenome(left: RuleGenome, right: RuleGenome): RuleGenome {
  return {
    deadZone: Math.random() > 0.5 ? left.deadZone : right.deadZone,
    trackingWeight: Math.random() > 0.5 ? left.trackingWeight : right.trackingWeight,
    velocityWeight: Math.random() > 0.5 ? left.velocityWeight : right.velocityWeight,
    homeBias: Math.random() > 0.5 ? left.homeBias : right.homeBias,
    homeTarget: Math.random() > 0.5 ? left.homeTarget : right.homeTarget
  };
}

export function mutateGenome(genome: RuleGenome, mutationRate: number, mutationScale: number): RuleGenome {
  const nextGenome = { ...genome };

  (Object.keys(GENOME_LIMITS) as Array<keyof RuleGenome>).forEach((key) => {
    if (Math.random() > mutationRate) return;
    const [min, max] = GENOME_LIMITS[key];
    const span = max - min;
    nextGenome[key] = clamp(nextGenome[key] + randomInRange(-1, 1) * span * mutationScale, min, max);
  });

  return nextGenome;
}

function waitForFrame(): Promise<void> {
  return new Promise((resolve) => {
    requestAnimationFrame(() => resolve());
  });
}

function randomInRange(min: number, max: number): number {
  return min + Math.random() * (max - min);
}

function randomIndex(length: number): number {
  return Math.floor(Math.random() * length);
}

function clamp(value: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, value));
}
