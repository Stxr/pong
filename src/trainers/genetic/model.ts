import type { RuleGenome } from '../../agents';
import type { GenerationReport, GeneticTrainingConfig } from './trainer';

export interface SavedGeneticModel {
  algorithm: 'genetic-rule-agent';
  version: 1;
  createdAt: string;
  genome: RuleGenome;
  config: GeneticTrainingConfig;
  report: {
    generation: number;
    bestFitness: number;
    averageFitness: number;
    wins: number;
    averageRally: number;
    averageSteps: number;
  };
}

export function buildSavedGeneticModel(
  genome: RuleGenome,
  config: GeneticTrainingConfig,
  report: GenerationReport
): SavedGeneticModel {
  return {
    algorithm: 'genetic-rule-agent',
    version: 1,
    createdAt: new Date().toISOString(),
    genome,
    config,
    report: {
      generation: report.generation,
      bestFitness: report.best.fitness,
      averageFitness: report.averageFitness,
      wins: report.best.wins,
      averageRally: report.best.averageRally,
      averageSteps: report.best.averageSteps
    }
  };
}

export function parseSavedGeneticModel(input: string): SavedGeneticModel {
  const parsed = JSON.parse(input) as Partial<SavedGeneticModel>;

  if (parsed.algorithm !== 'genetic-rule-agent' || parsed.version !== 1 || !parsed.genome || !parsed.config || !parsed.report) {
    throw new Error('Invalid genetic model file');
  }

  return parsed as SavedGeneticModel;
}
