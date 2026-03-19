import type { RuleGenome } from '../../agents';
import type { GenerationReport, GeneticTrainingConfig } from './trainer';

// 遗传训练结果序列化到磁盘时使用的 JSON 结构。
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
    draws: number;
    losses: number;
    averageRally: number;
    averageHits: number;
    averageMovement: number;
    averageInterceptAdjustment: number;
    averagePostHitMovement: number;
    averageSteps: number;
  };
}

// 把训练产出的最佳个体和统计信息打包成可保存的模型对象。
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
      draws: report.best.draws,
      losses: report.best.losses,
      averageRally: report.best.averageRally,
      averageHits: report.best.averageHits,
      averageMovement: report.best.averageMovement,
      averageInterceptAdjustment: report.best.averageInterceptAdjustment,
      averagePostHitMovement: report.best.averagePostHitMovement,
      averageSteps: report.best.averageSteps
    }
  };
}

// 从 JSON 字符串中恢复模型，并做最基础的格式校验。
export function parseSavedGeneticModel(input: string): SavedGeneticModel {
  const parsed = JSON.parse(input) as Partial<SavedGeneticModel>;

  if (parsed.algorithm !== 'genetic-rule-agent' || parsed.version !== 1 || !parsed.genome || !parsed.config || !parsed.report) {
    throw new Error('Invalid genetic model file');
  }

  return parsed as SavedGeneticModel;
}
