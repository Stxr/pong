// 遗传训练模块统一导出，方便上层按目录引用。
export { GeneticTrainer } from './trainer';
export type { GenerationReport, GeneticCandidate, GeneticTrainingConfig, GeneticTrainerOptions } from './trainer';
export { buildSavedGeneticModel, parseSavedGeneticModel } from './model';
export type { SavedGeneticModel } from './model';
