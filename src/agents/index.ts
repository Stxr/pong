// agents 目录统一导出，便于环境、训练器和 UI 共享同一组策略实现。
export { RandomAgent } from './randomAgent';
export { ParameterizedRuleAgent, RuleBasedAgent, getBaselineProfile } from './ruleBasedAgent';
export type { BaselineDifficulty, RuleGenome } from './ruleBasedAgent';
