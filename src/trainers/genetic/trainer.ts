import {
  ParameterizedRuleAgent,
  RuleBasedAgent,
  getBaselineProfile,
  type BaselineDifficulty,
  type RuleGenome
} from '../../agents';
import { PongEnv } from '../../core/pongEnv';
import type { Agent, PaddleSide } from '../../core/types';

// 遗传训练器的可调参数。
export interface GeneticTrainingConfig {
  // 每一代参与进化的个体总数。
  populationSize: number;
  // 按适应度直接保留到下一代的精英数量。
  eliteCount: number;
  // 单个基因在变异阶段发生改变的概率。
  mutationRate: number;
  // 变异时的扰动幅度，相对于当前基因可取范围的比例。
  mutationScale: number;
  // 每个个体用于评估适应度的对战次数。
  evaluationMatches: number;
  // 训练总共执行多少代进化。
  generations: number;
  // 训练评估时一局比赛打到多少分算赢。
  winningScore: number;
  // 训练评估时每次击球后的速度增幅比例。
  hitSpeedGain: number;
  // 单场比赛的最大步数，用于防止对局无限拖长。
  maxStepsPerMatch: number;
  // 右侧基线对手难度。
  opponentDifficulty: BaselineDifficulty;
}

// 单个候选体在一代评估后的统计结果。
export interface GeneticCandidate {
  // 候选体对应的规则参数基因组。
  genome: RuleGenome;
  // 综合得分后的适应度，值越大代表表现越好。
  fitness: number;
  // 在评估对战中取得胜利的场次。
  wins: number;
  // 在评估对战中打平的场次。
  draws: number;
  // 在评估对战中失利的场次。
  losses: number;
  // 平均每场对战最后一个回合持续长度。
  averageRally: number;
  // 平均每场对战的累计击球次数，更接近“总回合数”概念。
  averageHits: number;
  // 平均每场比赛使用的步数，越低通常代表越快结束比赛。
  averageSteps: number;
}

// 每一代训练结束后对外暴露的汇总信息。
export interface GenerationReport {
  // 当前是第几代。
  generation: number;
  // 本代表现最好的候选体。
  best: GeneticCandidate;
  // 本代所有候选体的平均适应度。
  averageFitness: number;
}

export interface GeneticTrainerOptions {
  // 可选的初始基因组；如果提供，首代种群会围绕它展开而不是完全随机。
  initialGenome?: RuleGenome;
}

// 遗传训练的默认参数，偏向较快迭代而不是极限搜索。
const DEFAULT_CONFIG: GeneticTrainingConfig = {
  populationSize: 18, // 每一代的种群数量
  eliteCount: 4, // 直接保留到下一代的精英个体数量
  mutationRate: 0.35, // 基因发生变异的概率
  mutationScale: 0.18, // 变异幅度大小
  evaluationMatches: 5, // 每个个体用于评估适应度的对战场次
  generations: 6, // 总训练代数
  winningScore: 7, // 训练评估时一局比赛打到多少分算赢
  hitSpeedGain: 0.045, // 训练评估时每次击球后的速度增幅比例
  maxStepsPerMatch: 3600, // 单场对战允许的最大步数
  opponentDifficulty: 'medium'
};

// 每个基因允许取值的上下界，防止训练结果落到不合理区间。
const GENOME_LIMITS: Record<keyof RuleGenome, [number, number]> = {
  deadZone: [0.002, 0.08],
  trackingWeight: [0.4, 2.4],
  velocityWeight: [-0.8, 0.8],
  homeBias: [0, 1.2],
  homeTarget: [0.15, 0.85],
  attackBias: [0.2, 2.2],
  attackWindow: [0.08, 0.42],
  attackOffsetScale: [0.02, 0.22],
  attackOffsetBias: [-0.12, 0.12]
};

// 使用遗传算法搜索一组更优的规则参数。
export class GeneticTrainer {
  readonly config: GeneticTrainingConfig;
  private population: RuleGenome[];
  private readonly opponent: Agent;

  constructor(
    config: Partial<GeneticTrainingConfig> = {},
    options: GeneticTrainerOptions = {}
  ) {
    this.config = { ...DEFAULT_CONFIG, ...config };
    const baselineProfile = getBaselineProfile(this.config.opponentDifficulty);
    this.opponent = new RuleBasedAgent(baselineProfile.label, baselineProfile.agentOptions);
    this.population = createInitialPopulation(this.config, options.initialGenome);
  }

  async train(onGeneration?: (report: GenerationReport) => void): Promise<GenerationReport> {
    let latestReport: GenerationReport | null = null;

    for (let generation = 1; generation <= this.config.generations; generation += 1) {
      // 先评估整代种群，再按适应度从高到低排序。
      const evaluated = this.population.map((genome) => evaluateGenome(genome, this.opponent, this.config));
      evaluated.sort((left, right) => right.fitness - left.fitness);

      latestReport = {
        generation,
        best: evaluated[0],
        averageFitness: evaluated.reduce((sum, candidate) => sum + candidate.fitness, 0) / evaluated.length
      };

      onGeneration?.(latestReport);
      // 基于当前评估结果生成下一代种群。
      this.population = evolvePopulation(evaluated, this.config);
      // 给浏览器事件循环一个喘息机会，避免长时间阻塞渲染。
      await yieldControl();
    }

    if (!latestReport) {
      throw new Error('Genetic trainer produced no generations');
    }

    return latestReport;
  }

  getBestGenome(): RuleGenome | null {
    // 当前种群可能尚未排序，因此这里临时重新评估一次。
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
  // 适应度明确以“先赢球，再追求更少回合” 为核心。
  let totalFitness = 0;
  let wins = 0;
  let draws = 0;
  let losses = 0;
  let rallyTotal = 0;
  let hitTotal = 0;
  let stepTotal = 0;

  for (let match = 0; match < config.evaluationMatches; match += 1) {
    const env = new PongEnv({
      winningScore: config.winningScore,
      hitSpeedGain: config.hitSpeedGain
    });
    const baselineProfile = getBaselineProfile(config.opponentDifficulty);
    env.setPaddleSpeed('right', env.config.maxPaddleSpeed * baselineProfile.speedScale);
    const leftAgent = new ParameterizedRuleAgent(genome);
    opponent.reset?.();
    let steps = 0;

    while (!env.getSnapshot().finished && steps < config.maxStepsPerMatch) {
      const leftAction = leftAgent.act(env.getObservation('left'));
      const rightAction = opponent.act(env.getObservation('right'));
      env.step(leftAction, rightAction);
      steps += 1;
    }

    const snapshot = env.getSnapshot();
    const scoreDelta = snapshot.leftScore - snapshot.rightScore;
    const outcomeScore = getOutcomeScore(snapshot.winner);
    const scoreBonus = scoreDelta * 160;
    const pointsBonus = snapshot.leftScore * 40 - snapshot.rightScore * 55;
    const stepPenalty = (steps / config.maxStepsPerMatch) * 10;
    const hitPenalty = getHitPenalty(snapshot.winner, snapshot.totalHits);
    const quadraticHitPenalty = getQuadraticHitPenalty(snapshot.winner, snapshot.totalHits);
    const fastWinBonus = getFastWinBonus(snapshot.winner, snapshot.totalHits);

    if (snapshot.winner === 'left') wins += 1;
    else if (snapshot.winner === 'right') losses += 1;
    else draws += 1;
    rallyTotal += snapshot.rallyHits;
    hitTotal += snapshot.totalHits;
    stepTotal += steps;
    // 先把“赢球”放在绝对优先级，再在赢球样本中偏好更少的累计击球次数。
    totalFitness += outcomeScore + scoreBonus + pointsBonus + fastWinBonus - stepPenalty - hitPenalty - quadraticHitPenalty;
  }

  return {
    genome,
    fitness: totalFitness / config.evaluationMatches,
    wins,
    draws,
    losses,
    averageRally: rallyTotal / config.evaluationMatches,
    averageHits: hitTotal / config.evaluationMatches,
    averageSteps: stepTotal / config.evaluationMatches
  };
}

function createInitialPopulation(
  config: GeneticTrainingConfig,
  initialGenome?: RuleGenome
): RuleGenome[] {
  // 未提供种子时，首代种群完全随机生成。
  if (!initialGenome) {
    return Array.from({ length: config.populationSize }, () => createRandomGenome());
  }

  // 提供种子时，保留一个原始个体，其余个体围绕它做轻度扰动，形成“继续训练”的起点。
  const seededPopulation: RuleGenome[] = [{ ...initialGenome }];
  while (seededPopulation.length < config.populationSize) {
    seededPopulation.push(mutateGenome(initialGenome, 1, config.mutationScale * 0.6));
  }
  return seededPopulation;
}

function getOutcomeScore(winner: PaddleSide | null): number {
  if (winner === 'left') return 2000;
  if (winner === 'right') return -2000;
  return -400;
}

function getHitPenalty(winner: PaddleSide | null, totalHits: number): number {
  // 赢球后再重点比较“谁用更少击球拿下比赛”。
  return winner === 'left' ? totalHits * 6 : totalHits * 0.8;
}

function getQuadraticHitPenalty(winner: PaddleSide | null, totalHits: number): number {
  // 只对赢球样本增加额外惩罚，进一步压缩“慢赢”。
  return winner === 'left' ? (totalHits * totalHits) / 40 : 0;
}

function getFastWinBonus(winner: PaddleSide | null, totalHits: number): number {
  // 额外奖励较快的胜利，但不再依赖外部手动阈值配置。
  return winner === 'left' ? Math.max(0, 120 - totalHits) * 10 : 0;
}

function evolvePopulation(evaluated: GeneticCandidate[], config: GeneticTrainingConfig): RuleGenome[] {
  // 精英保留：把当前最强的若干个体原样带入下一代。
  const nextPopulation = evaluated.slice(0, config.eliteCount).map((candidate) => candidate.genome);

  while (nextPopulation.length < config.populationSize) {
    // 其余个体由“选择 -> 交叉 -> 变异”流程生成。
    const parentA = tournamentSelect(evaluated);
    const parentB = tournamentSelect(evaluated);
    const child = mutateGenome(crossoverGenome(parentA.genome, parentB.genome), config.mutationRate, config.mutationScale);
    nextPopulation.push(child);
  }

  return nextPopulation;
}

function tournamentSelect(evaluated: GeneticCandidate[]): GeneticCandidate {
  // 锦标赛选择：随机挑 3 个候选体，返回其中最优者。
  const pool = [
    evaluated[randomIndex(evaluated.length)],
    evaluated[randomIndex(evaluated.length)],
    evaluated[randomIndex(evaluated.length)]
  ];
  pool.sort((left, right) => right.fitness - left.fitness);
  return pool[0];
}

export function createRandomGenome(): RuleGenome {
  // 按每个基因的合法范围随机初始化。
  return {
    deadZone: randomInRange(...GENOME_LIMITS.deadZone),
    trackingWeight: randomInRange(...GENOME_LIMITS.trackingWeight),
    velocityWeight: randomInRange(...GENOME_LIMITS.velocityWeight),
    homeBias: randomInRange(...GENOME_LIMITS.homeBias),
    homeTarget: randomInRange(...GENOME_LIMITS.homeTarget),
    attackBias: randomInRange(...GENOME_LIMITS.attackBias),
    attackWindow: randomInRange(...GENOME_LIMITS.attackWindow),
    attackOffsetScale: randomInRange(...GENOME_LIMITS.attackOffsetScale),
    attackOffsetBias: randomInRange(...GENOME_LIMITS.attackOffsetBias)
  };
}

export function crossoverGenome(left: RuleGenome, right: RuleGenome): RuleGenome {
  // 均匀交叉：每个基因独立地从左右父本中二选一继承。
  return {
    deadZone: Math.random() > 0.5 ? left.deadZone : right.deadZone,
    trackingWeight: Math.random() > 0.5 ? left.trackingWeight : right.trackingWeight,
    velocityWeight: Math.random() > 0.5 ? left.velocityWeight : right.velocityWeight,
    homeBias: Math.random() > 0.5 ? left.homeBias : right.homeBias,
    homeTarget: Math.random() > 0.5 ? left.homeTarget : right.homeTarget,
    attackBias: Math.random() > 0.5 ? left.attackBias : right.attackBias,
    attackWindow: Math.random() > 0.5 ? left.attackWindow : right.attackWindow,
    attackOffsetScale: Math.random() > 0.5 ? left.attackOffsetScale : right.attackOffsetScale,
    attackOffsetBias: Math.random() > 0.5 ? left.attackOffsetBias : right.attackOffsetBias
  };
}

export function mutateGenome(genome: RuleGenome, mutationRate: number, mutationScale: number): RuleGenome {
  const nextGenome = { ...genome };

  (Object.keys(GENOME_LIMITS) as Array<keyof RuleGenome>).forEach((key) => {
    if (Math.random() > mutationRate) return;
    const [min, max] = GENOME_LIMITS[key];
    const span = max - min;
    // 在当前值附近做随机扰动，并裁剪回合法范围内。
    nextGenome[key] = clamp(nextGenome[key] + randomInRange(-1, 1) * span * mutationScale, min, max);
  });

  return nextGenome;
}

function yieldControl(): Promise<void> {
  // 浏览器环境让出下一帧，Node 环境则让出下一轮事件循环。
  return new Promise((resolve) => {
    if (typeof globalThis.requestAnimationFrame === 'function') {
      globalThis.requestAnimationFrame(() => resolve());
      return;
    }

    setTimeout(resolve, 0);
  });
}

function randomInRange(min: number, max: number): number {
  // 生成 [min, max) 区间内的随机数。
  return min + Math.random() * (max - min);
}

function randomIndex(length: number): number {
  // 返回数组合法下标范围内的随机整数。
  return Math.floor(Math.random() * length);
}

function clamp(value: number, min: number, max: number): number {
  // 把数值限制在指定区间内。
  return Math.max(min, Math.min(max, value));
}
