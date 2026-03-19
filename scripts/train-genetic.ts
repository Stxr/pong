import { config as loadDotenv } from 'dotenv';
import { readFile } from 'node:fs/promises';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import type { BaselineDifficulty } from '../src/agents/index.ts';
import { GeneticTrainer, buildSavedGeneticModel, parseSavedGeneticModel } from '../src/trainers/genetic/index.ts';

loadDotenv();

// Node 侧无界面训练入口，适合跑较长时间的遗传算法实验。
// 会优先读取项目根目录下的 .env，再回退到代码里的默认值。
async function main(): Promise<void> {
  const initialGenome = await loadInitialGenome();
  const trainer = new GeneticTrainer({
    // 这些默认值比浏览器演示更偏向正式训练，可通过环境变量覆盖。
    populationSize: readNumberEnv('GENETIC_POPULATION', 24), // 每一代保留和进化的候选体数量
    eliteCount: readNumberEnv('GENETIC_ELITE', 6), // 直接保留到下一代、不参与变异的精英个体数量
    mutationRate: readNumberEnv('GENETIC_MUTATION_RATE', 0.375), // 每个基因发生变异的概率
    mutationScale: readNumberEnv('GENETIC_MUTATION_SCALE', 0.2), // 单次变异的扰动幅度
    evaluationMatches: readNumberEnv('GENETIC_MATCHES', 20), // 每个候选体用于计算 fitness 的对战场次
    generations: readNumberEnv('GENETIC_GENERATIONS', 190), // 总共要训练多少代
    winningScore: readNumberEnv('GENETIC_WINNING_SCORE', 7), // 训练评估时一局比赛打到多少分算赢
    hitSpeedGain: readNumberEnv('GENETIC_HIT_SPEED_GAIN', 0.045), // 训练评估时每次击球后的速度增幅比例
    maxStepsPerMatch: readNumberEnv('GENETIC_MAX_STEPS', 3600), // 单场比赛允许的最大步数，防止对局无限拖长
    opponentDifficulty: readDifficultyEnv('GENETIC_OPPONENT', 'medium') // 训练时固定基线对手的难度
  }, { initialGenome });
  let latestGeneration = 0;

  console.log('Starting headless genetic training...');
  console.log(
    `population=${trainer.config.populationSize} generations=${trainer.config.generations} matches=${trainer.config.evaluationMatches} winningScore=${trainer.config.winningScore} hitSpeedGain=${trainer.config.hitSpeedGain} maxSteps=${trainer.config.maxStepsPerMatch} opponent=${trainer.config.opponentDifficulty}`
  );
  if (initialGenome) {
    console.log(`initModel=${readStringEnv('GENETIC_INIT_MODEL') ?? 'loaded'}`);
  }

  const report = await trainer.train((generationReport) => {
    latestGeneration = generationReport.generation;
    // 每代输出一行核心指标，方便在终端观察进化趋势。
    console.log(
      [
        `gen=${generationReport.generation}`,
        `best=${generationReport.best.fitness.toFixed(3)}`,
        `avg=${generationReport.averageFitness.toFixed(3)}`,
        `record=${generationReport.best.wins}-${generationReport.best.draws}-${generationReport.best.losses}`,
        `hits=${generationReport.best.averageHits.toFixed(1)}`,
        `move=${generationReport.best.averageMovement.toFixed(1)}`,
        `lateAdj=${generationReport.best.averageInterceptAdjustment.toFixed(1)}`,
        `postHit=${generationReport.best.averagePostHitMovement.toFixed(1)}`,
        `steps=${generationReport.best.averageSteps.toFixed(1)}`
      ].join(' ')
    );
  });

  const model = buildSavedGeneticModel(report.best.genome, trainer.config, report);
  const json = `${JSON.stringify(model, null, 2)}\n`;

  // 同时写入实验产物目录和前端可直接加载的 public 目录。
  const artifactPath = resolve(process.cwd(), 'artifacts/genetic/latest.json');
  const publicPath = resolve(process.cwd(), 'public/models/genetic-latest.json');

  await ensureParentDir(artifactPath);
  await ensureParentDir(publicPath);
  await writeFile(artifactPath, json, 'utf8');
  await writeFile(publicPath, json, 'utf8');

  console.log('');
  console.log(`Completed at generation ${latestGeneration}`);
  console.log(`Saved artifact: ${artifactPath}`);
  console.log(`Saved public model: ${publicPath}`);
}

// 确保输出文件的父目录存在。
async function ensureParentDir(pathname: string): Promise<void> {
  await mkdir(dirname(pathname), { recursive: true });
}

async function loadInitialGenome() {
  const modelPath = readStringEnv('GENETIC_INIT_MODEL');
  if (!modelPath) return undefined;

  const resolvedPath = resolve(process.cwd(), modelPath);
  const model = parseSavedGeneticModel(await readFile(resolvedPath, 'utf8'));
  return model.genome;
}

// 读取数值型环境变量，缺失或非法时回退到默认值。
function readNumberEnv(name: string, fallback: number): number {
  const raw = process.env[name];
  if (!raw) return fallback;

  const value = Number(raw);
  return Number.isFinite(value) ? value : fallback;
}

// 读取字符串型环境变量，空字符串按未设置处理。
function readStringEnv(name: string): string | undefined {
  const raw = process.env[name]?.trim();
  return raw ? raw : undefined;
}

// 读取基线难度，只接受预定义的三个字符串枚举值。
function readDifficultyEnv(name: string, fallback: BaselineDifficulty): BaselineDifficulty {
  const raw = process.env[name];
  if (raw === 'easy' || raw === 'medium' || raw === 'hard') return raw;
  return fallback;
}

// 顶层错误兜底，避免未处理异常直接吞掉。
void main().catch((error: unknown) => {
  console.error(error);
  process.exitCode = 1;
});
