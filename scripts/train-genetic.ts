import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { GeneticTrainer, buildSavedGeneticModel } from '../src/trainers/genetic/index.ts';

async function main(): Promise<void> {
  const trainer = new GeneticTrainer({
    populationSize: readNumberEnv('GENETIC_POPULATION', 24),
    eliteCount: readNumberEnv('GENETIC_ELITE', 6),
    mutationRate: readNumberEnv('GENETIC_MUTATION_RATE', 0.35),
    mutationScale: readNumberEnv('GENETIC_MUTATION_SCALE', 0.16),
    evaluationMatches: readNumberEnv('GENETIC_MATCHES', 20),
    generations: readNumberEnv('GENETIC_GENERATIONS', 30),
    maxStepsPerMatch: readNumberEnv('GENETIC_MAX_STEPS', 3600)
  });
  let latestGeneration = 0;

  console.log('Starting headless genetic training...');
  console.log(`population=${trainer.config.populationSize} generations=${trainer.config.generations} matches=${trainer.config.evaluationMatches}`);

  const report = await trainer.train((generationReport) => {
    latestGeneration = generationReport.generation;
    console.log(
      [
        `gen=${generationReport.generation}`,
        `best=${generationReport.best.fitness.toFixed(3)}`,
        `avg=${generationReport.averageFitness.toFixed(3)}`,
        `wins=${generationReport.best.wins}/${trainer.config.evaluationMatches}`,
        `rally=${generationReport.best.averageRally.toFixed(2)}`,
        `steps=${generationReport.best.averageSteps.toFixed(1)}`
      ].join(' ')
    );
  });

  const model = buildSavedGeneticModel(report.best.genome, trainer.config, report);
  const json = `${JSON.stringify(model, null, 2)}\n`;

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

async function ensureParentDir(pathname: string): Promise<void> {
  await mkdir(dirname(pathname), { recursive: true });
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
