import { defineConfig, loadEnv } from 'vite';

export default defineConfig(({ mode }) => {
  const env = loadEnv(mode, process.cwd(), '');
  const winningScore = Number(env.GENETIC_WINNING_SCORE);
  const hitSpeedGain = Number(env.GENETIC_HIT_SPEED_GAIN);
  const base = env.VITE_BASE_PATH || (mode === 'production' ? '/pong/' : '/');

  return {
    base,
    define: {
      __GENETIC_WINNING_SCORE__: JSON.stringify(Number.isFinite(winningScore) ? winningScore : 7),
      __GENETIC_HIT_SPEED_GAIN__: JSON.stringify(Number.isFinite(hitSpeedGain) ? hitSpeedGain : 0.045)
    }
  };
});
