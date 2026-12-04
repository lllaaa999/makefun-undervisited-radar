# Undervisited Radar

Offline Node 22 breakout forecaster and Bayes-optimal ranker for make.fun's *Undervisited Radar: Rank the Next Roblox Breakout* bounty.

## Model

1. **Weekly Regime Classification**: Gaussian posterior over platform drift (`plat_s`) and top-5 / top-10 clean eligible log-visit slopes separating `none`, `quiet`, `normal`, and `viral` weeks.
2. **Spike Filtering**: Filters transient single-day spikes (`days_since_release > 5` with large daily log jumps / high log-OLS residual std).
3. **Continuous 30-Day Forecasters**: Trained on exact 30-day log-visit outcomes under strict 12-fold LOSO-CV:
   - *Growing games*: James-Stein shrunk excess slope integrated under staying-power-modulated exponential decay (`0.78`–`0.94`) with heteroscedastic uncertainty.
   - *New launches (`days_since_release <= 5`)*: 2-component Soft-EM Mixture-of-Experts separating organic growers from high-initial-visit launch faders.
   - *Flat/fading games*: Standardized Ridge baseline blended with a regime-conditioned post-snapshot surprise component (`days_since_release <= 120`).
4. **Bayes-Optimal Shortlist (`k = 0..10`)**: Exact `2^k` subset enumeration combined with Poisson-Binomial DP over remaining eligible games, conditioned on regime breakout counts, maximizing expected hidden-test points across bars `{0.2, 0.4, 0.6}` and `none` weeks.

## Usage

```bash
MAKEFUN_INPUT_DIR=/input MAKEFUN_OUTPUT_DIR=/output node main.ts
```
