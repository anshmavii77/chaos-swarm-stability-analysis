# Chaos → Swarm-Vortex

How does a swarm orbiting a vortex core react when it is kicked by **chaos** (Logistic, Hénon, Tent, Ikeda, Lorenz) instead of random noise?

## Quick start
```bash
pip install -r requirements.txt
python main.py                    # all figures + outputs/metrics.json  (~1 min)
python main.py --quick            # fast smoke run
python main.py --gif live.gif     # also export the animation
python live_vortex.py             # interactive window
python live_vortex.py --save v.gif --no-show --stride 3
python -m pytest                  # 20 tests
```

## Layout
| File | Role |
|---|---|
| `chaos_swarm/logistic_map.py` | orbits, vectorised Lyapunov exponent, bifurcation data, sensitivity |
| `chaos_swarm/henon_map.py` | orbits, true Lyapunov spectrum (λ1, λ2), Kaplan–Yorke dimension, bifurcation, sensitivity |
| `chaos_swarm/tent_map.py` | tent map (mu = 1.99): orbits, exact λ = ln mu, bifurcation data |
| `chaos_swarm/ikeda_map.py` | Ikeda optical-cavity map (u = 0.9): orbits, Benettin Lyapunov exponent |
| `chaos_swarm/lorenz.py` | Lorenz-63 flow (RK4): orbits, ensembles, Lyapunov exponent per unit time |
| `chaos_swarm/swarm_vortex.py` | `SwarmConfig` / `run_swarm` / `SwarmResult`, drivers, analytic predictions |
| `chaos_swarm/experiments.py` | Monte-Carlo ensembles and strength sweeps |
| `chaos_swarm/plotting.py`, `animation.py` | all figures and the live/GIF animation |
| `main.py`, `live_vortex.py` | command-line entry points |

## The model
Per step: exact rotation by `omega*dt`, linear relaxation of radius toward `R0`, plus a kick `strength · amp_i · ξ_t`.
Drivers `ξ` are standardised to zero mean / unit variance, so **every source injects identical energy**.
Sources: `none`, `logistic` (r = 3.9), `henon` (a = 1.4, b = 0.3), `tent` (mu = 1.99), `ikeda` (u = 0.9), `lorenz` (σ=10, ρ=28, β=8/3; x and z sampled every 0.2 time units), `noise` (white-noise control).
Coupling: `independent` (each agent has its own chaotic orbit) or `common` (one shared orbit).

## Results (12 runs per case, strength 0.07)
| Condition | Radial dispersion σ_r | In-ring | Order | Driver lag-1 autocorr. |
|---|---|---|---|---|
| Baseline | 0.000 | 100% | 1.00 | n/a |
| Logistic | 0.133 ± 0.008 | 100% | 0.63 | −0.50 |
| Hénon | 0.132 ± 0.011 | 100% | 0.67 | −0.30 |
| Tent | 0.235 ± 0.009 | 96% | 0.64 | −0.06 |
| White noise | 0.286 ± 0.020 | 91% | 0.69 | 0.00 |
| Ikeda | 0.316 ± 0.023 | 89% | 0.66 | +0.06 |
| Lorenz | 0.367 ± 0.044 | 83% | 0.70 | +0.27 |
| Hénon, strength 0.35 | 0.634 ± 0.042 | 59% | 0.17 | −0.30 |
| Hénon, shared drive | 0.123 ± 0.035 | 100% | 0.68 | −0.30 |

Validated Lyapunov exponents: Hénon λ1 = 0.4185 (λ1+λ2 = ln 0.3 exactly, Kaplan–Yorke dimension 1.258); logistic ln|2−r| at r = 2.8 and ln 2 at r = 4; tent ln 1.99 exact; Ikeda 0.500; Lorenz 0.904 per unit time (literature ≈ 0.906).

**Finding:** all drivers carry the same variance, yet they disturb the vortex very differently, from σ_r = 0.13 to 0.37. Chaos is **not** automatically gentler than noise. What matters is the driver's autocorrelation: the Logistic and Hénon maps have negative lag-1 autocorrelation, so successive kicks partly cancel and the swarm barely notices them. The smooth Lorenz flow is positively correlated, so its kicks accumulate and it is harsher than white noise. A linear-response formula using only the driver's autocorrelation predicts σ_r to within roughly 5% for the maps (`driver_analysis.png`). It over-predicts for the Lorenz driver and above σ_r ≈ 0.8, where the geometry is no longer linear. A shared drive moves the whole swarm together: lower σ_r, higher centroid drift.

## Notes on changes from v1
- The original added the *same* chaotic kick to every agent (rigid shift of the whole swarm) and used `np.roll` for the second component; now each agent gets its own orbit (shared drive is an option) and x/y use independent orbits.
- The Euler tangential step slowly spiralled agents outward; it is now an exact rotation.
- Added a white-noise control, Monte-Carlo ensembles (mean ± std), a strength sweep, and the true Hénon Lyapunov spectrum (v1 only measured one divergence run).
- The Hénon sensitivity run fits λ ≈ 0.37 from a single 33-step growth phase; it is a rough estimate, the tangent-vector value 0.4185 is the accurate one.
