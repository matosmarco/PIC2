# Complexity-Aware Model Predictive Control for Computational Neuroscience Models of Disease

**Marco Matos** · 2nd Cycle Integrated Project (PIC2) · December 2026  
Electrical and Computer Engineering · Instituto Superior Técnico, Universidade de Lisboa  
Supervisor · Prof. Sérgio Pequito

[Read the report (PDF)](report/105932-Marco-Matos.pdf) · [Browse the MATLAB experiments](simulations/) · [Explore the results](simulations/condensed_mpc/condensed_mpc_outputs/)

## How much history should a predictive controller retain?

Fractional-order models can represent long-term dependencies by weighting past states. Retaining more history can improve predictions, but a real-time controller must still compute its next input before the sampling deadline.

This project studies model selection for real-time model predictive control (MPC). It seeks the predictor with the lowest mean closed-loop cost among candidates that meet limits on prediction error, constraint violations and certified online execution time.

Predictive neurostimulation for epileptic seizure mitigation motivates the research. The PIC2 experiments use synthetic systems. Evaluating predictors on computational models of seizure dynamics is part of the planned dissertation work.

## Why memory can matter even when the matrices stop changing

Let *L* denote the number of retained state samples, including the current state, and *N* the prediction horizon. The stacked state predictions satisfy

> **X = w<sub>L</sub> + Γ<sub>L</sub> U**,

where w<sub>L</sub> is the **free response** determined by the available history and Γ<sub>L</sub> U is the **forced response** to the planned input sequence *U*.

With simple truncation, the input-response matrix Γ<sub>L</sub> stops changing once **L ≥ N − 1**. For fixed model coefficients, horizon, cost weights and a common representation of physical state and input constraints, the fully condensed quadratic program then has the same Hessian and constraint matrix across memory lengths.

Older samples can still change w<sub>L</sub>, the linear cost term and the constraint bounds. The controller can therefore choose a different input even when both matrices stay fixed. Chapter 3 of the [report](report/105932-Marco-Matos.pdf) gives the derivation. The matrix comparisons show the threshold at [9 samples for N = 10](simulations/condensed_mpc/condensed_mpc_outputs/matrix_metrics_N10.csv) and [19 samples for N = 20](simulations/condensed_mpc/condensed_mpc_outputs/matrix_metrics_N20.csv).

## Preliminary results

The three-state fractional-order benchmark compares finite-memory predictors against the full-history system. Each percentage below uses the shorter memory as its baseline.

| Metric | Memory change | Relative reduction | Data |
| --- | --- | ---: | --- |
| Free-run root-mean-square error | 2 → 40 | **91.9%** | [Prediction errors](simulations/condensed_mpc/condensed_mpc_outputs/open_loop_prediction_errors.csv) |
| Closed-loop cost, N = 10 | 9 → 80 | **3.81%** | [Cost for N = 10](simulations/condensed_mpc/condensed_mpc_outputs/closed_loop_summary_N10.csv) |
| Closed-loop cost, N = 20 | 19 → 80 | **1.90%** | [Cost for N = 20](simulations/condensed_mpc/condensed_mpc_outputs/closed_loop_summary_N20.csv) |

![Closed-loop cost versus memory length for both horizons, with the first state and applied input for a horizon of ten steps](simulations/condensed_mpc/condensed_mpc_outputs/fig_closed_loop_regulation.png)

For both horizons, extending memory from N − 1 to 80 samples increased median preparation time by **2 µs** on histories drawn from bounded-input trajectories. Median solver time stayed unchanged. The [timings for N = 10](simulations/condensed_mpc/condensed_mpc_outputs/timing_summary_N10.csv) and [N = 20](simulations/condensed_mpc/condensed_mpc_outputs/timing_summary_N20.csv) describe the test platform. They do not establish a worst-case execution-time bound.

## Run the experiments

Clone the repository and open the `PIC2` directory in MATLAB.

```bash
git clone https://github.com/matosmarco/PIC2.git
cd PIC2
```

### Check a result without rerunning the benchmark

In MATLAB, start at the repository root and use the saved costs to calculate the reduction for N = 10.

```matlab
folder = fullfile('simulations', 'condensed_mpc', 'condensed_mpc_outputs');
T = readtable(fullfile(folder, 'closed_loop_summary_N10.csv'));
reduction = 100 * (1 - T.Jcl(T.L == 80) / T.Jcl(T.L == 9));
fprintf('Closed-loop cost reduction: %.2f%%\n', reduction)  % 3.81%
```

### Reproduce the simulations

For a first run, compare the full-history trajectory with several truncated predictions. This example requires only MATLAB.

```matlab
cd simulations
fos_truncation_3state
cd ..
```

To reproduce the main memory-length study, start at the repository root and run the condensed MPC benchmark. It writes results to `condensed_mpc_outputs/` in the current folder. Use a fresh clone if you want to preserve existing outputs.

```matlab
cd simulations/condensed_mpc
condensed_mpc_benchmark
cd ../..
```

The report uses MATLAB R2026a Update 5 for the timing experiments. The condensed benchmark uses Optimization Toolbox for independent checks with `quadprog` and requires `linprog` whenever it needs a Phase I feasibility search.

### Experiment guide

Open each file in its own directory and run it by name in MATLAB.

| Entry point | What it tests | Report |
| --- | --- | --- |
| [mpc_lti.m](simulations/matrix_structure/mpc_lti.m) | How state dimension and five coupling patterns affect sparse MPC, KKT sparsity and solve time | Appendix A |
| [complexity_demo.m](simulations/complexity_sim/complexity_demo.m) | How initial conditions affect active-set iterations and working-set sequences for a double integrator | Appendix B |
| [fos_truncation_3state.m](simulations/fos_truncation_3state.m) | How truncation changes the free-running trajectory of a three-state fractional-order system | Chapter 4 |
| [condensed_mpc_benchmark.m](simulations/condensed_mpc/condensed_mpc_benchmark.m) | How memory affects prediction errors, condensed matrices, preparation time, solver iterations and closed-loop control | Chapter 4 and Appendix C |

The double-integrator demo samples a grid of initial states. Appendix B separately establishes a maximum of eight iterations over the full parameter domain for the specified exact-arithmetic algorithm. That certificate applies to the double-integrator example only.

## Next steps

The dissertation will investigate whether parameterizing the optimization problem through the free response makes complexity certification more tractable as memory grows. It will also evaluate identified predictors on models of seizure dynamics. The Epileptor is one candidate for the reference system.
