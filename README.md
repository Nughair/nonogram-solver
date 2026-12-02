# Nonogram Solver

[![make.fun](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/Nughair/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/Nughair/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

A nonogram solver for [make.fun's "Build the best nonogram solver" bounty](https://make.fun/bounty/nonogram-solver-01-run-20261202), $150 in USDC.

Single-file `main.ts` (Node 22, no dependencies): exact line DP (forward-backward over a block automaton) propagated to a fixed point, loopy belief propagation over row/column placements with deterministic decimation, and a budget-limited DFS fallback. Fully deterministic — fixed iteration counts and work-count budgets, never the clock.
