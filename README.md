# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/kornztt/nonogram-solver/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/kornztt/nonogram-solver/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

A fast exact nonogram solver, written for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202). One run answers a whole set of 10 puzzles in under 60 seconds, deterministically: two runs on the same set write byte-identical outputs.

## How it works

- **Exact line solving.** For one row or column, a forward/backward dynamic program over the block clues finds every cell that takes the same value in all placements consistent with the cells already known. Rows and columns are solved to a fixed point, and trials re-solve only the lines one changed cell touches.
- **Probing.** When propagation stalls, every unknown cell is tried both ways on copies; a value that contradicts is ruled out, and cells both trials agree on are kept. On some puzzles this alone settles nearly the whole grid.
- **Depth-first search.** The search branches on the line with the fewest consistent placements, fixing the whole line when it has few placements, and otherwise guessing the line's most balanced cell (fill fraction closest to a half, likelier value first). Search is nested, unlike the house baseline's flat guesses. The budget is counted in line solves, never in wall-clock time, so the cut is deterministic.

On the kit's practice set it scores 600,000 of 1,000,000 (6 of 10 puzzles solved; the house baseline line-guess 1.0.0 scores 200,000).

## Run it

Node 22 runs `main.ts` as-is; plain JavaScript, only `node:fs` / `node:path`, nothing to install, no network:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

It reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes `/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`), one `#` / `.` grid per puzzle. It only creates the output directories it writes into and never deletes anything.

## Layout

- `main.ts` — the whole solver, self-contained.
- `LICENSE` — MIT.

## License

MIT. See [LICENSE](LICENSE).
