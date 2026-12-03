// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Approach (written from scratch for this competition):
//   1. Exact line solving: for one line, a forward/backward dynamic program
//      over the block clues finds every cell that takes the same value in
//      all placements consistent with the cells already known. Applied to
//      rows and columns until nothing moves (propagation to a fixed point).
//      Trials propagate only the lines a changed cell touches, so a trial
//      costs a handful of line solves instead of a whole sweep.
//   2. Probing: when propagation stalls, try every unknown cell both ways
//      on copies; a value that contradicts is ruled out, and cells both
//      trials agree on are kept. On some puzzles this alone settles nearly
//      the whole grid; on others it settles nothing and the search below
//      has to do the work.
//   3. Depth-first search: branch on the line with the fewest consistent
//      placements, fixing the whole line when it has few placements, and
//      otherwise guessing the line's most balanced cell (fill fraction
//      closest to a half, likelier value first) — a balanced guess halves
//      the remaining placements, where a first-cell guess would barely
//      prune. Search is nested (unlike the house baseline's flat 100
//      guesses), so hard puzzles that need several guesses in a row still
//      fall.
//
// Determinism: the search budget is counted in line solves, never in wall
// clock time, so two runs on the same set write byte-identical outputs.
// Every instance always gets a well-formed solution.txt, even if the search
// budget runs out first (unknown cells are written empty, worth 0 points
// for that instance but still a valid answer). Each puzzle also has its
// own work cap, so one hard puzzle cannot starve the rest of the set.
//
// Input:  /input/<id>/puzzle.txt  (or $MAKEFUN_INPUT_DIR)
// Output: /output/<id>/solution.txt (or $MAKEFUN_OUTPUT_DIR), created here.
// Node 22 runs this file as-is; it uses only node:fs / node:path and plain
// JavaScript (no TypeScript-only syntax, no installs, no network).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget, counted in line solves, shared by the whole set of 10 and
// capped per puzzle. The caps keep the slowest full run near a third of
// the 60 s wall even on a slower grader machine (a failing big puzzle
// burns its cap and no more); the count, not the clock, decides the cut.
// The practice set's hardest solved puzzle needs ~78k, so 120k a puzzle
// leaves it headroom while bounding the whole set to ~600k.
//
// v2: the budget is split by puzzle size. Small and medium puzzles
// (at most 2500 cells: the 15-25, 20-30 and 40-50 tiers) are solved by
// the exact search above, which cracks them reliably. The 60-70 tier is
// a different regime: line solving settles ~nothing (2 of 4026 cells on
// i007), probing finds zero contradictions in 16k trials, and no line
// has under 346k placements, so exact search cannot finish them —
// measured on the practice set and on two freshly drawn sets. For those
// puzzles the exact search gets only a short attempt (60k solves, enough
// to catch an unusually easy draw), and the remaining work goes to a
// deterministic annealing fallback (fixed iteration count, fixed seed),
// which is the only method that gets anywhere near a solution there
// (cost ~230 after millions of iterations, versus no progress at all
// for exact search). The annealing grid is used only when it verifies
// as a complete solution; otherwise the exact solver's best grid stands.
const TOTAL_WORK_BUDGET = 1000000;
const PER_PUZZLE_WORK_CAP = 120000;
const SMALL_CELL_LIMIT = 2500;
const BIG_PUZZLE_WORK_CAP = 60000;
const LINE_BRANCH_MAX = 64; // branch on a whole line only at or below this many placements
const ANNEAL_ITERS_PER_BIG = 250000; // fixed annealing iterations per big puzzle

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

/** Parse puzzle.txt: "W H", then H row clues, then W column clues ("0" = empty). */
function parsePuzzle(text) {
  const lines = text.split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  const puzzle = { width, height, rows, cols };
  // Scratch buffers, reused by every line solve of this puzzle so the
  // search does not allocate on every call. Sized for the longest line
  // and the longest clue list in the puzzle.
  const maxL = Math.max(width, height);
  let maxK = 0;
  for (const c of rows) if (c.length > maxK) maxK = c.length;
  for (const c of cols) if (c.length > maxK) maxK = c.length;
  puzzle.scratch = {
    emp: new Int32Array(maxL + 1),
    fil: new Int32Array(maxL + 1),
    fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
    bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
    canEmpty: new Uint8Array(maxL),
    mark: new Int32Array(maxL + 1),
    cnt: new Float64Array((maxK + 1) * (maxL + 1)),
    fwdF: new Float64Array((maxK + 1) * (maxL + 1)),
    bwdF: new Float64Array((maxK + 1) * (maxL + 2)),
    frac: new Float64Array(maxL),
  };
  return puzzle;
}

/**
 * Forward/backward tables for one line against its clue, in the puzzle's
 * scratch buffers (callers must not hold them across another lineTables
 * call). fwd[j*(L+1)+i]: blocks 0..j-1 fit inside cells [0, i).
 * bwd[j*(L+2)+i]: blocks j..k-1 fit inside cells [i, L).
 * Returns null when no placement fits at all (a contradiction).
 */
function lineTables(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const { emp, fil, fwd, bwd } = S;
  for (let i = 0; i < L; i++) {
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundary the loops below read but never write: no block fits in an
  // empty prefix. The scratch is shared across calls, so a stale 1 left
  // by an earlier line would wrongly allow placements here.
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W + s - 1] === 1;
        }
      }
      fwd[j * W + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W + L] !== 1) return null;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Same boundary at the other end: no block fits in an empty suffix.
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  return { L, k, clue, fwd, bwd, W, W2, noEmpty, noFilled };
}

/**
 * Solve one line exactly: write into `out` every cell all consistent
 * placements agree on, leaving the rest UNKNOWN. Returns false on
 * contradiction. `line` holds the cells known so far.
 */
function solveLine(line, clue, out, S) {
  const t = lineTables(line, clue, S);
  if (t === null) return false;
  const { L, k, fwd, bwd, W, W2, noEmpty } = t;
  const canEmpty = S.canEmpty;
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      canEmpty[c] = 0;
      continue;
    }
    let e = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        e = 1;
        break;
      }
    }
    canEmpty[c] = e;
  }
  const mark = S.mark;
  for (let i = 0; i <= L; i++) mark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      mark[s]++;
      mark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += mark[c];
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = line[c] !== UNKNOWN ? line[c] : canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

/** Number of consistent placements of a line, capped at `cap` (0 = contradiction). */
function countPlacements(line, clue, cap, S) {
  const L = line.length;
  const k = clue.length;
  const { emp, fil, cnt } = S;
  for (let i = 0; i < L; i++) {
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const W = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  // Boundary the loop below reads but never writes (shared scratch).
  for (let j = 1; j <= k; j++) cnt[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? cnt[j * W + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (noFilled(0, s)) v += 1;
        } else if (s >= 1 && line[s - 1] !== FILLED) {
          v += cnt[(j - 1) * W + s - 1];
        }
      }
      cnt[j * W + i] = v > cap ? cap : v;
    }
  }
  return cnt[k * W + L];
}

/**
 * Every consistent placement of a line, as full line arrays, in a fixed
 * order (blocks placed as far left as possible first). `limit` caps how
 * many are returned; the caller only asks when the count is small.
 */
function enumeratePlacements(line, clue, limit, S) {
  const t = lineTables(line, clue, S);
  if (t === null) return [];
  const { L, k, fwd, bwd, W, W2, noEmpty, noFilled } = t;
  const out = [];
  const cur = new Int8Array(L).fill(EMPTY);
  const rec = (j, from) => {
    if (out.length >= limit) return;
    if (j === k) {
      // No filled cell may remain uncovered past `from`.
      for (let i = from; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j];
    for (let s = from; s + len <= L; s++) {
      if (out.length >= limit) return;
      // A filled cell in the gap [from, s) is covered by no block in this
      // placement or any later one, so this start and all later ones fail.
      if (!noFilled(from, s)) break;
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0
        ? fwd[s] === 1
        : s >= 1 && line[s - 1] !== FILLED && fwd[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? bwd[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      for (let i = s; i < e; i++) cur[i] = FILLED;
      rec(j + 1, e + 1);
      for (let i = s; i < e; i++) cur[i] = EMPTY;
      // Once a filled cell sits at s, no later start can cover it.
      if (line[s] === FILLED) break;
    }
  };
  rec(0, 0);
  return out;
}

/** A puzzle's working state: grid plus per-line scratch buffers. */
function makeState(puzzle) {
  const { width: W, height: H } = puzzle;
  return {
    puzzle,
    grid: new Int8Array(W * H),
    rowBuf: new Int8Array(W),
    rowOut: new Int8Array(W),
    colBuf: new Int8Array(H),
    colOut: new Int8Array(H),
  };
}

/**
 * Propagate line solving to a fixed point. Returns 'solved', 'stuck' or
 * 'contradiction'. `B` is the shared work counter ({used, max}, counted
 * in line solves); when it runs out the state is left as-is and 'stuck'
 * is returned, so the cut is by work, never by the clock. When
 * `rowDirty0` / `colDirty0` are given, only those lines are solved at
 * first (a trial re-solves just the lines one changed cell touches).
 */
function propagate(st, B, rowDirty0, colDirty0) {
  const { puzzle, grid } = st;
  const { width: W, height: H, rows, cols, scratch: S } = puzzle;
  const rowDirty = rowDirty0 ? rowDirty0.slice() : new Uint8Array(H).fill(1);
  const colDirty = colDirty0 ? colDirty0.slice() : new Uint8Array(W).fill(1);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        st.rowBuf[x] = grid[y * W + x];
        if (st.rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++B.used > B.max) return 'stuck';
      if (!solveLine(st.rowBuf, rows[y], st.rowOut, S)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (st.rowOut[x] !== st.rowBuf[x]) {
          grid[y * W + x] = st.rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        st.colBuf[y] = grid[y * W + x];
        if (st.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++B.used > B.max) return 'stuck';
      if (!solveLine(st.colBuf, cols[x], st.colOut, S)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (st.colOut[y] !== st.colBuf[y]) {
          grid[y * W + x] = st.colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

/** True when a complete grid satisfies every row and column clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

/**
 * Probing on a copy of `grid`: try every unknown cell both ways. A value
 * that contradicts is ruled out; a trial that solves finishes the puzzle;
 * cells both trials agree on are kept. Passes repeat until one moves
 * nothing. Returns {status, grid} with status 'solved' | 'stuck' |
 * 'contradiction' | 'budget-out'. The input grid is never modified.
 * Trials propagate only the tried cell's row and column, so one pass over
 * a big grid costs tens of thousands of line solves, not millions.
 */
function probe(puzzle, grid, B) {
  const { width: W, height: H } = puzzle;
  const st = makeState(puzzle);
  st.grid.set(grid);
  let status = propagate(st, B);
  if (status !== 'stuck') return { status, grid: st.grid };
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < st.grid.length; cell++) {
      if (st.grid[cell] !== UNKNOWN) continue;
      if (B.used > B.max) return { status: 'budget-out', grid: st.grid };
      const y = (cell / W) | 0;
      const x = cell % W;
      const rowDirty = new Uint8Array(H);
      const colDirty = new Uint8Array(W);
      rowDirty[y] = 1;
      colDirty[x] = 1;
      let solvedGrid = null;
      let contradictionValue = 0;
      let agreeGrid = null;
      for (const v of [FILLED, EMPTY]) {
        const trial = makeState(puzzle);
        trial.grid.set(st.grid);
        trial.grid[cell] = v;
        const s = propagate(trial, B, rowDirty, colDirty);
        if (s === 'solved') {
          solvedGrid = trial.grid;
          break;
        }
        if (s === 'contradiction') {
          contradictionValue = v;
          break;
        }
        if (s === 'stuck') {
          if (agreeGrid === null) agreeGrid = trial.grid;
          else {
            // Keep only the cells both trials agree on.
            for (let i = 0; i < agreeGrid.length; i++) {
              if (agreeGrid[i] !== trial.grid[i]) agreeGrid[i] = UNKNOWN;
            }
          }
        } else {
          agreeGrid = null;
        }
      }
      if (solvedGrid !== null) return { status: 'solved', grid: solvedGrid };
      if (contradictionValue !== 0) {
        // The other value is forced; set it and propagate again.
        const other = contradictionValue === FILLED ? EMPTY : FILLED;
        st.grid[cell] = other;
        status = propagate(st, B, rowDirty, colDirty);
        if (status !== 'stuck') return { status, grid: st.grid };
        moved = true;
        continue;
      }
      if (agreeGrid !== null) {
        let changed = false;
        for (let i = 0; i < st.grid.length; i++) {
          if (st.grid[i] === UNKNOWN && agreeGrid[i] !== UNKNOWN) {
            st.grid[i] = agreeGrid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(st, B);
          if (status !== 'stuck') return { status, grid: st.grid };
          moved = true;
        }
      }
    }
  }
  return { status: 'stuck', grid: st.grid };
}

/** The row or column with the fewest consistent placements (>1), or null. */
function bestBranchLine(puzzle, grid) {
  const { width: W, height: H, rows, cols, scratch: S } = puzzle;
  let best = null;
  const consider = (isRow, index, line, clue) => {
    let unknown = 0;
    for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unknown++;
    if (unknown === 0) return;
    // A high cap keeps the counts comparable, so the minimum is genuine.
    const count = countPlacements(line, clue, 1e12, S);
    if (count <= 1) return; // 0 is a contradiction (caught by propagate); 1 is forced.
    if (best === null || count < best.count) {
      best = { isRow, index, count, line: line.slice(), clue };
    }
  };
  const row = new Int8Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) row[x] = grid[y * W + x];
    consider(true, y, row, rows[y]);
  }
  const col = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    consider(false, x, col, cols[x]);
  }
  return best;
}

/**
 * For each cell of a line, the fraction of its consistent placements that
 * fill the cell (0 to 1; -1 where the cell is already known). Counted with
 * forward/backward placement-count tables in the puzzle's scratch buffers.
 * Float64 holds these counts (at most ~1e20 here) with far more precision
 * than the cell choice needs, and no cap is applied, so ratios stay true.
 */
function fillFractions(line, clue, S) {
  const L = line.length;
  const k = clue.length;
  const { emp, fil, fwdF: fwd, bwdF: bwd, frac } = S;
  for (let i = 0; i < L; i++) {
    fil[i + 1] = fil[i] + (line[i] === FILLED ? 1 : 0);
    emp[i + 1] = emp[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => fil[b] - fil[a] === 0;
  const noEmpty = (a, b) => emp[b] - emp[a] === 0;
  const W = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  // Boundaries the loops below read but never write (shared scratch).
  for (let j = 1; j <= k; j++) fwd[j * W] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = line[i - 1] !== FILLED ? fwd[j * W + i - 1] : 0;
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (noFilled(0, s)) v += 1;
        } else if (s >= 1 && line[s - 1] !== FILLED) {
          v += fwd[(j - 1) * W + s - 1];
        }
      }
      fwd[j * W + i] = v;
    }
  }
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let v = line[i] !== FILLED ? bwd[j * W2 + i + 1] : 0;
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (noFilled(e, L)) v += 1;
        } else if (e < L && line[e] !== FILLED) {
          v += bwd[(j + 1) * W2 + e + 1];
        }
      }
      bwd[j * W2 + i] = v;
    }
  }
  const total = fwd[k * W + L];
  for (let c = 0; c < L; c++) frac[c] = line[c] !== UNKNOWN ? -1 : 0;
  if (total <= 0) return frac;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      let left;
      if (j === 0) left = noFilled(0, s) ? 1 : 0;
      else left = s >= 1 && line[s - 1] !== FILLED ? fwd[j * W + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      let right;
      if (j === k - 1) right = noFilled(e, L) ? 1 : 0;
      else right = e < L && line[e] !== FILLED ? bwd[(j + 1) * W2 + e + 1] : 0;
      if (right === 0) continue;
      const share = (left * right) / total;
      for (let c = s; c < e; c++) {
        if (frac[c] >= 0) frac[c] += share;
      }
    }
  }
  for (let c = 0; c < L; c++) {
    if (frac[c] > 1) frac[c] = 1;
  }
  return frac;
}

/** The unknown cell of a line whose fill fraction is closest to a half. */
function balancedCell(line, clue, S) {
  const frac = fillFractions(line, clue, S);
  let best = -1;
  let bestDist = Infinity;
  for (let c = 0; c < line.length; c++) {
    if (frac[c] < 0) continue;
    const d = Math.abs(frac[c] - 0.5);
    if (d < bestDist) {
      bestDist = d;
      best = c;
    }
  }
  return best < 0 ? -1 : { cell: best, frac: frac[best] };
}

/**
 * Depth-first search for one solution. Returns a solved grid when one is
 * found; otherwise the best grid seen (fewest unknown cells), so the caller
 * can still answer with it. `B` is the shared work counter; `cap` is this
 * puzzle's own work cap on top of it.
 */
function search(puzzle, B, cap, doProbe = true) {
  const start = makeState(puzzle);
  const status = propagate(start, B);
  if (status === 'solved') return start.grid;
  if (status === 'contradiction') return new Int8Array(puzzle.width * puzzle.height);
  let bestGrid = start.grid.slice();
  let bestUnknown = countUnknown(bestGrid);
  const spent0 = B.used;
  const overCap = () => B.used >= B.max || B.used - spent0 >= cap;

  const visit = (grid, depth) => {
    if (overCap()) return null;
    const st = makeState(puzzle);
    st.grid.set(grid);
    const s = propagate(st, B);
    if (s === 'solved') return st.grid;
    if (s !== 'stuck') return null;
    const unknown = countUnknown(st.grid);
    if (unknown < bestUnknown) {
      bestUnknown = unknown;
      bestGrid = st.grid.slice();
    }
    // Probe at the root only: a full probe pass costs tens of thousands
    // of line solves on a big grid, and deep in the tree it settles
    // nothing new — spending that work on more search nodes instead.
    // (The root probe is what cracks puzzles like the 40-50 tier.)
    // On big puzzles probing is skipped entirely: measured on i007 it
    // burns ~half the puzzle's budget on 16k trials and finds zero
    // contradictions, so the work is better spent on the annealing
    // fallback below.
    let current = st.grid;
    if (depth === 0 && doProbe) {
      const probed = probe(puzzle, st.grid, B);
      if (probed.status === 'solved') return probed.grid;
      if (probed.status === 'contradiction' || probed.status === 'budget-out') return null;
      current = probed.grid;
    }
    const line = bestBranchLine(puzzle, current);
    if (line === null) return null;
    const S = puzzle.scratch;
    if (line.count <= LINE_BRANCH_MAX) {
      // Few placements: fix the whole line, one placement per child.
      const placements = enumeratePlacements(line.line, line.clue, LINE_BRANCH_MAX, S);
      for (const placement of placements) {
        if (overCap()) return null;
        const next = current.slice();
        if (line.isRow) {
          for (let x = 0; x < puzzle.width; x++) next[line.index * puzzle.width + x] = placement[x];
        } else {
          for (let y = 0; y < puzzle.height; y++) next[y * puzzle.width + line.index] = placement[y];
        }
        const found = visit(next, depth + 1);
        if (found !== null) return found;
      }
      return null;
    }
    // Many placements: guess one cell of this line, the one whose fill
    // fraction is closest to a half, so the two halves of the search are
    // as even as possible. Try the likelier value first.
    const pick = balancedCell(line.line, line.clue, S);
    if (pick === -1) return null;
    const cell = line.isRow
      ? line.index * puzzle.width + pick.cell
      : pick.cell * puzzle.width + line.index;
    const order = pick.frac >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
    for (const v of order) {
      if (overCap()) return null;
      const next = current.slice();
      next[cell] = v;
      const found = visit(next, depth + 1);
      if (found !== null) return found;
    }
    return null;
  };

  const found = visit(start.grid, 0);
  if (found !== null) return found;
  return bestGrid;
}

/** Solve one puzzle; always returns a grid (solved or best effort). */
function solvePuzzle(puzzle, B, cap = PER_PUZZLE_WORK_CAP, doProbe = true) {
  return search(puzzle, B, cap, doProbe);
}

function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const lines = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

// ---- Annealing fallback for big puzzles (v2) ----
// Deterministic simulated annealing + iterated local search over the
// sum of per-line min-flip distances. Fixed iteration count and fixed
// seed, so two runs write byte-identical outputs. Used only for big
// puzzles the exact search cannot finish, and its grid is kept only
// when it verifies as a complete solution.

function annealRng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s ^= s >>> 17; s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

// Fast min-flip line distance, O(k*L) with prefix sums, scratch reused.
function makeAnnealDist(maxL) {
  const pref = new Float64Array(maxL + 1);
  let prev = new Float64Array(maxL + 1);
  let cur = new Float64Array(maxL + 1);
  return function lineDist(line, clue) {
    const L = line.length, k = clue.length;
    for (let i = 0; i < L; i++) pref[i + 1] = pref[i] + line[i];
    for (let i = 0; i <= L; i++) prev[i] = pref[i];
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1];
      cur[0] = Infinity;
      for (let i = 1; i <= L; i++) {
        let best = cur[i - 1] + line[i - 1];
        const s = i - len;
        if (s >= 0) {
          let base;
          if (j === 1) base = pref[s];
          else base = s >= 1 ? prev[s - 1] + line[s - 1] : Infinity;
          const v = base + (len - (pref[i] - pref[s]));
          if (v < best) best = v;
        }
        cur[i] = best;
      }
      const tmp = prev; prev = cur; cur = tmp;
    }
    return prev[L];
  };
}

// A uniform random valid placement of a line (counting DP + sampling).
// The s >= 1 guard matters: without it the counting DP reads out of
// bounds for a block starting at cell 0 with earlier blocks, and the
// sampler can return placements that break the clue.
function annealRandomPlacement(L, clue, rand, cnt) {
  const k = clue.length;
  const Wd = L + 1;
  for (let i = 0; i <= L; i++) cnt[i] = 1;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let v = cnt[j * Wd + i - 1];
      const s = i - len;
      if (s >= 0) v += j === 1 ? 1 : (s >= 1 ? cnt[(j - 1) * Wd + s - 1] : 0);
      cnt[j * Wd + i] = v;
    }
  }
  const out = new Uint8Array(L);
  let j = k, i = L;
  while (j > 0) {
    const len = clue[j - 1];
    const total = cnt[j * Wd + i];
    const skipW = cnt[j * Wd + i - 1];
    if (rand() * total < skipW) { i--; continue; }
    const s = i - len;
    for (let c = s; c < i; c++) out[c] = 1;
    i = s - 1;
    j--;
  }
  return out;
}

/**
 * Anneal one puzzle. Returns {grid, cost} with the best grid seen
 * (0/1 values) and its total line-distance cost. Deterministic: the
 * iteration count and the seed are fixed, no wall clock is read.
 */
function annealPuzzle(puzzle, iters, seed) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rand = annealRng(seed);
  const lineDist = makeAnnealDist(Math.max(W, H));
  const cntScratch = new Float64Array(128 * (Math.max(W, H) + 1));
  const grid = new Uint8Array(W * H);
  for (let y = 0; y < H; y++) {
    const pl = annealRandomPlacement(W, rows[y], rand, cntScratch);
    for (let x = 0; x < W; x++) grid[y * W + x] = pl[x];
  }
  const rowLine = new Uint8Array(W);
  const colLine = new Uint8Array(H);
  const rowCosts = new Float64Array(H);
  const colCosts = new Float64Array(W);
  const rowDist = (y) => {
    for (let x = 0; x < W; x++) rowLine[x] = grid[y * W + x];
    return lineDist(rowLine, rows[y]);
  };
  const colDist = (x) => {
    for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
    return lineDist(colLine, cols[x]);
  };
  let cost = 0;
  for (let y = 0; y < H; y++) { rowCosts[y] = rowDist(y); cost += rowCosts[y]; }
  for (let x = 0; x < W; x++) { colCosts[x] = colDist(x); cost += colCosts[x]; }
  let best = cost;
  let bestGrid = grid.slice();
  let sinceImprove = 0;
  const PERTURB_AFTER = 60000;
  const PERTURB_FLIPS = 40;
  for (let it = 0; it < iters; it++) {
    if (cost === 0) break;
    const phase = (it % 120000) / 120000;
    const T = 2.0 * Math.pow(0.05 / 2.0, phase);
    let cell;
    if (rand() < 0.5) {
      let y, tries = 0;
      do { y = (rand() * H) | 0; tries++; } while (rowCosts[y] === 0 && tries < 20);
      cell = y * W + ((rand() * W) | 0);
    } else {
      let x, tries = 0;
      do { x = (rand() * W) | 0; tries++; } while (colCosts[x] === 0 && tries < 20);
      cell = ((rand() * H) | 0) * W + x;
    }
    const y = (cell / W) | 0, x = cell % W;
    const oldR = rowCosts[y], oldC = colCosts[x];
    grid[cell] ^= 1;
    const newR = rowDist(y), newC = colDist(x);
    const delta = (newR - oldR) + (newC - oldC);
    if (delta <= 0 || rand() < Math.exp(-delta / T)) {
      rowCosts[y] = newR; colCosts[x] = newC; cost += delta;
      if (cost < best) {
        best = cost;
        bestGrid = grid.slice();
        sinceImprove = 0;
      } else sinceImprove++;
    } else {
      grid[cell] ^= 1;
      sinceImprove++;
    }
    if (sinceImprove >= PERTURB_AFTER) {
      grid.set(bestGrid);
      cost = 0;
      for (let yy = 0; yy < H; yy++) { rowCosts[yy] = rowDist(yy); cost += rowCosts[yy]; }
      for (let xx = 0; xx < W; xx++) { colCosts[xx] = colDist(xx); cost += colCosts[xx]; }
      for (let q = 0; q < PERTURB_FLIPS; q++) {
        const c = (rand() * W * H) | 0;
        const yy = (c / W) | 0, xx = c % W;
        grid[c] ^= 1;
        rowCosts[yy] = rowDist(yy);
        colCosts[xx] = colDist(xx);
      }
      cost = 0;
      for (let yy = 0; yy < H; yy++) cost += rowCosts[yy];
      for (let xx = 0; xx < W; xx++) cost += colCosts[xx];
      sinceImprove = 0;
    }
  }
  return { grid: bestGrid, cost: best };
}

// Budget shared across the whole set, counted in line solves.
const budget = { max: TOTAL_WORK_BUDGET, used: 0 };
for (const id of readdirSync(INPUT_DIR).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
  const cells = puzzle.width * puzzle.height;
  const isBig = cells > SMALL_CELL_LIMIT;
  const cap = isBig ? BIG_PUZZLE_WORK_CAP : PER_PUZZLE_WORK_CAP;
  let grid = solvePuzzle(puzzle, budget, cap, !isBig);
  if (isBig && !verify(puzzle, grid)) {
    // Annealing fallback for the big tier: fixed iterations, fixed seed
    // (deterministic). Kept only when it verifies as a full solution.
    const num = parseInt(id.slice(1), 10) || 1;
    const annealed = annealPuzzle(puzzle, ANNEAL_ITERS_PER_BIG, 1000003 * num + 12345);
    if (annealed.cost === 0 && verify(puzzle, annealed.grid)) {
      grid = annealed.grid;
    }
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
