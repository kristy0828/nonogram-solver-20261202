'use strict';
/**
 * Nonogram solver — draft entry for make.fun bounty
 * "Build the best nonogram solver, 2 December 2026"
 * (https://make.fun/bounty/nonogram-solver-01-run-20261202)
 *
 * Pure JavaScript, no dependencies, no network, no wall-clock reads.
 *
 * Contract (verified against the official kit: generator/subject/generate.mjs,
 * scorer/checker/check.mjs, competition.yaml, starter/main.ts):
 *  - Input : $MAKEFUN_INPUT_DIR/<id>/puzzle.txt (default /input)
 *            line 1: "<width> <height>"; then one clue line per row (top to
 *            bottom), then one per column (left to right); block lengths
 *            separated by a single space, an empty line's clue is "0".
 *  - Output: $MAKEFUN_OUTPUT_DIR/<id>/solution.txt (default /output),
 *            one line per row, '#' filled / '.' empty, trailing newline.
 *            A grid satisfying every clue scores 1000; anything else 0.
 *  - One run answers all 10 instances within a 60 s wall budget, 1 CPU,
 *            512 MB. Two executions must write byte-identical output, so
 *            this program NEVER reads the wall clock: every cut-off is a
 *            deterministic count of line analyses ("work"). It also never
 *            reads the environment as a source of variation (env vars only
 *            select the input/output directories, as the starter does).
 *  - Every instance is always answered in the stated format, even when
 *            unsolved (unknown cells written '.'), because an entry that
 *            leaves any instance unanswered ranks below every passing entry
 *            and takes no reward.
 *
 * Algorithm
 *  1. Exact line solving: for each row/column a forward/backward dynamic
 *     program counts the placements of its blocks that are consistent with
 *     the cells already known (counts are capped, only comparisons matter).
 *     A cell is forced when it is filled in every placement or empty in
 *     every placement. Lines are re-solved to a fixed point with dirty
 *     flags, so every deduction of one line feeds the crossing lines.
 *  2. Probing (shallow, work-bounded): at the search root and its children,
 *     unknown cells of the most constrained line are tried both ways with
 *     line solving on a copy; a value that contradicts is ruled out, and
 *     cells both trials agree on are fixed.
 *  3. Depth-first backtracking: when propagation stalls, branch on an
 *     unknown cell of the line with the fewest unknown cells, picking the
 *     cell whose placement counts are most skewed, and trying the majority
 *     value first. Every node re-runs propagation, so the search tree stays
 *     small on the drawn puzzles (random planted grids at density ~0.5).
 *
 * How this beats the house baseline (line-guess 1.0.0): the baseline does
 * line solving plus at most 100 shallow, non-nested guesses. This solver
 * adds probing and fully nested backtracking, so puzzles the baseline
 * leaves half-empty are searched to a complete, clue-satisfying grid.
 *
 * Usage:
 *   node solver.js            # reads MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR
 *   node solver.js in/ out/   # ... or two positional arguments
 * As a library: require('./solver.js') exposes parsePuzzle, cluesOf,
 * solvePuzzle and friends (used by the test script, not by the entry).
 */

const fs = require('node:fs');
const path = require('node:path');

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

/** Counts above this are saturated; only zero/non-zero and order matter. */
const CAP = 1e9;

/* ------------------------------------------------------------------ */
/* Puzzle text                                                         */
/* ------------------------------------------------------------------ */

/** Parse puzzle.txt text into { width, height, rows, cols }. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

/** Block lengths of one line of FILLED/EMPTY cells. */
function lineClue(cells) {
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
}

/** Clues of a solved grid (Int8Array of FILLED/EMPTY, row-major). */
function cluesOf(cells, width, height) {
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) {
    rows.push(lineClue(cells.subarray(y * width, (y + 1) * width)));
  }
  for (let x = 0; x < width; x++) {
    const col = new Int8Array(height);
    for (let y = 0; y < height; y++) col[y] = cells[y * width + x];
    cols.push(lineClue(col));
  }
  return { rows, cols };
}

/** Whether a complete grid (no UNKNOWN) satisfies every clue. */
function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = new Int8Array(H);
    for (let y = 0; y < H; y++) col[y] = grid[y * W + x];
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

/** solution.txt text for a grid: '#' filled, '.' anything else. */
function gridText(puzzle, grid) {
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    out.push(row);
  }
  return out.join('\n') + '\n';
}

/* ------------------------------------------------------------------ */
/* Exact line solving                                                  */
/* ------------------------------------------------------------------ */

// Scratch buffers reused across line analyses (single-threaded, and no
// analysis is re-entered while another is in flight).
let scratchFwd = new Float64Array(0);
let scratchBwd = new Float64Array(0);
let scratchEmpty = new Int32Array(0);
let scratchFilled = new Int32Array(0);

/**
 * Analyse one line exactly against its clue.
 *
 * `line` is an Int8Array of UNKNOWN/FILLED/EMPTY, length L; `clue` is the
 * block lengths. `out` receives, per cell, the forced value (UNKNOWN when
 * the line does not decide it) and the placement counts fill[c] / empty[c]
 * (how many consistent placements fill / empty the cell, capped at CAP).
 *
 * Returns false when no placement of the blocks fits the known cells
 * (contradiction), true otherwise.
 */
function analyzeLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const needF = (k + 1) * W1;
  const needB = (k + 1) * W1;
  if (scratchFwd.length < needF) scratchFwd = new Float64Array(needF);
  if (scratchBwd.length < needB) scratchBwd = new Float64Array(needB);
  if (scratchEmpty.length < W1) scratchEmpty = new Int32Array(W1);
  if (scratchFilled.length < W1) scratchFilled = new Int32Array(W1);
  const fwd = scratchFwd;
  const bwd = scratchBwd;
  const emptyBefore = scratchEmpty;
  const filledBefore = scratchFilled;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;

  // fwd[j * W1 + i]: ways to place blocks 0..j-1 inside cells [0, i).
  // (The scratch buffers are reused across calls, so the cells no loop
  // writes — fwd[j][0] for j >= 1 and bwd[j][L] for j < k — must be set
  // explicitly; stale values there once made impossible lines look
  // solvable.)
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) fwd[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += fwd[base + i - 1]; // cell i-1 empty
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += fwd[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += fwd[prev + s - 1];
      }
      fwd[base + i] = v > CAP ? CAP : v;
    }
  }
  if (fwd[k * W1 + L] === 0) return false;

  // bwd[j * W1 + i]: ways to place blocks j..k-1 inside cells [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W1 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = 0; j < k; j++) bwd[j * W1 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W1;
    const next = (j + 1) * W1;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += bwd[base + i + 1]; // cell i empty
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += bwd[k * W1 + e];
        else if (e < L && line[e] !== FILLED) v += bwd[next + e + 1];
      }
      bwd[base + i] = v > CAP ? CAP : v;
    }
  }

  const { forced, fill, empty } = out;
  // empty[c]: placements with cell c empty = sum over j of
  //   (first j blocks in [0, c)) * (blocks j.. in [c+1, L)).
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) {
      empty[c] = 0;
      continue;
    }
    let v = 0;
    for (let j = 0; j <= k; j++) {
      v += fwd[j * W1 + c] * bwd[j * W1 + c + 1];
      if (v > CAP) {
        v = CAP;
        break;
      }
    }
    empty[c] = v;
  }
  // fill[c]: placements where some block covers c. For each block j and
  // each start s covering c, add left(s, j) * right(s, j); a difference
  // array spreads one placement's weight over its whole block at O(1).
  const diff = new Float64Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left =
        j === 0 ? fwd[s] : s >= 1 && line[s - 1] !== FILLED ? fwd[j * W1 + s - 1] : 0;
      if (left === 0) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? bwd[k * W1 + e]
          : e < L && line[e] !== FILLED
            ? bwd[(j + 1) * W1 + e + 1]
            : 0;
      if (right === 0) continue;
      const w = Math.min(left * right, CAP);
      diff[s] += w;
      diff[e] -= w;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    fill[c] = run > CAP ? CAP : run;
    if (line[c] === EMPTY) fill[c] = 0;
    const f = fill[c] > 0;
    const e = empty[c] > 0;
    if (!f && !e) return false;
    forced[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

/* ------------------------------------------------------------------ */
/* Propagation (line solving to a fixed point)                         */
/* ------------------------------------------------------------------ */

/**
 * Line-solve `grid` (changed in place) to a fixed point.
 * `ctx` is the shared work counter { work, budget }: each line analysis
 * costs 1 work. Returns { status, exhausted } with status
 * 'solved' | 'stuck' | 'contradiction'; exhausted is true when the work
 * budget ran out (status is then 'stuck').
 */
function propagate(puzzle, grid, ctx) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = new Uint8Array(H).fill(1);
  const colDirty = new Uint8Array(W).fill(1);
  const rowLine = new Int8Array(W);
  const colLine = new Int8Array(H);
  const rowOut = {
    forced: new Int8Array(W),
    fill: new Float64Array(W),
    empty: new Float64Array(W),
  };
  const colOut = {
    forced: new Int8Array(H),
    fill: new Float64Array(H),
    empty: new Float64Array(H),
  };
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowLine[x] = grid[y * W + x];
        if (rowLine[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return { status: 'stuck', exhausted: true };
      if (!analyzeLine(rowLine, rows[y], rowOut)) {
        return { status: 'contradiction', exhausted: false };
      }
      for (let x = 0; x < W; x++) {
        if (rowOut.forced[x] !== UNKNOWN && rowOut.forced[x] !== rowLine[x]) {
          grid[y * W + x] = rowOut.forced[x];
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
        colLine[y] = grid[y * W + x];
        if (colLine[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++ctx.work > ctx.budget) return { status: 'stuck', exhausted: true };
      if (!analyzeLine(colLine, cols[x], colOut)) {
        return { status: 'contradiction', exhausted: false };
      }
      for (let y = 0; y < H; y++) {
        if (colOut.forced[y] !== UNKNOWN && colOut.forced[y] !== colLine[y]) {
          grid[y * W + x] = colOut.forced[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) {
    if (grid[i] === UNKNOWN) return { status: 'stuck', exhausted: false };
  }
  return {
    status: verify(puzzle, grid) ? 'solved' : 'contradiction',
    exhausted: false,
  };
}

/* ------------------------------------------------------------------ */
/* Branch choice                                                       */
/* ------------------------------------------------------------------ */

/**
 * Pick the unknown cell to branch on: the first unknown cell of the line
 * with the fewest unknown cells; inside that line, the cell whose
 * placement counts are most skewed (so the majority value is most likely
 * right, and the wrong one contradicts fast). Returns
 * { cell, first, second } (values to try, majority first) or null when the
 * grid is full.
 */
function pickBranch(puzzle, grid, ctx) {
  const { width: W, height: H, rows, cols } = puzzle;
  let bestLine = null; // { kind: 'row'|'col', index, unknowns, cells: [...] }
  const consider = (kind, index, line, clue) => {
    let n = 0;
    let first = -1;
    for (let i = 0; i < line.length; i++) {
      if (line[i] === UNKNOWN) {
        n++;
        if (first < 0) first = i;
      }
    }
    if (n > 0 && (!bestLine || n < bestLine.unknowns)) {
      bestLine = { kind, index, unknowns: n, first };
    }
  };
  const rowLine = new Int8Array(W);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowLine[x] = grid[y * W + x];
    consider('row', y, rowLine, rows[y]);
  }
  const colLine = new Int8Array(H);
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colLine[y] = grid[y * W + x];
    consider('col', x, colLine, cols[x]);
  }
  if (!bestLine) return null;
  // Re-analyse the chosen line to get its placement counts.
  const out = {
    forced: new Int8Array(bestLine.kind === 'row' ? W : H),
    fill: new Float64Array(bestLine.kind === 'row' ? W : H),
    empty: new Float64Array(bestLine.kind === 'row' ? W : H),
  };
  let line;
  let clue;
  if (bestLine.kind === 'row') {
    line = rowLine;
    clue = rows[bestLine.index];
    for (let x = 0; x < W; x++) line[x] = grid[bestLine.index * W + x];
  } else {
    line = colLine;
    clue = cols[bestLine.index];
    for (let y = 0; y < H; y++) line[y] = grid[y * W + bestLine.index];
  }
  if (++ctx.work > ctx.budget) return { cell: -1, first: FILLED, second: EMPTY };
  if (!analyzeLine(line, clue, out)) return { cell: -2, first: FILLED, second: EMPTY };
  let cell = -1;
  let bestSkew = -1;
  let firstVal = FILLED;
  for (let i = 0; i < line.length; i++) {
    if (line[i] !== UNKNOWN) continue;
    const skew = Math.abs(out.fill[i] - out.empty[i]);
    if (skew > bestSkew) {
      bestSkew = skew;
      cell =
        bestLine.kind === 'row'
          ? bestLine.index * W + i
          : i * W + bestLine.index;
      firstVal = out.fill[i] >= out.empty[i] ? FILLED : EMPTY;
    }
  }
  if (cell < 0) return null;
  return { cell, first: firstVal, second: firstVal === FILLED ? EMPTY : FILLED };
}

/* ------------------------------------------------------------------ */
/* Probing                                                             */
/* ------------------------------------------------------------------ */

/**
 * Bounded probing on `grid` (changed in place): try the unknown cells of
 * the most constrained line both ways with propagation on copies. A value
 * that contradicts is ruled out; cells both trials agree on are fixed.
 * `maxTrials` caps the number of cells tried. Returns
 * { status, exhausted } like propagate.
 */
function probe(puzzle, grid, ctx, maxTrials) {
  const branch = pickBranch(puzzle, grid, ctx);
  if (!branch || branch.cell < 0) {
    return { status: branch && branch.cell === -2 ? 'contradiction' : 'stuck', exhausted: false };
  }
  const { width: W } = puzzle;
  const y0 = (branch.cell / W) | 0;
  const x0 = branch.cell % W;
  // Candidate cells: the unknowns of the branch cell's row and column.
  const candidates = [];
  const seen = new Set();
  const add = (cell) => {
    if (!seen.has(cell) && grid[cell] === UNKNOWN) {
      seen.add(cell);
      candidates.push(cell);
    }
  };
  add(branch.cell);
  for (let x = 0; x < W; x++) add(y0 * W + x);
  for (let y = 0; y < puzzle.height; y++) add(y * W + x0);

  let trials = 0;
  for (const cell of candidates) {
    if (trials >= maxTrials || ctx.work > ctx.budget) break;
    if (grid[cell] !== UNKNOWN) continue;
    trials++;
    const trialGrids = [];
    let contradictionCount = 0;
    let solvedGrid = null;
    for (const value of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = value;
      const r = propagate(puzzle, g, ctx);
      if (r.exhausted) return { status: 'stuck', exhausted: true };
      if (r.status === 'contradiction') contradictionCount++;
      else if (r.status === 'solved') solvedGrid = g;
      else trialGrids.push(g);
    }
    if (solvedGrid) {
      grid.set(solvedGrid);
      return { status: 'solved', exhausted: false };
    }
    if (contradictionCount === 2) return { status: 'contradiction', exhausted: false };
    if (contradictionCount === 1) {
      // The contradicting value is ruled out: set the other one, then
      // propagate the consequence on the real grid. The surviving trial
      // grid still holds at `cell` the value that was tried for it.
      const keeper = trialGrids[0][cell];
      grid[cell] = keeper;
      const r = propagate(puzzle, grid, ctx);
      if (r.exhausted) return { status: 'stuck', exhausted: true };
      if (r.status !== 'stuck') return { status: r.status, exhausted: false };
      continue;
    }
    // Both trials stuck: fix every cell both trials agree on.
    if (trialGrids.length === 2) {
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (
          grid[i] === UNKNOWN &&
          trialGrids[0][i] !== UNKNOWN &&
          trialGrids[0][i] === trialGrids[1][i]
        ) {
          grid[i] = trialGrids[0][i];
          changed = true;
        }
      }
      if (changed) {
        const r = propagate(puzzle, grid, ctx);
        if (r.exhausted) return { status: 'stuck', exhausted: true };
        if (r.status !== 'stuck') return { status: r.status, exhausted: false };
      }
    }
  }
  return { status: 'stuck', exhausted: false };
}

/* ------------------------------------------------------------------ */
/* Search                                                              */
/* ------------------------------------------------------------------ */

/**
 * Solve one puzzle. `budget` is the work cap in line analyses (see
 * propagate). Returns { grid, solved, work, exhausted, bestUnknown }.
 * `grid` is the solved grid when solved, otherwise the best partial grid
 * seen (fewest unknown cells) with unknowns left as UNKNOWN.
 */
function solvePuzzle(puzzle, budget) {
  const ctx = { work: 0, budget };
  const start = new Int8Array(puzzle.width * puzzle.height);
  let best = start.slice();
  let bestUnknown = start.length;
  const noteBest = (grid) => {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    if (n < bestUnknown) {
      bestUnknown = n;
      best = grid.slice();
    }
  };

  const dfs = (grid, depth) => {
    const r = propagate(puzzle, grid, ctx);
    if (r.exhausted) return 'budget';
    if (r.status === 'contradiction') return null;
    if (r.status === 'solved') return grid;
    noteBest(grid);
    // Probe at every node: the kit's own reference search shows probing is
    // the difference between solving and not solving the mid-size puzzles
    // (its probe solves i005 in ~76k work; plain search fails at 200k).
    // Trials per node are capped by depth so deep nodes stay cheap.
    const p = probe(puzzle, grid, ctx, depth === 0 ? 40 : depth <= 2 ? 24 : 12);
    if (p.exhausted) return 'budget';
    if (p.status === 'contradiction') return null;
    if (p.status === 'solved') return grid;
    noteBest(grid);
    const branch = pickBranch(puzzle, grid, ctx);
    if (!branch) return null; // full grid that failed verify() above
    if (branch.cell === -1) return 'budget'; // work ran out inside pickBranch
    if (branch.cell === -2) return null; // contradiction found by pickBranch
    for (const value of [branch.first, branch.second]) {
      const child = grid.slice();
      child[branch.cell] = value;
      const found = dfs(child, depth + 1);
      if (found === 'budget') return 'budget';
      if (found) return found;
      if (ctx.work > ctx.budget) return 'budget';
    }
    return null;
  };

  const found = dfs(start, 0);
  if (found && found !== 'budget') {
    return { grid: found, solved: true, work: ctx.work, exhausted: false, bestUnknown: 0 };
  }
  return {
    grid: best,
    solved: false,
    work: ctx.work,
    exhausted: found === 'budget',
    bestUnknown,
  };
}

/** Work budget for one puzzle, by size (cells). Calibrated on the practice set. */
function budgetFor(puzzle) {
  const cells = puzzle.width * puzzle.height;
  if (cells <= 900) return 120000; // up to 30x30
  if (cells <= 2600) return 300000; // up to ~50x50
  return 600000; // up to 70x70
}

/* ------------------------------------------------------------------ */
/* Whole-set driver                                                    */
/* ------------------------------------------------------------------ */

function main(argv) {
  const inputDir = argv[2] || process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = argv[3] || process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const ids = fs
    .readdirSync(inputDir, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();
  const puzzles = ids.map((id) => ({
    id,
    puzzle: parsePuzzle(
      fs.readFileSync(path.join(inputDir, id, 'puzzle.txt'), 'utf8'),
    ),
  }));
  // Smallest first: bank the easy points before the big puzzles spend work.
  puzzles.sort((a, b) => a.puzzle.width * a.puzzle.height - b.puzzle.width * b.puzzle.height
    || (a.id < b.id ? -1 : 1));
  // Deterministic global work budget: a puzzle may spend at most its tier
  // cap, and never more than what is left after reserving a line-solve-only
  // fallback (20k work) for each puzzle still to come.
  let globalBudget = 0;
  for (const { puzzle } of puzzles) globalBudget += budgetFor(puzzle);
  let spent = 0;
  const results = [];
  for (let i = 0; i < puzzles.length; i++) {
    const { id, puzzle } = puzzles[i];
    const reserve = 20000 * (puzzles.length - i - 1);
    const budget = Math.max(
      20000,
      Math.min(budgetFor(puzzle), globalBudget - spent - reserve),
    );
    const { grid, solved, work } = solvePuzzle(puzzle, budget);
    spent += work;
    fs.mkdirSync(path.join(outputDir, id), { recursive: true });
    fs.writeFileSync(path.join(outputDir, id, 'solution.txt'), gridText(puzzle, grid));
    results.push({ id, solved, work });
  }
  return results;
}

if (require.main === module) {
  const results = main(process.argv.slice(2));
  for (const r of results) {
    // One line per instance on stderr: progress, never part of the output.
    process.stderr.write(`${r.id}: ${r.solved ? 'solved' : 'unsolved'} (${r.work} work)\n`);
  }
}

module.exports = {
  UNKNOWN,
  FILLED,
  EMPTY,
  parsePuzzle,
  lineClue,
  cluesOf,
  verify,
  gridText,
  analyzeLine,
  propagate,
  pickBranch,
  probe,
  solvePuzzle,
  budgetFor,
  main,
};
