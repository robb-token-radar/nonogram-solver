// Nonogram solver entry: answers every instance of a set in one run.
//
// Each instance under the input directory holds puzzle.txt (the generator's
// form: "<width> <height>", then a line of block lengths a row, top to bottom,
// then one a column, left to right, "0" for an empty line's clue). The answer
// is written as solution.txt under the output directory, one line a row of
// '#' (filled) and '.' (empty).
//
// The set's work is budgeted in search nodes, never by the clock, and shared
// out by puzzle size with whatever a puzzle leaves unspent rolling on to the
// rest, so two executions of the program write the same bytes.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Solver, gridText, readPuzzle, type Puzzle } from './solver.ts';

/** Branch nodes the whole set may spend; tuned so the set answers in seconds. */
const TOTAL_NODES = 120_000;
/** A puzzle's floor, so a small one is never starved by the shares' rounding. */
const MIN_NODES = 1_500;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
const puzzles: Puzzle[] = ids.map((id) => readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')));

let nodesLeft = TOTAL_NODES;
let cellsLeft = puzzles.reduce((sum, p) => sum + p.width * p.height, 0);
for (let k = 0; k < ids.length; k++) {
  const puzzle = puzzles[k]!;
  const cells = puzzle.width * puzzle.height;
  const share = Math.max(MIN_NODES, Math.floor((nodesLeft * cells) / Math.max(1, cellsLeft)));
  const budget = Math.min(nodesLeft, share);
  const result = new Solver(puzzle).solve(budget);
  nodesLeft -= result.nodes;
  cellsLeft -= cells;
  mkdirSync(join(O, ids[k]!), { recursive: true });
  writeFileSync(join(O, ids[k]!, 'solution.txt'), gridText(puzzle, result.grid));
}
