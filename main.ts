// Nonogram solver entry: answers every instance of a set in one run.
//
// Each instance under the input directory holds puzzle.txt (the generator's
// form: "<width> <height>", then a line of block lengths a row, top to bottom,
// then one a column, left to right, "0" for an empty line's clue). The answer
// is written as solution.txt under the output directory, one line a row of
// '#' (filled) and '.' (empty).
//
// Each puzzle's work is budgeted in solver work — branch nodes and probe
// trials — never by the clock, so two executions of the program write the
// same bytes. The budgets go by size class: probing is what cracks the
// mid-size puzzles, so they get trials in proportion to their cells, while
// the largest puzzles, where a single search node already costs the most,
// get a bounded taste of both and a best-effort answer.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { Solver, gridText, readPuzzle, type Puzzle } from './solver.ts';

/** Above this many cells a puzzle is in the largest class. */
const BIG_CELLS = 2500;

function budgets(cells: number): { nodes: number; probes: number } {
  if (cells > BIG_CELLS) return { nodes: 250, probes: 8_000 };
  return { nodes: 3_000, probes: 8_000 + 4 * cells };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

const ids = readdirSync(I).sort();
for (const id of ids) {
  const puzzle: Puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { nodes, probes } = budgets(puzzle.width * puzzle.height);
  const result = new Solver(puzzle).solve(nodes, probes);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, result.grid));
}
