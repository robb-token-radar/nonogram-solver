// The solver: exact line deduction (line.ts) driven to a fixed point over the
// whole grid, then depth-first search over the cells deduction leaves open.
// Propagation is exact, so a contradiction found at any node is real, and the
// search is complete: given budget enough it always finds a solution when one
// exists (the generator plants one). The search spends a budget counted in
// branch nodes — never the clock — so two runs of the program agree byte for
// byte, and a puzzle whose budget runs out is answered with the most-decided
// grid the search saw, unknowns empty, in the stated format.

import { EMPTY, FILLED, UNKNOWN, completions, countLine, deduceLine, lineConsistent, makeLine, type Line } from './line.ts';

export interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export interface SolveResult {
  /** The grid to answer with, every cell FILLED or EMPTY. */
  grid: Int8Array;
  solved: boolean;
  /** Branch nodes the search spent. */
  nodes: number;
}

export class Solver {
  private readonly w: number;
  private readonly h: number;
  private readonly lines: Line[] = [];
  /** linesOf[cell] = the two line indexes (row, column) through that cell. */
  private readonly linesOf: Int32Array;
  private readonly grid: Int8Array;
  private readonly lineUnknown: Int32Array;
  /** Bumped whenever a cell of the line is set; drives propagate's dedup. */
  private readonly lineVer: Int32Array;
  /** The lineVer a line had when a propagate last finished deducing it, and in which propagate. */
  private readonly doneVer: Int32Array;
  private readonly doneRun: Int32Array;
  private runStamp = 0;
  private unknown = 0;
  private readonly trail: number[] = [];
  private readonly forced: Int8Array;
  private readonly fillCounts: Float64Array;
  private nodes = 0;
  private budget = 0;
  private exhausted = false;
  private best: Int8Array;
  private bestUnknown: number;

  constructor(p: Puzzle) {
    this.w = p.width;
    this.h = p.height;
    for (let y = 0; y < p.height; y++) this.lines.push(makeLine(p.rows[y]!, y * p.width, 1, p.width));
    for (let x = 0; x < p.width; x++) this.lines.push(makeLine(p.cols[x]!, x, p.width, p.height));
    this.linesOf = new Int32Array(p.width * p.height * 2);
    for (let y = 0; y < p.height; y++) {
      for (let x = 0; x < p.width; x++) {
        const i = y * p.width + x;
        this.linesOf[2 * i] = y;
        this.linesOf[2 * i + 1] = p.height + x;
      }
    }
    this.grid = new Int8Array(p.width * p.height);
    this.lineUnknown = new Int32Array(this.lines.length);
    this.lineVer = new Int32Array(this.lines.length);
    this.doneVer = new Int32Array(this.lines.length).fill(-1);
    this.doneRun = new Int32Array(this.lines.length).fill(-1);
    for (let li = 0; li < this.lines.length; li++) this.lineUnknown[li] = this.lines[li]!.n;
    this.unknown = p.width * p.height;
    this.forced = new Int8Array(Math.max(p.width, p.height));
    this.fillCounts = new Float64Array(Math.max(p.width, p.height));
    this.best = this.grid.slice();
    this.bestUnknown = this.unknown;
  }

  /** Set one unknown cell, record it on the trail, and queue its two lines. */
  private setCell(idx: number, value: number, queue: number[]): void {
    this.grid[idx] = value;
    this.trail.push(idx);
    this.unknown--;
    const a = this.linesOf[2 * idx]!;
    const b = this.linesOf[2 * idx + 1]!;
    this.lineUnknown[a]!--;
    this.lineUnknown[b]!--;
    this.lineVer[a]!++;
    this.lineVer[b]!++;
    queue.push(a, b);
  }

  /** Undo every trail entry past `mark`, restoring those cells to UNKNOWN. */
  private undo(mark: number): void {
    while (this.trail.length > mark) {
      const idx = this.trail.pop()!;
      this.grid[idx] = UNKNOWN;
      this.unknown++;
      this.lineUnknown[this.linesOf[2 * idx]!]!++;
      this.lineUnknown[this.linesOf[2 * idx + 1]!]!++;
    }
  }

  /**
   * Drive deduction to a fixed point, starting from the given dirty lines.
   * Returns false on a contradiction (the trail keeps the changes; the caller
   * undoes them).
   */
  private propagate(seed: number[]): boolean {
    const run = ++this.runStamp;
    const queue = seed.slice();
    for (let head = 0; head < queue.length; head++) {
      const li = queue[head]!;
      if (this.doneRun[li] === run && this.doneVer[li] === this.lineVer[li]) continue;
      const line = this.lines[li]!;
      if (this.lineUnknown[li] === 0) {
        // Fully decided: deduction has nothing to add, but the line must
        // still satisfy its clue — a wrong branch completes lines wrongly.
        if (!lineConsistent(line, this.grid)) return false;
        this.doneRun[li] = run;
        this.doneVer[li] = this.lineVer[li]!;
        continue;
      }
      if (!deduceLine(line, this.grid, this.forced)) return false;
      for (let pos = 0; pos < line.n; pos++) {
        const f = this.forced[pos]!;
        if (f === UNKNOWN) continue;
        const idx = line.offset + pos * line.stride;
        if (this.grid[idx] !== UNKNOWN) continue;
        // setCell queues the cell's two lines, this line among them.
        this.setCell(idx, f, queue);
      }
      this.doneRun[li] = run;
      this.doneVer[li] = this.lineVer[li]!;
    }
    return true;
  }

  /** The line with the fewest unknown cells (at least one), or -1 when solved. */
  private pickLine(): number {
    let best = -1;
    let bestCount = Infinity;
    for (let li = 0; li < this.lines.length; li++) {
      const c = this.lineUnknown[li]!;
      if (c > 0 && c < bestCount) {
        bestCount = c;
        best = li;
      }
    }
    return best;
  }

  private dfs(): boolean {
    if (this.unknown === 0) return true;
    if (this.nodes >= this.budget) {
      this.exhausted = true;
      return false;
    }
    this.nodes++;
    if (this.unknown < this.bestUnknown) {
      this.bestUnknown = this.unknown;
      this.best = this.grid.slice();
    }
    const li = this.pickLine();
    const line = this.lines[li]!;
    // When the most decided line has few completions left, branch over them
    // whole: each one settles the line at once, and most die on the spot.
    const comps = completions(line, this.grid, 24);
    if (comps !== null) {
      for (const comp of comps) {
        const mark = this.trail.length;
        const queue: number[] = [];
        for (let pos = 0; pos < line.n; pos++) {
          const idx = line.offset + pos * line.stride;
          if (this.grid[idx] === UNKNOWN) this.setCell(idx, comp[pos]!, queue);
        }
        if (this.propagate(queue) && this.dfs()) return true;
        this.undo(mark);
        if (this.exhausted) return false;
      }
      return false;
    }
    const total = countLine(line, this.grid, this.fillCounts);
    // The most decisive unknown cell of the line: the one whose rarer value is
    // rarest. Try its commoner value first.
    let cellPos = -1;
    let cellRare = Infinity;
    let cellFirst = FILLED;
    for (let pos = 0; pos < line.n; pos++) {
      const idx = line.offset + pos * line.stride;
      if (this.grid[idx] !== UNKNOWN) continue;
      const fc = this.fillCounts[pos]!;
      const rare = Math.min(fc, total - fc);
      if (rare < cellRare) {
        cellRare = rare;
        cellPos = pos;
        cellFirst = fc >= total - fc ? FILLED : EMPTY;
      }
    }
    const idx = line.offset + cellPos * line.stride;
    for (const value of [cellFirst, cellFirst === FILLED ? EMPTY : FILLED]) {
      const mark = this.trail.length;
      const queue: number[] = [];
      this.setCell(idx, value, queue);
      if (this.propagate(queue) && this.dfs()) return true;
      this.undo(mark);
      if (this.exhausted) return false;
    }
    return false;
  }

  /** Solve with a budget of `nodeBudget` branch nodes. */
  solve(nodeBudget: number): SolveResult {
    this.budget = nodeBudget;
    const all: number[] = [];
    for (let li = 0; li < this.lines.length; li++) all.push(li);
    const ok = this.propagate(all);
    if (ok && this.unknown === 0) {
      return { grid: this.grid.slice(), solved: true, nodes: 0 };
    }
    if (ok) {
      this.best = this.grid.slice();
      this.bestUnknown = this.unknown;
      if (this.dfs() && this.lines.every((line) => lineConsistent(line, this.grid))) {
        return { grid: this.grid.slice(), solved: true, nodes: this.nodes };
      }
    }
    const grid = this.best.slice();
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    return { grid, solved: false, nodes: this.nodes };
  }
}

/** Parse puzzle.txt's text (the generator's header gives the form). */
export function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number) as [number, number];
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** A grid as the checker reads it: one line a row, '#' filled, '.' empty. */
export function gridText(p: Puzzle, grid: Int8Array): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}
