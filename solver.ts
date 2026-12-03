// The solver: exact line deduction (line.ts) driven to a fixed point, then
// probing, then depth-first search over what is left. Probing tries every
// unknown cell both ways on top of deduction: a value that contradicts is
// ruled out, and a cell both trials settle the same way is settled — on the
// planted random grids this collapses most of a puzzle before search starts.
// The search then branches over the whole completions of the line with the
// fewest of them, or over that line's most decisive cell. Deduction and
// probing are exact, so a contradiction at any node is real, and the search
// is complete: given budget enough it always finds a solution when one
// exists (the generator plants one).
//
// Both budgets are counted in work — branch nodes and probe trials — never
// the clock, so two runs of the program agree byte for byte. A puzzle whose
// budget runs out is answered with the most-decided consistent grid the
// solver saw, unknowns empty, in the stated format.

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
  /** Probe trials the solver spent. */
  probes: number;
}

/** Above this many unknowns a full probing pass costs more than it can win. */
const PROBE_UNKNOWN_LIMIT = 1200;
/** Lines counted per node when choosing which line to branch on. */
const COUNT_LINES = 14;
/** Branch over a line's whole completions when it has at most this many. */
const COMPLETION_BRANCH = 32;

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
  /** Completion counts cached per line, keyed by the line's version. */
  private readonly countCache = new Map<number, { ver: number; total: number }>();
  private nodes = 0;
  private budget = 0;
  private probes = 0;
  private probeBudget = 0;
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

  /**
   * One probe trial: set the cell, propagate, and record what got decided.
   * The caller undoes to its mark. Returns null on a contradiction.
   */
  private trial(idx: number, value: number): Map<number, number> | null {
    const mark = this.trail.length;
    const queue: number[] = [];
    this.setCell(idx, value, queue);
    this.probes++;
    if (!this.propagate(queue)) return null;
    const decided = new Map<number, number>();
    for (let t = mark; t < this.trail.length; t++) {
      const i = this.trail[t]!;
      decided.set(i, this.grid[i]!);
    }
    return decided;
  }

  /**
   * Probing to a fixed point: every unknown cell tried both ways. A value
   * that contradicts is ruled out for real; the cells both trials settle the
   * same way are settled (the merge). Stops early when the probe budget runs
   * out — the fixes it already made stand. Returns false on a contradiction
   * of the grid itself.
   */
  private probeFull(): boolean {
    for (;;) {
      let changed = false;
      for (let idx = 0; idx < this.grid.length; idx++) {
        if (this.grid[idx] !== UNKNOWN) continue;
        if (this.probes >= this.probeBudget) return true;
        let mark = this.trail.length;
        const decidedA = this.trial(idx, FILLED);
        this.undo(mark);
        if (decidedA === null) {
          const queue: number[] = [];
          this.setCell(idx, EMPTY, queue);
          if (!this.propagate(queue)) return false;
          changed = true;
          if (this.unknown === 0) return true;
          continue;
        }
        if (this.probes >= this.probeBudget) return true;
        mark = this.trail.length;
        const decidedB = this.trial(idx, EMPTY);
        this.undo(mark);
        if (decidedB === null) {
          const queue: number[] = [];
          this.setCell(idx, FILLED, queue);
          if (!this.propagate(queue)) return false;
          changed = true;
          if (this.unknown === 0) return true;
          continue;
        }
        // The merge: cells both trials settled the same way are forced.
        const queue: number[] = [];
        let merged = 0;
        for (const [i, v] of decidedA) {
          if (decidedB.get(i) === v && this.grid[i] === UNKNOWN) {
            this.setCell(i, v, queue);
            merged++;
          }
        }
        if (merged > 0) {
          if (!this.propagate(queue)) return false;
          changed = true;
          if (this.unknown === 0) return true;
        }
      }
      if (!changed) return true;
    }
  }

  /** The completion count of a line, cached by the line's version. */
  private countOf(li: number): number {
    const cached = this.countCache.get(li);
    if (cached && cached.ver === this.lineVer[li]) return cached.total;
    const total = countLine(this.lines[li]!, this.grid, this.fillCounts);
    this.countCache.set(li, { ver: this.lineVer[li]!, total });
    return total;
  }

  /**
   * The line to branch on: among the fewest-unknown lines, the one with the
   * fewest completions left, and that count.
   */
  private pickLine(): { li: number; total: number } {
    const open: number[] = [];
    for (let li = 0; li < this.lines.length; li++) if (this.lineUnknown[li]! > 0) open.push(li);
    open.sort((a, b) => this.lineUnknown[a]! - this.lineUnknown[b]!);
    let bestLi = open[0]!;
    let bestTotal = Infinity;
    const n = Math.min(open.length, COUNT_LINES);
    for (let i = 0; i < n; i++) {
      const total = this.countOf(open[i]!);
      if (total < bestTotal) {
        bestTotal = total;
        bestLi = open[i]!;
        if (total <= 2) break;
      }
    }
    return { li: bestLi, total: bestTotal };
  }

  private snapshot(): void {
    if (this.unknown < this.bestUnknown) {
      this.bestUnknown = this.unknown;
      this.best = this.grid.slice();
    }
  }

  private dfs(): boolean {
    if (this.unknown === 0) return true;
    if (this.nodes >= this.budget) {
      this.exhausted = true;
      return false;
    }
    this.nodes++;
    if (this.unknown <= PROBE_UNKNOWN_LIMIT && this.probes < this.probeBudget) {
      if (!this.probeFull()) return false;
      if (this.unknown === 0) return true;
      if (this.nodes >= this.budget) {
        this.exhausted = true;
        return false;
      }
    }
    this.snapshot();
    const { li, total } = this.pickLine();
    const line = this.lines[li]!;
    // When the most decided line has few completions left, branch over them
    // whole: each one settles the line at once, and most die on the spot.
    if (total <= COMPLETION_BRANCH) {
      const comps = completions(line, this.grid, COMPLETION_BRANCH);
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
    }
    // Branch on the line's most decisive unknown cell: the one whose rarer
    // value (by completion counts) is rarest. Try its commoner value first.
    countLine(line, this.grid, this.fillCounts);
    let cellIdx = -1;
    let cellRare = -1;
    let cellFirst = FILLED;
    for (let pos = 0; pos < line.n; pos++) {
      const idx = line.offset + pos * line.stride;
      if (this.grid[idx] !== UNKNOWN) continue;
      const fc = this.fillCounts[pos]!;
      const rare = Math.min(fc, total - fc);
      if (rare > cellRare) {
        cellRare = rare;
        cellIdx = idx;
        cellFirst = fc * 2 >= total ? FILLED : EMPTY;
      }
    }
    for (const value of [cellFirst, cellFirst === FILLED ? EMPTY : FILLED]) {
      const mark = this.trail.length;
      const queue: number[] = [];
      this.setCell(cellIdx, value, queue);
      if (this.propagate(queue) && this.dfs()) return true;
      this.undo(mark);
      if (this.exhausted) return false;
    }
    return false;
  }

  /** Cells deduction alone leaves unknown (the search's real workload). */
  rootUnknowns(): number {
    const all: number[] = [];
    for (let li = 0; li < this.lines.length; li++) all.push(li);
    this.propagate(all);
    return this.unknown;
  }

  /** Solve within `nodeBudget` branch nodes and `probeBudget` probe trials. */
  solve(nodeBudget: number, probeBudget: number): SolveResult {
    this.budget = nodeBudget;
    this.probeBudget = probeBudget;
    const all: number[] = [];
    for (let li = 0; li < this.lines.length; li++) all.push(li);
    const ok = this.propagate(all);
    if (ok && this.unknown === 0) {
      return { grid: this.grid.slice(), solved: true, nodes: 0, probes: 0 };
    }
    if (ok) {
      this.snapshot();
      if (this.probeFull()) {
        this.snapshot();
        if (this.unknown === 0) {
          return { grid: this.grid.slice(), solved: true, nodes: 0, probes: this.probes };
        }
        if (this.dfs() && this.lines.every((line) => lineConsistent(line, this.grid))) {
          return { grid: this.grid.slice(), solved: true, nodes: this.nodes, probes: this.probes };
        }
      }
    }
    const grid = this.best.slice();
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) grid[i] = EMPTY;
    return { grid, solved: false, nodes: this.nodes, probes: this.probes };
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
