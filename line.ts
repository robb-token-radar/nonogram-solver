// Exact line deduction for one nonogram line, by dynamic programming over a small
// automaton. A line's states are (block index, length of the block's open run); the
// final state is "all blocks placed". Forward and backward reachability over the
// line's cells, respecting the cells already known, tells exactly which values each
// unknown cell takes in some completion of the line — the same deduction enumerating
// every placement would give, in time polynomial in the line's length.

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

/** One row or column: its clue, its cells' places in the grid, and its automaton. */
export interface Line {
  n: number;
  offset: number;
  stride: number;
  clue: number[];
  states: number;
  transF: Int32Array;
  transE: Int32Array;
  accept: Uint8Array;
}

const MAXN = 70;
const MAXS = 128;
/** Scratch for the boolean DP, shared by every line (lines are solved one at a time). */
const fwdB = new Uint8Array((MAXN + 1) * MAXS);
const bwdB = new Uint8Array((MAXN + 1) * MAXS);
/** Scratch for the counting DP (completion counts, capped). */
const fwdC = new Float64Array((MAXN + 1) * MAXS);
const bwdC = new Float64Array((MAXN + 1) * MAXS);
const COUNT_CAP = 1e9;

/** Build a line's automaton from its clue (block lengths, possibly none). */
export function makeLine(clue: number[], offset: number, stride: number, n: number): Line {
  const k = clue.length;
  const off = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) off[j + 1] = off[j]! + clue[j]! + 1;
  const states = off[k]! + 1;
  const transF = new Int32Array(states).fill(-1);
  const transE = new Int32Array(states).fill(-1);
  const accept = new Uint8Array(states);
  const fin = off[k]!;
  for (let j = 0; j < k; j++) {
    for (let r = 0; r <= clue[j]!; r++) {
      const s = off[j]! + r;
      if (r < clue[j]!) transF[s] = s + 1;
      if (r === 0) transE[s] = s;
      else if (r === clue[j]) transE[s] = j + 1 < k ? off[j + 1]! : fin;
    }
  }
  transE[fin] = fin;
  accept[fin] = 1;
  if (k > 0) accept[off[k - 1]! + clue[k - 1]!] = 1;
  return { n, offset, stride, clue, states, transF, transE, accept };
}

/** Check a fully decided line's cells against its clue, directly. */
export function lineConsistent(line: Line, grid: Int8Array): boolean {
  const { n, offset, stride, clue } = line;
  let j = 0;
  let run = 0;
  for (let pos = 0; pos < n; pos++) {
    if (grid[offset + pos * stride] === FILLED) {
      run++;
    } else if (run > 0) {
      if (j >= clue.length || clue[j] !== run) return false;
      j++;
      run = 0;
    }
  }
  if (run > 0) {
    if (j >= clue.length || clue[j] !== run) return false;
    j++;
  }
  return j === clue.length;
}

/**
 * Enumerate up to `cap` completions of `line` against `grid`, each a full
 * value assignment (FILLED/EMPTY per position, consistent with the cells
 * already known). Returns null when there are more than `cap` (the caller
 * falls back to guessing single cells), and an empty array when there are
 * none. The order is fixed: at each cell the filled branch is walked first.
 */
export function completions(line: Line, grid: Int8Array, cap: number): Int8Array[] | null {
  const { n, states: S, transF, transE, accept, offset, stride } = line;
  fwdB.fill(0, 0, (n + 1) * S);
  bwdB.fill(0, 0, (n + 1) * S);
  fwdB[0] = 1;
  for (let pos = 0; pos < n; pos++) {
    const kv = grid[offset + pos * stride]!;
    const base = pos * S;
    const next = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      if (fwdB[base + s] === 0) continue;
      if (kv !== EMPTY && transF[s] >= 0) fwdB[next + transF[s]!] = 1;
      if (kv !== FILLED && transE[s] >= 0) fwdB[next + transE[s]!] = 1;
    }
  }
  for (let s = 0; s < S; s++) bwdB[n * S + s] = accept[s]!;
  for (let pos = n - 1; pos >= 0; pos--) {
    const kv = grid[offset + pos * stride]!;
    const base = pos * S;
    const next = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (kv !== EMPTY && transF[s] >= 0 && bwdB[next + transF[s]!] === 1) ok = 1;
      else if (kv !== FILLED && transE[s] >= 0 && bwdB[next + transE[s]!] === 1) ok = 1;
      bwdB[base + s] = ok;
    }
  }
  if (bwdB[0] === 0) return [];
  const out: Int8Array[] = [];
  const cur = new Int8Array(n);
  let overflow = false;
  const walk = (pos: number, s: number): void => {
    if (overflow) return;
    if (pos === n) {
      if (accept[s] === 1) {
        out.push(cur.slice());
        if (out.length > cap) overflow = true;
      }
      return;
    }
    const kv = grid[offset + pos * stride]!;
    const next = (pos + 1) * S;
    if (kv !== EMPTY && transF[s] >= 0 && bwdB[next + transF[s]!] === 1) {
      cur[pos] = FILLED;
      walk(pos + 1, transF[s]!);
    }
    if (overflow) return;
    if (kv !== FILLED && transE[s] >= 0 && bwdB[next + transE[s]!] === 1) {
      cur[pos] = EMPTY;
      walk(pos + 1, transE[s]!);
    }
  };
  walk(0, 0);
  return overflow ? null : out;
}

/**
 * Run the boolean DP for `line` against `grid`. Writes into `forced` (length line.n)
 * the value each cell is forced to (UNKNOWN when both values occur in some
 * completion). Returns false when the line has no completion at all.
 */
export function deduceLine(line: Line, grid: Int8Array, forced: Int8Array): boolean {
  const { n, states: S, transF, transE, accept, offset, stride } = line;
  fwdB.fill(0, 0, (n + 1) * S);
  bwdB.fill(0, 0, (n + 1) * S);
  fwdB[0] = 1;
  for (let pos = 0; pos < n; pos++) {
    const kv = grid[offset + pos * stride]!;
    const base = pos * S;
    const next = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      if (fwdB[base + s] === 0) continue;
      if (kv !== EMPTY && transF[s] >= 0) fwdB[next + transF[s]!] = 1;
      if (kv !== FILLED && transE[s] >= 0) fwdB[next + transE[s]!] = 1;
    }
  }
  for (let s = 0; s < S; s++) bwdB[n * S + s] = accept[s]!;
  for (let pos = n - 1; pos >= 0; pos--) {
    const kv = grid[offset + pos * stride]!;
    const base = pos * S;
    const next = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      let ok = 0;
      if (kv !== EMPTY && transF[s] >= 0 && bwdB[next + transF[s]!] === 1) ok = 1;
      else if (kv !== FILLED && transE[s] >= 0 && bwdB[next + transE[s]!] === 1) ok = 1;
      bwdB[base + s] = ok;
    }
  }
  if (bwdB[0] === 0) return false;
  for (let pos = 0; pos < n; pos++) {
    const gi = offset + pos * stride;
    if (grid[gi] !== UNKNOWN) {
      forced[pos] = grid[gi]!;
      continue;
    }
    const base = pos * S;
    const next = (pos + 1) * S;
    let canF = false;
    let canE = false;
    for (let s = 0; s < S; s++) {
      if (fwdB[base + s] === 0) continue;
      if (!canF && transF[s] >= 0 && bwdB[next + transF[s]!] === 1) canF = true;
      if (!canE && transE[s] >= 0 && bwdB[next + transE[s]!] === 1) canE = true;
      if (canF && canE) break;
    }
    forced[pos] = canF ? (canE ? UNKNOWN : FILLED) : EMPTY;
  }
  return true;
}

/**
 * Count `line`'s completions against `grid` (capped at COUNT_CAP) and, for each
 * cell, how many of them fill it. Returns the total; `fillCounts` is filled in.
 * Used only to steer the search's next guess, never to deduce.
 */
export function countLine(line: Line, grid: Int8Array, fillCounts: Float64Array): number {
  const { n, states: S, transF, transE, accept, offset, stride } = line;
  fwdC.fill(0, 0, (n + 1) * S);
  bwdC.fill(0, 0, (n + 1) * S);
  fwdC[0] = 1;
  for (let pos = 0; pos < n; pos++) {
    const kv = grid[offset + pos * stride]!;
    const base = pos * S;
    const next = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      const v = fwdC[base + s]!;
      if (v === 0) continue;
      if (kv !== EMPTY && transF[s] >= 0) {
        const t = next + transF[s]!;
        fwdC[t] = Math.min(COUNT_CAP, fwdC[t]! + v);
      }
      if (kv !== FILLED && transE[s] >= 0) {
        const t = next + transE[s]!;
        fwdC[t] = Math.min(COUNT_CAP, fwdC[t]! + v);
      }
    }
  }
  for (let s = 0; s < S; s++) bwdC[n * S + s] = accept[s]!;
  for (let pos = n - 1; pos >= 0; pos--) {
    const kv = grid[offset + pos * stride]!;
    const base = pos * S;
    const next = (pos + 1) * S;
    for (let s = 0; s < S; s++) {
      let sum = 0;
      if (kv !== EMPTY && transF[s] >= 0) sum += bwdC[next + transF[s]!]!;
      if (kv !== FILLED && transE[s] >= 0) sum += bwdC[next + transE[s]!]!;
      bwdC[base + s] = Math.min(COUNT_CAP, sum);
    }
  }
  const total = bwdC[0]!;
  for (let pos = 0; pos < n; pos++) {
    const base = pos * S;
    const next = (pos + 1) * S;
    let fc = 0;
    for (let s = 0; s < S; s++) {
      const v = fwdC[base + s]!;
      if (v !== 0 && transF[s] >= 0) fc += v * bwdC[next + transF[s]!]!;
    }
    fillCounts[pos] = Math.min(COUNT_CAP, fc);
  }
  return total;
}
