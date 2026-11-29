// Deterministic 6-Way Symmetry-Reduced Two-Phase Rubik's Cube Solver
// Runs on Node 22+ (`node /bot/main.ts`) with erasable TypeScript syntax and stdlib only.

import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ============================================================================
// 1. CONFIGURATION & CONSTANTS
// ============================================================================

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Deterministic work budget across the entire batch (no wall-clock reads).
// Each work unit corresponds to one DFS node visit in Phase 1 or Phase 2.
const TOTAL_WORK_BUDGET = 60_000_000;
const ORIENT_TIERS = [25_000, 500_000, 2_200_000];
const MAX_P1_DEPTH = 18;
const EARLY_STOP_LEN = 14;        // Par is 14..16, so <= 14 moves always earns 1000/1000

const N_TWIST = 2187;
const N_FLIP = 2048;
const N_SLICE = 495;
const N_FS_CLS = 64430;
const N_PERM8 = 40320;
const N_CP_CLS = 2768;
const N_PERM4 = 24;
const N_P2_MOVES = 10;

// ============================================================================
// 2. CUBIE MODEL & FACELET PARSER
// ============================================================================

interface Cubie {
  cp: Uint8Array;
  co: Uint8Array;
  ep: Uint8Array;
  eo: Uint8Array;
}

const FACE_LETTERS = 'URFDLB';
const MOVE_LABELS = [
  'U', 'U2', "U'",
  'R', 'R2', "R'",
  'F', 'F2', "F'",
  'D', 'D2', "D'",
  'L', 'L2', "L'",
  'B', 'B2', "B'",
];

// Kociemba facelet order: U(0..8), R(9..17), F(18..26), D(27..35), L(36..44), B(45..53)
const CORNER_SLOTS: readonly [number, number, number][] = [
  [8, 9, 20],   // URF
  [6, 18, 38],  // UFL
  [0, 36, 47],  // ULB
  [2, 45, 11],  // UBR
  [29, 26, 15], // DFR
  [27, 44, 24], // DLF
  [33, 53, 42], // DBL
  [35, 17, 51], // DRB
];

const EDGE_SLOTS: readonly [number, number][] = [
  [5, 10],  // UR
  [7, 19],  // UF
  [3, 37],  // UL
  [1, 46],  // UB
  [32, 16], // DR
  [28, 25], // DF
  [30, 43], // DL
  [34, 52], // DB
  [23, 12], // FR
  [21, 41], // FL
  [50, 39], // BL
  [48, 14], // BR
];

const CORNER_FACES: readonly [number, number, number][] = [
  [0, 1, 2], [0, 2, 4], [0, 4, 5], [0, 5, 1],
  [3, 2, 1], [3, 4, 2], [3, 5, 4], [3, 1, 5],
];

const EDGE_FACES: readonly [number, number][] = [
  [0, 1], [0, 2], [0, 4], [0, 5],
  [3, 1], [3, 2], [3, 4], [3, 5],
  [2, 1], [2, 4], [5, 4], [5, 1],
];

function makeCubie(
  cp: readonly number[],
  co: readonly number[],
  ep: readonly number[],
  eo: readonly number[],
): Cubie {
  return {
    cp: new Uint8Array(cp),
    co: new Uint8Array(co),
    ep: new Uint8Array(ep),
    eo: new Uint8Array(eo),
  };
}

function makeIdentity(): Cubie {
  return makeCubie(
    [0, 1, 2, 3, 4, 5, 6, 7],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
  );
}

// Compose cubies: result = a * b (apply b after a). Handles mirror orientation (3..5).
function composeCubies(a: Cubie, b: Cubie): Cubie {
  const cp = new Uint8Array(8);
  const co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const src = b.cp[i];
    cp[i] = a.cp[src];
    const oa = a.co[src];
    const ob = b.co[i];
    let o: number;
    if (oa < 3) {
      o = oa + ob;
      if (ob < 3) {
        if (o >= 3) o -= 3;
      } else {
        if (o >= 6) o -= 3;
      }
    } else {
      o = oa - ob;
      if (ob < 3) {
        if (o < 3) o += 3;
      } else {
        if (o < 0) o += 3;
      }
    }
    co[i] = o;
  }

  const ep = new Uint8Array(12);
  const eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const src = b.ep[i];
    ep[i] = a.ep[src];
    eo[i] = a.eo[src] ^ b.eo[i];
  }
  return { cp, co, ep, eo };
}

function invertCubie(a: Cubie): Cubie {
  const cp = new Uint8Array(8);
  const co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const dst = a.cp[i];
    cp[dst] = i;
    const o = a.co[i];
    co[dst] = o >= 3 ? o : (o === 0 ? 0 : 3 - o);
  }
  const ep = new Uint8Array(12);
  const eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const dst = a.ep[i];
    ep[dst] = i;
    eo[dst] = a.eo[i];
  }
  return { cp, co, ep, eo };
}

function cubieSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) {
    if (c.cp[i] !== i || c.co[i] !== 0) return false;
  }
  for (let i = 0; i < 12; i++) {
    if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  }
  return true;
}

function cubiesEqual(a: Cubie, b: Cubie): boolean {
  for (let i = 0; i < 8; i++) {
    if (a.cp[i] !== b.cp[i] || a.co[i] !== b.co[i]) return false;
  }
  for (let i = 0; i < 12; i++) {
    if (a.ep[i] !== b.ep[i] || a.eo[i] !== b.eo[i]) return false;
  }
  return true;
}

function parseFacelets(raw: string): Cubie {
  const s = raw.trim();
  if (s.length !== 54) {
    throw new Error(`Expected 54 facelets, got ${s.length}`);
  }
  const f = new Uint8Array(54);
  for (let i = 0; i < 54; i++) {
    const code = FACE_LETTERS.indexOf(s[i]);
    if (code < 0) {
      throw new Error(`Invalid facelet '${s[i]}' at index ${i}`);
    }
    f[i] = code;
  }

  const cp = new Uint8Array(8);
  const co = new Uint8Array(8);
  for (let i = 0; i < 8; i++) {
    const slot = CORNER_SLOTS[i];
    let ori = 0;
    while (ori < 3) {
      const col = f[slot[ori]];
      if (col === 0 || col === 3) break;
      ori++;
    }
    if (ori === 3) throw new Error(`Missing U/D sticker on corner ${i}`);
    const c1 = f[slot[(ori + 1) % 3]];
    const c2 = f[slot[(ori + 2) % 3]];
    let found = -1;
    for (let j = 0; j < 8; j++) {
      if (CORNER_FACES[j][1] === c1 && CORNER_FACES[j][2] === c2) {
        found = j;
        break;
      }
    }
    if (found < 0) throw new Error(`Unrecognized corner at ${i}`);
    cp[i] = found;
    co[i] = ori;
  }

  const ep = new Uint8Array(12);
  const eo = new Uint8Array(12);
  for (let i = 0; i < 12; i++) {
    const slot = EDGE_SLOTS[i];
    const c0 = f[slot[0]];
    const c1 = f[slot[1]];
    let found = -1;
    let flip = 0;
    for (let j = 0; j < 12; j++) {
      if (EDGE_FACES[j][0] === c0 && EDGE_FACES[j][1] === c1) {
        found = j;
        flip = 0;
        break;
      }
      if (EDGE_FACES[j][1] === c0 && EDGE_FACES[j][0] === c1) {
        found = j;
        flip = 1;
        break;
      }
    }
    if (found < 0) throw new Error(`Unrecognized edge at ${i}`);
    ep[i] = found;
    eo[i] = flip;
  }

  return { cp, co, ep, eo };
}

const QUARTER_TURNS: readonly Cubie[] = [
  // U
  makeCubie([3, 0, 1, 2, 4, 5, 6, 7], [0, 0, 0, 0, 0, 0, 0, 0], [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  // R
  makeCubie([4, 1, 2, 0, 7, 5, 6, 3], [2, 0, 0, 1, 1, 0, 0, 2], [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  // F
  makeCubie([1, 5, 2, 3, 0, 4, 6, 7], [1, 2, 0, 0, 2, 1, 0, 0], [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0]),
  // D
  makeCubie([0, 1, 2, 3, 5, 6, 7, 4], [0, 0, 0, 0, 0, 0, 0, 0], [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  // L
  makeCubie([0, 2, 6, 3, 4, 1, 5, 7], [0, 1, 2, 0, 0, 2, 1, 0], [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
  // B
  makeCubie([0, 1, 3, 7, 4, 5, 2, 6], [0, 0, 1, 2, 0, 0, 2, 1], [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1]),
];

const TURN_CUBIES: Cubie[] = [];
const TURN_INV = new Uint8Array(18);
for (let f = 0; f < 6; f++) {
  const t1 = QUARTER_TURNS[f];
  const t2 = composeCubies(t1, t1);
  const t3 = composeCubies(t2, t1);
  TURN_CUBIES.push(t1, t2, t3);
  TURN_INV[f * 3] = f * 3 + 2;
  TURN_INV[f * 3 + 1] = f * 3 + 1;
  TURN_INV[f * 3 + 2] = f * 3;
}

function locateTurn(c: Cubie): number {
  for (let m = 0; m < 18; m++) {
    if (cubiesEqual(c, TURN_CUBIES[m])) return m;
  }
  return -1;
}

// ============================================================================
// 3. D4h SYMMETRY GROUP & 3-AXIS CONJUGATION
// ============================================================================

const SYM_URF3 = makeCubie(
  [0, 4, 5, 1, 3, 7, 6, 2],
  [1, 2, 1, 2, 2, 1, 2, 1],
  [1, 8, 5, 9, 3, 11, 7, 10, 0, 4, 6, 2],
  [1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1],
);
const SYM_F2 = makeCubie(
  [5, 4, 7, 6, 1, 0, 3, 2],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [6, 5, 4, 7, 2, 1, 0, 3, 9, 8, 11, 10],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
);
const SYM_U4 = makeCubie(
  [3, 0, 1, 2, 7, 4, 5, 6],
  [0, 0, 0, 0, 0, 0, 0, 0],
  [3, 0, 1, 2, 7, 4, 5, 6, 11, 8, 9, 10],
  [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1],
);
const SYM_LR2 = makeCubie(
  [1, 0, 3, 2, 5, 4, 7, 6],
  [3, 3, 3, 3, 3, 3, 3, 3],
  [2, 1, 0, 3, 6, 5, 4, 7, 9, 8, 11, 10],
  [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
);

const D4H: Cubie[] = new Array(16);
const D4H_INV = new Uint8Array(16);
const D4H_MUL = new Uint8Array(16 * 16);
{
  let cur = makeIdentity();
  let idx = 0;
  for (let f2 = 0; f2 < 2; f2++) {
    for (let u4 = 0; u4 < 4; u4++) {
      for (let lr2 = 0; lr2 < 2; lr2++) {
        D4H[idx++] = cur;
        cur = composeCubies(cur, SYM_LR2);
      }
      cur = composeCubies(cur, SYM_U4);
    }
    cur = composeCubies(cur, SYM_F2);
  }
  for (let i = 0; i < 16; i++) {
    for (let j = 0; j < 16; j++) {
      const prod = composeCubies(D4H[i], D4H[j]);
      for (let k = 0; k < 16; k++) {
        if (cubiesEqual(prod, D4H[k])) {
          D4H_MUL[i * 16 + j] = k;
          if (k === 0) D4H_INV[i] = j;
          break;
        }
      }
    }
  }
}

// Precompute inverse-symmetry update: symInvUpdate[sDelta * 16 + symInv] = (sym * sDelta)^-1
const SYM_INV_UPDATE = new Uint8Array(16 * 16);
for (let sDelta = 0; sDelta < 16; sDelta++) {
  const sDeltaInv = D4H_INV[sDelta];
  for (let symInv = 0; symInv < 16; symInv++) {
    SYM_INV_UPDATE[sDelta * 16 + symInv] = D4H_MUL[sDeltaInv * 16 + symInv];
  }
}

// SYM_TURN[s * 18 + m] = move index of (D4H[s] * TURN_CUBIES[m] * D4H[s]^-1)
const SYM_TURN = new Uint8Array(16 * 18);
for (let s = 0; s < 16; s++) {
  const sInv = D4H[D4H_INV[s]];
  for (let m = 0; m < 18; m++) {
    SYM_TURN[s * 18 + m] = locateTurn(composeCubies(composeCubies(D4H[s], TURN_CUBIES[m]), sInv));
  }
}

// 3-axis rotations: URF3^0, URF3^1, URF3^2
const AXIS_ROT: readonly Cubie[] = [
  makeIdentity(),
  SYM_URF3,
  composeCubies(SYM_URF3, SYM_URF3),
];
const AXIS_ROT_INV: readonly Cubie[] = [AXIS_ROT[0], AXIS_ROT[2], AXIS_ROT[1]];
const AXIS_UNROTATE_MOVE = new Uint8Array(3 * 18);
for (let a = 0; a < 3; a++) {
  for (let m = 0; m < 18; m++) {
    AXIS_UNROTATE_MOVE[a * 18 + m] = locateTurn(
      composeCubies(composeCubies(AXIS_ROT_INV[a], TURN_CUBIES[m]), AXIS_ROT[a]),
    );
  }
}

// ============================================================================
// 4. COORDINATES, MOVE TABLES & PRUNING TABLES
// ============================================================================

const BINOM: Int32Array[] = Array.from({ length: 13 }, () => new Int32Array(13));
for (let n = 0; n <= 12; n++) {
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) {
    BINOM[n][k] = BINOM[n - 1][k - 1] + BINOM[n - 1][k];
  }
}

function encodeTwist(c: Cubie): number {
  let v = 0;
  for (let i = 0; i < 7; i++) v = v * 3 + c.co[i];
  return v;
}

function decodeTwist(c: Cubie, v: number): void {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    const o = v % 3;
    c.co[i] = o;
    sum += o;
    v = (v / 3) | 0;
  }
  c.co[7] = (3 - (sum % 3)) % 3;
}

function encodeFlip(c: Cubie): number {
  let v = 0;
  for (let i = 0; i < 11; i++) v = (v << 1) | c.eo[i];
  return v;
}

function decodeFlip(c: Cubie, v: number): void {
  let parity = 0;
  for (let i = 10; i >= 0; i--) {
    const bit = v & 1;
    c.eo[i] = bit;
    parity ^= bit;
    v >>>= 1;
  }
  c.eo[11] = parity;
}

function encodeSlice(c: Cubie): number {
  let a = 0;
  let k = 1;
  for (let j = 11; j >= 0; j--) {
    if (c.ep[j] >= 8) {
      a += BINOM[11 - j][k++];
    }
  }
  return a;
}

function decodeSlice(c: Cubie, idx: number): void {
  let k = 4;
  let sliceEdge = 8;
  let otherEdge = 0;
  for (let j = 0; j < 12; j++) {
    const cnk = BINOM[11 - j][k];
    if (idx >= cnk) {
      idx -= cnk;
      c.ep[j] = sliceEdge++;
      k--;
    } else {
      c.ep[j] = otherEdge++;
    }
  }
}

function encodePerm8(arr: Uint8Array): number {
  let code = 0;
  for (let i = 0; i < 7; i++) {
    let inv = 0;
    const ai = arr[i];
    for (let j = i + 1; j < 8; j++) {
      if (arr[j] < ai) inv++;
    }
    code = (code + inv) * (7 - i);
  }
  return code;
}

const FACT8 = [5040, 720, 120, 24, 6, 2, 1, 1];
function decodePerm8(arr: Uint8Array, code: number): void {
  let mask = 0;
  for (let i = 0; i < 8; i++) {
    const f = FACT8[i];
    let q = (code / f) | 0;
    code -= q * f;
    for (let v = 0; v < 8; v++) {
      if ((mask & (1 << v)) === 0) {
        if (q === 0) {
          arr[i] = v;
          mask |= 1 << v;
          break;
        }
        q--;
      }
    }
  }
}

function encodePerm4(arr: Uint8Array, offset: number): number {
  let code = 0;
  for (let i = 0; i < 3; i++) {
    let inv = 0;
    const ai = arr[offset + i];
    for (let j = i + 1; j < 4; j++) {
      if (arr[offset + j] < ai) inv++;
    }
    code = (code + inv) * (3 - i);
  }
  return code;
}

const FACT4 = [6, 2, 1, 1];
function decodePerm4(arr: Uint8Array, offset: number, code: number): void {
  let mask = 0;
  for (let i = 0; i < 4; i++) {
    const f = FACT4[i];
    let q = (code / f) | 0;
    code -= q * f;
    for (let v = 0; v < 4; v++) {
      if ((mask & (1 << v)) === 0) {
        if (q === 0) {
          arr[offset + i] = offset + v;
          mask |= 1 << v;
          break;
        }
        q--;
      }
    }
  }
}

// Phase-2 restricted move set G1 = <U, R2, F2, D, L2, B2>
const G1_MOVES = [0, 1, 2, 4, 7, 9, 10, 11, 13, 16];
const G1_FACE = [0, 0, 0, 1, 2, 3, 3, 3, 4, 5];
const IN_G1 = new Uint8Array(18);
for (const m of G1_MOVES) IN_G1[m] = 1;

// Move pruning lists indexed by previous face (0..5, 6 = root)
const P1_NEXT_MOVES: Uint8Array[] = Array.from({ length: 7 }, (_, prev) => {
  const list: number[] = [];
  for (let m = 0; m < 18; m++) {
    const f = (m / 3) | 0;
    if (f === prev || (prev >= 3 && f === prev - 3)) continue;
    list.push(m);
  }
  return new Uint8Array(list);
});

const P1_LAST_MOVES: Uint8Array[] = Array.from({ length: 7 }, (_, prev) => {
  const list: number[] = [];
  for (let m = 0; m < 18; m++) {
    if (IN_G1[m]) continue;
    const f = (m / 3) | 0;
    if (f === prev || (prev >= 3 && f === prev - 3)) continue;
    list.push(m);
  }
  return new Uint8Array(list);
});

// At Phase-2 depth 0 (right after Phase 1), only forbid the exact same face so
// cross-face transitions like L -> R2 are found without waiting for d1 + 1.
const P2_FIRST_MOVES: Uint8Array[] = Array.from({ length: 7 }, (_, prev) => {
  const list: number[] = [];
  for (let j = 0; j < N_P2_MOVES; j++) {
    if (G1_FACE[j] === prev) continue;
    list.push(j);
  }
  return new Uint8Array(list);
});

const P2_NEXT_MOVES: Uint8Array[] = Array.from({ length: 7 }, (_, prev) => {
  const list: number[] = [];
  for (let j = 0; j < N_P2_MOVES; j++) {
    const f = G1_FACE[j];
    if (f === prev || (prev >= 3 && f === prev - 3)) continue;
    list.push(j);
  }
  return new Uint8Array(list);
});

// Phase-1 raw coordinate move tables
const twistMove = new Uint16Array(N_TWIST * 18);
const flipMove = new Uint16Array(N_FLIP * 18);
const sliceMove = new Uint16Array(N_SLICE * 18);
{
  const c = makeIdentity();
  for (let i = 0; i < N_TWIST; i++) {
    decodeTwist(c, i);
    for (let m = 0; m < 18; m++) {
      twistMove[i * 18 + m] = encodeTwist(composeCubies(c, TURN_CUBIES[m]));
    }
  }
  const cFlip = makeIdentity();
  for (let i = 0; i < N_FLIP; i++) {
    decodeFlip(cFlip, i);
    for (let m = 0; m < 18; m++) {
      flipMove[i * 18 + m] = encodeFlip(composeCubies(cFlip, TURN_CUBIES[m]));
    }
  }
  const cSlice = makeIdentity();
  for (let i = 0; i < N_SLICE; i++) {
    decodeSlice(cSlice, i);
    for (let m = 0; m < 18; m++) {
      sliceMove[i * 18 + m] = encodeSlice(composeCubies(cSlice, TURN_CUBIES[m]));
    }
  }
}

// twistConjInv[t * 16 + s] = twist(D4H[s]^-1 * cube(t) * D4H[s])
const twistConjInv = new Uint16Array(N_TWIST * 16);
{
  const c = makeIdentity();
  const rawConj = new Uint16Array(16);
  for (let t = 0; t < N_TWIST; t++) {
    decodeTwist(c, t);
    for (let s = 0; s < 16; s++) {
      rawConj[s] = encodeTwist(composeCubies(composeCubies(D4H[s], c), D4H[D4H_INV[s]]));
    }
    for (let s = 0; s < 16; s++) {
      twistConjInv[t * 16 + s] = rawConj[D4H_INV[s]];
    }
  }
}

// Coupled Flip-Slice symmetry equivalence classes (495 * 2048 -> 64,430 classes)
const fsRawToSym = new Int32Array(N_SLICE * N_FLIP).fill(-1);
const fsClsToRaw = new Int32Array(N_FS_CLS);
const fsSelfMask = new Uint16Array(N_FS_CLS);
{
  const sliceConj = new Uint16Array(N_SLICE * 16);
  const sliceFlipDelta = new Uint16Array(N_SLICE * 16);
  const flipPermConj = new Uint16Array(N_FLIP * 16);

  const cs = makeIdentity();
  for (let sl = 0; sl < N_SLICE; sl++) {
    decodeSlice(cs, sl);
    cs.eo.fill(0);
    for (let s = 0; s < 16; s++) {
      const conj = composeCubies(composeCubies(D4H[s], cs), D4H[D4H_INV[s]]);
      sliceConj[sl * 16 + s] = encodeSlice(conj);
      sliceFlipDelta[sl * 16 + s] = encodeFlip(conj);
    }
  }

  const cf = makeIdentity();
  for (let fl = 0; fl < N_FLIP; fl++) {
    decodeFlip(cf, fl);
    for (let s = 0; s < 16; s++) {
      const conj = composeCubies(composeCubies(D4H[s], cf), D4H[D4H_INV[s]]);
      flipPermConj[fl * 16 + s] = encodeFlip(conj);
    }
  }

  let clsCount = 0;
  for (let sl = 0; sl < N_SLICE; sl++) {
    for (let fl = 0; fl < N_FLIP; fl++) {
      const raw = sl * N_FLIP + fl;
      if (fsRawToSym[raw] !== -1) continue;
      const cls = clsCount++;
      fsClsToRaw[cls] = raw;
      let mask = 0;
      for (let s = 0; s < 16; s++) {
        const sl2 = sliceConj[sl * 16 + s];
        const fl2 = flipPermConj[fl * 16 + s] ^ sliceFlipDelta[sl * 16 + s];
        const raw2 = sl2 * N_FLIP + fl2;
        if (raw2 === raw) mask |= 1 << s;
        if (fsRawToSym[raw2] === -1) fsRawToSym[raw2] = (cls << 4) | s;
      }
      fsSelfMask[cls] = mask;
    }
  }
}

const fsMove = new Int32Array(N_FS_CLS * 18);
for (let cls = 0; cls < N_FS_CLS; cls++) {
  const raw = fsClsToRaw[cls];
  const sl = raw >>> 11;
  const fl = raw & 2047;
  for (let m = 0; m < 18; m++) {
    fsMove[cls * 18 + m] = fsRawToSym[(sliceMove[sl * 18 + m] << 11) | flipMove[fl * 18 + m]];
  }
}

// Phase-1 pruning table: 64,430 * 2,187 = 140,908,410 states (4-bit packed: ~70.5 MB).
// Exact for depths 0..9, lower bound 10 for depth >= 10.
const p1Prun = new Uint8Array((N_FS_CLS * N_TWIST + 1) >> 1).fill(0xff);
{
  const readNibble = (idx: number): number => {
    const b = p1Prun[idx >>> 1];
    return (idx & 1) !== 0 ? (b >>> 4) : (b & 0x0f);
  };
  const writeNibble = (idx: number, val: number): void => {
    const pos = idx >>> 1;
    p1Prun[pos] = (idx & 1) !== 0
      ? ((p1Prun[pos] & 0x0f) | (val << 4))
      : ((p1Prun[pos] & 0xf0) | val);
  };

  writeNibble(0, 0);
  // Pack frontier entries as (cls << 12) | tw to eliminate integer division in BFS.
  let frontier = new Int32Array([0]);
  const frontierCaps = [30, 350, 3500, 35000, 260000, 1400000, 6200000];
  for (let d = 0; d < 8; d++) {
    const keepNext = d < 7;
    const nextBuf = keepNext ? new Int32Array(frontierCaps[d]) : null;
    let nextLen = 0;
    const nextDepth = d + 1;
    for (let i = 0; i < frontier.length; i++) {
      const packed = frontier[i];
      const cls = packed >>> 12;
      const tw = packed & 4095;
      const fsBase = cls * 18;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const fsNext = fsMove[fsBase + m];
        const nCls = fsNext >>> 4;
        const sDelta = fsNext & 15;
        const nTw = twistConjInv[twistMove[twBase + m] * 16 + sDelta];
        const nIdx = nCls * N_TWIST + nTw;
        if (readNibble(nIdx) === 15) {
          writeNibble(nIdx, nextDepth);
          if (keepNext) nextBuf![nextLen] = (nCls << 12) | nTw;
          nextLen++;
          const mask = fsSelfMask[nCls];
          if (mask !== 1) {
            const symBase = nTw * 16;
            const clsOffset = nCls * N_TWIST;
            for (let s = 1; s < 16; s++) {
              if ((mask & (1 << s)) !== 0) {
                const sTw = twistConjInv[symBase + s];
                const sIdx = clsOffset + sTw;
                if (readNibble(sIdx) === 15) {
                  writeNibble(sIdx, nextDepth);
                  if (keepNext) nextBuf![nextLen] = (nCls << 12) | sTw;
                  nextLen++;
                }
              }
            }
          }
        }
      }
    }
    frontier = keepNext ? nextBuf!.subarray(0, nextLen) : new Int32Array(0);
  }

  // Depth 8 -> 9 pass via nested loops (zero extra RAM, zero integer division)
  for (let cls = 0; cls < N_FS_CLS; cls++) {
    const fsBase = cls * 18;
    let idx = cls * N_TWIST;
    for (let tw = 0; tw < N_TWIST; tw++, idx++) {
      if (readNibble(idx) !== 8) continue;
      const twBase = tw * 18;
      for (let m = 0; m < 18; m++) {
        const fsNext = fsMove[fsBase + m];
        const nCls = fsNext >>> 4;
        const sDelta = fsNext & 15;
        const nTw = twistConjInv[twistMove[twBase + m] * 16 + sDelta];
        const nIdx = nCls * N_TWIST + nTw;
        if (readNibble(nIdx) === 15) {
          writeNibble(nIdx, 9);
          const mask = fsSelfMask[nCls];
          if (mask !== 1) {
            const symBase = nTw * 16;
            const clsOffset = nCls * N_TWIST;
            for (let s = 1; s < 16; s++) {
              if ((mask & (1 << s)) !== 0) {
                const sIdx = clsOffset + twistConjInv[symBase + s];
                if (readNibble(sIdx) === 15) writeNibble(sIdx, 9);
              }
            }
          }
        }
      }
    }
  }

  for (let i = 0; i < p1Prun.length; i++) {
    let b = p1Prun[i];
    if ((b & 0x0f) === 15) b = (b & 0xf0) | 10;
    if ((b >>> 4) === 15) b = (b & 0x0f) | (10 << 4);
    p1Prun[i] = b;
  }
}

// Phase-2 move tables (plus 18-move cp replay table for fast Phase-1 -> Phase-2 transition)
const cpMove18 = new Uint16Array(N_PERM8 * 18);
const cpMoveP2 = new Uint16Array(N_PERM8 * N_P2_MOVES);
const epMoveP2 = new Uint16Array(N_PERM8 * N_P2_MOVES);
const mpMoveP2 = new Uint8Array(N_PERM4 * N_P2_MOVES);
{
  const tmp = new Uint8Array(12);
  const out = new Uint8Array(12);
  for (let i = 0; i < N_PERM8; i++) {
    decodePerm8(tmp, i);
    for (let m = 0; m < 18; m++) {
      const turn = TURN_CUBIES[m];
      for (let k = 0; k < 8; k++) out[k] = tmp[turn.cp[k]];
      cpMove18[i * 18 + m] = encodePerm8(out);
    }
    for (let j = 0; j < N_P2_MOVES; j++) {
      const m = G1_MOVES[j];
      cpMoveP2[i * N_P2_MOVES + j] = cpMove18[i * 18 + m];
      const turn = TURN_CUBIES[m];
      for (let k = 0; k < 8; k++) out[k] = tmp[turn.ep[k]];
      epMoveP2[i * N_P2_MOVES + j] = encodePerm8(out);
    }
  }
  for (let i = 0; i < N_PERM4; i++) {
    decodePerm4(tmp, 8, i);
    for (let j = 0; j < N_P2_MOVES; j++) {
      const turn = TURN_CUBIES[G1_MOVES[j]];
      for (let k = 8; k < 12; k++) out[k] = tmp[turn.ep[k]];
      mpMoveP2[i * N_P2_MOVES + j] = encodePerm4(out, 8);
    }
  }
}

// Phase-2 CP 16-fold symmetry reduction (40,320 -> 2,768 classes) & inverse-conjugated EP
const epConjInv = new Uint16Array(N_PERM8 * 16);
const cpRawToSym = new Int32Array(N_PERM8).fill(-1);
const cpClsToRaw = new Int32Array(N_CP_CLS);
const cpSelfMask = new Uint16Array(N_CP_CLS);
{
  const cpConj = new Uint16Array(N_PERM8 * 16);
  const epConjRaw = new Uint16Array(16);
  const tmp = new Uint8Array(8);
  const out = new Uint8Array(8);
  for (let i = 0; i < N_PERM8; i++) {
    decodePerm8(tmp, i);
    for (let s = 0; s < 16; s++) {
      const sym = D4H[s];
      const sInv = D4H[D4H_INV[s]];
      for (let k = 0; k < 8; k++) out[k] = sym.cp[tmp[sInv.cp[k]]];
      cpConj[i * 16 + s] = encodePerm8(out);
      for (let k = 0; k < 8; k++) out[k] = sym.ep[tmp[sInv.ep[k]]];
      epConjRaw[s] = encodePerm8(out);
    }
    for (let s = 0; s < 16; s++) {
      epConjInv[i * 16 + s] = epConjRaw[D4H_INV[s]];
    }
  }
  let clsCount = 0;
  for (let i = 0; i < N_PERM8; i++) {
    if (cpRawToSym[i] !== -1) continue;
    const cls = clsCount++;
    cpClsToRaw[cls] = i;
    let mask = 0;
    for (let s = 0; s < 16; s++) {
      const j = cpConj[i * 16 + s];
      if (j === i) mask |= 1 << s;
      if (cpRawToSym[j] === -1) cpRawToSym[j] = (cls << 4) | s;
    }
    cpSelfMask[cls] = mask;
  }
}

const cpSymMove = new Int32Array(N_CP_CLS * N_P2_MOVES);
for (let cls = 0; cls < N_CP_CLS; cls++) {
  const raw = cpClsToRaw[cls];
  for (let j = 0; j < N_P2_MOVES; j++) {
    cpSymMove[cls * N_P2_MOVES + j] = cpRawToSym[cpMoveP2[raw * N_P2_MOVES + j]];
  }
}

// Phase-2 exact small tables: CP x MP and EP x MP (967 KB each)
const cpMpPrun = new Int8Array(N_PERM8 * N_PERM4).fill(-1);
const epMpPrun = new Int8Array(N_PERM8 * N_PERM4).fill(-1);
{
  const buildPairTable = (tbl: Int8Array, moveTbl: Uint16Array): void => {
    tbl[0] = 0;
    const queue = new Int32Array(N_PERM8 * N_PERM4);
    let head = 0;
    let tail = 1;
    while (head < tail) {
      const idx = queue[head++];
      const p = (idx / N_PERM4) | 0;
      const m = idx - p * N_PERM4;
      const nextDist = tbl[idx] + 1;
      const pBase = p * N_P2_MOVES;
      const mBase = m * N_P2_MOVES;
      for (let j = 0; j < N_P2_MOVES; j++) {
        const nIdx = moveTbl[pBase + j] * N_PERM4 + mpMoveP2[mBase + j];
        if (tbl[nIdx] === -1) {
          tbl[nIdx] = nextDist;
          queue[tail++] = nIdx;
        }
      }
    }
  };
  buildPairTable(cpMpPrun, cpMoveP2);
  buildPairTable(epMpPrun, epMoveP2);
}

// Phase-2 large pruning table: CPSym (2,768) x EP (40,320) = 111,605,760 states (~55.8 MB).
// Exact for depths 0..9, lower bound 10 for depth >= 10.
const p2BigPrun = new Uint8Array((N_CP_CLS * N_PERM8 + 1) >> 1).fill(0xff);
{
  const readNibble = (idx: number): number => {
    const b = p2BigPrun[idx >>> 1];
    return (idx & 1) !== 0 ? (b >>> 4) : (b & 0x0f);
  };
  const writeNibble = (idx: number, val: number): void => {
    const pos = idx >>> 1;
    p2BigPrun[pos] = (idx & 1) !== 0
      ? ((p2BigPrun[pos] & 0x0f) | (val << 4))
      : ((p2BigPrun[pos] & 0xf0) | val);
  };

  writeNibble(0, 0);
  // Pack frontier entries as (cls << 16) | epRaw to avoid integer division in BFS.
  let frontier = new Int32Array([0]);
  const frontierCaps = [20, 150, 1200, 11000, 95000, 750000, 5000000];
  for (let d = 0; d < 8; d++) {
    const keepNext = d < 7;
    const nextBuf = keepNext ? new Int32Array(frontierCaps[d]) : null;
    let nextLen = 0;
    const nextDepth = d + 1;
    for (let i = 0; i < frontier.length; i++) {
      const packed = frontier[i];
      const cls = packed >>> 16;
      const epRaw = packed & 0xffff;
      const cpBase = cls * N_P2_MOVES;
      const epBase = epRaw * N_P2_MOVES;
      for (let j = 0; j < N_P2_MOVES; j++) {
        const cpNext = cpSymMove[cpBase + j];
        const nCls = cpNext >>> 4;
        const sDelta = cpNext & 15;
        const nEpRaw = epConjInv[epMoveP2[epBase + j] * 16 + sDelta];
        const nIdx = nCls * N_PERM8 + nEpRaw;
        if (readNibble(nIdx) === 15) {
          writeNibble(nIdx, nextDepth);
          if (keepNext) nextBuf![nextLen] = (nCls << 16) | nEpRaw;
          nextLen++;
          const mask = cpSelfMask[nCls];
          if (mask !== 1) {
            const symBase = nEpRaw * 16;
            const clsOffset = nCls * N_PERM8;
            for (let s = 1; s < 16; s++) {
              if ((mask & (1 << s)) !== 0) {
                const sEp = epConjInv[symBase + s];
                const sIdx = clsOffset + sEp;
                if (readNibble(sIdx) === 15) {
                  writeNibble(sIdx, nextDepth);
                  if (keepNext) nextBuf![nextLen] = (nCls << 16) | sEp;
                  nextLen++;
                }
              }
            }
          }
        }
      }
    }
    frontier = keepNext ? nextBuf!.subarray(0, nextLen) : new Int32Array(0);
  }

  // Depth 8 -> 9 pass via nested loops (zero extra RAM, zero division)
  for (let cls = 0; cls < N_CP_CLS; cls++) {
    const cpBase = cls * N_P2_MOVES;
    let idx = cls * N_PERM8;
    for (let epRaw = 0; epRaw < N_PERM8; epRaw++, idx++) {
      if (readNibble(idx) !== 8) continue;
      const epBase = epRaw * N_P2_MOVES;
      for (let j = 0; j < N_P2_MOVES; j++) {
        const cpNext = cpSymMove[cpBase + j];
        const nCls = cpNext >>> 4;
        const sDelta = cpNext & 15;
        const nEpRaw = epConjInv[epMoveP2[epBase + j] * 16 + sDelta];
        const nIdx = nCls * N_PERM8 + nEpRaw;
        if (readNibble(nIdx) === 15) {
          writeNibble(nIdx, 9);
          const mask = cpSelfMask[nCls];
          if (mask !== 1) {
            const symBase = nEpRaw * 16;
            const clsOffset = nCls * N_PERM8;
            for (let s = 1; s < 16; s++) {
              if ((mask & (1 << s)) !== 0) {
                const sIdx = clsOffset + epConjInv[symBase + s];
                if (readNibble(sIdx) === 15) writeNibble(sIdx, 9);
              }
            }
          }
        }
      }
    }
  }

  for (let i = 0; i < p2BigPrun.length; i++) {
    let b = p2BigPrun[i];
    if ((b & 0x0f) === 15) b = (b & 0xf0) | 10;
    if ((b >>> 4) === 15) b = (b & 0x0f) | (10 << 4);
    p2BigPrun[i] = b;
  }
}

// ============================================================================
// 5. 6-WAY TWO-PHASE IDA* & PRIORITY BUDGET SCHEDULER
// ============================================================================

interface CubeWorkState {
  id: string;
  origCube: Cubie;
  viewEp: Uint8Array[];
  initCp: Uint16Array;
  initFs: Int32Array;
  initTw: Uint16Array;
  orientNodes: Int32Array;
  doneDepth: Int32Array;
  orientCap: Int32Array;
  tier: number;
  usedNodes: number;
  bestLen: number;
  bestMoves: number[] | null;
}

const p1Path = new Uint8Array(32);
const p2Path = new Uint8Array(32);
const scratchEpA = new Uint8Array(12);
const scratchEpB = new Uint8Array(12);

// Shared search state for current runOrientAtDepth invocation
let callNodes = 0;
let callLimit = 0;
let callAborted = false;

function phase2LowerBound(cp: number, ep: number, mp: number): number {
  let lb = cpMpPrun[cp * N_PERM4 + mp];
  const lb2 = epMpPrun[ep * N_PERM4 + mp];
  if (lb2 > lb) lb = lb2;
  const cs = cpRawToSym[cp];
  const idx = (cs >>> 4) * N_PERM8 + epConjInv[ep * 16 + (cs & 15)];
  const b = p2BigPrun[idx >>> 1];
  const lb3 = (idx & 1) !== 0 ? (b >>> 4) : (b & 0x0f);
  return lb3 > lb ? lb3 : lb;
}

function searchPhase2(
  cp: number,
  ep: number,
  mp: number,
  rem: number,
  lastFace: number,
  depth: number,
): boolean {
  if (++callNodes >= callLimit) {
    callAborted = true;
    return false;
  }
  const moves = depth === 0 ? P2_FIRST_MOVES[lastFace] : P2_NEXT_MOVES[lastFace];
  const cpBase = cp * N_P2_MOVES;
  const epBase = ep * N_P2_MOVES;
  const mpBase = mp * N_P2_MOVES;

  if (rem === 1) {
    for (let i = 0; i < moves.length; i++) {
      const j = moves[i];
      if (
        cpMoveP2[cpBase + j] === 0 &&
        mpMoveP2[mpBase + j] === 0 &&
        epMoveP2[epBase + j] === 0
      ) {
        p2Path[depth] = G1_MOVES[j];
        return true;
      }
    }
    return false;
  }

  const rem1 = rem - 1;
  for (let i = 0; i < moves.length; i++) {
    const j = moves[i];
    const ncp = cpMoveP2[cpBase + j];
    const nmp = mpMoveP2[mpBase + j];
    if (cpMpPrun[ncp * N_PERM4 + nmp] > rem1) continue;
    const nep = epMoveP2[epBase + j];
    if (epMpPrun[nep * N_PERM4 + nmp] > rem1) continue;
    if (rem1 >= 2) {
      const cs = cpRawToSym[ncp];
      const idx = (cs >>> 4) * N_PERM8 + epConjInv[nep * 16 + (cs & 15)];
      const b = p2BigPrun[idx >>> 1];
      if (((idx & 1) !== 0 ? (b >>> 4) : (b & 0x0f)) > rem1) continue;
    }
    p2Path[depth] = G1_MOVES[j];
    if (searchPhase2(ncp, nep, nmp, rem1, G1_FACE[j], depth + 1)) return true;
    if (callAborted) return false;
  }
  return false;
}

function enterPhase2(
  state: CubeWorkState,
  k: number,
  d1: number,
  lastFace: number,
): void {
  const maxD2 = state.bestLen - 1 - d1;
  if (maxD2 < 0) return;

  // Replay Phase-1 moves: cp via cpMove18 table, ep via 12-byte permutation
  let cp = state.initCp[k];
  let epA = scratchEpA;
  let epB = scratchEpB;
  const baseEp = state.viewEp[k];
  for (let i = 0; i < 12; i++) epA[i] = baseEp[i];
  for (let step = 0; step < d1; step++) {
    const m = p1Path[step];
    cp = cpMove18[cp * 18 + m];
    const turnEp = TURN_CUBIES[m].ep;
    for (let i = 0; i < 12; i++) epB[i] = epA[turnEp[i]];
    const tmp = epA;
    epA = epB;
    epB = tmp;
  }

  const ep = encodePerm8(epA);
  const mp = encodePerm4(epA, 8);
  const h2 = phase2LowerBound(cp, ep, mp);
  if (h2 > maxD2) return;

  for (let d2 = h2; d2 <= maxD2; d2++) {
    let solved = false;
    if (d2 === 0) {
      solved = cp === 0 && ep === 0 && mp === 0;
    } else {
      solved = searchPhase2(cp, ep, mp, d2, lastFace, 0);
    }
    if (solved) {
      const axis = k % 3;
      const isInverse = k >= 3;
      const total = d1 + d2;
      const sol = new Array<number>(total);
      const axisOffset = axis * 18;
      if (!isInverse) {
        for (let i = 0; i < d1; i++) sol[i] = AXIS_UNROTATE_MOVE[axisOffset + p1Path[i]];
        for (let i = 0; i < d2; i++) sol[d1 + i] = AXIS_UNROTATE_MOVE[axisOffset + p2Path[i]];
      } else {
        for (let i = 0; i < d2; i++) {
          sol[i] = TURN_INV[AXIS_UNROTATE_MOVE[axisOffset + p2Path[d2 - 1 - i]]];
        }
        for (let i = 0; i < d1; i++) {
          sol[d2 + i] = TURN_INV[AXIS_UNROTATE_MOVE[axisOffset + p1Path[d1 - 1 - i]]];
        }
      }
      state.bestMoves = sol;
      state.bestLen = total;
      return;
    }
    if (callAborted) return;
  }
}

function searchPhase1(
  state: CubeWorkState,
  k: number,
  cls: number,
  tw: number,
  symInv: number,
  rem: number,
  lastFace: number,
  depth: number,
  d1: number,
): void {
  if (++callNodes >= callLimit) {
    callAborted = true;
    return;
  }

  const fsBase = cls * 18;
  const twBase = tw * 18;
  const symTurnBase = symInv * 18;

  // Leaf specialization: at rem === 1, skip pruning-table lookup and check G1 arrival directly
  if (rem === 1) {
    const moves = P1_LAST_MOVES[lastFace];
    for (let i = 0; i < moves.length; i++) {
      const m = moves[i];
      const mc = SYM_TURN[symTurnBase + m];
      const fsNext = fsMove[fsBase + mc];
      if ((fsNext >>> 4) !== 0) continue;
      if (twistMove[twBase + mc] !== 0) continue;
      p1Path[depth] = m;
      enterPhase2(state, k, d1, (m / 3) | 0);
      if (callAborted || d1 >= state.bestLen || state.bestLen <= EARLY_STOP_LEN) return;
    }
    return;
  }

  const moves = P1_NEXT_MOVES[lastFace];
  const rem1 = rem - 1;
  for (let i = 0; i < moves.length; i++) {
    const m = moves[i];
    const mc = SYM_TURN[symTurnBase + m];
    const fsNext = fsMove[fsBase + mc];
    const nCls = fsNext >>> 4;
    const sDelta = fsNext & 15;
    const nTw = twistConjInv[twistMove[twBase + mc] * 16 + sDelta];
    const idx = nCls * N_TWIST + nTw;
    const b = p1Prun[idx >>> 1];
    if (((idx & 1) !== 0 ? (b >>> 4) : (b & 0x0f)) > rem1) continue;
    p1Path[depth] = m;
    searchPhase1(
      state,
      k,
      nCls,
      nTw,
      SYM_INV_UPDATE[sDelta * 16 + symInv],
      rem1,
      (m / 3) | 0,
      depth + 1,
      d1,
    );
    if (callAborted || d1 >= state.bestLen || state.bestLen <= EARLY_STOP_LEN) return;
  }
}

function runOrientAtDepth(
  state: CubeWorkState,
  k: number,
  d1: number,
  nodeLimit: number,
): number {
  if (d1 >= state.bestLen || state.bestLen <= EARLY_STOP_LEN) return 0;
  const fs = state.initFs[k];
  const cls = fs >>> 4;
  const sym = fs & 15;
  const tw = state.initTw[k];
  const idx = cls * N_TWIST + tw;
  const b = p1Prun[idx >>> 1];
  if (((idx & 1) !== 0 ? (b >>> 4) : (b & 0x0f)) > d1) {
    state.doneDepth[k] = d1;
    return 0;
  }

  callNodes = 0;
  callLimit = nodeLimit;
  callAborted = false;

  if (d1 === 0) {
    if (cls === 0 && tw === 0) enterPhase2(state, k, 0, 6);
  } else {
    searchPhase1(state, k, cls, tw, D4H_INV[sym], d1, 6, 0, d1);
  }

  state.orientNodes[k] += callNodes;
  state.usedNodes += callNodes;
  if (!callAborted) {
    state.doneDepth[k] = d1;
  }
  return callNodes;
}

function createCubeState(id: string, origCube: Cubie): CubeWorkState {
  const viewEp: Uint8Array[] = new Array(6);
  const initCp = new Uint16Array(6);
  const initFs = new Int32Array(6);
  const initTw = new Uint16Array(6);
  const invOrig = invertCubie(origCube);

  for (let k = 0; k < 6; k++) {
    const axis = k % 3;
    const base = k < 3 ? origCube : invOrig;
    const c = composeCubies(composeCubies(AXIS_ROT[axis], base), AXIS_ROT_INV[axis]);
    viewEp[k] = c.ep;
    initCp[k] = encodePerm8(c.cp);
    const fs = fsRawToSym[(encodeSlice(c) << 11) | encodeFlip(c)];
    initFs[k] = fs;
    initTw[k] = twistConjInv[encodeTwist(c) * 16 + (fs & 15)];
  }

  return {
    id,
    origCube,
    viewEp,
    initCp,
    initFs,
    initTw,
    orientNodes: new Int32Array(6),
    doneDepth: new Int32Array(6).fill(-1),
    orientCap: new Int32Array(6),
    tier: 0,
    usedNodes: 0,
    bestLen: cubieSolved(origCube) ? 0 : 30,
    bestMoves: cubieSolved(origCube) ? [] : null,
  };
}

function advanceCube(state: CubeWorkState, maxTotalWork: number): number {
  let spent = 0;
  for (let d1 = 0; d1 <= MAX_P1_DEPTH; d1++) {
    if (d1 >= state.bestLen || state.bestLen <= EARLY_STOP_LEN || spent >= maxTotalWork) break;
    for (let k = 0; k < 6; k++) {
      if (d1 >= state.bestLen || state.bestLen <= EARLY_STOP_LEN || spent >= maxTotalWork) break;
      if (d1 <= state.doneDepth[k]) continue;
      const orientRem = state.orientCap[k] - state.orientNodes[k];
      if (orientRem <= 0) continue;
      const allowance = Math.min(orientRem, maxTotalWork - spent);
      spent += runOrientAtDepth(state, k, d1, allowance);
    }
  }
  return spent;
}

function solveBatch(states: CubeWorkState[]): void {
  let remainingBudget = TOTAL_WORK_BUDGET;
  const tier0Cap = ORIENT_TIERS[0];

  // Round 1: quick pass across every cube at Tier 0 to establish tight upper bounds
  for (const st of states) {
    if (st.bestLen <= EARLY_STOP_LEN || remainingBudget <= 0) continue;
    for (let k = 0; k < 6; k++) st.orientCap[k] = tier0Cap;
    const spent = advanceCube(st, Math.min(tier0Cap * 6, remainingBudget));
    remainingBudget -= spent;
  }

  // Round 2: deterministic priority tier escalation favoring smaller minDoneDepth then larger bestLen
  while (remainingBudget > 0) {
    let pick: CubeWorkState | null = null;
    let pickMinDone = MAX_P1_DEPTH + 1;
    for (const st of states) {
      if (st.bestLen <= EARLY_STOP_LEN) continue;
      if (st.tier + 1 >= ORIENT_TIERS.length) continue;
      let minDone = MAX_P1_DEPTH + 1;
      for (let k = 0; k < 6; k++) {
        if (st.doneDepth[k] < minDone) minDone = st.doneDepth[k];
      }
      if (minDone >= MAX_P1_DEPTH) continue;
      if (
        pick === null ||
        st.tier < pick.tier ||
        (st.tier === pick.tier &&
          (minDone < pickMinDone || (minDone === pickMinDone && st.bestLen > pick.bestLen)))
      ) {
        pick = st;
        pickMinDone = minDone;
      }
    }
    if (pick === null) break;

    pick.tier += 1;
    const nextCap = ORIENT_TIERS[pick.tier];
    for (let k = 0; k < 6; k++) pick.orientCap[k] = nextCap;
    const spent = advanceCube(pick, remainingBudget);
    if (spent === 0) continue;
    remainingBudget -= spent;
  }

  // Safety fallback: guarantee every cube has a verified solution
  for (const st of states) {
    if (st.bestMoves !== null) continue;
    for (let d1 = 0; d1 <= 14 && st.bestMoves === null; d1++) {
      for (let k = 0; k < 6 && st.bestMoves === null; k++) {
        if (d1 > st.doneDepth[k]) {
          runOrientAtDepth(st, k, d1, 0x3fffffff);
        }
      }
    }
  }
}

function verifySolution(orig: Cubie, moves: number[]): boolean {
  let c = orig;
  for (let i = 0; i < moves.length; i++) {
    c = composeCubies(c, TURN_CUBIES[moves[i]]);
  }
  return cubieSolved(c);
}

// ============================================================================
// 6. BATCH I/O ENTRYPOINT
// ============================================================================

function main(): void {
  const ids = readdirSync(INPUT_DIR, { withFileTypes: true })
    .filter((d) => d.isDirectory())
    .map((d) => d.name)
    .sort();

  const states: CubeWorkState[] = [];
  for (const id of ids) {
    const inFile = join(INPUT_DIR, id, 'cube.txt');
    if (!existsSync(inFile)) continue;
    const cube = parseFacelets(readFileSync(inFile, 'utf8'));
    states.push(createCubeState(id, cube));
  }

  solveBatch(states);

  for (const st of states) {
    const moves = st.bestMoves ?? [];
    if (!verifySolution(st.origCube, moves)) {
      throw new Error(`Self-verification failed for ${st.id}`);
    }
    const text = moves.map((m) => MOVE_LABELS[m]).join(' ') + '\n';
    const outDir = join(OUTPUT_DIR, st.id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'solution.txt'), text, 'utf8');
  }
}

main();
