# 6-Way Symmetry-Reduced Two-Phase Rubik's Cube Solver

Deterministic two-phase Kociemba solver in Node 22 TypeScript (`main.ts`) using stdlib only.

## Design
- **6-way orientation search**: Runs across 3 cube axes (`id`, `URF3`, `URF3^2`) on both the cube and its inverse.
- **D4h symmetry reduction**:
  - Phase 1: coupled Flip-Slice symmetry (`495 x 2048 -> 64,430` classes) x Twist (`2,187`) packed into a 70.5 MB 4-bit pruning table (exact depths `0..9`, lower bound `10`).
  - Phase 2: Corner Permutation symmetry (`40,320 -> 2,768` classes) x Edge Permutation (`40,320`) packed into a 55.8 MB 4-bit pruning table (exact depths `0..9`, lower bound `10`), plus exact `CP x MP` and `EP x MP` tables.
- **Deterministic priority budget**: Uses a fixed total node budget (`60,000,000` nodes) with two-round tier escalation (`25,000 -> 500,000 -> 2,200,000` nodes per orientation), prioritizing cubes with shallower completed Phase-1 depth and longer current solutions. Zero wall-clock, environment, or randomness reads.
- **Verification**: Every output sequence is replayed against the parsed cubie state prior to writing `solution.txt`.
