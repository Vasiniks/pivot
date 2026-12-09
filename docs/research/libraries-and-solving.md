# Cube libraries, datasets & solving approaches (researched 2026-12-09)

Decision: PIVOT uses its own cube engine and solver; GPL code (csTimer, cubing-algs) is reference-only.

Research report (reuse vs write), verified via web 2026-12-09. Uncertainties marked; licenses quoted from registries/repos, not inferred.

## 1. cubing.js (`cubing` on npm)

- Version/license: npm registry latest **0.66.1**, `MPL-2.0 OR GPL-3.0-or-later` https://registry.npmjs.org/cubing/latest https://www.npmjs.com/package/cubing ; GitHub main `package.json` shows `0.66.2-dev`, same license https://github.com/cubing/cubing.js/blob/main/package.json — re-pin at install time.
- README position: library *users* can effectively treat it as MPL; modifications to the library source must be published. Vendored bits under Apache/MIT etc. — treat MPL file-level obligation seriously, do not fork/vendor blindly. https://github.com/cubing/cubing.js
- Exports (subpath imports, practical for Vite): `./alg ./kpuzzle ./scramble ./search ./twisty ./puzzles ./notation ./protocol ./puzzle-geometry ./stream ./bluetooth` https://github.com/cubing/cubing.js/blob/main/package.json
  - `cubing/alg`: parse/transform SiGN/WCA alg notation (`Alg`, invert/expand) — reuse.
  - `cubing/kpuzzle`: puzzle state/permutation model — reuse as cube-state engine.
  - `cubing/scramble`: `randomScrambleForEvent("333")`, random-state scrambles, worker-based. https://js.cubing.net/cubing/scramble/
  - `cubing/search`: pruning/search machinery; experimental `experimentalSolve3x3x3IgnoringCenters(pattern)` exists but is **experimental, not a stable general solver API** — do not build core solving on it untested. https://github.com/vitejs/vite/issues/14499 (usage example)
  - `cubing/twisty`: `<twisty-player>`/`TwistyPlayer` (Three.js rendering) — reuse for playback/recon viewing. https://js.cubing.net/cubing/
- Vite+React caveats:
  - Subpath imports avoid importing twisty/three; `alg/kpuzzle/search/scramble` work in Node/Bun out of box, `twisty` needs browser DOM. https://github.com/cubing/cubing.js/issues/323
  - Scramble/search run in Web Workers; needs http(s)/localhost (not `file://`). Historical Vite recursive-dynamic-import worker issues noted in #323; maintainers historically discouraging React, but working Vite+React19 examples exist (e.g. recube) — budget integration/test time. https://github.com/cubing/cubing.js/issues/323 https://github.com/warapolj/recube
  - ESM-only, ES2022 syntax required. Dependencies include `three` (only needed if twisty imported).
- Verdict: **Reuse** alg+kpuzzle+scramble+twisty-player. Import subpaths, lazy-load twisty/search. Do not assume a production-grade solver API.

## 2. Other JS/TS solvers

- **cubejs** (ldez/cubejs): **MIT**, v1.3.2, last published 2019-04-27 — unmaintained. Kociemba 2-phase, ≤22 moves, `Cube.initSolver()` ~4-5s precompute, CoffeeScript heritage, awkward npm dep. https://www.npmjs.com/package/cubejs https://github.com/ldez/cubejs
- **cs0x7f/min2phase.js**: JS port of min2phase; README offers **GPLv3 OR MIT** (Copyright 2023 Chen Shuang), though GitHub SPDX detection shows GPL-3.0 only. Owner confirmed MIT option usable incl. closed-source in issue discussion. ~2.3ms/solve after init, ≤21 moves per README. **Verify LICENSE/README in pinned commit before relying on MIT.** https://github.com/cs0x7f/min2phase.js https://github.com/cs0x7f/min2phase/issues/20 https://github.com/cs0x7f/min2phase/issues/17
  - Older forks (e.g. `@biohuns/min2phase`, npm `min2phase@0.0.1`) show GPL/CNRI listings — avoid, use upstream.
- **torjusti/cube-solver**: npm **MIT**, v2.4.1 but ~5+ years stale. Includes Kociemba, Cross, XCross, EOLine, FB solvers (~2s table init for Kociemba/XCross). Useful as reference/port source, risky as dependency. https://www.npmjs.com/package/cube-solver https://deepwiki.com/torjusti/cube-solver/2-getting-started
- **csTimer wholesale**: **GPL-3.0** (+ §7 app-store exception). Copying `cross.js`/tools into a permissively/closed app contaminates it. https://github.com/cs0x7f/cstimer — Prefer standalone min2phase (MIT option) over extracting from csTimer. Derivatives like cstimer-engine are GPL-3.0. https://github.com/Cubing-Way/cstimer-engine
- Verdict: Use **min2phase.js (pinned, MIT-option verified)** for fast non-optimal full solves if needed; cubejs only as fallback/reference. Neither gives CFOP stages.

## 3. Canonical OLL 57 / PLL 21 datasets

- **No clearly permissively-licensed canonical machine-readable dataset found.** SpeedCubeDB (https://speedcubedb.com/a/3x3/OLL , /PLL) is the de-facto reference (case, group, setup, standard alg) but **no license/terms found** — do not bulk-scrape/redistribute assuming reuse rights; credit/permission needed. https://speedcubedb.com/a/3x3/OLL
- JPerm-derived JSON exists (e.g. Jjens19/Cubing-algs: `jperm_algorithms.json`, cross-checked vs SpeedCubeDB) but its data license was **not verified**. https://github.com/Jjens19/Cubing-algs
- saurav255/oll-pll-trainer: MIT code, JSON import/export (id,type,name,category,alg,setup), 57+21, but default-data provenance unclear. https://github.com/saurav255/oll-pll-trainer
- spencerchubb/algdb: announced open-source DB, archived/moved into cubingapp; current license/format **unverified** — check https://github.com/spencerchubb/cubingapp before use. https://github.com/spencerchubb/algdb https://www.speedsolving.com/threads/lets-make-alternatives-to-speedcubedb-and-cubedb.89654/
- Naming: OLL canonical = **OLL 1–57** (nicknames: Sune 27, Anti-Sune 26, etc.; "H" collides: OLL 21 vs 57 across sources — store numeric ID primary, alias secondary). PLL canonical = letter perms (Ua/Ub, Aa/Ab, Ja/Jb, Ra/Rb, Ga–Gd, T,F,V,Y,E,H,Z,Na/Nb), 21 incl. mirrors, + skip = 22 states. https://www.speedsolving.com/wiki/index.php/OLL
- Verdict: **Write your own dataset** (standard-community algs, cross-checked against SpeedCubeDB/JPerm/Wiki, validated by applying alg to case pattern with cubing.js), store numeric/letter IDs + your chosen alg; document provenance. This avoids license risk; individual short move sequences are community-standard, selection/arrangement is yours.

## 4. CFOP segmentation of a reconstruction

- CubeDB: reconstructions are primarily **human-annotated** (`// Cross`, `// F2L 1`… comments, one step/line), with F2L/OLL/PLL autocomplete; Bluetooth-captured solves pasted in get step suggestions. No official published detection algorithm found — internal auto-id is **uncertain/undocumented**. https://www.speedsolving.com/threads/the-db-in-cubedb-new-version-of-cubedb-now-supports-profiles-and-socials.85427/ https://www.cubelelo.com/blogs/cubing/how-to-do-3x3-solve-reconstructions-with-good-analysis-and-comments
- Established deterministic approach (state-based, must write): replay moves with orientation tracking (cubing.js kpuzzle), boundary = first move where condition holds:
  - Cross: 4 bottom edges solved+oriented relative to centers (after inspection rotation).
  - F2L i: that corner+edge pair solved in its slot without later disturbing it (handle pair created during cross = x-cross merge).
  - OLL: last layer fully oriented (top color uniform) — then classify OLL case via pattern matching to your dataset (up to U rotation).
  - PLL: solved — classify by perm pattern (up to AUF).
- Edge cases to implement: y-rotations/regrips mid-solve, AUF counted in PLL, x-cross/XX-cross merged stages, "pair solved then temporarily disturbed" — define first-permanent-solve semantics. Reference state-classifier work: earchibald/cfop PR shows `cfopStage` reading held-cube state and naming 41 F2L cases. https://github.com/earchibald/cfop/pull/56
- Verdict: **Must write** segmentation + OLL/PLL case classification; use CubeDB-format annotations as interchange, not as oracle.

## 5. Optimal cross / x-cross

- csTimer `cross.js` (GPL — read/reimplement ideas, don't copy): solves cross for all 6 faces, x-cross (cross+1 pair, 4 slots), xx/xxx-cross. Exact cross state space 190,080 (495×24×16), separate perm (11,880) + flip (7,920) pruning tables, lower bound = max; pair tables 576 states, joint 2-pair 331,776. Search via `mathlib.Searcher` (IDA*-style inference), depth caps 50/20. https://github.com/cs0x7f/cstimer/blob/master/src/js/tools/cross.js (via cstimer-engine vendored copy https://github.com/Cubing-Way/cstimer-engine)
- General principle (Kociemba/IDA*): BFS pattern-database tables from solved over reduced coordinates; prune when depth+tableLB > bound; iterative deepening 0→max. Cross ≤8 moves HTM always solvable in theory (per exact-table implementations); x-cross typically ≤~11 — treat exact maxima as implementation-dependent.
- Alternatives: torjusti XCrossSolver (MIT, stale) builds edge+corner move/pruning tables, ~2s init; itsjuststin/cstimer-xcross is GPL fork with IDA*+ergonomic cost. https://github.com/itsjuststin/cstimer-xcross
- Verdict: **Write** cross/x-cross solver (190k exact table is tiny: precompute at build, ship as Uint8Array; IDA* over HTM moves with inverse-move pruning). Reuse csTimer *design*, not code (GPL).

## 6. Human execution-time models

- Metrics (definitions vary by tool — pick & document yours): HTM (half-turn=1, slice=2; FMC official), QTM (double=2), STM (any layer turn=1), ETM (perceived movement, rotations count only when regrip — David Woner; other tools count all rotations). https://www.speedsolving.com/wiki/index.php/Metric
- **Trangium Movecount Coefficient (MCC)**: heuristic alg-speed score (lower=faster), internally optimises fingertricks, penalises regrips/slices (S/E ≥1.25×, half-slice ≥2.05× etc.), reports STM/SQTM. Repo **MIT** (verified LICENSE: Copyright 2021 trangium). https://trangium.github.io/MovecountCoefficient/ https://github.com/trangium/trangium.github.io/blob/master/LICENSE https://www.speedsolving.com/threads/movecount-coefficient-calculator-online-tool-to-evaluate-the-speed-of-3x3-algorithms.79025/
- Python `cubing-algs` (GPL-3.0 — reference only): HTM/etc + ergonomics `comfort_rating`, `estimated_time_ms`, `regrip_count`, `finger_usage`. https://github.com/Fantomas42/cubing-algs
- Verdict: **Reuse MCC concept/code (MIT)** for relative alg ranking/STPS estimates; calibrate against real TPS if you want absolute seconds. HTM/QTM/STM/ETM: implement all four (trivial from parsed alg), label ETM convention explicitly.

## Bottom line

- Reuse: cubing.js alg/kpuzzle/scramble/twisty (MPL), min2phase.js MIT-option (pin+verify), Trangium MCC (MIT), HTM/QTM/STM definitions.
- Must write (deterministic): CFOP segmentation, OLL/PLL pattern classification, own validated OLL57/PLL21 dataset, optimal cross/x-cross IDA*+pruning, stage timing/TPS aggregation.
- License risks: csTimer & cubing-algs GPL; SpeedCubeDB/JPerm data license unclear; min2phase GitHub SPDX vs README mismatch — resolve before shipping.
