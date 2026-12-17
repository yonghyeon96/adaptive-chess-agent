# Adaptive Chess Agent

**Adaptive Deliberation in Resource-Bounded Chess: When Should an Agent Keep Searching?**

ECE-GY 6263 Game Theory (Fall 2026) — Option 3+C, Computational Research + Agentic Competition.

## Research question

Under identical game-clock rules (30 s + 0.3 s increment, per-move cap min(5 s, remaining clock)) and a shared
alpha-beta engine, does **best-move stability across completed iterative-deepening depths** improve game score when
used to stop or extend search, compared with a well-calibrated clock-only policy? How does the effect vary across
opponents?

## Time policies (2 x 2 ablation on one frozen engine)

| Policy      | Early stopping | Search extension |
|-------------|:--------------:|:----------------:|
| Clock-only  | Off            | Off              |
| Stop-only   | On             | Off              |
| Extend-only | Off            | On               |
| Combined    | On             | On               |

- Base budget `b0(T, I) = min(αT + βI, H(T))`, where `H(T)` is an internal hard limit below both the remaining
  clock and the 5 s move cap.
- Best move and stability state (stable / unstable / insufficient evidence) are updated only at **completed** depths.
- Stable → may stop early after minimum depth and minimum elapsed budget.
- Unstable → at most one bounded extension per move, only when `b0 < H(T)`.
- The hard deadline always wins; an incomplete depth is never adopted as a result.

## Common engine (shared by every policy)

1. Iterative deepening on negamax/alpha-beta (PVS), safe interruption that discards incomplete depths,
   last-completed-depth result, legal fallback.
2. Phase-blended PeSTO evaluation `E(s) = φ(s)·E_MG(s) + (1 − φ(s))·E_EG(s)`, with φ from remaining material.
   The piece values and piece-square tables are the published PeSTO tables (Ronald Friederich), which their author
   fitted to game positions offline (Texel tuning); they were not designed by hand for this project. See
   [Official competition result](#official-competition-result).
3. Bounded quiescence (captures, queen promotions, check evasions near the horizon, delta pruning).
4. Per-game transposition table (bounded, mate-distance corrected); TT-move, MVV-LVA, killer and history ordering.
5. No opening book, tablebase, or model trained in this project. The PeSTO tables above are, however, externally
   tuned evaluation weights.

## Experiments

- Pilot: completed-depth distribution, fraction of moves with stability evidence, stop/extend frequency.
- Opponents: Random/Greedy (smoke tests), supplied shallow minimax, two weakened own-engine variants
  (`opp_shallow`, `opp_material`), and `opp_self` (the full engine, Clock-only). `opp_self` was added after the
  dev calibration: every policy won all 288 games against the weaker opponents, so only an equal-strength
  opponent can separate the policies by result.
- Submitted policy: **Combined**, chosen by a rule fixed in advance (higher dev score vs `opp_self` between
  Clock-only and Combined; tie → Clock-only). Dev: Combined 0.667, Clock-only 0.531 (48 games each).
- Held-out test: 4 policies × 4 opponents × 20 opening families × 2 colors = 640 games, plus a 160-game
  generous Clock-only sensitivity baseline.
- Empirical meta-game: the four policies are treated as strategies. Policy-vs-policy games (each pair, 20 families
  × 2 colors; pairs against Clock-only come from the `opp_self` games, 120 extra games) give a payoff matrix;
  `analyze.py` reports best responses per opponent, dominance, Condorcet winner, non-transitive cycles and a
  symmetric Nash equilibrium of the zero-sum form, with opening-family bootstrap.
- Fixed-position diagnostics (`tools/diagnose.py`): 150 dev-game positions stratified by phase; every policy
  chooses a move with the recorded clock, and a 10 s Clock-only search gives a reference depth D; every candidate
  (the reference move included) is then searched on its own to depth D from an empty transposition table.
  Reports agreement, centipawn loss, misleading stability (stopped early on a move ≥ 50 cp worse) and extension
  outcomes against Clock-only on the same positions. `diag-02` re-scores the `diag-01` choices this way
  (`diag-01` reused the reference search's table).
- Outcomes: score rate `(W + 0.5D) / N`, timeout rate, opponent-specific scores, move-time distributions,
  completed depths, extension productivity; opening-family bootstrap intervals.

## Official competition result

The submitted agent (`workspace/ys7240.py`, Combined policy, tag `submission-v1`, listed as **AlphaGo**) is the
engine evaluated in the local experiments above; the file has not changed since the policy was chosen.

| Measure | Value |
|---|---|
| Hidden Benchmark B | 93.75 (30 of 32 points) |
| Student League R | 54.375 (43.5 of 80 points against 20 other agents) |
| Q = 0.5·B + 0.5·R | 74.06 |
| Games (benchmark + league) | 69 W / 9 D / 34 L |
| Original rank / final rank | 10 / 15 of 21 (league stage only; the top 8 seeds entered the playoffs) |

**Rule compliance.** The course clarified that offline-trained or data-fitted evaluation and move-selection weights
are not allowed in the official competition, even when embedded in the source file; hand-designed piece-square
tables and parameter tuning are allowed. Because the engine uses the published PeSTO tables, which were fitted to
data by their author, the course staff applied a five-place ranking penalty; the match results were not changed.
The penalty concerns the official ranking only. All four time policies share the same evaluation, so the controlled
policy comparisons in this repository are unaffected, but the engine's absolute strength includes the PeSTO tables'
contribution. Replacing them with hand-designed tables is left as future work.

The official results are reported separately from the local controlled evidence; the local experiments were not
used to predict them.

## Repository layout

| Path | Purpose |
|---|---|
| `workspace/` | Agent source (`TEMPLATE_agent.py`, `example_minimax.py`, and the research agent) |
| `chess_tournament_api/` | Course-supplied Agent API — **do not modify** |
| `chess_student_app/` | Course-supplied validator and local match runner |
| `public_agents/` | Random / Greedy practice opponents |
| `tests/` | Engine, timing, policy and tooling tests (stdlib `unittest`) |
| `tools/` | `bench.py`, `build_variants.py`, `openings.py`, `runner.py`, `analyze.py`, `diagnose.py`, `figures.py` (report figures) |
| `experiments/agents/` | Generated policy / opponent variants + `manifest.json` (SHA-256, CONFIG) |
| `experiments/openings/` | Pilot / dev / test opening sets (disjoint families) |
| `experiments/runs/` | Raw experiment output (git-ignored) |
| `experiments/diagnostics/` | Fixed-position diagnostic output (git-ignored) |
| `local_runs/` | Local match reports (git-ignored) |

## Running

Requires [uv](https://docs.astral.sh/uv/). Python 3.12 and `chess==1.11.2` are pinned by `.python-version` and `uv.lock`.

```bash
uv sync --frozen
uv run python -m chess_student_app            # local web UI on 127.0.0.1
uv run python -m chess_student_app.cli validate workspace/AGENT.py
uv run python -m chess_student_app.cli match --agent workspace/AGENT.py --opponent greedy --games 4

# Research workflow
uv run python -m unittest discover -s tests
uv run python tools/bench.py --budget 1.0
uv run python tools/build_variants.py           # regenerate variants after any engine change
uv run python tools/openings.py
uv run python tools/runner.py --split dev --policies clock,stop,extend,combined \
    --opponents minimax,opp_shallow,opp_material --workers 6 --run-id dev-01
uv run python tools/analyze.py experiments/runs/dev-01 --out experiments/runs/dev-01/summary.md
uv run python tools/runner.py --split dev --policies clock,combined --opponents opp_self \
    --repeats 2 --workers 8 --run-id dev-02-self

# Held-out evaluation (frozen protocol)
uv run python tools/runner.py --split test --policies clock,stop,extend,combined,clock_plus \
    --opponents minimax,opp_shallow,opp_material,opp_self --workers 8 --run-id test-main
uv run python tools/runner.py --split test --policies stop --opponents extend,combined --workers 8 --run-id test-meta-stop
uv run python tools/runner.py --split test --policies extend --opponents combined --workers 8 --run-id test-meta-extend
uv run python tools/analyze.py experiments/runs/test-main experiments/runs/test-meta-stop \
    experiments/runs/test-meta-extend --out experiments/runs/test-main/summary.md
uv run python tools/diagnose.py sample --runs experiments/runs/dev-02-self --n 150 --seed 1 \
    --out experiments/diagnostics/diag-01
uv run python tools/diagnose.py run experiments/diagnostics/diag-01 --ref-budget 10 --workers 8
uv run python tools/diagnose.py report experiments/diagnostics/diag-01 --out experiments/diagnostics/diag-01/summary.md
uv run python tools/diagnose.py rescore experiments/diagnostics/diag-01 --out experiments/diagnostics/diag-02 --workers 8
uv run python tools/diagnose.py report experiments/diagnostics/diag-02 --out experiments/diagnostics/diag-02/summary.md

# Report figures (matplotlib is pulled in for this command only)
uv run --with matplotlib python tools/figures.py --out <figures dir>
```

See `README_FIRST.md` for the original starter instructions.

## Submission constraints

Single Python file ≤ 1 MiB, exactly one no-argument `ChessAgent` subclass, only the supplied API + standard library +
`chess==1.11.2`; no external engines, network, subprocesses, threads, or data files. 1 vCPU, 512 MiB.
Course clarification: no offline-trained or data-fitted evaluation or move-selection weights, even when written into
the source; learning during a matchup is allowed if memory resets before each new matchup.
