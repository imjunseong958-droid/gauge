<!-- BEGIN lim_agent [theory]: managed by lim.sh (replaced on update). Put repo-specific rules below the END line. -->
## Verification

1. Verify the changed behavior once through the lightest path that exercises it (targeted unit/in-process test, direct function/handler call, or a quick CLI run). Do not boot full stacks, servers, databases, or browsers for routine changes; reserve end-to-end checks for tasks that specifically touch that layer.
2. Keep test runs fast: while iterating, run only the narrow, fast tests directly affected, and do not re-run tests after every small edit. Skip slow E2E, browser, and heavy integration suites locally unless the task specifically edits them—let CI run E2E, the full suite, build, and linter (without CI, run the fast suite once at the end).
3. Never weaken a check to get a pass: no changing tests, snapshots, golden files, lint settings, or CI config, and no rerunning, skipping, or loosening a flaky test. Change a test or regenerate a snapshot only when the task changes the behavior it checks, and list those files in your reply or PR. If a check still fails after 3 fix attempts, stop and report what fails, what you tried, and your best guess why.

## Tests

1. Add a test only for behavior the task adds or changes, or to reproduce a bug you fixed. Not for coverage or to show work. Prefer fast in-process tests at the module or handler boundary and extend existing test files; do not add slow E2E, browser, or full-stack tests unless the task specifically requires one.
2. A test states what the task asked so breaking that behavior makes it fail. No tests that mirror the implementation or check only mocks, getters, constructors, or the framework.
3. One-off checks are scratch commands, deleted afterwards, not tests.
4. Where a property exists (round-trip, old versus new output, an invariant that must never break), check the property instead of adding examples.

## Docs

1. No new doc files (overviews, design notes, summaries) unless the user asks. Plans, progress notes, and verification reports go in your reply or the PR instead.
2. Write only what the code cannot show: how to install, run, and use the project, why a non-obvious choice was made, and constraints from outside the code. Never directory layouts, per-file descriptions, call flows, or lists of types and functions. Agents read the code faster, and such docs go stale and mislead them.
3. When your change makes part of a doc wrong (usage, options, setup), fix it in the same change.

## Git

1. Never push directly to the default branch. Branch from the latest default branch for independent work, from an open PR branch for stacked (dependent) work, or reuse the existing branch when continuing a PR. Do not wait on an open PR before starting the next branch.
2. Never discard uncommitted work. Commit only the task's changes. Ask before force-pushing.
3. When opening or updating a PR, keep the description short: what changed, what you ran to verify it and what you saw, what you did not check and why, and any tests or config you changed.

## Theory and open problems

1. On design, algorithmic, modeling, optimization, stability, numerical, or architectural problems, first apply the established theory of the problem's own domain. That is the baseline, not the contribution. This section does not apply to routine plumbing or CRUD.
2. Then go beyond the domain. Look anywhere in mathematics or physics for theory this domain does not normally reach for and that could restructure the problem rather than tune it. Choose by structure, not subject matter: identify the problem's objects and the maps between them, its symmetries, invariants and conserved quantities, constraints, scales, and randomness, then ask which theory studies that structure, in whatever field it lives. Present the strongest candidates in your reply or PR.
3. A result you cite needs no proof. Mathematics you derived yourself and the design rests on is unverified until a proof assistant (Lean 4, or the one the repo already uses) checks the claim itself, not a weaker variant, with no `sorry`, `admit`, or new axiom. Where none is installed, say so and report the claim as unverified.
4. Where theory runs out: if no exact formulation is available or tractable, ship a principled approximation when it produces a measurable gain, and state its gap and limits in your reply or PR. What still cannot be solved because the needed theory does not exist (an unproven guarantee, a missing tractable formulation, a foundational limit that no current theory closes) is an open problem: file it to this repo's GitHub Issues with the command below. Never file bugs, tuning issues, engineering or compute constraints, or gaps you have not checked against existing theory. Filing is write-only: never list, read, or search existing `[Open Problem]` issues during normal tasks (ordinary issues are unaffected), and duplicates are fine, since frequency signals priority.
    ```bash
    gh issue create --title "[Open Problem] <domain>: <concise title>" --body-file - <<'EOF'
    ## Problem
    <Formal statement and its discipline.>

    ## Where it applies
    <Subsystem, bottleneck, and what solving it unlocks.>

    ## What was tried and where theory breaks
    <Theories checked, the exact assumption that fails or result that is missing, and any approximation shipped.>

    ## Success criteria
    <Properties, bounds, or invariants a valid solution must satisfy.>
    EOF
    ```
    Keep the formulation self-contained and abstract (omit secrets, customer data, and unnecessary proprietary internals), and cite the issue URL in your reply or PR. If `gh issue create` is refused (some cloud agent sessions allow only the REST API), send the same title and body with `gh api repos/{owner}/{repo}/issues -f title="<title>" -F body=@-`. If no issue can be created, include the formatted entry and command in your reply or PR instead of a repo file.
<!-- END lim_agent -->

## Architecture lock

`tools/kerf-layers/architecture.lock` holds how the workspace is built: its crates, which
crate names which, which modules of another crate a crate's code reaches, which modules of an
engine crate name each other, every source file under a crate's `src` and its build script,
how long the files past 800 lines of code are, how many lints each crate excuses, and the
lints and clippy settings the workspace turns on. The tree may have no more than the lock
holds, or CI fails. Tests are not read (`#[cfg(test)]`, `tests/`, `benches/`, `examples/`),
and of the editor's crates only that they exist. Check before you push, in seconds and with
nothing else built:

```bash
cargo test -q -p kerf-layers
```

1. A feature goes where its kind already lives. Before adding a module, a cache, a registry,
   a reader or writer of a format, or a second function that answers a question the engine
   already answers, find the one that exists and extend it. The engine's backends and oracles
   are installed in `kerf_engine::init_unified_backends()`: clippy refuses a call that
   installs one anywhere else, and excusing it there is a line of the lock.
2. Where the tree has more, the check names each thing and why it matters. Undo what the task
   did not set out to add. Only what the task itself is to add is taken, one line to a
   command, with `cargo run -q -p kerf-layers -- accept '<line>'`, and every line taken is
   listed in your reply or PR. Never edit the lock by hand, and never take a line to get a
   pass: that is weakening a check.
3. Where the tree has less or has only moved (a module gone, a long file shorter, a file at a
   new path), nothing fails. Run `cargo run -q -p kerf-layers -- tighten` and commit the lock
   with the change, so that what was given up is not left for a later change to take.
4. A file past 800 lines of code is held to the length it has, with 24 lines of room for a
   fix. To add more, move a part of it into a module right under it: the parts are not new
   while together they hold no more than the file gave up.
5. A conflict in the lock is settled by taking the base branch's lock, then `tighten`, then
   `accept` for each line the change itself adds.

## Editor

`apps/kerf-editor` and `apps/kerf-editor/crates/*` are members of the root Cargo workspace,
so workspace-wide `cargo` commands cover them too (`-p kerf-editor` builds the desktop app).
To launch, drive, or screenshot the editor in a real window, follow
`.agents/skills/run-kerf-editor/SKILL.md`.

## Home folder

Find a person's home folder with `kerf_paths::home()`, their `~/.kerf` with
`kerf_paths::user_dir()`, Kerf's cache folder with `kerf_paths::cache_dir()` and its crash
folder with `kerf_paths::crash_dir()`, never by reading `HOME`: Windows sets none, so code
that reads it finds nothing there. A font folder that each system places by its own rule
may name `HOME` in its macOS and Linux branches.

## Motion UI

Before adding or changing UI animation in `apps/kerf-editor`, read
`apps/kerf-editor/MOTION_UI.md`. Keep its scenes table current in the same change,
and put new durations and distances in `theme::motion` (`apps/kerf-editor/crates/editor_ui/src/theme.rs`).
