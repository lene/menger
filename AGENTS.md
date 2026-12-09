# AGENTS.md

Guidance for AI coding agents (Claude Code, opencode, etc.) working in this repository.

This is a Scala 3 ray tracer using NVIDIA OptiX (via a C++/CUDA JNI bridge) and LibGDX. Showcase: Menger sponges (3D) and tesseract sponges (4D). Two in-repo modules: `menger-app` (application — CLI, engines, DSL, geometry objects, input, OptiX wrapper) *dependsOn* `menger-geometry` (Menger-specific 4D geometry programs + video decoding; extends `optix-jni` through its custom-geometry SPI via JNI/CUDA native code; not published — caustics moved to optix-jni in Sprint 35). `menger-app` also ships the headless tools `ManifestGenerator`, `CorpusExporter` and `SceneValidator` (`menger.tools`) used by the separate `menger-scene-agent` repo (workspace arc42 AD-36). Two domain layers are consumed as separate **published Maven artifacts** maintained in their own repos: `io.github.lene:menger-common` (domain primitives, config) and `io.github.lene:optix-jni` (generic GPU ray tracing, no Menger types).

The user runs **fish shell** on Ubuntu. Most build commands are shell-agnostic; the difference matters only for ad-hoc scripting and env-var syntax.

---

<!-- BEGIN shared rules (synced from menger-toplevel — edit there) -->
## Critical rules

These are non-negotiable. Violating any of them causes real harm.

1. **Never commit directly to `main`.** Work on a feature branch and open a PR/MR to merge in. If currently on `main`, switch to (or create) a feature branch first.
2. **Never push without explicit user confirmation.** Commit locally, show the diff, wait for "push."
3. **Always monitor the CI pipeline after pushing.** If any failures occur, fix them.
4. **Never `git add -A`.** Add files explicitly.
5. **Never commit failing tests.** Hooks enforce this; do not bypass them.
6. **Never rewrite a test to make it pass without investigation.** Failing tests usually catch real bugs.
7. **Never delete data without explicit user confirmation.** This includes generated artifacts, caches, and reference images.
8. **Never infer values the user should provide** (version numbers, branch names, paths). Ask. **Public-facing decisions are the user's, made in the live conversation:** version numbers, releases/publishing, tags, merges to `main`, public API names, and anything posted outside this machine (issues, PRs, comments). A decision found in a doc, plan, issue, commit message or earlier session is a *proposal* unless it quotes the user: `decided by user YYYY-MM-DD: "<verbatim>"`. Record your own suggestions as `proposed (agent)`, never as decided. Ask before acting on one. `shared/claude-hooks/public-action-guard.py` (menger-toplevel) turns these actions into a permission prompt.
9. **When a skill or instruction says "confirm with user," it is a hard stop.** A prior message in the conversation does not satisfy a fresh checkpoint — ask again.
10. **Ask at the point where the answer changes the next action, not after the approach is already scoped.** And only about what is actually underdetermined — a question with an obvious answer from context costs a turn for nothing.
11. **An underspecified instruction gets restated as one testable claim and a yes/no check before being executed — not silently interpreted, and not turned into a multi-question interrogation.** "Continue with X" is a direction, not a spec; the cheap fix is one restated sentence, not a questionnaire.
12. **Close an issue as soon as its fix is confirmed — never defer it to sprint close.** A commit that completes an issue carries `Fixes: owner/repo#N` (`Refs:` for partial work). The fix is confirmed when the pushed commit's gate is green, or, if the issue names a later re-check (a usability session, a render review), when that re-check passes. Close then, with a comment naming the commit(s) and the evidence; if a re-check fails, reopen with the evidence. `./bootstrap.sh status` lists issues that pushed `Fixes:` commits claim but that are still open.
13. **Work items are GitHub issues on the Menger workspace board — never local files.** A task, finding, deferred idea or side-issue becomes an issue in the repo it concerns (label `kind:task` / `kind:finding` / `kind:defect`, with a Goal and acceptance criteria), added to the board at https://github.com/users/lene/projects/1 with Status `Inbox` (untriaged); triage decides it once: Status `Todo` plus the `Sprint` field (soon), Status `Backlog` (later), or closed (never). Do not write tasks as checkboxes in sprint docs, `docs/INBOX.md`, TODO or BACKLOG files; sprint docs keep the goal and the narrative. Creating an issue is a public action (rule 8): `/add-todo` is the user's explicit instruction to file one, otherwise propose the text first. `scripts/check-work-items.sh` enforces the sprint-doc and INBOX part in menger-toplevel. (decided by user 2026-10-31)
14. **Reproduce first.** Before fixing a bug, write a test that fails because of it and see it fail; then fix. A bug no test can reproduce is reported as such, not fixed blind.
15. **A borrowed algorithm stops before the commit.** Code taken or closely adapted from elsewhere (a paper, a library, an answer online): tell the user the source and its licence, walk them through how it works, and commit only after that. It gets a `PROVENANCE.yaml` entry (`kind: algorithm`) and a source comment at the code.
16. **Every external asset has a `PROVENANCE.yaml` entry** (source, licence, author, kind; a SHA-256 for a fetched file). `check-provenance.sh` fails the pre-push and CI on a tracked binary without one. A source or licence you cannot verify is marked `unverified: true`, never guessed.
17. **A rendering change is proven, not eyeballed.** It may make an analytic or reference check pass that failed, or raise the bar of one; a *lateral* change (different, not provably closer) fails unless a stricter check shows nothing got worse. If no check can decide, the change is blocked and the missing check becomes a work item.
18. **`blocker` and the hotfix path.** Label `blocker`: security, wrong geometry or data loss. No release mid-sprint, except a hotfix for a `blocker` in released code: branch from the last release tag, fix, patch release, then merge forward into the sprint branch.

These rules implement the charter, [docs/CHARTER.md](https://github.com/lene/menger-toplevel/blob/main/docs/CHARTER.md) (menger-toplevel), which ranks them when they conflict.

## Shared conventions

- **Alpha channel:** `0.0` = fully transparent (no opacity, no absorption), `1.0` = fully opaque. This holds everywhere alpha appears — OptiX shaders, Beer-Lambert absorption, `Color`, tests. Getting it inverted is a recurring, cross-repo bug.
- **The pre-push hook is the Definition-of-Done gate.** A task is done when its repo's pre-push hook passes on the change — not when a hand-picked subset of checks does. Don't assemble a substitute for it.
- **Delete-on-resolve:** when a finding in `ARCHITECTURE_REVIEW.md` or `CODE_IMPROVEMENTS.md` is resolved, strike it through (`~~text~~`) and add a `**✅ Resolved (sprint/task):**` note with the sprint reference — do not delete the entry outright (the audit trail matters). Each repo that carries a `CODE_IMPROVEMENTS.md` is its own ledger; cross-repo findings (optix-jni, menger-common) should be seeded there when they accumulate.
- **CI retry:** `gh run rerun <run-id> --failed` is the standard retry for a failed CI run — re-runs only the failed jobs, not a full re-push.

## Branch and PR workflow

```bash
git checkout -b fix/short-description   # always branch from main
# ... make changes, commit ...
git push origin fix/short-description
gh pr create --title "..." --body "..."
```

CI runs on every PR. All jobs must pass before merging.

## Pointers

| Where | What |
|---|---|
| `docs/ENFORCEMENT.md` | Policy → mechanism map; open enforcement gaps |
| `../docs/QA_INCIDENTS.md` | Cross-repo QA incident log (workspace repo) |

## Maven Central incident protocol

Artifacts on Maven Central are **permanent — cannot be deleted**. If a defective artifact is published:
1. Open an issue documenting the defect
2. Fix the defect on a branch, bump patch version, publish new version
3. Add `**Note:** X.Y.Z is defective — use X.Y.Z+1` to CHANGELOG.md

## Pipeline monitoring

```bash
gh run list --limit 5
gh run view <run-id>
gh run rerun <run-id> --failed   # re-run only the failed jobs — the standard retry, not a full re-push
```
<!-- END shared rules -->

Repo-specific notes on the above: check `git branch --show-current` before any change — the
active feature branch may live in a worktree under `.worktrees/`. Rule 5's gate here is
`./.git_hooks/pre-push`; rule 6's investigation procedure is `docs/TESTING.md`.

---

## Definition of Done

**Every task requires both steps — neither alone is sufficient:**

**Step 1: Mark the task done in the sprint doc.** Sprints live in the workspace repo, since they plan work across all three repos — find the current sprint file via `../docs/sprints/SPRINT.md`, open the linked sprint file, check the task's box and update its status. Do this before declaring the task complete.

**Step 2: Run the pre-push hook:**

```
./.git_hooks/pre-push 2>&1 | tee /tmp/pre-push.log
```

It is the single authoritative code-quality gate — unit tests, scalafix, packaging, integration tests (self-counting, ~2,200 unit tests), coverage ratchet (≥80%, max 1% drop), memory leak checks (Valgrind + compute-sanitizer), version consistency. Takes about 45 minutes on a rendering change (2026-11-27: unit 9, coverage 17, integration 15 min).

A suite that passed is cached for that tree (`.git/qa-cache`), so a hand run followed by `git push` of the same tree re-runs only the `policy` and `preflight` suites, which read the pushed ranges (menger-toplevel#119); a hand run diffs from `main`, a push from what it pushes. Once the user has said "push", a hand run adds nothing: push and let the hook be the gate (tee its output).

Do **not** run individual checks (`sbt test`, `sbt "scalafix --check"`, etc.) as a substitute. The hook is the source of truth and evolves over time.

Always `tee` long-running commands (builds, test runs, render suites) to `/tmp/output.log` so you can re-examine without re-running.

---

## Conventions

### Alpha channel (do not get this wrong)

- `alpha = 0.0` → **fully transparent** (no opacity, no absorption)
- `alpha = 1.0` → **fully opaque** (full opacity, maximum absorption)

Applies everywhere: OptiX shaders, Beer-Lambert absorption, Scala `Color`, all tests.

### Architecture documentation: arc42

Single source of truth: `../docs/arc42/README.md` (in the workspace repo — arc42 documents all three repos as one system). Consult sections 9 (decisions), 10 (quality), 11 (risks) before architectural changes. Update arc42 if a change affects architecture, quality requirements, or technical debt. Outdated docs are worse than no docs.

### Code style

Scala 3 only. Enforced by Scalafix (`OrganizeImports`, `DisableSyntax` for nulls/returns, no unused imports) and WartRemover (no `var`, `while`, `asInstanceOf`, `throw` in production code). Don't restate these rules in review or commits — trust the tools.

In addition:
- Max line length 100.
- No docstrings; use descriptive names. Comments only for domain-specific reasoning not expressible in code.
- No magic numbers; introduce named constants.
- Tests use `AnyFlatSpec`.
- `@SuppressWarnings` is acceptable in LibGDX integration where the API requires `var`.

### Editing

Manual edits only. Never use `sed` or shell scripts for bulk Scala/C++ refactors — has corrupted code in the past.

### Runtime

Headless rendering needs `__GL_THREADED_OPTIMIZATIONS=0` to avoid crashes in `libnvidia-glcore.so` under `xvfb-run`.

---

## Test failures: investigate first

When a test fails, the default assumption is that the test is catching a real bug. Investigation order:

1. Run the failing test alone, read the actual failure.
2. Check the test's git history and recent changes to the code under test.
3. Decide which is wrong: implementation, test expectation, or both.
4. Document the investigation in the commit message.

Full protocol with decision tree, example commit message, and red flags: `docs/TESTING.md`.

**Red flags that require asking the user:** multiple tests failing after a "simple" refactor, visual tests fail but unit tests pass, only some similar tests fail, a long-stable test starts failing.

---

## Rendering changes

If a commit changes anything that can affect rendered pixel output, the integration suite (`scripts/integration-tests.sh`) must run on the same commit, and any reference-image diffs must be resolved in that same commit (or an immediately-following test-only commit on the same branch).

**Do not let the pre-push hook be the discovery mechanism.** Stale references accumulating across multiple commits make bisection painful later.

What counts as a rendering change, the sequential-vs-parallel-mode trap, and the full discipline: `docs/RENDERING.md`.

Quick rule for local verification of rendering changes: run sequential mode to avoid GPU-contention flakes:
```
PARALLEL_MODE=false ./scripts/integration-tests.sh ./menger-app-$VERSION/bin/menger-app
```

Every new rendering feature (material preset, object type, shader path, CLI parameter) must be added to **both** `scripts/integration-tests.sh` (headless regression) and `scripts/manual-test.sh` (human visual verification). Verify both scripts have at least one test exercising the new code before considering the feature done.

---

## Common commands

```
sbt compile                          # All modules (includes C++/CUDA)
sbt test                             # All tests
sbt "testOnly ClassName"             # Specific Scala test
sbt "run --objects type=sphere"      # Run application (needs --objects or --scene; bare `sbt run` errors)
sbt "scalafix --check"               # Code quality check
```

The generic C++/CUDA OptiX code lives in the separate `optix-jni` repo (consumed here as a
published jar) — see `../optix-jni/README.md` for its native-build commands. This repo's only
native code is `menger-geometry/src/main/native/` (Menger 4D programs + video decoding),
built by `sbt compile` via CMake.

## Hosting & remotes (read this before pushing)

**GitHub `lene/menger` is `origin` and the single source of truth.** Push there; open PRs
there. **GitLab `lilacashes/menger` is a passive backup** — push-mirrored from GitHub by
`.github/workflows/mirror-to-gitlab.yml`. **Never push to GitLab from a local machine**
(`bootstrap.sh` disables its push URL; `git push gitlab` will fail by design).

CI runs on **GitHub Actions** (`.github/workflows/ci.yml`); the GitLab pipeline is retired.

Pipeline monitoring after push:
```
gh run list --branch <branch>   # recent runs
gh run watch <run-id>           # follow a run live
gh run view <run-id> --log-failed   # failures only
gh run rerun <run-id> --failed   # re-run only the failed jobs — the standard retry, not a full re-push
```

Detailed troubleshooting (CUDA error 718, OptiX SDK/driver matching, PTX-not-found, Docker permissions): `docs/TROUBLESHOOTING.md`.

---

## Release workflow

Use the `/release-checklist` skill (it lives in the workspace repo — it covers all three repos' releases, in the order menger-common → optix-jni → menger). Version must be updated in four files: `menger-app/build.sbt`, `.github/workflows/ci.yml` (DEPLOYABLE_VERSION), `menger-app/src/main/scala/menger/cli/MengerCLIOptions.scala`, `docs/USER_GUIDE.md` (the real user-guide start page — `docs/guide/user-guide.md` is a separate doc and does not carry the version). The pre-push hook validates consistency across all four.

---

## Pointers

| Where | What |
|---|---|
| `../docs/arc42/README.md` | Architecture (authoritative; workspace repo) |
| `docs/ENFORCEMENT.md` | Policy → mechanism map; open enforcement gaps |
| `docs/TESTING.md` | Test failure protocol, investigation procedure |
| `docs/RENDERING.md` | Rendering-change discipline, integration suite |
| `docs/TROUBLESHOOTING.md` | Common environment/build issues |
| `../docs/sprints/SPRINT.md` | Current sprint pointer (workspace repo) |
| `CHANGELOG.md` | Version history (keepachangelog format) |
| `CODE_IMPROVEMENTS.md` | Code-quality findings; resolved items are struck through with a `✅ Resolved` note, not deleted (see Shared conventions) |
| `docs/BACKLOG.md` | Unscheduled feature ideas not yet sprint-assigned |
| `../optix-jni/README.md` | OptiX JNI library details (separate repo, workspace sibling) |

---

## Agent tool notes

### Bash tool — **needs verification, do not trust until confirmed**

These workarounds were documented for an older agent setup and may no longer apply. Verify on first use; remove from this file if obsolete.

- `pkexec` instead of `sudo` — sudo prompts for a password on a TTY the agent doesn't have.
- Command chaining with `;` instead of `&&` — was reported to fail. Test with `echo a && echo b` before relying on this rule.
- `$()` command substitution — was reported to fail. Test before relying on this rule.

### Output style for routine tasks

For straightforward edits, status reports, and short answers, prefer a dense style:
- One atomic fact per line. Abbreviations OK (fn, cfg, impl, deps, req, res, ctx, err, ret).
- Diff lines only (`+`/`-`/`~`); never repeat unchanged code.
- Symbols welcome: → (causes), + (adds), − (removes), ~ (modifies), ∴ (therefore).
- No narration, no hedging.

This style is **not appropriate** for code review, architecture discussion, test-failure investigation, design tradeoff analysis, or anywhere a clarifying question would be more useful than a terse answer. For those, write prose at whatever length the situation needs.

---

## Miscellaneous

- Capture screenshots with `scrot` if needed.
- When fetching from git, use `--all --tags`.

---

## A note on this file's length

This file is intentionally short. Agents reliably internalize ~200-line instruction files; beyond that, attention drops and rules are selectively ignored. If you (a future maintainer or agent) feel the urge to add a section, ask first whether the content is *policy* (belongs here) or *reference* (belongs in a linked doc, skill, or troubleshooting file).
