#!/usr/bin/env bash
# SA-AD-18's sandboxed run wrapper for the scene-validator image: no network egress, no Linux
# capabilities, an immutable root filesystem, resource/wall-clock bounds, and a mount topology
# reduced to exactly one read-only file -- a copy of the scene under validation. Nothing else is mounted:
# not the texture directory, not an output directory, and (this is load-bearing, not an
# omission) no manifest/corpus artifact directory. SA-AD-9 scopes the manifest+corpus artifact to
# the agent side only; a scene-validator run has no legitimate reason to read or write it.
set -euo pipefail

usage() {
  cat >&2 <<'USAGE'
Usage: run-sandboxed.sh <scene-file.scala> [--image <tag>] [--expect-dsl-revision <hex>]
       run-sandboxed.sh --attest [--image <tag>]
       (the sandbox's own tests only: --test-only-no-vocabulary, after either form)

Runs `menger.tools.SceneValidator` against <scene-file.scala> inside the SA-AD-18 sandbox.

  --image <tag>      Image to run (default: menger-scene-validator:latest -- see build.sh).
  --expect-dsl-revision <hex>
                     Refuse (tag `refused`, exit 2, nothing run) unless the image's
                     `menger.dsl-content-revision` label is <hex> (the manifest's contentRevision): the caller's DSL and
                     the image's must be the same build (usability review 2026-10, F99).

--attest prints one JSON line saying how this script runs its container (sandbox, network,
root file system, image, image digest, and `scene_vocabulary`: "on" or "off") and starts nothing:
the scene agent asserts it instead of trusting the script's name (menger-scene-agent#58;
contracts/process-result.json, launcherAttestation).

--test-only-no-vocabulary  TEST ONLY, never for a scene an agent wrote: turns off the validator's
                     compile-time check of the symbols a scene references (menger#135), so that the
                     hostile scenes of the sandbox's own tests (docker/scene-validator/hostile)
                     reach the container they test. Warns on stderr; `--attest` reports
                     `scene_vocabulary: off`. The validator inside the container reads
                     MENGER_SCENE_VOCABULARY, which this script sets to on or off on every run:
                     a variable in the caller's environment is not passed on.

Prints SceneValidator's tagged JSON result (ok | compile-errors | lint-findings | refused) to
stdout. Exit codes mirror the validator's own: 0 for `ok`, 1 for a scene defect
(compile-errors/lint-findings), 2 for `refused` -- including a usage error, as the validator's
own (contracts/process-result.json). A run killed by the wall-clock timeout below exits 124
with no JSON -- callers should treat "no valid JSON on stdout" as its own failure mode, not
just a non-zero exit. The validator's own time limit (100 s) is below that one: a scene that
keeps the validation from ending gets a `refused` result with exit 2, not a 124 (menger#137).
What the container prints is passed back up to 16 MiB of each of stdout and stderr (a marker line
says where stderr was cut; a result document that does not fit is `refused`), and the container
has a deadline of its own, for the case that this script is killed (menger#140).
USAGE
  refuse "run-sandboxed.sh: usage error (see stderr)"
}

# shellcheck source=refused-result.sh
. "$(dirname "$(readlink -f "$0")")/refused-result.sh"   # refuse <message>: tagged JSON, exit 2
# shellcheck source=attestation.sh
. "$(dirname "$(readlink -f "$0")")/attestation.sh"      # containment_flags, attestation
# shellcheck source=output-cap.sh
. "$(dirname "$(readlink -f "$0")")/output-cap.sh"       # OUTPUT_LIMIT_BYTES, run_capped

# Review round 1 findings, both fixed here: no resource/time bounds on the sandboxed process
# (a pathological or adversarial generated scene could hang or exhaust the host), and the
# scene's *entire parent directory* was mounted read-only rather than just the one file
# (any sibling file in that directory was readable from inside the sandbox, and could be
# copied into a writable --output mount -- an exfiltration path that doesn't need network
# egress at all, so --network none alone didn't close it).
#
# Review round 2 findings, fixed here:
#   - `--textures` and `--output` are gone. Nothing consumed either: SceneValidator reads only
#     the scene file and writes only stdout. `--output` was a writable destination and
#     `--textures` a whole-directory mount, together reopening the very exfiltration shape the
#     single-file scene mount was introduced to close. The story that needs them re-adds them,
#     with the same read-only single-file discipline.
#   - `--gpus all` is gone. The image's own code path never touches the CUDA/OptiX bridge, so
#     handing untrusted generated code full device access bought nothing.
#   - The vendored seccomp profile is gone. It was Docker's stock default.json verbatim (428
#     syscalls, `socket`/`connect`/`execve`/`ptrace` all allowed), so `--security-opt seccomp=`
#     pointed at it was byte-identical in effect to passing nothing at all, while reading as a
#     control that existed. The real containment is enumerated below.
#   - `timeout` no longer wraps only the docker *client*. See the teardown block.
TIMEOUT_SECONDS="${SCENE_VALIDATOR_TIMEOUT:-120}"
MEMORY_LIMIT="${SCENE_VALIDATOR_MEMORY:-2g}"
CPU_LIMIT="${SCENE_VALIDATOR_CPUS:-2}"
PIDS_LIMIT="${SCENE_VALIDATOR_PIDS_LIMIT:-256}"

containment_flags "$MEMORY_LIMIT" "$CPU_LIMIT" "$PIDS_LIMIT" rw,noexec,nosuid,size=256m
# More than the host's `timeout` below, which ends a run itself: this is the deadline of a run
# whose wrapper was killed with SIGKILL (the agent's own timeout, an OOM kill), which no trap
# survives. The image's entrypoint (container-deadline.sh) kills the validator then, and --init
# lets the container end with it, instead of a container with its whole budget running on.
CONTAINER_DEADLINE_GRACE_SECONDS=15
# --ipc none: the JVM needs no SysV or POSIX shared memory with anything. The RLIMIT_NPROC counts
# the processes of the container's uid on the whole host, not in the container: the limit equals
# --pids-limit, which is the stricter one wherever the uid has no other processes.
CONTAINMENT+=(
  --ipc none
  --ulimit "nproc=$PIDS_LIMIT:$PIDS_LIMIT"
  -e "MENGER_DEADLINE_SECONDS=$((TIMEOUT_SECONDS + CONTAINER_DEADLINE_GRACE_SECONDS))"
)
IMAGE_TAG="menger-scene-validator:latest"

# The compile-time check of the symbols a scene references (menger#135) is on, and the container
# is always told so explicitly, so that nothing the caller's environment or the image sets can
# change it: the variable the container reads is set from here and from nowhere else. The only way
# to turn it off is the flag below, which the sandbox's own tests pass (hostile scenes must reach
# the container to be contained) and nothing else does; it warns on stderr and `--attest` reports it.
SCENE_VOCABULARY=on
TEST_ONLY_NO_VOCABULARY=--test-only-no-vocabulary

turn_vocabulary_off() {
  SCENE_VOCABULARY=off
  echo "WARNING: $TEST_ONLY_NO_VOCABULARY: the scene vocabulary check is OFF; for the sandbox's own tests only" >&2
}

# `--attest`: say how the container below is run (the very CONTAINMENT array), start nothing.
if [ "${1:-}" = "--attest" ]; then
  shift
  while [ $# -gt 0 ]; do
    case "$1" in
      --image) IMAGE_TAG="${2:?--image needs a tag}"; shift 2 ;;
      "$TEST_ONLY_NO_VOCABULARY") turn_vocabulary_off; shift ;;
      *) echo "--attest takes only --image <tag> and $TEST_ONLY_NO_VOCABULARY" >&2; usage ;;
    esac
  done
  ATTESTATION_EXTRA="$(printf ', "scene_vocabulary": "%s"' "$SCENE_VOCABULARY")"
  attestation "$IMAGE_TAG" "${CONTAINMENT[@]}"
  exit 0
fi

# Review round 2: `-h`/`--help` was handled in the option loop below, but never reached it --
# the first positional was consumed as the scene file unconditionally, so `--help` reported
# "Scene file not found: --help". Any leading flag is a usage error, not a filename.
[ $# -ge 1 ] || usage
case "$1" in
  -h|--help) usage ;;
  -*) echo "Expected a scene file, got option: $1" >&2; usage ;;
esac

SCENE_FILE="$1"; shift
EXPECTED_DSL_REVISION=""

while [ $# -gt 0 ]; do
  case "$1" in
    --image)    IMAGE_TAG="${2:?--image needs a tag}"; shift 2 ;;
    --expect-dsl-revision)
      EXPECTED_DSL_REVISION="${2:?--expect-dsl-revision needs a revision}"; shift 2 ;;
    "$TEST_ONLY_NO_VOCABULARY") turn_vocabulary_off; shift ;;
    -h|--help)  usage ;;
    *) echo "Unknown argument: $1" >&2; usage ;;
  esac
done

[ -f "$SCENE_FILE" ] || refuse "Scene file not found: $SCENE_FILE"
# `-f` and the daemon's bind mount both follow a link, so a symlinked scene file would validate
# (and echo, as compiler diagnostics) some other file than the one named (menger#142).
[ ! -L "$SCENE_FILE" ] || refuse "Scene file may not be a symlink: $SCENE_FILE"

# F99: the image's version label is the app version, unchanged within a sprint, so a stale
# image (re-tagged by CI from older sources) passed for current. build.sh labels the image with
# the sha256 of the manifest it was built with; a caller holding a different manifest gets a
# refusal it can show as is, instead of validating against an older DSL.
if [ -n "$EXPECTED_DSL_REVISION" ]; then
  IMAGE_DSL_REVISION="$(docker inspect -f '{{index .Config.Labels "menger.dsl-content-revision"}}' \
    "$IMAGE_TAG" 2>/dev/null || true)"
  if [ "$IMAGE_DSL_REVISION" != "$EXPECTED_DSL_REVISION" ]; then
    refuse "validator image $IMAGE_TAG was built from a different DSL manifest (image: ${IMAGE_DSL_REVISION:-<no label>}, caller: $EXPECTED_DSL_REVISION); rebuild it: menger/docker/scene-validator/build.sh"
  fi
fi

# The directory is resolved (`pwd -P`): a symlinked ancestor (/home -> /var/home, /tmp on macOS)
# is followed, and what is copied and mounted below is the file at its real path. Only a
# symlinked scene file itself is refused (above); the copy below closes the swap window.
SCENE_DIR="$(cd "$(dirname "$SCENE_FILE")" && pwd -P)"
SCENE_FILE_ABS="$SCENE_DIR/$(basename "$SCENE_FILE")"
SCENE_BASENAME="$(basename "$SCENE_FILE")"

# Review round 2: `--mount` takes a comma-separated key=value list, so a path containing `,`
# or `=` is silently split into bogus mount options rather than mounting the file. Reject it
# with a real message instead.
case "$SCENE_FILE_ABS" in
  *,*|*=*) refuse "Scene path may not contain ',' or '=': $SCENE_FILE_ABS" ;;
esac

# --- Containment (SA-AD-18) -----------------------------------------------------------------
# The flags below are spelled once, in attestation.sh's containment_flags (the CONTAINMENT array
# the `docker run` gets and `--attest` reports); what each one is for:
#   --pull never                        never implicitly fetch $IMAGE_TAG over the network if
#                                        it's not already cached locally -- `docker run` alone
#                                        would pull it via the *daemon's* own network access,
#                                        which happens before --network none applies to the
#                                        container being started, so an unbuilt/mistyped image
#                                        tag fails loudly instead of silently reaching out
#   --network none                      no egress (SA-AD-2: the renderer already needs none --
#                                        this is the enforcement, not a new constraint)
#   --memory / --cpus / --pids-limit    bounds a pathological or adversarial generated scene
#                                        (an infinite loop or huge allocation in a val
#                                        initializer, a fork bomb) to a fixed resource budget
#                                        instead of being able to exhaust the host
#   --security-opt no-new-privileges    blocks setuid/setgid privilege escalation
#   --cap-drop ALL                      no Linux capabilities beyond the unprivileged default
#   --read-only + tmpfs /tmp            root filesystem is immutable; SceneCompiler's
#                                        Files.createTempDirectory("menger-scene-") writes to
#                                        java.io.tmpdir (/tmp), which is the one writable path
#   single read-only bind mount         a copy of the scene file, made after the checks, and
#                                        nothing else
#   (the image additionally runs as a non-root user -- see Dockerfile's USER)
#
# Wall-clock teardown (review round 2): `timeout --signal=KILL ... docker run` sent SIGKILL to
# the docker *client*, which the containerd-supervised container outlives -- so a hung
# compile kept its memory, CPUs and PID budget indefinitely, exactly the outcome the bound
# exists to prevent, while the header claimed otherwise. The container now gets a name, the
# client is backgrounded, and the trap kills the container itself.
CONTAINER_NAME="menger-scene-validator-$$-$(date +%s)"

# The validator's stdout is held back until it is checked (verify_single_result below).
STDOUT_FILE="$(mktemp)"
SCENE_COPY_DIR="$(mktemp -d)"

cleanup() {
  docker kill "$CONTAINER_NAME" >/dev/null 2>&1 || true
  docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
  rm -f "$STDOUT_FILE"
  [ -z "$SCENE_COPY_DIR" ] || rm -rf "$SCENE_COPY_DIR"
}
trap cleanup EXIT INT TERM

# The container gets a copy, made once after the checks above: a file swapped for a link, or a
# directory for a symlink, between those checks and the bind mount cannot change what is mounted.
# Only a regular file is copied (a FIFO swapped in would hang `cp`, hence also the timeout), and
# `cp -P` copies a link as a link, which the test below then refuses.
SCENE_COPY="$SCENE_COPY_DIR/$SCENE_BASENAME"
{ [ -f "$SCENE_FILE_ABS" ] && [ ! -L "$SCENE_FILE_ABS" ]; } || \
  refuse "Scene file must be a regular file, not a link or a pipe: $SCENE_FILE"
timeout 10 cp -P -- "$SCENE_FILE_ABS" "$SCENE_COPY" 2>/dev/null || \
  refuse "Scene file could not be copied: $SCENE_FILE"
{ [ -f "$SCENE_COPY" ] && [ ! -L "$SCENE_COPY" ]; } || \
  refuse "Scene file may not be a symlink: $SCENE_FILE"
chmod 444 "$SCENE_COPY"

# What the container prints passes through a cap (output-cap.sh): its stdout into STDOUT_FILE, its
# stderr to ours, each cut at OUTPUT_LIMIT_BYTES with a marker.
mkdir "$SCENE_COPY_DIR/capture"
set +e
run_capped "$SCENE_COPY_DIR/capture" "$STDOUT_FILE" \
  timeout --signal=TERM --kill-after=10s "${TIMEOUT_SECONDS}s" \
  docker run --rm \
  --name "$CONTAINER_NAME" \
  "${CONTAINMENT[@]}" \
  -e "MENGER_SCENE_VOCABULARY=$SCENE_VOCABULARY" \
  --mount "type=bind,source=$SCENE_COPY,target=/workspace/scene/$SCENE_BASENAME,readonly" \
  "$IMAGE_TAG" \
  "/workspace/scene/$SCENE_BASENAME"
STATUS=$?
set -e

# menger#137: the verdict is the validator's one document and its exit code, in agreement. A scene
# that gets a document onto the container's stdout by some other route (it runs next to the
# validator) leaves two documents, or a tag the exit code contradicts, and that is `refused`,
# never what the scene wrote. Only the validator's own exit codes are checked: a run killed from
# outside (124, 137) has no result to hold to it.
verify_single_result() {  # verify_single_result <stdout-file> <exit-status>: 0 if it holds
  python3 - "$1" "$2" "$TAG_EXIT_CODES" "$OUTPUT_LIMIT_BYTES" <<'PY'
import json, sys
path, status, table = sys.argv[1], int(sys.argv[2]), dict(p.split(":") for p in sys.argv[3].split())
limit = int(sys.argv[4])
with open(path, encoding="utf-8", errors="replace") as f:
    text = f.read(limit + 1)
try:
    document, end = json.JSONDecoder().raw_decode(text.lstrip())
    ok = (len(text) <= limit and text.lstrip()[end:].strip() == "" and isinstance(document, dict)
          and table.get(document.get("tag")) == str(status))
except ValueError:
    ok = False
sys.exit(0 if ok else 1)
PY
}

case "$STATUS" in
  0|1|2)
    verify_single_result "$STDOUT_FILE" "$STATUS" || \
      refuse "the validator's output is not exactly one result document that agrees with its exit status $STATUS (the scene wrote to the validator's output?)" ;;
esac
cat "$STDOUT_FILE"

# `timeout` reports 124 on expiry. cleanup() (via the EXIT trap) stops the container itself,
# which is what the client being killed never did.
exit $STATUS
