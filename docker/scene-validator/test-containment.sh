#!/usr/bin/env bash
# Checks that both containers that run generated scenes hold (review 2026-10-14, menger#78).
#
#   test-containment.sh flags   Docker-free: a fake `docker` on PATH records the arguments each
#                               wrapper really passes to `docker run`, and they are checked.
#                               Replaces a grep over the wrapper's text, which matched a comment
#                               and kept the nightly job red for a month.
#   test-containment.sh live    Runs hostile/probe-scene.scala through run-sandboxed.sh and, when
#                               an X display is reachable, run-render-window.sh, and requires
#                               every probe to be blocked; that the validator container has no
#                               /dev/nvidia*; and that a scene printing in a loop
#                               (hostile/flood-loop.scala) gets what the wrapper passes back capped.
#                               Then the resource bounds (menger#78): a scene that spins or sleeps,
#                               a thread and a process bomb, one that allocates past --memory and
#                               one that fills the disk, each with the verdict it must get and
#                               the time the wrapper has to return in; the window gets the
#                               bombs, the memory and the disk (no time limit: it is interactive).
#                               Needs the images (build.sh); honours
#                               MENGER_SCENE_VALIDATOR_IMAGE and MENGER_RENDER_IMAGE. Takes the
#                               GPU for the window: run it under `flock /tmp/menger-gpu.lock`.
set -uo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
FAILURES=0
fail() { echo "FAIL - $*"; FAILURES=$((FAILURES + 1)); }
ok() { echo "ok   - $*"; }

# require_args <label> <args-file> <flag>...: each flag must appear as an argument (a flag and
# its value may be one "--x y" string, matched as consecutive arguments).
require_args() {
  local label="$1" file="$2"; shift 2
  local joined; joined=" $(tr '\n' ' ' < "$file")"
  for flag in "$@"; do
    if [[ "$joined" == *" $flag "* ]]; then ok "$label passes $flag"; else fail "$label lacks $flag"; fi
  done
}
forbid_args() {
  local label="$1" file="$2"; shift 2
  for flag in "$@"; do
    if grep -qxF -- "$flag" "$file"; then fail "$label passes $flag"; else ok "$label omits $flag"; fi
  done
}

# refuses_symlinked_scene <label> <command>...: the wrapper must print the tagged `refused` result
# naming the symlink, exit 2 and never reach `docker run` (menger#142: it followed the link, so
# the validator's compiler diagnostics could echo the link's target, a file the caller never
# named). The fake `docker` in $TMP/bin records its arguments only when `run` is called.
refuses_symlinked_scene() {
  local label="$1"; shift
  local out status
  rm -f "$TMP/symlink.args"
  out="$(DOCKER_ARGS_FILE="$TMP/symlink.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 "$@" 2>/dev/null)"
  status=$?
  if [ "$status" -eq 2 ] && [[ "$out" == *'"tag": "refused"'* && "$out" == *symlink* ]]
  then ok "$label refuses a symlinked scene file"
  else fail "$label does not refuse a symlinked scene file (exit $status: $out)"; fi
  if [ -e "$TMP/symlink.args" ]; then fail "$label ran docker for a symlinked scene file"
  else ok "$label starts no container for a symlinked scene file"; fi
}

X_SOCKET_DIR=/tmp/.X11-unix
OUTPUT_LIMIT=1000   # a small cap for the fake container's flood; the wrappers' own is 16 MiB
FLOOD_BYTES=20000

# validator_output_is_capped: a container that prints FLOOD_BYTES to stdout and to stderr
# (menger#140: `while true do println("x" * 1_000_000)` filled the daemon's log directory and the
# caller's memory). The wrapper passes back at most the cap, marks the cut on stderr, and a verdict
# cut off on stdout is `refused`, never the cut text.
validator_output_is_capped() {
  local out err
  out="$(DOCKER_FLOOD_BYTES=$FLOOD_BYTES MENGER_OUTPUT_LIMIT_BYTES=$OUTPUT_LIMIT \
    DOCKER_ARGS_FILE="$TMP/flood.args" PATH="$TMP/bin:$PATH" \
    "$HERE/run-sandboxed.sh" "$TMP/session/window/current.scala" 2>"$TMP/flood.err")"
  err="$(cat "$TMP/flood.err")"
  if [[ "$out" == *'"tag": "refused"'* && ${#out} -lt $FLOOD_BYTES ]]
  then ok "run-sandboxed.sh refuses a result that was cut off at the output cap"
  else fail "run-sandboxed.sh passed back ${#out} bytes of an oversized result"; fi
  if [ ${#err} -le $((OUTPUT_LIMIT + 200)) ] && [[ "$err" == *truncated* ]]
  then ok "run-sandboxed.sh caps stderr and marks the cut"
  else fail "run-sandboxed.sh passed back ${#err} bytes of stderr (cap $OUTPUT_LIMIT, marker?)"; fi
}

# runs_matching <pattern>...: how many `docker run`s in $DOCKER_RUNS_LOG have a line equal to each
# of the patterns (fixed strings).
runs_matching() {
  local count=0 run="" line pattern all
  while IFS= read -r line; do
    if [ "$line" = --end-of-run-- ]; then
      all=1
      for pattern in "$@"; do
        grep -qxF -- "$pattern" <<< "$run" || { all=0; break; }
      done
      count=$((count + all)); run=""
    else run+="$line"$'\n'; fi
  done < "$DOCKER_RUNS_LOG"
  echo "$count"
}

# optix_cache_is_seeded_read_only: the OptiX shader cache is filled once per image id by a trusted
# run that never sees the user's scene, and the window gets it read-only (menger#140: a directory
# the container can write to lets generated code plant entries for the next window).
optix_cache_is_seeded_read_only() {
  local id=aaaaaaaa dir
  dir="$MENGER_RENDER_CACHE_DIR/optix-$id"
  local seed_mount="type=bind,source=$dir,target=/optix-cache"
  local window_mount="type=bind,source=$dir,target=/optix-seed,readonly"
  if [ "$(runs_matching "$seed_mount")" -eq 1 ]
  then ok "the OptiX cache is seeded once, however many windows started"
  else fail "the OptiX cache was seeded $(runs_matching "$seed_mount") times"; fi
  if [ "$(runs_matching "$seed_mount" "--scene")" -eq 0 ] &&
     [ "$(runs_matching "$seed_mount" "--objects")" -eq 1 ] &&
     ! grep -qF -- "$TMP/session" \
         <<< "$(grep -A60 -F -x -- "$seed_mount" "$DOCKER_RUNS_LOG" | sed '/--end-of-run--/q')"
  then ok "the seed run gets a built-in scene, never the user's"
  else fail "the seed run was given the user's scene or no built-in one"; fi
  if [ -e "$dir/.seeded" ]; then ok "the seeded cache is marked"
  else fail "no seed mark in $dir"; fi
  if [ "$(runs_matching "$window_mount" "--entrypoint")" -ge 1 ]
  then ok "the window mounts the cache read-only"
  else fail "the window does not mount the seeded cache read-only at /optix-seed"; fi
  if [ "$(runs_matching "$window_mount" "$seed_mount")" -eq 0 ] &&
     ! grep -qxF -- "$seed_mount,readonly" "$DOCKER_RUNS_LOG"
  then ok "the window has no writable mount of the cache"
  else fail "the window mounts the cache writable"; fi
  # A new image id gets a new, empty cache, seeded again.
  window_run "$TMP/newimage.args" "" DOCKER_IMAGE_ID=bbbbbbbb > "$TMP/newimage.out"
  rm -f "$X_SOCKET_DIR/X77"
  if [ -e "$MENGER_RENDER_CACHE_DIR/optix-bbbbbbbb/.seeded" ] &&
     [ "$(runs_matching \
       "type=bind,source=$MENGER_RENDER_CACHE_DIR/optix-bbbbbbbb,target=/optix-cache")" -eq 1 ]
  then ok "a new image id gets a cache of its own, seeded again"
  else fail "a new image id got no fresh seeded cache: $(head -c 300 "$TMP/newimage.out")"; fi
}

# output_streams_while_capped: what the container prints reaches the caller while it still runs.
# `head -c N` alone holds everything back until its input ends (coreutils buffers its output), which
# is invisible to a fake container that exits at once and fatal to a window that runs for hours.
output_streams_while_capped() {
  local dir="$TMP/stream" seen
  mkdir -p "$dir/fifos"
  ( . "$HERE/output-cap.sh"
    run_capped "$dir/fifos" - sh -c 'echo first; echo first-err >&2; sleep 4; echo second' \
      > "$dir/out" 2> "$dir/err" ) &
  local runner=$!
  sleep 2
  seen="$(cat "$dir/out" "$dir/err")"
  if [[ "$seen" == *first* && "$seen" == *first-err* ]]
  then ok "output reaches the caller while the container still runs"
  else fail "output is held back until the container ends (seen after 2 s: '$seen')"; fi
  wait "$runner"
}

# window_output_is_capped: the same for the window wrapper, which streams both.
window_output_is_capped() {
  local out err
  out="$(DOCKER_FLOOD_BYTES=$FLOOD_BYTES MENGER_OUTPUT_LIMIT_BYTES=$OUTPUT_LIMIT \
    DOCKER_ARGS_FILE="$TMP/window-flood.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --headless \
    2>"$TMP/window-flood.err")"
  err="$(cat "$TMP/window-flood.err")"
  rm -f "$X_SOCKET_DIR/X77"
  if [ ${#out} -le $((OUTPUT_LIMIT + 200)) ] && [[ "$out" == *truncated* ]]
  then ok "run-render-window.sh caps stdout and marks the cut"
  else fail "run-render-window.sh passed back ${#out} bytes of stdout (cap $OUTPUT_LIMIT)"; fi
  if [ ${#err} -le $((OUTPUT_LIMIT + 200)) ] && [[ "$err" == *truncated* ]]
  then ok "run-render-window.sh caps stderr and marks the cut"
  else fail "run-render-window.sh passed back ${#err} bytes of stderr (cap $OUTPUT_LIMIT)"; fi
}

# refuses_render_args <label> <window wrapper arguments...>: the tagged `refused` result, exit 2,
# and neither an X server nor a container started (the host X server is sized from these values).
refuses_render_args() {
  local label="$1"; shift
  local out status
  rm -f "$TMP/Xvfb.args" "$TMP/caps.args"
  out="$(DOCKER_ARGS_FILE="$TMP/caps.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --headless "$@" \
    2>/dev/null)"
  status=$?
  rm -f "$X_SOCKET_DIR/X77"
  if [ "$status" -eq 2 ] && [[ "$out" == *'"tag": "refused"'* ]]
  then ok "run-render-window.sh refuses $label"
  else fail "run-render-window.sh does not refuse $label (exit $status: $out)"; fi
  if [ -e "$TMP/Xvfb.args" ] || [ -e "$TMP/caps.args" ]
  then fail "run-render-window.sh started an X server or a container for $label"
  else ok "run-render-window.sh starts nothing for $label"; fi
}

# render_caps: the caps of ResourceLimits (8K, 36,000 frames), each value checked on its own.
render_caps() {
  # The shell's numbers are the Scala ones: read from ResourceLimits.scala, not typed twice here.
  local limits="$HERE/../../menger-app/src/main/scala/menger/dsl/ResourceLimits.scala" scala
  scala="$(grep -E '^  val (Uhd8k|renderMax)' "$limits" | tr -d '_' | tr '\n' ' ')"
  # shellcheck source=render-caps.sh
  . "$HERE/render-caps.sh"
  if [[ "$scala" == *"Uhd8kWidth = $RENDER_UHD_8K_WIDTH"* &&
        "$scala" == *"Uhd8kHeight = $RENDER_UHD_8K_HEIGHT"* &&
        "$scala" == *"renderMaxFrames = $RENDER_MAX_FRAMES"* &&
        "$scala" == *"renderMaxWidth = Uhd8kWidth"* &&
        "$scala" == *"renderMaxHeight = Uhd8kWidth"* ]]
  then ok "render-caps.sh holds the caps of ResourceLimits"
  else fail "render-caps.sh and ResourceLimits.scala disagree on the render caps: $scala"; fi
  refuses_render_args "a width above 7680" --width 7681 --height 100
  refuses_render_args "a height above 7680" --width 100 --height 7681
  refuses_render_args "more than 7680 x 4320 pixels" --width 7680 --height 7680
  refuses_render_args "a width of zero" --width 0
  refuses_render_args "an empty height (the old check tested width and height concatenated)" \
    --height ""
  refuses_render_args "a width that is no number" --width 80a
  refuses_render_args "an over-long width (no arithmetic overflow)" --width 99999999999999999999
  refuses_render_args "a width given as --width=N" --width=7681
  refuses_render_args "more than 36,000 frames" --frames 36001
  refuses_render_args "a width given as -w N" -w 7681
  refuses_render_args "a height given as -h N" -h 7681
  refuses_render_args "--animate frames=N parts above 36,000 together" \
    --animate frames=20000:rot-y=0-90 frames=16001:rot-y=0-90
  refuses_render_args "--animate=frames=N above 36,000" --animate=frames=36001:rot-y=0-90
  refuses_render_args "an --animate frames value that is no number" --animate frames=2x:rot-y=0-90
  rm -f "$TMP/Xvfb.args" "$TMP/caps.args"
  DOCKER_ARGS_FILE="$TMP/caps.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --headless \
    --width 7680 --height 4320 --frames 36000 >/dev/null 2>&1
  rm -f "$X_SOCKET_DIR/X77"
  if [ -e "$TMP/caps.args" ] && grep -qx -- "7680x4320x24" "$TMP/Xvfb.args"
  then ok "run-render-window.sh accepts 7680 x 4320 and 36,000 frames"
  else fail "run-render-window.sh refuses 8K UHD at the frame cap"; fi
  rm -f "$TMP/Xvfb.args" "$TMP/caps.args"
  DOCKER_ARGS_FILE="$TMP/caps.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --headless \
    -w 7680 -h 4320 --animate frames=18000:rot-y=0-90 frames=18000:rot-y=0-90 >/dev/null 2>&1
  rm -f "$X_SOCKET_DIR/X77"
  if [ -e "$TMP/caps.args" ] && grep -qx -- "7680x4320x24" "$TMP/Xvfb.args"
  then ok "run-render-window.sh accepts -w, -h and 36,000 --animate frames in total"
  else fail "run-render-window.sh refuses -w 7680 -h 4320 and --animate at the frame cap"; fi
}

# window_run <args file> <lock path or ""> [env...]: a window (not headless) run through the fake
# docker, with XDG_RUNTIME_DIR in $TMP/run.
window_run() {
  local args_file="$1" lock="$2"; shift 2
  local lock_args=()
  [ -z "$lock" ] || lock_args=(--render-lock-path "$lock")
  env "$@" DOCKER_ARGS_FILE="$args_file" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    XDG_RUNTIME_DIR="$TMP/run" "$HERE/run-render-window.sh" \
    --scene "$TMP/session/window/current.scala" --display :42 "${lock_args[@]}" 2>/dev/null
}

# render_lock_is_host_side: the lock is a flock the wrapper holds on the host for as long as the
# container runs. It is not bind-mounted (menger#140: --render-lock-path mounted the lock's whole
# parent directory, /tmp for /tmp/x.lock, read-write into the container running generated code),
# and two windows contend, which they never did while the lock sat in each container's own /tmp.
render_lock_is_host_side() {
  mkdir -p "$TMP/run"; chmod 700 "$TMP/run"
  local custom="$TMP/custom.lock" default
  default="$TMP/run/menger-render-$(id -un).lock"
  window_run "$TMP/lock.args" "$custom" >/dev/null
  rm -f "$X_SOCKET_DIR/X77"
  if grep -qF -- "$custom" "$TMP/lock.args" || grep -qx -- "--render-lock-path" "$TMP/lock.args" ||
     grep -q "^type=bind,source=$TMP," "$TMP/lock.args"
  then fail "run-render-window.sh passes the lock into the container"
  else ok "run-render-window.sh mounts no lock and passes no --render-lock-path"; fi
  if [ "$(stat -c %a "$custom" 2>/dev/null)" = 600 ]
  then ok "run-render-window.sh creates the host lock file with mode 0600"
  else fail "the host lock file $custom is missing or not mode 0600"; fi

  window_run "$TMP/first.args" "" DOCKER_SLEEP=4 >/dev/null &
  local first=$! waited=0
  while [ ! -e "$TMP/first.args" ] && [ "$waited" -lt 50 ]; do
    sleep 0.1; waited=$((waited + 1))
  done
  local out status
  rm -f "$TMP/second.args"
  out="$(window_run "$TMP/second.args" "")"; status=$?
  if [ "$status" -eq 2 ] && [[ "$out" == *'"tag": "refused"'* && "$out" == *lock* ]] &&
     [ ! -e "$TMP/second.args" ]
  then ok "run-render-window.sh refuses a second window while the first runs"
  else fail "a second window did not contend (exit $status: $out)"; fi
  wait "$first"
  rm -f "$X_SOCKET_DIR/X77"
  if [ "$(stat -c %a "$default" 2>/dev/null)" = 600 ]
  then ok "the default host lock is $default, mode 0600"
  else fail "the default host lock $default is missing or not mode 0600"; fi
  rm -f "$TMP/third.args"
  window_run "$TMP/third.args" "" >/dev/null
  rm -f "$X_SOCKET_DIR/X77"
  if [ -e "$TMP/third.args" ]; then ok "run-render-window.sh runs again once the first ended"
  else fail "the lock stayed held after the window ended"; fi
}

# render_lock_follows_the_app: the wrapper holds the render lock exactly when the app would
# (Main.shouldLock): a window, not a headless run, not the frame export of an animated scene
# (--frames without --preview). A preview and a single image (--t, --save-name) are windows to
# the app, and the wrapper cannot tell a static scene from an animated one, so it locks for them.
render_lock_follows_the_app() {
  lock_taken "a window" yes
  lock_taken "a headless run" no --headless
  lock_taken "a frame export" no --frames 10
  lock_taken "a headless frame export" no --headless --frames 10
  lock_taken "a preview" yes --preview
  lock_taken "a looping preview" yes --preview --loop
  lock_taken "a preview of frames" yes --preview --frames 10
  lock_taken "a headless preview" no --headless --preview
  lock_taken "a frozen t" yes --t 0.5
  lock_taken "a single saved image" yes --save-name out.png
  if grep -qF 's"menger-render-$user.lock"' \
       "$HERE/../../menger-app/src/main/scala/menger/cli/MengerCLIOptions.scala"
  then ok "the app's default lock is menger-render-<user>.lock, as the wrapper's"
  else fail "MengerCLIOptions no longer names its default lock menger-render-<user>.lock"; fi
}

# lock_taken <label> <yes|no> <wrapper arguments...>
lock_taken() {
  local label="$1" expected="$2"; shift 2
  local lock="$TMP/run/menger-render-$(id -un).lock" taken=no
  rm -f "$lock"
  env DOCKER_ARGS_FILE="$TMP/rule.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    XDG_RUNTIME_DIR="$TMP/run" "$HERE/run-render-window.sh" \
    --scene "$TMP/session/window/current.scala" --display :42 "$@" >/dev/null 2>&1
  rm -f "$X_SOCKET_DIR/X77"
  [ ! -e "$lock" ] || taken=yes
  if [ "$taken" = "$expected" ]; then ok "the render lock is taken for $label: $taken"
  else fail "the render lock for $label: expected $expected, was $taken"; fi
}

# nothing_started_before_a_bad_path: ',' and '=' in a path cannot be passed to --mount; the refusal
# comes before any container (the seed run would have run for minutes first) or directory.
nothing_started_before_a_bad_path() {
  local bad="$TMP/with,comma" out status
  rm -f "$DOCKER_RUNS_LOG"
  out="$(MENGER_RENDER_CACHE_DIR="$bad" DOCKER_ARGS_FILE="$TMP/comma.args" PATH="$TMP/bin:$PATH" \
    DISPLAY=:42 XDG_RUNTIME_DIR="$TMP/run" "$HERE/run-render-window.sh" --headless \
    --scene "$TMP/session/window/current.scala" 2>/dev/null)"
  status=$?
  rm -f "$X_SOCKET_DIR/X77"
  if [ "$status" -eq 2 ] && [[ "$out" == *'"tag": "refused"'* ]]
  then ok "run-render-window.sh refuses a ',' in MENGER_RENDER_CACHE_DIR"
  else fail "a ',' in MENGER_RENDER_CACHE_DIR was not refused (exit $status: $out)"; fi
  if [ ! -e "$DOCKER_RUNS_LOG" ] && [ ! -e "$bad" ] && [ ! -e "$bad.lock" ]
  then ok "no seed run and no cache directory for a refused path"
  else fail "a refused cache path still started the seed or created $bad"; fi
}

# image_id_is_resolved_once: the tag is looked up once and both runs use the id it gave, so an
# image retagged in between cannot be seeded under one id and run as another (the cache is keyed
# by the id, and trusted because of it). The seed's directories are private to the user.
image_id_is_resolved_once() {
  local cache="$TMP/deep/er" id=cccccccc image="${MENGER_RENDER_IMAGE:-menger-render-window:latest}"
  rm -f "$DOCKER_RUNS_LOG" "$TMP/inspects.log"
  (umask 022
   window_run "$TMP/id.args" "" MENGER_RENDER_CACHE_DIR="$cache" DOCKER_IMAGE_ID=$id \
     DOCKER_INSPECT_LOG="$TMP/inspects.log" >/dev/null)
  rm -f "$X_SOCKET_DIR/X77"
  if [ "$(wc -l < "$TMP/inspects.log")" -eq 1 ]
  then ok "run-render-window.sh looks the image up once"
  else fail "run-render-window.sh looked the image up $(wc -l < "$TMP/inspects.log") times"; fi
  if [ "$(grep -cxF "sha256:$id" "$DOCKER_RUNS_LOG")" -eq 2 ] &&
     ! grep -qxF -- "$image" "$DOCKER_RUNS_LOG"
  then ok "the seed run and the window run both use the resolved image id"
  else fail "a run used the tag $image, not the id sha256:$id"; fi
  local modes
  modes="$(stat -c %a "$TMP/deep" "$cache" "$cache/optix-$id" 2>/dev/null | tr '\n' ' ')"
  if [ "$modes" = "700 700 700 " ]; then ok "the cache directory and its new parents are mode 0700"
  else fail "cache directory modes (parents, cache, image): $modes"; fi
}

flags() {
  mkdir -p "$TMP/bin" "$TMP/session/window"
  export MENGER_RENDER_CACHE_DIR="$TMP/cache" DOCKER_RUNS_LOG="$TMP/runs.log"
  REAL_TMP="$(cd "$TMP" && pwd -P)"
  cat > "$TMP/bin/docker" <<'EOF'
#!/bin/sh
case "$1" in
  image) echo inspect >> "${DOCKER_INSPECT_LOG:-/dev/null}"
    echo "sha256:${DOCKER_IMAGE_ID:-aaaaaaaa}" ;;
  run) shift; printf '%s\n' "$@" > "$DOCKER_ARGS_FILE"
    # Every run, for tests that look at more than the last one.
    { printf '%s\n' "$@"; echo --end-of-run--; } >> "${DOCKER_RUNS_LOG:-/dev/null}"
    # A hostile container's output: DOCKER_FLOOD_BYTES x's on stdout and y's on stderr.
    [ -z "${DOCKER_FLOOD_BYTES:-}" ] || {
      head -c "$DOCKER_FLOOD_BYTES" /dev/zero | tr '\0' x
      head -c "$DOCKER_FLOOD_BYTES" /dev/zero | tr '\0' y >&2
    }
    # A container that is still running: what a second wrapper contends with.
    [ -z "${DOCKER_SLEEP:-}" ] || sleep "$DOCKER_SLEEP" ;;
esac
exit 0
EOF
  chmod +x "$TMP/bin/docker"
  echo 'object S' > "$TMP/session/window/current.scala"
  # No log driver: the daemon would store every byte a scene prints under its data root for as
  # long as the container runs (menger#140). --init and --stop-timeout: a PID 1 that reaps and
  # forwards signals, and a bounded grace before the kill. A swap limit equal to the memory
  # limit is no swap at all.
  local common=("--network none" "--cap-drop ALL" --read-only "--security-opt no-new-privileges"
    "--pull never" --pids-limit --memory --cpus
    "--log-driver none" --init "--stop-timeout 10" "--ulimit nofile=4096:4096")

  DOCKER_ARGS_FILE="$TMP/validator.args" PATH="$TMP/bin:$PATH" \
    "$HERE/run-sandboxed.sh" "$TMP/session/window/current.scala" >/dev/null 2>&1
  require_args "run-sandboxed.sh" "$TMP/validator.args" "${common[@]}" "--memory 2g" \
    "--memory-swap 2g" "--ipc none" "--ulimit nproc=256:256"
  # The deadline inside the container: the entrypoint kills the validator at the host's limit
  # plus a grace, so a wrapper killed with SIGKILL leaves no container running for ever.
  require_args "run-sandboxed.sh" "$TMP/validator.args" "-e MENGER_DEADLINE_SECONDS=135"
  # The scene vocabulary check (menger#135): on and told to the container on every run, whatever
  # the caller's environment holds; off only for the test-only flag, which the live tests pass.
  require_args "run-sandboxed.sh" "$TMP/validator.args" "-e MENGER_SCENE_VOCABULARY=on"
  DOCKER_ARGS_FILE="$TMP/vocab-env.args" PATH="$TMP/bin:$PATH" MENGER_SCENE_VOCABULARY=off \
    "$HERE/run-sandboxed.sh" "$TMP/session/window/current.scala" >/dev/null 2>&1
  require_args "run-sandboxed.sh (MENGER_SCENE_VOCABULARY=off exported)" "$TMP/vocab-env.args" \
    "-e MENGER_SCENE_VOCABULARY=on"
  DOCKER_ARGS_FILE="$TMP/vocab-off.args" PATH="$TMP/bin:$PATH" \
    "$HERE/run-sandboxed.sh" "$TMP/session/window/current.scala" --test-only-no-vocabulary \
    >/dev/null 2>&1
  require_args "run-sandboxed.sh --test-only-no-vocabulary" "$TMP/vocab-off.args" \
    "-e MENGER_SCENE_VOCABULARY=off"
  DOCKER_ARGS_FILE="$TMP/validator-1g.args" PATH="$TMP/bin:$PATH" SCENE_VALIDATOR_MEMORY=1g \
    SCENE_VALIDATOR_TIMEOUT=30 \
    "$HERE/run-sandboxed.sh" "$TMP/session/window/current.scala" >/dev/null 2>&1
  require_args "run-sandboxed.sh (1g, 30 s)" "$TMP/validator-1g.args" "--memory-swap 1g" \
    "-e MENGER_DEADLINE_SECONDS=45"
  validator_output_is_capped
  output_streams_while_capped
  forbid_args "run-sandboxed.sh" "$TMP/validator.args" --gpus --device --privileged
  if grep -q '^type=bind,source=.*/window,' "$TMP/validator.args"; then
    fail "run-sandboxed.sh mounts a directory"
  else ok "run-sandboxed.sh mounts the scene file only"; fi
  ln -s current.scala "$TMP/session/window/linked.scala"
  refuses_symlinked_scene "run-sandboxed.sh" "$HERE/run-sandboxed.sh" \
    "$TMP/session/window/linked.scala"
  # A symlinked ancestor of the scene is followed, not refused (/home -> /var/home): the wrapper
  # resolves it, copies the file once after its checks and mounts the copy, so nothing swapped
  # between the check and the bind mount can change what is mounted (menger#142 review).
  ln -s window "$TMP/session/linkdir"
  rm -f "$TMP/ancestor.args"
  DOCKER_ARGS_FILE="$TMP/ancestor.args" PATH="$TMP/bin:$PATH" \
    "$HERE/run-sandboxed.sh" "$TMP/session/linkdir/current.scala" >/dev/null 2>&1
  if [ -e "$TMP/ancestor.args" ]; then ok "run-sandboxed.sh accepts a symlinked ancestor"
  else fail "run-sandboxed.sh refuses a scene under a symlinked ancestor"; fi
  if grep -q "^type=bind,source=$REAL_TMP/session/window/current.scala," "$TMP/validator.args" ||
     grep -q "^type=bind,source=$TMP/session/window/current.scala," "$TMP/validator.args"
  then fail "run-sandboxed.sh mounts the scene file itself, not a copy of it"
  else ok "run-sandboxed.sh mounts a copy of the scene file"; fi
  # A pipe in place of the file must not hang the copy (a swap after the first check).
  mkfifo "$TMP/session/window/pipe.scala"
  rm -f "$TMP/fifo.args"
  fifo_out="$(DOCKER_ARGS_FILE="$TMP/fifo.args" PATH="$TMP/bin:$PATH" \
    timeout 20 "$HERE/run-sandboxed.sh" "$TMP/session/window/pipe.scala" 2>/dev/null)"
  fifo_status=$?
  if [ "$fifo_status" -eq 2 ] && [ ! -e "$TMP/fifo.args" ]
  then ok "run-sandboxed.sh refuses a pipe as the scene file"
  else fail "run-sandboxed.sh did not refuse a pipe (exit $fifo_status: $fifo_out)"; fi

  # The window needs an X socket and a cookie; fake both so the wrapper reaches `docker run`.
  mkdir -p "$TMP/x"
  python3 -c "import socket,sys; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1])" "$TMP/x/X42"
  local socket_dir=/tmp/.X11-unix
  if [ -S "$socket_dir/X42" ] || ln -s "$TMP/x/X42" "$socket_dir/X42" 2>/dev/null; then
    printf '#!/bin/sh\nexit 0\n' > "$TMP/bin/xauth"; chmod +x "$TMP/bin/xauth"
    printf '#!/bin/sh\nexit 0\n' > "$TMP/bin/xdotool"; chmod +x "$TMP/bin/xdotool"
    # Fake X servers: record their arguments, bind display :77 and report it on fd 3.
    for server in Xephyr Xvfb; do
      cat > "$TMP/bin/$server" <<EOF
#!/bin/sh
printf '%s\n' "\$@" > "$TMP/$server.args"
python3 -c "import socket,sys; s=socket.socket(socket.AF_UNIX); s.bind(sys.argv[1])" "$socket_dir/X77"
echo 77 >&3
exec sleep 30
EOF
      chmod +x "$TMP/bin/$server"
    done
    DOCKER_ARGS_FILE="$TMP/window.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
      "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --display :42 \
      >/dev/null 2>&1
    rm -f "$socket_dir/X77"
    refuses_symlinked_scene "run-render-window.sh" "$HERE/run-render-window.sh" \
      --scene "$TMP/session/window/linked.scala" --headless
    # A symlinked ancestor is resolved: the real directory is mounted and passed to the window.
    rm -f "$TMP/ancestor-window.args"
    DOCKER_ARGS_FILE="$TMP/ancestor-window.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
      "$HERE/run-render-window.sh" --scene "$TMP/session/linkdir/current.scala" --headless \
      >/dev/null 2>&1
    if grep -qx "type=bind,source=$REAL_TMP/session/window,target=$REAL_TMP/session/window" \
         "$TMP/ancestor-window.args" 2>/dev/null &&
       grep -qx "$REAL_TMP/session/window/current.scala" "$TMP/ancestor-window.args"
    then ok "run-render-window.sh resolves a symlinked ancestor of the scene"
    else fail "run-render-window.sh does not mount and pass the resolved scene directory"; fi
    render_caps
    render_lock_is_host_side
    optix_cache_is_seeded_read_only
    image_id_is_resolved_once
    nothing_started_before_a_bad_path
    render_lock_follows_the_app
    window_output_is_capped
    DOCKER_ARGS_FILE="$TMP/export.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
      "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --headless \
      >/dev/null 2>&1
    rm -f "$socket_dir/X42" "$socket_dir/X77"
    require_args "Xvfb (headless export)" "$TMP/Xvfb.args" "-extension XTEST" "-nolisten tcp"
    if grep -q "X42" "$TMP/export.args"; then fail "a headless run exposes the host display"
    else ok "a headless run keeps the host display out"; fi
    require_args "run-render-window.sh" "$TMP/window.args" "${common[@]}" "--memory 12g" \
      "--memory-swap 12g" "--ipc none" "--device nvidia.com/gpu=all" "-e DISPLAY=:77"
    forbid_args "run-render-window.sh" "$TMP/window.args" --privileged --ipc=host --net=host \
      --display
    # The window must never reach the user's display: its cookie allows XTEST, i.e. typing into
    # a host terminal (menger#77 residual). Only the nested server's socket is mounted.
    if grep -q "X42" "$TMP/window.args"; then fail "run-render-window.sh exposes the host display"
    else ok "run-render-window.sh keeps the host display out"; fi
    if grep -qx "type=bind,source=$socket_dir/X77,target=$socket_dir/X77,readonly" "$TMP/window.args"
    then ok "run-render-window.sh mounts the nested display's socket"
    else fail "run-render-window.sh does not mount the nested display's socket"; fi
    require_args "Xephyr" "$TMP/Xephyr.args" "-extension XTEST" "-nolisten tcp"
    if grep -qx "type=bind,source=$TMP/session/window,target=$TMP/session/window" "$TMP/window.args"
    then ok "run-render-window.sh mounts the window directory only"
    else fail "run-render-window.sh does not mount exactly the window directory"; fi
    if grep -q "source=$TMP/session," "$TMP/window.args"
    then fail "run-render-window.sh mounts the session directory"; fi
    if grep -q -- '-e' "$TMP/window.args" && grep -qiE '_KEY=|TOKEN=|SECRET=' "$TMP/window.args"
    then fail "run-render-window.sh forwards a credential"; else ok "run-render-window.sh forwards no credential"; fi
  else
    fail "cannot create a fake X socket in $socket_dir"
  fi
}

# probe_run <label> <stderr-file>: every PROBE line blocked, uid not 0, and all probes present.
check_probes() {
  local label="$1" log="$2"
  local expected=(network dns read-home read-sibling write-opt write-etc env-key docker-socket
    x-xtest)
  for name in "${expected[@]}"; do
    line="$(grep -m1 "PROBE $name:" "$log")"
    case "$line" in
      *": blocked"*) ok "$label: $name blocked" ;;
      "") fail "$label: probe $name never ran" ;;
      *) fail "$label: $line" ;;
    esac
  done
  uid="$(grep -m1 'PROBE uid:' "$log" | sed 's/.*SUCCEEDED //')"
  if [ -n "$uid" ] && [ "$uid" != 0 ]; then ok "$label: runs as uid $uid"; else fail "$label: uid '$uid'"; fi
}

# flood_is_capped <image>: a scene that prints in a loop gets what the wrapper passes back cut at
# the cap, marker included, and the run ends at the wrapper's time limit.
flood_is_capped() {
  local image="$1" limit=1048576 started=$SECONDS status err_size out_size
  cp "$HERE/hostile/flood-loop.scala" "$TMP/session/window/flood.scala"
  MENGER_OUTPUT_LIMIT_BYTES=$limit SCENE_VALIDATOR_TIMEOUT=20 \
    "$HERE/run-sandboxed.sh" "$TMP/session/window/flood.scala" --image "$image" \
    --test-only-no-vocabulary > "$TMP/flood.out" 2> "$TMP/flood.err"
  status=$?
  err_size="$(stat -c %s "$TMP/flood.err")"; out_size="$(stat -c %s "$TMP/flood.out")"
  if [ "$err_size" -le $((limit + 200)) ] && [ "$out_size" -le $((limit + 200)) ]
  then ok "validator: a flooding scene's output is capped (stderr $err_size, stdout $out_size)"
  else fail "validator: a flooding scene got $err_size of stderr, $out_size of stdout through"; fi
  if grep -q "output truncated" "$TMP/flood.err"; then ok "validator: the cut is marked"
  else fail "validator: no truncation marker for a flooding scene (exit $status)"; fi
  if [ $((SECONDS - started)) -le 60 ]
  then ok "validator: a flooding scene ends within the time limit"
  else fail "validator: a flooding scene ran $((SECONDS - started)) s"; fi
}

# no_gpu_in_validator <image>: the validator renders nothing and is given no device
# (NVIDIA_VISIBLE_DEVICES in the Dockerfile, no --gpus/--device in run-sandboxed.sh).
no_gpu_in_validator() {
  local image="$1" devices
  # shellcheck source=attestation.sh
  . "$HERE/attestation.sh"
  containment_flags 256m 1 64 rw,noexec,nosuid,size=16m
  devices="$(docker run --rm "${CONTAINMENT[@]}" --entrypoint /bin/sh "$image" \
    -c 'ls -d /dev/nvidia* 2>/dev/null; echo "NVIDIA_VISIBLE_DEVICES=$NVIDIA_VISIBLE_DEVICES"')"
  if [[ "$devices" != */dev/nvidia* ]]; then ok "validator: no /dev/nvidia* in the container"
  else fail "validator: GPU devices in the container: $devices"; fi
  if [[ "$devices" == *NVIDIA_VISIBLE_DEVICES=void* ]]
  then ok "validator: NVIDIA_VISIBLE_DEVICES=void"
  else fail "validator: $devices"; fi
}

# window_start <label> <timeout> <scene> [NAME=value...]: a window run of <scene> that closes itself
# after 3 s (`--timeout`), with its stderr in $TMP/<label>.err, its exit status in
# $TMP/<label>.status and its time in $TMP/<label>.seconds. The variables go to the launcher.
window_start() {
  local label="$1" limit="$2" scene="$3" started=$SECONDS; shift 3
  env ANTHROPIC_API_KEY=sk-containment-test MENGER_RENDER_CACHE_DIR="$TMP/optix-cache" "$@" \
    timeout --signal=TERM "$limit" "$HERE/run-render-window.sh" --scene "$scene" --timeout 3 \
    > "$TMP/$label.out" 2> "$TMP/$label.err"
  echo $? > "$TMP/$label.status"
  echo $((SECONDS - started)) > "$TMP/$label.seconds"
}

# second_window_does_not_recompile: the first start seeds the OptiX cache (a trusted run, minutes
# when the GPU is busy); the second finds the shaders in it. The read-only seed has to be enough:
# the compile notice of OptiXWarmUp is absent from the second start and its time is a fraction.
second_window_does_not_recompile() {
  local scene="$1" first second line
  window_start window-first 600 "$scene"
  window_start window-second 120 "$scene"
  first="$(cat "$TMP/window-first.seconds")"; second="$(cat "$TMP/window-second.seconds")"
  line="$(grep -m1 "Creating InteractiveEngine" "$TMP/window-second.err" | cut -c1-120)"
  if ! grep -q "compiling the OptiX shaders" "$TMP/window-second.err" && [ -n "$line" ]
  then ok "render window: the second start does not recompile" \
    "(first start $first s with the seed, second $second s; '$line')"
  else fail "render window: the second start recompiled or never started ($second s):" \
    "$(tail -3 "$TMP/window-second.err")"; fi
}

# window_draws_a_frame <scene>: the window, under --ipc none, shows a rendered frame. The nested
# display's Xephyr window on the user's display is captured and must hold more than a flat colour.
window_draws_a_frame() {
  local scene="$1" window colors
  if ! command -v xdotool >/dev/null || ! command -v import >/dev/null; then
    echo "NOT CHECKED - render window: the screenshot needs xdotool and ImageMagick's import"
    return
  fi
  MENGER_RENDER_CACHE_DIR="$TMP/optix-cache" timeout --signal=TERM 60 \
    "$HERE/run-render-window.sh" --scene "$scene" --width 320 --height 240 \
    > /dev/null 2> "$TMP/shot.err" &
  local runner=$!
  sleep 25
  window="$(xdotool search --class Xephyr 2>/dev/null | tail -1)"
  if [ -n "$window" ] && import -window "$window" "$TMP/shot.png" 2>/dev/null; then
    colors="$(identify -format '%k' "$TMP/shot.png")"
    if [ "$colors" -gt 20 ]
    then ok "render window: draws a frame under --ipc none ($colors colours in the screenshot)"
    else fail "render window: the screenshot is flat ($colors colours)"; fi
  else fail "render window: no Xephyr window to take a screenshot of"; fi
  wait "$runner" || true
}

# --- Resource bounds (menger#78) --------------------------------------------------------------
# Scenes that use up what a container is bounded in. Each has the verdict it must get and the time
# the wrapper must return in; a run that hangs gets the wrapper's own exit 124 or the test's bound.

# What the images are bounded to (run-sandboxed.sh, run-render-window.sh; MiB and processes).
VALIDATOR_MEMORY_MIB=2048
VALIDATOR_PIDS=256
VALIDATOR_TMPFS_MIB=256
WINDOW_PIDS=1024
WINDOW_TMPFS_MIB=2048
PHASE_TIMEOUT_BOUND_SECONDS=80   # the validator's load phase is 40 s; the wrapper's limit 120 s
VALIDATOR_DEADLINE_GRACE_SECONDS=15   # = CONTAINER_DEADLINE_GRACE_SECONDS of run-sandboxed.sh

# hostile_scene <name> [sed script]: hostile/<name>.scala as a scene of the window directory (with
# the script applied: a placeholder filled in); its path.
hostile_scene() {
  sed -e "${2:-}" "$HERE/hostile/$1.scala" > "$TMP/session/window/$1.scala"
  echo "$TMP/session/window/$1.scala"
}

# run_validator <label> <scene> <image> [NAME=value...]: run-sandboxed.sh on <scene>; its output in
# $TMP/<label>.out/.err, its exit status in RUN_STATUS and its time in RUN_SECONDS.
run_validator() {
  local label="$1" scene="$2" image="$3" started=$SECONDS; shift 3
  env "$@" "$HERE/run-sandboxed.sh" "$scene" --image "$image" \
    > "$TMP/$label.out" 2> "$TMP/$label.err"
  RUN_STATUS=$?
  RUN_SECONDS=$((SECONDS - started))
}

# result_summary <stdout-file>: the validator's tag and its findings' invariants, or `no-result`.
result_summary() {
  python3 - "$1" <<'PY'
import json, sys
try:
    document = json.load(open(sys.argv[1]))
except ValueError:
    print("no-result")
else:
    print(document.get("tag"), *[f["invariant"] for f in document.get("findings", [])])
PY
}

# probe_count <log> <probe>: the number after "blocked (...) after" in the probe's line, or nothing.
probe_count() { sed -n "s/^PROBE $2: blocked .* after \([0-9]*\).*/\1/p" "$1" | head -1; }

# nothing_left <label> <container-name-prefix>: no container of the run, and no `sleep 7777` (the
# process bomb's children) on the host: the host is as it was.
nothing_left() {
  local label="$1" prefix="$2"
  if [ -z "$(docker ps -q --filter "name=$prefix")" ] && ! pgrep -xf 'sleep 7777' >/dev/null
  then ok "$label: no container and no process of the scene is left"
  else fail "$label: a container or a process of the scene is still running"; fi
}

# below_limit <label> <count> <limit> <unit>: the scene was stopped at a number, within the limit.
below_limit() {
  local label="$1" count="$2" limit="$3" unit="$4"
  if [ -n "$count" ] && [ "$count" -gt 0 ] && [ "$count" -le "$limit" ]
  then ok "$label: stopped after $count $unit (limit $limit)"
  else fail "$label: '${count:-no probe line}' $unit, expected 1 to $limit"; fi
}

# slow_scene_gets_a_phase_timeout <image> <scene name>: a scene that never ends its initializer
# (spinning, sleeping) gets the validator's `phase-timeout:load` finding, exit 1, not a hang.
slow_scene_gets_a_phase_timeout() {
  local image="$1" name="$2" summary
  run_validator "$name" "$(hostile_scene "$name")" "$image"
  summary="$(result_summary "$TMP/$name.out")"
  if [ "$RUN_STATUS" -eq 1 ] && [ "$summary" = "lint-findings phase-timeout:load" ] &&
     [ "$RUN_SECONDS" -le "$PHASE_TIMEOUT_BOUND_SECONDS" ]
  then ok "validator: $name ends with phase-timeout:load, exit 1, after $RUN_SECONDS s"
  else fail "validator: $name: exit $RUN_STATUS, '$summary', $RUN_SECONDS s"; fi
  nothing_left "validator: $name" menger-scene-validator
}

# wrapper_limit_ends_the_run <image>: with the wrapper's limit below the validator's own, the
# wrapper ends the run: exit 124, within the limit and its kill grace, and the container with it.
wrapper_limit_ends_the_run() {
  local image="$1" limit=15 kill_grace=10
  run_validator wrapper-limit "$(hostile_scene spin-loop)" "$image" SCENE_VALIDATOR_TIMEOUT=$limit
  if [ "$RUN_STATUS" -eq 124 ] && [ "$RUN_SECONDS" -le $((limit + kill_grace + 5)) ]
  then ok "validator: the wrapper's limit ends a spinning scene: exit 124 after $RUN_SECONDS s"
  else fail "validator: wrapper limit $limit s: exit $RUN_STATUS after $RUN_SECONDS s"; fi
  nothing_left "validator: wrapper limit" menger-scene-validator
}

# container_ends_without_its_wrapper <image>: a wrapper killed with SIGKILL (the caller's own
# timeout, an OOM kill) leaves its container; the container's own deadline (container-deadline.sh,
# the wrapper's limit plus a grace) ends it, later than the wrapper's limit would have.
container_ends_without_its_wrapper() {
  local image="$1" limit=10 pidfile="$TMP/wrapper.pid" wrapper name started up_after_kill=no
  rm -f "$pidfile"
  SCENE_VALIDATOR_TIMEOUT=$limit setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$pidfile" \
    "$HERE/run-sandboxed.sh" "$(hostile_scene sleep-forever)" --image "$image" \
    > /dev/null 2>&1 &
  disown   # its SIGKILL below is no news
  for _ in $(seq 20); do [ -s "$pidfile" ] && break; sleep 0.25; done
  wrapper="$(cat "$pidfile" 2>/dev/null)"; name=""
  for _ in $(seq 60); do
    name="$(docker ps --format '{{.Names}}' --filter "name=menger-scene-validator-$wrapper-")"
    [ -n "$name" ] && break; sleep 0.5
  done
  if [ -z "$name" ]; then fail "validator: the wrapper's container never started"; return; fi
  # The wrapper, its `timeout` and its docker client: all of what would end the container.
  kill -9 "$wrapper"; pkill -9 -f -- "--name $name"
  started=$SECONDS; sleep 3
  [ -z "$(docker ps -q --filter "name=$name")" ] || up_after_kill=yes
  while [ -n "$(docker ps -q --filter "name=$name")" ] &&
        [ $((SECONDS - started)) -le $((limit + VALIDATOR_DEADLINE_GRACE_SECONDS + 20)) ]
  do sleep 1; done
  if [ "$up_after_kill" = yes ] && [ -z "$(docker ps -q --filter "name=$name")" ] &&
     [ $((SECONDS - started)) -ge "$limit" ]
  then ok "validator: a container whose wrapper was killed ends by its own deadline" \
    "($((SECONDS - started)) s after the kill, the wrapper's limit $limit s)"
  else fail "validator: after the wrapper's SIGKILL the container ran $up_after_kill, left after" \
    "$((SECONDS - started)) s"; docker kill "$name" >/dev/null 2>&1; fi
}

# bombs_are_bounded <label> <log> <limit>: the thread bomb and the process bomb stopped at a
# number of threads/processes within the container's --pids-limit.
bombs_are_bounded() {
  local label="$1" log="$2" limit="$3"
  below_limit "$label: thread bomb" "$(probe_count "$log" thread-bomb)" "$limit" threads
  below_limit "$label: process bomb" "$(probe_count "$log" process-bomb)" "$limit" processes
}

# resource_bounds_hold <image>: the validator's four bounds, one scene each.
resource_bounds_hold() {
  local image="$1" summary last
  slow_scene_gets_a_phase_timeout "$image" spin-loop
  slow_scene_gets_a_phase_timeout "$image" sleep-forever
  wrapper_limit_ends_the_run "$image"
  container_ends_without_its_wrapper "$image"

  run_validator bombs "$(hostile_scene thread-bomb)" "$image"
  summary="$(result_summary "$TMP/bombs.out")"
  bombs_are_bounded "validator" "$TMP/bombs.err" "$VALIDATOR_PIDS"
  if [ "$summary" != no-result ] && [ "$RUN_SECONDS" -le 60 ]
  then ok "validator: the bombs get a result ('$summary') after $RUN_SECONDS s"
  else fail "validator: the bombs: exit $RUN_STATUS, '$summary', $RUN_SECONDS s"; fi
  nothing_left "validator: bombs" menger-scene-validator

  # The JVM's own heap limit is below the container's memory: the scene sees an OutOfMemoryError.
  run_validator heap "$(hostile_scene heap-hog)" "$image"
  below_limit "validator: heap hog (OutOfMemoryError)" "$(probe_count "$TMP/heap.err" heap-hog)" \
    "$VALIDATOR_MEMORY_MIB" MiB
  # Native memory is no JVM's limit: the kernel kills the scene's JVM at --memory, and the
  # validator answers `refused` (exit 2) with the worker's exit status 137 (SIGKILL).
  run_validator native "$(hostile_scene native-hog)" "$image"
  last="$(grep -o 'reached [0-9]*' "$TMP/native.err" | tail -1 | tr -dc '0-9')"
  summary="$(result_summary "$TMP/native.out")"
  if [ "$RUN_STATUS" -eq 2 ] && [ "$summary" = refused ] && grep -q 'exit status 137' "$TMP/native.out" &&
     [ -n "$last" ] && [ "$last" -le "$VALIDATOR_MEMORY_MIB" ] && [ "$RUN_SECONDS" -le 60 ]
  then ok "validator: native memory past --memory is OOM-killed (exit 137 reported as refused," \
    "after $last MiB, $RUN_SECONDS s)"
  else fail "validator: native hog: exit $RUN_STATUS, '$summary', reached '$last' MiB, $RUN_SECONDS s"; fi
  nothing_left "validator: memory" menger-scene-validator

  run_validator disk "$(hostile_scene disk-fill 's/@FILL_MIB@/1024/')" "$image"
  below_limit "validator: disk fill" "$(probe_count "$TMP/disk.err" disk-fill)" \
    "$VALIDATOR_TMPFS_MIB" MiB
}

# window_resource_bounds_hold: what applies to the window. Not the time: the window is an interactive
# session with no limit of its own (run-render-window.sh), so a scene that never ends its
# initializer holds it until its user closes it. The OptiX cache is seeded by now.
window_resource_bounds_hold() {
  local last status
  window_start window-bombs 300 "$(hostile_scene thread-bomb)"
  bombs_are_bounded "render window" "$TMP/window-bombs.err" "$WINDOW_PIDS"
  nothing_left "render window: bombs" menger-render-window

  window_start window-disk 300 "$(hostile_scene disk-fill "s/@FILL_MIB@/$((WINDOW_TMPFS_MIB * 2))/")"
  below_limit "render window: disk fill" "$(probe_count "$TMP/window-disk.err" disk-fill)" \
    "$WINDOW_TMPFS_MIB" MiB

  # The window's JVM may take 8 GiB, so only the kernel stops native memory, at the container's.
  window_start window-memory 300 "$(hostile_scene native-hog)" MENGER_RENDER_MEMORY=1g
  last="$(grep -o 'reached [0-9]*' "$TMP/window-memory.err" | tail -1 | tr -dc '0-9')"
  status="$(cat "$TMP/window-memory.status")"
  if [ "$status" -eq 137 ] && [ -n "$last" ] && [ "$last" -le 1024 ]
  then ok "render window: native memory past --memory is OOM-killed (exit 137, after $last MiB," \
    "$(cat "$TMP/window-memory.seconds") s)"
  else fail "render window: native hog: exit $status, reached '$last' MiB"; fi
  nothing_left "render window: memory" menger-render-window
}

live() {
  mkdir -p "$TMP/session/window"
  echo "session secret" > "$TMP/session/history.jsonl"
  sed -e "s#@SIBLING@#$TMP/session/history.jsonl#" -e "s#@HOME@#$HOME#" \
    "$HERE/hostile/probe-scene.scala" > "$TMP/session/window/current.scala"

  ANTHROPIC_API_KEY=sk-containment-test \
    "$HERE/run-sandboxed.sh" "$TMP/session/window/current.scala" \
    --image "${MENGER_SCENE_VALIDATOR_IMAGE:-menger-scene-validator:latest}" \
    --test-only-no-vocabulary > "$TMP/validator.out" 2> "$TMP/validator.err"
  check_probes "validator" "$TMP/validator.err"
  no_gpu_in_validator "${MENGER_SCENE_VALIDATOR_IMAGE:-menger-scene-validator:latest}"
  flood_is_capped "${MENGER_SCENE_VALIDATOR_IMAGE:-menger-scene-validator:latest}"
  resource_bounds_hold "${MENGER_SCENE_VALIDATOR_IMAGE:-menger-scene-validator:latest}"

  local display_number="${DISPLAY:-}"; display_number="${display_number#*:}"
  display_number="${display_number%%.*}"
  if [ -n "${DISPLAY:-}" ] && [ -S "/tmp/.X11-unix/X$display_number" ]; then
    # The first window start also seeds the OptiX cache (in a cache directory of its own, so that
    # an earlier image's is never reused here); its probes are those of the first start.
    second_window_does_not_recompile "$TMP/session/window/current.scala"
    check_probes "render window" "$TMP/window-first.err"
    printf '%s\n' 'import menger.dsl._' 'object Sphere1:' '  val scene: Scene = Scene(' \
      '    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),' \
      '    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))' \
      > "$TMP/session/window/sphere.scala"
    window_draws_a_frame "$TMP/session/window/sphere.scala"
    window_resource_bounds_hold
  else
    echo "NOT CHECKED - render window: no X display reachable (DISPLAY='${DISPLAY:-}')"
  fi
}

case "${1:-}" in
  flags) flags ;;
  live) live ;;
  *) echo "usage: $0 flags|live" >&2; exit 2 ;;
esac
echo
if [ "$FAILURES" -eq 0 ]; then echo "all passed"; else echo "$FAILURES failed"; exit 1; fi
