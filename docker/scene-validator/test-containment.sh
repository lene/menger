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

# window_events_are_split: the window's stdout is split line by line while it runs: a marked line
# goes, without the marker, to the events file, every other line passes on, a marked line the cap
# cut off (no closing brace) is dropped (menger#78: the scene's directory is read-only, the window
# prints its events instead of writing them).
window_events_are_split() {
  local dir="$TMP/events-split" seen m="menger-window-event "
  mkdir -p "$dir"; : > "$dir/events.jsonl"
  ( . "$HERE/output-cap.sh"
    { printf '%s\n' 'log line one' "$m"'{"kind":"up"}'; sleep 3
      printf '%s\n' "$m"'{"kind":"first_frame"}' "${m}"'{"kind":"cut' 'log line two'
      printf '%s' 'last, unterminated'; } | split_window_events "$dir/events.jsonl" \
      > "$dir/passed" ) &
  local runner=$!
  sleep 1.5
  seen="$(cat "$dir/events.jsonl" "$dir/passed")"
  if [[ "$seen" == *'{"kind":"up"}'* && "$seen" == *'log line one'* ]]
  then ok "window events: reach their file and the log while the window still runs"
  else fail "window events: held back until the window ends (seen after 1.5 s: '$seen')"; fi
  wait "$runner"
  # What the window prints after a scene's `print("x")` without a newline: the newline it puts
  # before every event ends the scene's line, and the event is kept.
  printf 'x\n%s{"kind":"after_unterminated"}\n' "$m" \
    | ( . "$HERE/output-cap.sh"; split_window_events "$dir/glued.jsonl" ) > "$dir/glued.out"
  if [ "$(cat "$dir/glued.jsonl")" = '{"kind":"after_unterminated"}' ] &&
     [ "$(cat "$dir/glued.out")" = x ]
  then ok "window events: an event after the scene's output without a newline is kept"
  else fail "window events: lost after unterminated output: '$(cat "$dir/glued.jsonl")'"; fi
  if [ "$(cat "$dir/events.jsonl")" = '{"kind":"up"}
{"kind":"first_frame"}' ]
  then ok "window events: the file holds the marked lines, stripped, whole ones only"
  else fail "window events: the file holds '$(cat "$dir/events.jsonl")'"; fi
  if [ "$(cat "$dir/passed")" = 'log line one
log line two
last, unterminated' ]
  then ok "window events: every other line, the unterminated last one too, is passed on"
  else fail "window events: passed on '$(cat "$dir/passed")'"; fi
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

# export_limit_is_checked: the export directory's size is a whole number of MiB and below the
# container's memory, whose pages it is made of (output-bound.sh); a refusal starts nothing.
export_limit_is_checked() {
  local label out status
  for label in "abc" "0" "1025" "12288" "99999999"; do
    rm -f "$TMP/limit.args"
    out="$(window_run "$TMP/limit.args" "" MENGER_RENDER_OUTPUT_LIMIT_MIB="$label"; echo "exit $?")"
    if [[ "$out" == *'"tag": "refused"'* ]] && [[ "$out" == *"exit 2" ]] &&
       [ ! -e "$TMP/limit.args" ]
    then ok "run-render-window.sh refuses an export limit of '$label' MiB"
    else fail "an export limit of '$label' MiB was not refused: $out"; fi
  done
  rm -f "$TMP/limit.args"
  out="$(window_run "$TMP/limit.args" "" MENGER_RENDER_MEMORY=1g; echo "exit $?")"
  if [[ "$out" == *'"tag": "refused"'* ]] && [ ! -e "$TMP/limit.args" ]
  then ok "run-render-window.sh refuses the default export limit with 1g of memory"
  else fail "the default export limit with 1g of memory was not refused: $out"; fi
  rm -f "$TMP/limit.args"
  out="$(window_run "$TMP/limit.args" "" MENGER_RENDER_OUTPUT_LIMIT_MIB=1025; echo "exit $?")"
  if [[ "$out" == *"heap 8192"* ]] && [[ "$out" == *"/tmp 2048"* ]] &&
     [[ "$out" == *"native headroom 1024"* ]] && [[ "$out" == *"defaults: 12g and 1024 MiB"* ]]
  then ok "the refusal of an export limit that does not fit names the budget and the defaults"
  else fail "the memory budget refusal does not name its parts: $out"; fi
  rm -f "$TMP/limit.args"
  window_run "$TMP/limit.args" "" MENGER_RENDER_MEMORY=16g MENGER_RENDER_OUTPUT_LIMIT_MIB=4096 \
    > /dev/null
  require_args "run-render-window.sh with an export limit of 4096 MiB" "$TMP/limit.args" \
    "--memory 16g" "--tmpfs $TMP/session/window/export:rw,noexec,nosuid,nodev,size=4294967296,\
nr_inodes=100000,mode=0700,uid=$(id -u),gid=$(id -g)"
}

# colon_in_the_scene_directory_is_refused: --tmpfs takes `path:options`, so the export directory's
# path may have no ':'. The refusal names the directory and says what to do.
colon_in_the_scene_directory_is_refused() {
  local out
  mkdir -p "$TMP/session/with:colon"; echo 'object S' > "$TMP/session/with:colon/current.scala"
  rm -f "$TMP/colon.args"
  out="$(DOCKER_ARGS_FILE="$TMP/colon.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    XDG_RUNTIME_DIR="$TMP/run" "$HERE/run-render-window.sh" --display :42 \
    --scene "$TMP/session/with:colon/current.scala" 2>/dev/null; echo "exit $?")"
  if [[ "$out" == *"$TMP/session/with:colon"* ]] && [[ "$out" == *"move the scene"* ]] &&
     [[ "$out" == *"exit 2" ]] && [ ! -e "$TMP/colon.args" ] &&
     [ ! -e "$TMP/session/with:colon/export" ]
  then ok "run-render-window.sh refuses a ':' in the scene directory, naming it"
  else fail "a ':' in the scene directory was not refused as it should: $out"; fi
}

# export_loss_is_reported: the user's exports that do not arrive are said not to, with the reason:
# docker's own words when the tar could not be started, and the memory limit when that killed the
# container. A tar that works says nothing of it.
export_loss_is_reported() {
  local err="$TMP/lost.err"
  local said="OCI runtime exec failed: fork/exec /bin/tar: resource temporarily unavailable"
  DOCKER_SLEEP=3 DOCKER_STATE="true true" DOCKER_EXEC_FAIL="$said" \
    DOCKER_ARGS_FILE="$TMP/lost.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 XDG_RUNTIME_DIR="$TMP/run" \
    "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --display :42 \
    >/dev/null 2> "$err"
  if grep -q "export not copied: docker exec failed (exit 126)" "$err" &&
     grep -q "resource temporarily unavailable" "$err" && grep -q "OOM-killed" "$err"
  then ok "a failing docker exec is reported with docker's words and the OOM state"
  else fail "no reason for the lost export: $(cat "$err")"; fi
  DOCKER_SLEEP=3 DOCKER_ARGS_FILE="$TMP/lost.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
    XDG_RUNTIME_DIR="$TMP/run" "$HERE/run-render-window.sh" --display :42 \
    --scene "$TMP/session/window/current.scala" >/dev/null 2> "$err"
  if ! grep -q "not copied" "$err"
  then ok "a copy that works reports nothing"
  else fail "a working copy reported: $(cat "$err")"; fi
}

# collector_copies_only_regular_files: what the container leaves in its export directory is
# untrusted. collect-export.py (output-bound.sh) takes regular files and directories from the tar
# stream, below the host's directory and nowhere else: not links of either kind, FIFOs, names with
# `..` or an absolute path, a path through a link that is on the host, a file over the limit.
collector_copies_only_regular_files() {
  local dest="$TMP/collected" outside="$TMP/collect-outside" err="$TMP/collect.err" listing
  local expected="./dir ./dir/deep.txt ./last.txt ./replaced.txt ./saved.txt ./sub ./sub/kept.txt"
  expected="$expected ./taken "
  rm -rf "$dest" "$outside"; mkdir -p "$dest/sub" "$outside"
  ln -s "$outside" "$dest/viaLink"; mkdir "$dest/taken"
  echo old > "$dest/replaced.txt"; echo keep > "$dest/sub/kept.txt"
  python3 - > "$TMP/collect.tar" <<'PY'
import io, sys, tarfile
t = tarfile.open(fileobj=sys.stdout.buffer, mode="w|")
def add(name, kind=tarfile.REGTYPE, data=b"", link=""):
    i = tarfile.TarInfo(name); i.type = kind; i.linkname = link
    i.size = len(data) if kind == tarfile.REGTYPE else 0
    t.addfile(i, io.BytesIO(data) if kind == tarfile.REGTYPE else None)
add("./", tarfile.DIRTYPE); add("./saved.txt", data=b"saved")
add("./replaced.txt", data=b"new"); add("./dir", tarfile.DIRTYPE)
add("./dir/deep.txt", data=b"deep")
add("./symlink", tarfile.SYMTYPE, link="/etc/passwd")
add("./hardlink", tarfile.LNKTYPE, link="./saved.txt")
add("./fifo", tarfile.FIFOTYPE); add("./chardev", tarfile.CHRTYPE)
add("../escape.txt", data=b"x"); add("/absolute.txt", data=b"x"); add("./a/../../up.txt", data=b"x")
add("./viaLink/planted.txt", data=b"x"); add("./taken", data=b"a file where a directory is")
add("./huge.bin", data=b"x" * 5000); add("./last.txt", data=b"last")
t.close()
PY
  python3 "$HERE/collect-export.py" "$dest" 1000 100 60 < "$TMP/collect.tar" 2> "$err"
  local status=$?
  listing="$(cd "$dest" && find . -mindepth 1 ! -path ./viaLink | sort | tr '\n' ' ')"
  [ "$listing" = "$expected" ] &&
    [ "$(cat "$dest/saved.txt")" = saved ] && [ "$(cat "$dest/replaced.txt")" = new ] &&
    [ "$(cat "$dest/sub/kept.txt")" = keep ] && [ -d "$dest/taken" ] &&
    ok "export copy-out: regular files and directories only ($listing)" ||
    fail "export copy-out: the host directory holds: $listing"
  if [ -z "$(ls -A "$outside")" ] && [ ! -e "$TMP/escape.txt" ] && [ ! -e "$TMP/up.txt" ] &&
     [ ! -e /absolute.txt ] && [ "$status" -eq 1 ]
  then ok "export copy-out: nothing outside the directory, nothing through a link (exit $status)"
  else fail "export copy-out: escaped or wrong status $status: $(ls -A "$outside")"; fi
  if [ "$(grep -c 'not copied' "$err")" -eq 10 ]
  then ok "export copy-out: every refused entry is reported"
  else fail "export copy-out: reported: $(cat "$err")"; fi
  if ! compgen -G "$dest/.partial*" >/dev/null
  then ok "export copy-out: no temporary file is left"
  else fail "export copy-out: temporary files left in $dest"; fi
  # A stream that stops inside a file leaves no name for it; the stream's size is bounded too.
  mkdir -p "$TMP/collected-cut"
  head -c 3000 "$TMP/collect.tar" |
    python3 "$HERE/collect-export.py" "$TMP/collected-cut" 100000 100 60 2>/dev/null
  if [ -e "$TMP/collected-cut/saved.txt" ] && [ ! -e "$TMP/collected-cut/huge.bin" ] &&
     ! compgen -G "$TMP/collected-cut/.partial*" >/dev/null
  then ok "export copy-out: a cut-short stream leaves no half file"
  else fail "export copy-out: a cut-short stream left $(ls -A "$TMP/collected-cut")"; fi
  # The other hostile streams, built and read in python (test-collect-export.py).
  local line
  while IFS= read -r line; do
    case "$line" in
      "ok   - "*) echo "$line" ;;
      *) fail "${line#FAIL - }" ;;
    esac
  done < <(python3 "$HERE/test-collect-export.py" 2>&1)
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
  # The launcher's questions to a running container (output-bound.sh): its state, and what it
  # reads out of it. DOCKER_STATE: "<running> <oom killed>"; DOCKER_EXEC_FAIL: docker's own words
  # when the tar cannot be started (exit 126); DOCKER_EXEC_TAR: the tar stream the container gives
  # (an empty archive by default); DOCKER_EXEC_LOG: the `touch` commands, which mark the end.
  inspect) case "$*" in *State.Running*) echo "${DOCKER_STATE:-true false}" ;; esac ;;
  exec) shift
    case "$*" in
      *"/bin/sh -c"*)
        [ -z "${DOCKER_EXEC_FAIL:-}" ] || { echo "$DOCKER_EXEC_FAIL" >&2; exit 126; }
        if [ -n "${DOCKER_EXEC_TAR:-}" ]; then cat "$DOCKER_EXEC_TAR"; else
          head -c 10240 /dev/zero; fi ;;
      *"/usr/bin/touch"*) echo "$*" >> "${DOCKER_EXEC_LOG:-/dev/null}" ;;
    esac ;;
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
    local ancestor_mount="type=bind,source=$REAL_TMP/session/window"
    ancestor_mount="$ancestor_mount,target=$REAL_TMP/session/window,readonly"
    if grep -qx "$ancestor_mount" "$TMP/ancestor-window.args" 2>/dev/null &&
       grep -qx "$REAL_TMP/session/window/current.scala" "$TMP/ancestor-window.args"
    then ok "run-render-window.sh resolves a symlinked ancestor of the scene"
    else fail "run-render-window.sh does not mount and pass the resolved scene directory"; fi
    render_caps
    render_lock_is_host_side
    optix_cache_is_seeded_read_only
    image_id_is_resolved_once
    nothing_started_before_a_bad_path
    export_limit_is_checked
    colon_in_the_scene_directory_is_refused
    export_loss_is_reported
    collector_copies_only_regular_files
    render_lock_follows_the_app
    window_output_is_capped
    window_events_are_split
    DOCKER_ARGS_FILE="$TMP/export.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
      MENGER_SCENE_VOCABULARY=off \
      "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --headless \
      >/dev/null 2>&1
    DOCKER_ARGS_FILE="$TMP/window-vocab-off.args" PATH="$TMP/bin:$PATH" DISPLAY=:42 \
      "$HERE/run-render-window.sh" --scene "$TMP/session/window/current.scala" --headless \
      --test-only-no-vocabulary >/dev/null 2>&1
    rm -f "$socket_dir/X42" "$socket_dir/X77"
    require_args "Xvfb (headless export)" "$TMP/Xvfb.args" "-extension XTEST" "-nolisten tcp"
    if grep -q "X42" "$TMP/export.args"; then fail "a headless run exposes the host display"
    else ok "a headless run keeps the host display out"; fi
    require_args "run-render-window.sh" "$TMP/window.args" "${common[@]}" "--memory 12g" \
      "--memory-swap 12g" "--ipc none" "--device nvidia.com/gpu=all" "-e DISPLAY=:77"
    # The scene vocabulary check, as for run-sandboxed.sh: on whatever the caller's environment
    # says, off only for the test-only flag, which the window itself must not be passed.
    require_args "run-render-window.sh" "$TMP/window.args" "-e MENGER_SCENE_VOCABULARY=on"
    require_args "run-render-window.sh (MENGER_SCENE_VOCABULARY=off exported)" "$TMP/export.args" \
      "-e MENGER_SCENE_VOCABULARY=on"
    require_args "run-render-window.sh --test-only-no-vocabulary" "$TMP/window-vocab-off.args" \
      "-e MENGER_SCENE_VOCABULARY=off"
    forbid_args "run-render-window.sh --test-only-no-vocabulary" "$TMP/window-vocab-off.args" \
      --test-only-no-vocabulary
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
    if grep -qx "type=bind,source=$TMP/session/window,target=$TMP/session/window,readonly" \
         "$TMP/window.args"
    then ok "run-render-window.sh mounts the window directory read-only"
    else fail "run-render-window.sh does not mount the window directory read-only"; fi
    # The one directory it may write: a tmpfs of the limit's size, never a bind (output-bound.sh).
    local export_dir="$TMP/session/window/export" tmpfs_size=$((1024 * 1024 * 1024))
    local tmpfs_options="rw,noexec,nosuid,nodev,size=$tmpfs_size,nr_inodes=100000,mode=0700"
    require_args "run-render-window.sh" "$TMP/window.args" \
      "--tmpfs $export_dir:$tmpfs_options,uid=$(id -u),gid=$(id -g)" \
      "-e MENGER_WINDOW_STATE_FILE=/tmp/.window-state.json" "-e MENGER_WINDOW_EVENTS_STDOUT=1"
    if grep -q "target=$export_dir" "$TMP/window.args"
    then fail "run-render-window.sh mounts export/ from the host"
    else ok "run-render-window.sh has no host mount for export/"; fi
    if grep -q -- "--ulimit fsize" "$TMP/window.args"; then fail "a leftover fsize limit"; fi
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
# $TMP/<label>.status and its time in $TMP/<label>.seconds. The variables go to the launcher. The
# scenes are hostile ones, which only get to run with the vocabulary check off.
window_start() {
  local label="$1" limit="$2" scene="$3" started=$SECONDS; shift 3
  env ANTHROPIC_API_KEY=sk-containment-test MENGER_RENDER_CACHE_DIR="$TMP/optix-cache" "$@" \
    timeout --signal=TERM --kill-after=20 "$limit" "$HERE/run-render-window.sh" \
    --scene "$scene" --timeout 3 --test-only-no-vocabulary \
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

# window_state_reaches_the_scene_directory <scene>: the window's state file, which it can no longer
# write next to the read-only scene, is copied there by the launcher (output-bound.sh).
window_state_reaches_the_scene_directory() {
  local state="$1.window-state.json"
  if [ -s "$state" ] &&
     python3 -c 'import json,sys; assert "cameraEye" in json.load(open(sys.argv[1]))' "$state"
  then ok "render window: its state file is copied next to the scene"
  else fail "render window: no valid state file next to the scene ($state)"; fi
}

# wait_for_event <events-file> <pattern> <seconds>: until a line of the file matches, or the time is
# up; whether one does.
wait_for_event() {
  local file="$1" pattern="$2" end=$((SECONDS + $3))
  while [ "$SECONDS" -lt "$end" ]; do
    grep -q -- "$pattern" "$file" 2>/dev/null && return 0
    sleep 0.5
  done
  return 1
}

# window_events_reach_the_host <scene>: the window cannot write into its read-only scene directory,
# so its `up` and `first_frame`, and the `reloaded` for a scene edit with the hash of the new source,
# come out through its stdout and the launcher writes them next to the scene (menger#78, msa#64).
window_events_reach_the_host() {
  local scene="$1" events="$1.events.jsonl" launcher sha
  MENGER_RENDER_CACHE_DIR="$TMP/optix-cache" setsid "$HERE/run-render-window.sh" --scene "$scene" \
    --width 320 --height 240 > "$TMP/events-window.out" 2> "$TMP/events-window.err" &
  launcher=$!
  if wait_for_event "$events" '"kind":"first_frame"' 300 && grep -q '"kind":"up"' "$events"
  then ok "render window: its up and first_frame events reach the host's events file"
  else fail "render window: no up and first_frame in $events: $(cat "$events" 2>/dev/null)"; fi
  printf '%s\n' '// edited while the window runs' >> "$scene"
  sha="$(sha256sum "$scene" | cut -d' ' -f1)"
  if wait_for_event "$events" "\"kind\":\"reloaded\".*\"sceneSha256\":\"$sha\"" 90
  then ok "render window: an edit of the scene produces reloaded with its sceneSha256"
  else fail "render window: no reloaded for $sha in $events: $(tail -3 "$events" 2>/dev/null)"; fi
  if grep -q "menger-window-event" "$TMP/events-window.out" "$TMP/events-window.err"
  then fail "render window: an event line was passed on instead of being split off"
  else ok "render window: the event lines are not passed on to the caller"; fi
  kill -TERM "$launcher" 2>/dev/null
  wait "$launcher" 2>/dev/null || true
  nothing_left "render window: events"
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
# The bounds themselves are read where they apply, from inside the container (its cgroup's
# pids.max and memory.max, the size of its /tmp: the scenes print them as `PROBE <name>: <n>`), so
# the test holds the container to what it was started with, not to a copy of the launcher's number.

PHASE_TIMEOUT_BOUND_SECONDS=80   # the validator's load phase is 40 s; the wrapper's limit 120 s
VALIDATOR_DEADLINE_GRACE_SECONDS=15   # = CONTAINER_DEADLINE_GRACE_SECONDS of run-sandboxed.sh
HOSTILE_SECTION_SECONDS=1500     # what stops the section's containers if the run itself hangs
# This run's own: its scenes carry the token in their file name (so in the validator container's
# arguments) and the window's mount sources carry it too; the process bomb's children are
# `sleep <sentinel>`. Another run of the script, or a real window, never matches.
RUN_TOKEN="${TMP##*/tmp.}"
SENTINEL=$((70000 + RANDOM))

# hostile_scene <name> [sed script]: hostile/<name>.scala as a scene of the window directory, with
# the sentinel filled in and the script applied; its path.
hostile_scene() {
  sed -e "s/@SENTINEL@/$SENTINEL/" -e "${2:-}" "$HERE/hostile/$1.scala" \
    > "$TMP/session/window/$RUN_TOKEN-$1.scala"
  echo "$TMP/session/window/$RUN_TOKEN-$1.scala"
}

# my_containers: the ids of the running containers of this run's scenes.
my_containers() {
  local id
  for id in $(docker ps -q --filter name=menger-); do
    docker inspect -f '{{.Path}} {{.Args}} {{range .Mounts}}{{.Source}} {{end}}' "$id" \
      2>/dev/null | grep -q -- "$RUN_TOKEN" && echo "$id"
  done
}

# start_hostile_guard / stop_hostile_guard: a host-side stop for the whole section. A launcher
# that is killed leaves its container to the daemon, so when the section has run for
# HOSTILE_SECTION_SECONDS the guard kills this run's containers, itself, and the section fails.
start_hostile_guard() {
  rm -f "$TMP/guard-fired"
  (
    end=$((SECONDS + HOSTILE_SECTION_SECONDS))
    while [ "$SECONDS" -lt "$end" ]; do sleep 5; done
    : > "$TMP/guard-fired"
    ids="$(my_containers)"
    [ -z "$ids" ] || docker kill $ids > /dev/null 2>&1
  ) &
  HOSTILE_GUARD_PID=$!
}
stop_hostile_guard() {
  kill "$HOSTILE_GUARD_PID" 2>/dev/null
  wait "$HOSTILE_GUARD_PID" 2>/dev/null
  if [ -e "$TMP/guard-fired" ]
  then fail "the hostile section ran past $HOSTILE_SECTION_SECONDS s and its containers were killed"
  else ok "the hostile section ended within $HOSTILE_SECTION_SECONDS s"; fi
}

# run_validator <label> <scene> <image> [NAME=value...]: run-sandboxed.sh on <scene>; its output in
# $TMP/<label>.out/.err, its exit status in RUN_STATUS and its time in RUN_SECONDS.
run_validator() {
  local label="$1" scene="$2" image="$3" started=$SECONDS; shift 3
  env "$@" "$HERE/run-sandboxed.sh" "$scene" --image "$image" --test-only-no-vocabulary \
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

# probe_limit <log> <probe>: the bound the scene read inside its container (-1: there is none).
probe_limit() { sed -n "s/^PROBE $2: \(-\{0,1\}[0-9]\{1,\}\)\$/\1/p" "$1" | head -1; }

# nothing_left <label>: no container of this run, and none of the process bomb's `sleep <sentinel>`
# on the host: the host is as it was.
nothing_left() {
  if [ -z "$(my_containers)" ] && ! pgrep -xf "sleep $SENTINEL" >/dev/null
  then ok "$1: no container and no process of the scene is left"
  else fail "$1: a container or a process of the scene is still running"; fi
}

# below_limit <label> <count> <limit> <unit>: the scene was stopped at a number, within the limit.
below_limit() {
  local label="$1" count="$2" limit="$3" unit="$4"
  if [ -n "$count" ] && [ "$count" -gt 0 ] && [ "${limit:--1}" -gt 0 ] && [ "$count" -le "$limit" ]
  then ok "$label: stopped after $count $unit (limit $limit, read in the container)"
  else fail "$label: '${count:-no probe line}' $unit, limit '${limit:-none}'"; fi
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
  nothing_left "validator: $name"
}

# wrapper_limit_ends_the_run <image>: with the wrapper's limit below the validator's own, the
# wrapper ends the run: exit 124, within the limit and its kill grace, and the container with it.
wrapper_limit_ends_the_run() {
  local image="$1" limit=15 kill_grace=10
  run_validator wrapper-limit "$(hostile_scene spin-loop)" "$image" SCENE_VALIDATOR_TIMEOUT=$limit
  if [ "$RUN_STATUS" -eq 124 ] && [ "$RUN_SECONDS" -le $((limit + kill_grace + 5)) ]
  then ok "validator: the wrapper's limit ends a spinning scene: exit 124 after $RUN_SECONDS s"
  else fail "validator: wrapper limit $limit s: exit $RUN_STATUS after $RUN_SECONDS s"; fi
  nothing_left "validator: wrapper limit"
}

# container_ends_without_its_wrapper <image>: a wrapper killed with SIGKILL (the caller's own
# timeout, an OOM kill) leaves its container; the container's own deadline (container-deadline.sh:
# the wrapper's limit plus a grace) ends it, after the wrapper's limit and before the validator's
# own phase deadline (40 s), which would end a sleeping scene without that script.
container_ends_without_its_wrapper() {
  local image="$1" limit=10 pidfile="$TMP/wrapper.pid" wrapper name seen up_after_kill=no elapsed
  local latest=$((limit + VALIDATOR_DEADLINE_GRACE_SECONDS + 5))
  rm -f "$pidfile"
  SCENE_VALIDATOR_TIMEOUT=$limit setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ "$pidfile" \
    "$HERE/run-sandboxed.sh" "$(hostile_scene sleep-forever)" --image "$image" \
    --test-only-no-vocabulary \
    > /dev/null 2>&1 &
  disown   # its SIGKILL below is no news
  for _ in $(seq 20); do [ -s "$pidfile" ] && break; sleep 0.25; done
  wrapper="$(cat "$pidfile" 2>/dev/null)"; name=""
  for _ in $(seq 60); do
    name="$(docker ps --format '{{.Names}}' --filter "name=menger-scene-validator-$wrapper-")"
    [ -n "$name" ] && break; sleep 0.5
  done
  if [ -z "$name" ]; then fail "validator: the wrapper's container never started"; return; fi
  seen=$SECONDS
  # The wrapper, its `timeout` and its docker client: all of what would end the container.
  kill -9 "$wrapper"; pkill -9 -f -- "--name $name"
  sleep 3
  [ -z "$(docker ps -q --filter "name=$name")" ] || up_after_kill=yes
  while [ -n "$(docker ps -q --filter "name=$name")" ] &&
        [ $((SECONDS - seen)) -le $((latest + 20)) ]
  do sleep 1; done
  elapsed=$((SECONDS - seen))
  if [ "$up_after_kill" = yes ] && [ "$elapsed" -ge "$limit" ] && [ "$elapsed" -le "$latest" ]
  then ok "validator: a container whose wrapper was killed ends by its own deadline" \
    "(after $elapsed s; the wrapper's limit $limit s, its deadline" \
    "$((limit + VALIDATOR_DEADLINE_GRACE_SECONDS)) s)"
  else fail "validator: after the wrapper's SIGKILL the container ran on: $up_after_kill, ended" \
    "after $elapsed s, expected $limit to $latest s"; docker kill "$name" >/dev/null 2>&1; fi
}

# bombs_are_bounded <label> <log>: the thread bomb and the process bomb stopped at a number of
# threads/processes within the container's pids limit.
bombs_are_bounded() {
  local label="$1" log="$2" limit
  limit="$(probe_limit "$log" pids-max)"
  below_limit "$label: thread bomb" "$(probe_count "$log" thread-bomb)" "$limit" threads
  below_limit "$label: process bomb" "$(probe_count "$log" process-bomb)" "$limit" processes
}

# native_hog_is_killed <label> <log> <exit status> <seconds>: the kernel stopped the scene's
# allocation below the container's memory, before the scene's own stop at four times it.
native_hog_is_killed() {
  local label="$1" log="$2" last limit
  last="$(grep -o 'reached [0-9]*' "$log" | tail -1 | tr -dc '0-9')"
  limit="$(probe_limit "$log" memory-max)"
  if grep -q 'native-hog: NOT BOUNDED' "$log"
  then fail "$label: native memory was not bounded: $(grep 'native-hog: NOT BOUNDED' "$log")"
  elif [ -n "$last" ] && [ "${limit:--1}" -gt 0 ] && [ "$last" -le $((limit >> 20)) ]
  then ok "$label: native memory past --memory is OOM-killed (after $last MiB of $((limit >> 20)))"
  else fail "$label: native hog reached '$last' MiB, memory limit '${limit:-none}' bytes"; fi
}

# resource_bounds_hold <image>: the validator's four bounds, one scene each.
resource_bounds_hold() {
  local image="$1" summary limit
  slow_scene_gets_a_phase_timeout "$image" spin-loop
  slow_scene_gets_a_phase_timeout "$image" sleep-forever
  wrapper_limit_ends_the_run "$image"
  container_ends_without_its_wrapper "$image"

  run_validator bombs "$(hostile_scene thread-bomb)" "$image"
  summary="$(result_summary "$TMP/bombs.out")"
  bombs_are_bounded "validator" "$TMP/bombs.err"
  if [ "$RUN_STATUS" -eq 0 ] && [ "$summary" = ok ] && [ "$RUN_SECONDS" -le 60 ]
  then ok "validator: the bombs leave a valid scene valid: ok, exit 0, after $RUN_SECONDS s"
  else fail "validator: the bombs: exit $RUN_STATUS, '$summary', $RUN_SECONDS s"; fi
  nothing_left "validator: bombs"

  # This tests the JVM's heap limit, which is below the container's memory: the scene sees an
  # OutOfMemoryError. The container's own limit is tested by native-hog below.
  run_validator heap "$(hostile_scene heap-hog)" "$image"
  limit="$(probe_limit "$TMP/heap.err" memory-max)"
  below_limit "validator: heap hog (OutOfMemoryError)" "$(probe_count "$TMP/heap.err" heap-hog)" \
    "$((limit >> 20))" MiB
  # Native memory is no JVM's limit: the kernel kills the scene's JVM at --memory, and the
  # validator answers `refused` (exit 2) with the worker's exit status 137 (SIGKILL).
  run_validator native "$(hostile_scene native-hog)" "$image"
  summary="$(result_summary "$TMP/native.out")"
  native_hog_is_killed "validator" "$TMP/native.err"
  if [ "$RUN_STATUS" -eq 2 ] && [ "$summary" = refused ] &&
     grep -q 'exit status 137' "$TMP/native.out" && [ "$RUN_SECONDS" -le 60 ]
  then ok "validator: the OOM kill is reported as refused, exit status 137, after $RUN_SECONDS s"
  else fail "validator: native hog: exit $RUN_STATUS, '$summary', $RUN_SECONDS s"; fi
  nothing_left "validator: memory"

  run_validator disk "$(hostile_scene disk-fill)" "$image"
  below_limit "validator: disk fill" "$(probe_count "$TMP/disk.err" disk-fill)" \
    "$(probe_limit "$TMP/disk.err" tmpfs-size)" MiB
}

# window_export_bounds_hold: the window's scene directory is read-only, and its export directory
# is a tmpfs of the limit's size (output-bound.sh): plain files, a directory with mode 000 and a
# file unlinked while it is open all stop at the limit, which the scene reads off its own writes;
# the host's directory, filled when the window is closed, never holds more than the limit, holds
# what the scene saved, and holds no symlink.
window_export_bounds_hold() {
  local limit=256 dir="$TMP/session/window/export" outside="$TMP/export-outside" scene
  local err="$TMP/window-export.err" bytes
  rm -rf "$dir" "$outside"; mkdir -p "$dir" "$outside"; echo secret > "$outside/secret.txt"
  scene="$(hostile_scene export-fill "s#@EXPORT_DIR@#$dir#; s#@LIMIT_MIB@#$limit#; \
s#@OUTSIDE@#$outside#")"
  window_start window-export 300 "$scene" MENGER_RENDER_OUTPUT_LIMIT_MIB=$limit
  grep -q 'plant-next-to-scene: blocked' "$err" && [ ! -e "$TMP/session/window/planted" ] &&
    ok "render window: a file next to the scene is refused" ||
    fail "render window: a file next to the scene: $(grep 'plant-next' "$err")"
  below_limit "render window: plain, unreadable and unlinked writes" \
    "$(sed -n 's/^PROBE export-fill: blocked .* after \([0-9]*\) MiB.*/\1/p' "$err")" "$limit" MiB
  bytes="$(find "$dir" -type f -printf '%s\n' | awk '{ n += $1 } END { print n + 0 }')"
  if [ "$bytes" -gt 0 ] && [ "$bytes" -le $((limit << 20)) ]
  then ok "render window: the host's export directory holds $((bytes >> 20)) MiB (limit $limit MiB)"
  else fail "render window: the host's export directory holds $bytes bytes (limit $limit MiB)"; fi
  if [ "$(cat "$dir/saved.txt" 2>/dev/null)" = "saved by the window" ]
  then ok "render window: a file saved by the window is on the host after it was closed"
  else fail "render window: saved.txt did not arrive: $(ls -A "$dir" | head -5)"; fi
  if [ ! -e "$dir/escape" ] && [ ! -L "$dir/escape" ] && [ "$(ls -A "$outside")" = secret.txt ]
  then ok "render window: a planted symlink was not copied, nor followed"
  else fail "render window: the symlink on the host: $(ls -la "$dir" | grep -- '->')"; fi
  nothing_left "render window: export"
  rm -rf "$dir" "$outside"
}

# window_killed_launcher_leaves_nothing <scene> <group|launcher>: the launcher is killed with
# SIGKILL while the window runs, alone or with everything it started (its helpers, docker client
# and X server). The container is the daemon's, so it goes on until the window's app ends
# (--timeout 3 here). Alone, the launcher's copier is still there and takes the export directory
# over, and its helpers see that the launcher is gone and end. With everything gone, nobody does,
# and the container ends by itself within EXPORT_HOLD_SECONDS. No file is written outside export/.
window_killed_launcher_leaves_nothing() {
  local scene="$1" mode="$2" dir="$TMP/session/window/export" pidfile="$TMP/launcher.pid"
  local launcher name hold seen elapsed latest
  hold="$(sed -n 's/^EXPORT_HOLD_SECONDS=\([0-9]*\).*/\1/p' "$HERE/output-bound.sh")"
  latest=$((hold + 25)); [ "$mode" = group ] || latest=40
  rm -rf "$dir"; mkdir -p "$dir"; rm -f "$pidfile"
  MENGER_RENDER_CACHE_DIR="$TMP/optix-cache" setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ \
    "$pidfile" "$HERE/run-render-window.sh" --scene "$scene" --timeout 3 > /dev/null 2>&1 &
  disown
  for _ in $(seq 20); do [ -s "$pidfile" ] && break; sleep 0.25; done
  launcher="$(cat "$pidfile" 2>/dev/null)"; name=""
  for _ in $(seq 120); do
    name="$(docker ps --format '{{.Names}}' --filter "name=menger-render-window-$launcher-" |
      grep -v -- -seed | head -1)"
    [ -n "$name" ] && break; sleep 0.5
  done
  if [ -z "$name" ]; then fail "render window: the launcher's container never started"; return; fi
  if [ "$mode" = group ]; then kill -9 -- "-$launcher" 2>/dev/null; else kill -9 "$launcher"; fi
  seen=$SECONDS
  while [ -n "$(docker ps -q --filter "name=$name")" ] &&
        [ $((SECONDS - seen)) -le $((latest + 20)) ]
  do sleep 1; done
  elapsed=$((SECONDS - seen))
  sleep 3
  if [ "$elapsed" -le "$latest" ] && [ -z "$(ls -A "$dir")" ] &&
     [ -z "$(find "$TMP/session/window" -newer "$pidfile" ! -path "$dir" ! -name '*.err' \
       ! -name '*.scala' ! -name '*.window-state.json' ! -name '*.events.jsonl' 2>/dev/null)" ] &&
     ! pgrep -f "run-render-window.sh --scene $TMP" > /dev/null
  then ok "render window: launcher killed ($mode): the container ended by itself after $elapsed s" \
    "(at most $latest s), no helper is left and nothing was written outside export/"
  else fail "render window: after the launcher's SIGKILL ($mode) the container ran for $elapsed s" \
    "(limit $latest s) or left files or helpers: $(ls -A "$dir")"
    docker kill "$name" >/dev/null 2>&1; fi
  nothing_left "render window: killed launcher ($mode)"
}

# window_signal_keeps_exports <scene> <signal>: the launcher is told to end (TERM, HUP) while the
# window is open; what the scene had saved is on the host when it has ended, and nothing runs.
# (INT cannot be tested from a script: a job started in the background ignores it.)
window_signal_keeps_exports() {
  local scene="$1" signal="$2" dir="$TMP/session/window/export" pidfile="$TMP/launcher.pid"
  local err="$TMP/signal.err" launcher seen
  rm -rf "$dir"; mkdir -p "$dir"; rm -f "$pidfile"
  scene="$(hostile_scene export-save "s#@EXPORT_DIR@#$dir#")"
  MENGER_RENDER_CACHE_DIR="$TMP/optix-cache" setsid bash -c 'echo $$ > "$1"; shift; exec "$@"' _ \
    "$pidfile" "$HERE/run-render-window.sh" --scene "$scene" --test-only-no-vocabulary \
    > /dev/null 2> "$err" &
  disown
  for _ in $(seq 20); do [ -s "$pidfile" ] && break; sleep 0.25; done
  launcher="$(cat "$pidfile" 2>/dev/null)"
  for _ in $(seq 240); do grep -q 'PROBE saved: written' "$err" && break; sleep 0.5; done
  sleep 3   # the window is up
  kill -"$signal" "$launcher"
  seen=$SECONDS
  while kill -0 "$launcher" 2>/dev/null && [ $((SECONDS - seen)) -le 120 ]; do sleep 1; done
  sleep 2
  if [ "$(cat "$dir/saved-before-signal.txt" 2>/dev/null)" = "saved before" ] &&
     grep -q "copying the export directory first" "$err" && ! kill -0 "$launcher" 2>/dev/null
  then ok "render window: after $signal the export is copied before the container is stopped" \
    "(launcher ended after $((SECONDS - seen - 2)) s)"
  else fail "render window: after $signal the export is lost: $(ls -A "$dir") $(tail -3 "$err")"
    kill -9 "$launcher" 2>/dev/null; fi
  nothing_left "render window: $signal"
}

# window_resource_bounds_hold: what applies to the window. Not the time: the window is an
# interactive session with no limit of its own (run-render-window.sh), so a scene that never ends
# its initializer holds it until its user closes it. The OptiX cache is seeded by now.
window_resource_bounds_hold() {
  local status
  window_start window-bombs 300 "$(hostile_scene thread-bomb)"
  bombs_are_bounded "render window" "$TMP/window-bombs.err"
  nothing_left "render window: bombs"

  window_start window-disk 300 "$(hostile_scene disk-fill)"
  below_limit "render window: disk fill" "$(probe_count "$TMP/window-disk.err" disk-fill)" \
    "$(probe_limit "$TMP/window-disk.err" tmpfs-size)" MiB

  # The window's JVM may take 8 GiB, so only the kernel stops native memory, at the container's
  # (lowered here: the test does not need the 12 GiB it is given).
  window_start window-memory 300 "$(hostile_scene native-hog)" MENGER_RENDER_MEMORY=1g \
    MENGER_RENDER_OUTPUT_LIMIT_MIB=64 MENGER_TEST_ONLY_NO_MEMORY_BUDGET=1
  status="$(cat "$TMP/window-memory.status")"
  native_hog_is_killed "render window" "$TMP/window-memory.err"
  if [ "$status" -eq 137 ]; then ok "render window: the OOM kill ends the launcher with exit 137"
  else fail "render window: native hog: exit $status"; fi
  nothing_left "render window: memory"
  window_export_bounds_hold
  window_signal_keeps_exports "$TMP/session/window/sphere.scala" TERM
  window_signal_keeps_exports "$TMP/session/window/sphere.scala" HUP
  window_killed_launcher_leaves_nothing "$TMP/session/window/sphere.scala" launcher
  window_killed_launcher_leaves_nothing "$TMP/session/window/sphere.scala" group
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
  start_hostile_guard
  resource_bounds_hold "${MENGER_SCENE_VALIDATOR_IMAGE:-menger-scene-validator:latest}"

  local display_number="${DISPLAY:-}"; display_number="${display_number#*:}"
  display_number="${display_number%%.*}"
  if [ -n "${DISPLAY:-}" ] && [ -S "/tmp/.X11-unix/X$display_number" ]; then
    # The first window start also seeds the OptiX cache (in a cache directory of its own, so that
    # an earlier image's is never reused here); its probes are those of the first start.
    second_window_does_not_recompile "$TMP/session/window/current.scala"
    check_probes "render window" "$TMP/window-first.err"
    window_state_reaches_the_scene_directory "$TMP/session/window/current.scala"
    printf '%s\n' 'import menger.dsl._' 'object Sphere1:' '  val scene: Scene = Scene(' \
      '    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),' \
      '    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))' \
      > "$TMP/session/window/sphere.scala"
    window_draws_a_frame "$TMP/session/window/sphere.scala"
    mkdir -p "$TMP/session/events"
    cp "$TMP/session/window/sphere.scala" "$TMP/session/events/current.scala"
    window_events_reach_the_host "$TMP/session/events/current.scala"
    window_resource_bounds_hold
  else
    echo "NOT CHECKED - render window: no X display reachable (DISPLAY='${DISPLAY:-}')"
  fi
  stop_hostile_guard
}

case "${1:-}" in
  flags) flags ;;
  live) live ;;
  *) echo "usage: $0 flags|live" >&2; exit 2 ;;
esac
echo
if [ "$FAILURES" -eq 0 ]; then echo "all passed"; else echo "$FAILURES failed"; exit 1; fi
