#!/usr/bin/env bash
# Canonical render of a looping animation (menger#185): the frames of one cycle in chunks, resumable,
# stopping at the first bad chunk, and an optional video.
#
# Usage:
#   scripts/render-cycle.sh BIN SCENE --seconds T --out DIR
#       [--fps 30] [--chunk 60] [--width 1920] [--height 1080] [--timeout-per-frame SECONDS]
#       [--texture-dir DIR] [--hdri RELPATH] [--frames FROM:TO] [--video FILE | --assemble]
#
#   BIN            the staged launcher, menger-app/target/universal/stage/bin/menger-app
#   SCENE          a scene name that --scene resolves (examples.dsl.ladder.DimensionLadder), or an
#                  existing .scala file
#   --seconds T    the cycle's length; F = round(T x fps) frames, frame g at t = g / fps, so the
#                  last frame is at T - 1/fps and a looping scene does not repeat its first frame
#   --out DIR      frames/f_%05d.png (numbered by the global frame index), logs/chunk_<c>.log, and
#                  work/ for the chunk being rendered, run.params
#   --fps N        frames per second (positive number, default 30)
#   --chunk N      frames per app invocation (positive integer, default 60)
#   --width/height render size (positive integers, default 1920x1080); frames are not checked
#   --timeout-per-frame S  a chunk of n frames is killed after n x S seconds (positive integer,
#                  default 3600); the time waiting for the GPU lock does not count
#   --texture-dir  where the scene's env map is resolved (default: the menger checkout this
#                  script is in; a worktree has no assets/hdri, so pass the main checkout)
#   --hdri RELPATH the env map the scene uses, relative to --texture-dir, checked before the
#                  first render (default assets/hdri/kiara_2_sunrise_4k.hdr)
#   --frames FROM:TO  render only the global frames FROM (inclusive) to TO (exclusive), so that
#                  several runs (render-cycle-spot.sh: one per instance) write disjoint frames of
#                  one cycle. The chunk grid stays global (chunk c is frames c x CHUNK to
#                  (c+1) x CHUNK), cut at FROM and TO; a rerun of the same range resumes. --video
#                  is refused with a range of less than the whole cycle (the other frames are
#                  not there); progress counts the range's frames
#   --video FILE   when all frames exist, ffmpeg makes FILE (H.264, yuv420p) from them; without
#                  it the command is printed
#   --assemble     render nothing: check that all F frames exist in --out (exit 1, naming the
#                  missing ranges, when not), then the video as above. BIN is not used, and
#                  --frames not allowed. For frames that were rendered elsewhere
#
# Before each render it waits while the self-hosted CI runner works (CI has the GPU's priority: a
# Runner.Worker process of this user exists), polling every 30 s and printing a line when it
# starts to wait and one when it goes on; RUNNER_PROBE and RUNNER_POLL_SECONDS override that (the
# tests do).
#
# A chunk whose global frames all exist is skipped, so a rerun continues with the first
# incomplete chunk. A chunk is rendered into work/chunk_<c>/ and its frames are moved to their
# global names only when the app exited 0, logged no ERROR line and wrote all of them. Otherwise
# the run stops with exit 1, naming the chunk, its frame range, the first missing frame and the
# log, and leaves work/chunk_<c>/ in place. A rendered frame is never deleted; a work directory
# left by an earlier failure is moved aside (work/chunk_<c>.old.<time>) before the chunk is tried
# again, and the log of each attempt is kept (logs/chunk_<c>.log, then chunk_<c>.attempt2.log, ...).
# The first run stamps scene, seconds, fps, size and hdri in run.params; a rerun into the same --out
# with different ones is refused (exit 2) instead of reusing frames of another render. The video
# takes exactly F frames, whatever else frames/ holds. Every render runs under flock /tmp/menger-gpu.lock (GPU_LOCK overrides it, for the
# tests) and never outlives it: on INT/TERM/HUP the render's process group is killed and the
# script exits 130 with everything kept.
# Exit 1: a chunk failed, the launcher, scene file or HDRI is missing, frames are missing under
# --assemble, or ffmpeg failed.
# Exit 2: bad arguments, or parameters that differ from the first run in this --out.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_FILE="${BASH_SOURCE[0]}"
SCRIPT_NAME="$(basename "$SCRIPT_FILE")"
# shellcheck source-path=SCRIPTDIR source=lib/render-lock.sh
source "$SCRIPT_DIR/lib/render-lock.sh"
# shellcheck source-path=SCRIPTDIR source=lib/frame-ranges.sh
source "$SCRIPT_DIR/lib/frame-ranges.sh"
DEFAULT_FPS=30
DEFAULT_CHUNK=60
DEFAULT_WIDTH=1920
DEFAULT_HEIGHT=1080
DEFAULT_TIMEOUT_PER_FRAME=3600
LOCAL_FRAME_PATTERN='l_%05d.png'

parse_args() {
  case "${1:-}" in -h | --help) usage 0 ;; esac
  [ "$#" -ge 2 ] || usage 2
  BIN="$1"; SCENE="$2"; shift 2
  SECONDS_TOTAL=""; OUT_DIR=""; VIDEO=""; HDRI=$DEFAULT_HDRI; FRAME_RANGE=""; ASSEMBLE=false
  FPS=$DEFAULT_FPS; CHUNK=$DEFAULT_CHUNK; WIDTH=$DEFAULT_WIDTH; HEIGHT=$DEFAULT_HEIGHT
  TIMEOUT_PER_FRAME=$DEFAULT_TIMEOUT_PER_FRAME
  TEXTURE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
  while [ "$#" -gt 0 ]; do
    case "$1" in
      --seconds)
        need_values 1 "$@"; is_positive_number "$2" || die_usage "--seconds must be a positive number, got '$2'"
        SECONDS_TOTAL="$2"; shift 2 ;;
      --out) need_values 1 "$@"; OUT_DIR="$2"; shift 2 ;;
      --fps)
        need_values 1 "$@"; is_positive_number "$2" || die_usage "--fps must be a positive number, got '$2'"
        FPS="$2"; shift 2 ;;
      --chunk)
        need_values 1 "$@"; is_positive_integer "$2" || die_usage "--chunk must be a positive integer, got '$2'"
        CHUNK="$2"; shift 2 ;;
      --width)
        need_values 1 "$@"; is_positive_integer "$2" || die_usage "--width must be a positive integer, got '$2'"
        WIDTH="$2"; shift 2 ;;
      --height)
        need_values 1 "$@"; is_positive_integer "$2" || die_usage "--height must be a positive integer, got '$2'"
        HEIGHT="$2"; shift 2 ;;
      --timeout-per-frame)
        need_values 1 "$@"
        is_positive_integer "$2" || die_usage "--timeout-per-frame must be a positive integer (seconds), got '$2'"
        TIMEOUT_PER_FRAME="$2"; shift 2 ;;
      --texture-dir) need_values 1 "$@"; TEXTURE_DIR="$2"; shift 2 ;;
      --hdri)
        need_values 1 "$@"
        case "$2" in /* | *..*) die_usage "--hdri must be a relative path without '..', got '$2'" ;; esac
        HDRI="$2"; shift 2 ;;
      --frames)
        need_values 1 "$@"
        [[ "$2" =~ ^[0-9]+:[0-9]+$ ]] || die_usage "--frames must be FROM:TO (global frame numbers), got '$2'"
        FRAME_RANGE="$2"; shift 2 ;;
      --video) need_values 1 "$@"; VIDEO="$2"; shift 2 ;;
      --assemble) ASSEMBLE=true; shift ;;
      *) die_usage "unknown option: $1" ;;
    esac
  done
  [ -n "$SECONDS_TOTAL" ] || die_usage "give --seconds"
  [ -n "$OUT_DIR" ] || die_usage "give --out"
  TOTAL_FRAMES="$(awk -v t="$SECONDS_TOTAL" -v fps="$FPS" 'BEGIN { print int(t * fps + 0.5) }')"
  [ "$TOTAL_FRAMES" -ge 1 ] || die_usage "--seconds $SECONDS_TOTAL at $FPS fps is less than one frame"
  resolve_frame_range
}

# FIRST_FRAME (inclusive) and END_FRAME (exclusive): the range to render, the whole cycle by default.
resolve_frame_range() {
  FIRST_FRAME=0
  END_FRAME=$TOTAL_FRAMES
  if [ -n "$FRAME_RANGE" ]; then
    FIRST_FRAME=$((10#${FRAME_RANGE%%:*}))
    END_FRAME=$((10#${FRAME_RANGE##*:}))
    [ "$FIRST_FRAME" -lt "$END_FRAME" ] || die_usage "--frames $FRAME_RANGE is an empty range (FROM must be less than TO)"
    [ "$END_FRAME" -le "$TOTAL_FRAMES" ] \
      || die_usage "--frames $FRAME_RANGE reaches beyond the cycle's $TOTAL_FRAMES frames"
    ! $ASSEMBLE || die_usage "--assemble checks the whole cycle; --frames is not allowed with it"
    [ -z "$VIDEO" ] || [ "$((END_FRAME - FIRST_FRAME))" -eq "$TOTAL_FRAMES" ] \
      || die_usage "--video needs the whole cycle, not --frames $FRAME_RANGE"
  fi
}

check_environment() {
  if $ASSEMBLE; then check_assembly_environment; return; fi
  [ -x "$BIN" ] || fail "launcher not found or not executable: $BIN (run: sbt mengerApp/stage)"
  case "$SCENE" in
    *.scala) [ -f "$SCENE" ] || fail "scene file not found: $SCENE" ;;
  esac
  [ -f "$TEXTURE_DIR/$HDRI" ] \
    || fail "$TEXTURE_DIR/$HDRI is missing; run scripts/fetch-kiara-hdri.sh 4k"
  if [ -n "$VIDEO" ]; then
    command -v ffmpeg > /dev/null || fail "ffmpeg is not installed (needed for --video)"
  fi
  mkdir -p "$OUT_DIR/frames" "$OUT_DIR/work" "$OUT_DIR/logs" 2> /dev/null && [ -w "$OUT_DIR" ] \
    || fail "$OUT_DIR is not writable"
  check_run_params "$OUT_DIR/run.params" "$OUT_DIR" "scene=$SCENE" "seconds=$SECONDS_TOTAL" \
    "fps=$FPS" "width=$WIDTH" "height=$HEIGHT" "hdri=$HDRI"
}

# --assemble needs only the output directory and ffmpeg: nothing is rendered.
check_assembly_environment() {
  if [ -n "$VIDEO" ]; then
    command -v ffmpeg > /dev/null || fail "ffmpeg is not installed (needed for --video)"
  fi
  [ -d "$OUT_DIR/frames" ] || fail "$OUT_DIR/frames does not exist: nothing to assemble"
  check_run_params "$OUT_DIR/run.params" "$OUT_DIR" "scene=$SCENE" "seconds=$SECONDS_TOTAL" \
    "fps=$FPS" "width=$WIDTH" "height=$HEIGHT" "hdri=$HDRI"
}

# The t of global frame $1, with 6 decimals as the app is given it.
frame_t() { awk -v g="$1" -v fps="$FPS" 'BEGIN { printf "%.6f", g / fps }'; }

global_frame() { # global_frame <index>: the path
  local name
  # shellcheck disable=SC2059
  printf -v name "$GLOBAL_FRAME_PATTERN" "$1"
  echo "$OUT_DIR/frames/$name"
}

local_frame() { # local_frame <chunk work dir> <index>: the path
  local name
  # shellcheck disable=SC2059
  printf -v name "$LOCAL_FRAME_PATTERN" "$2"
  echo "$1/$name"
}

chunk_complete() { # chunk_complete <first frame> <count>
  local i
  for ((i = $1; i < $1 + $2; i++)); do [ -f "$(global_frame "$i")" ] || return 1; done
}

# Prints the first local frame of a chunk's work directory that is missing; nothing if all exist.
first_missing_local() { # first_missing_local <work dir> <count>
  local i
  for ((i = 0; i < $2; i++)); do
    [ -f "$(local_frame "$1" "$i")" ] || { echo "$i"; return 0; }
  done
}

# Stops the run for a bad chunk, leaving its work directory and log.
fail_chunk() { # fail_chunk <chunk> <first frame> <count> <work dir> <log> <reason> [missing local]
  local chunk="$1" g0="$2" n="$3" work="$4" log="$5" reason="$6" missing="${7:-}"
  echo "ERROR: chunk $chunk (frames $g0 to $((g0 + n - 1)) of $TOTAL_FRAMES) failed: $reason" >&2
  if [ -n "$missing" ]; then
    echo "  first missing local frame $missing (global frame $((g0 + missing)))" >&2
  fi
  echo "  log: $log" >&2
  echo "  partial output kept in: $work" >&2
  exit 1
}

# The log of the next attempt at a chunk: chunk_<c>.log, then chunk_<c>.attempt2.log, ...; the
# log of an earlier attempt is evidence and is never overwritten.
next_chunk_log() { # next_chunk_log <chunk>
  local base="$OUT_DIR/logs/chunk_$1" attempt=2
  if [ ! -e "$base.log" ]; then echo "$base.log"; return 0; fi
  while [ -e "$base.attempt$attempt.log" ]; do attempt=$((attempt + 1)); done
  echo "$base.attempt$attempt.log"
}

# Moves a work directory left by an earlier failure out of the way; nothing is deleted.
set_aside_stale_work() { # set_aside_stale_work <work dir>
  [ ! -e "$1" ] || mv "$1" "$1.old.$(date +%s%N)"
}

promote_frames() { # promote_frames <work dir> <first frame> <count>: local files to global names
  local i
  for ((i = 0; i < $3; i++)); do mv -f "$(local_frame "$1" "$i")" "$(global_frame $(($2 + i)))"; done
  rmdir "$1"
}

render_chunk() { # render_chunk <chunk> <first frame> <count>
  local chunk="$1" g0="$2" n="$3" work log start_t end_t pattern reason="" missing
  work="$OUT_DIR/work/chunk_$chunk"
  log="$(next_chunk_log "$chunk")"
  start_t="$(frame_t "$g0")"
  end_t="$(frame_t $((g0 + n - 1)))"
  set_aside_stale_work "$work"
  mkdir -p "$work"
  echo "chunk $chunk: frames $g0 to $((g0 + n - 1)), t = $start_t to $end_t"
  pattern="$work/$LOCAL_FRAME_PATTERN"
  run_render "$((n * TIMEOUT_PER_FRAME))" "$log" "$BIN" \
    --scene "$SCENE" --texture-dir "$TEXTURE_DIR" --frames "$n" \
    --start-t "$start_t" --end-t "$end_t" --save-name "$pattern" \
    --width "$WIDTH" --height "$HEIGHT"
  RENDERED_MS=$((RENDERED_MS + RENDER_ELAPSED_MS))
  RENDERED_FRAMES=$((RENDERED_FRAMES + n))

  missing="$(first_missing_local "$work" "$n")"
  if stopped_by_timeout "$RENDER_STATUS" "$RENDER_ELAPSED_MS" "$((n * TIMEOUT_PER_FRAME))"; then
    reason="timed out after $((n * TIMEOUT_PER_FRAME)) s"
  elif [ "$RENDER_STATUS" -ne 0 ]; then reason="the app exited with status $RENDER_STATUS"
  elif log_has_error "$log"; then reason="the app logged an ERROR"
  elif [ -n "$missing" ]; then reason="the app did not write all $n frames"
  fi
  [ -z "$reason" ] || fail_chunk "$chunk" "$g0" "$n" "$work" "$log" "$reason" "$missing"
  promote_frames "$work" "$g0" "$n"
}

print_progress() { # print_progress <frames done>
  awk -v done="$1" -v total="$((END_FRAME - FIRST_FRAME))" -v ms="$RENDERED_MS" -v rendered="$RENDERED_FRAMES" \
    -v per_second="$MS_PER_SECOND" 'BEGIN {
      if (rendered == 0) { printf "progress: %d of %d frames\n", done, total; exit }
      mean = ms / rendered / per_second
      printf "progress: %d of %d frames, mean %.2f s/frame, about %.0f s left\n",
        done, total, mean, mean * (total - done)
    }'
}

finish_video() {
  local command line
  command=(ffmpeg -y -framerate "$FPS" -i "$OUT_DIR/frames/$GLOBAL_FRAME_PATTERN"
    -c:v libx264 -pix_fmt yuv420p -frames:v "$TOTAL_FRAMES" "${VIDEO:-VIDEO.mp4}")
  line="$(printf '%q ' "${command[@]}")"
  if [ -z "$VIDEO" ]; then
    echo "all $TOTAL_FRAMES frames exist; to make a video:"
    echo "  $line"
    return 0
  fi
  echo "encoding: $line"
  "${command[@]}" < /dev/null || fail "ffmpeg failed (command: $line)"
  echo "video: $VIDEO"
}

# Fails, naming the missing ranges, unless all F frames of the cycle exist.
check_all_frames_exist() {
  local missing
  missing="$(missing_frame_ranges "$OUT_DIR/frames" 0 "$TOTAL_FRAMES")"
  [ -z "$missing" ] || fail "$(count_frames_in_ranges <<< "$missing") of $TOTAL_FRAMES frames are missing" \
    "from $OUT_DIR/frames (ranges FROM:TO, TO excluded): $(paste -sd' ' <<< "$missing")"
}

# Renders the chunks of the range; the chunk grid is global, cut at the range's ends.
render_range() {
  local chunk g0 g1 n frames_done=0
  RENDERED_MS=0
  RENDERED_FRAMES=0
  for ((chunk = FIRST_FRAME / CHUNK; chunk * CHUNK < END_FRAME; chunk++)); do
    g0=$((chunk * CHUNK < FIRST_FRAME ? FIRST_FRAME : chunk * CHUNK))
    g1=$(((chunk + 1) * CHUNK > END_FRAME ? END_FRAME : (chunk + 1) * CHUNK))
    n=$((g1 - g0))
    if chunk_complete "$g0" "$n"; then
      echo "chunk $chunk: frames $g0 to $((g0 + n - 1)) exist, skipped"
    else
      render_chunk "$chunk" "$g0" "$n"
    fi
    frames_done=$((frames_done + n))
    print_progress "$frames_done"
  done
}

main() {
  parse_args "$@"
  check_environment
  if $ASSEMBLE; then
    check_all_frames_exist
    finish_video
    return 0
  fi
  RENDER_STATE_DIR="$(mktemp -d)"
  trap 'rm -rf "$RENDER_STATE_DIR"' EXIT
  trap on_interrupt INT TERM HUP

  render_range
  if [ "$((END_FRAME - FIRST_FRAME))" -eq "$TOTAL_FRAMES" ]; then
    finish_video
  else
    echo "frames $FIRST_FRAME to $((END_FRAME - 1)) of $TOTAL_FRAMES exist"
  fi
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
