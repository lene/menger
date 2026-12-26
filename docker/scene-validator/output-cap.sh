# shellcheck shell=bash
# Sourced by run-sandboxed.sh and run-render-window.sh: a cap on what a container may print
# through the launcher (menger#140). The scene's code runs in the container and its output used to
# go, unbounded, to the daemon's log (see --log-driver none in attestation.sh) and to the caller
# (the scene agent captures it in memory): `while true do println("x" * 1_000_000)` ran for the
# whole time limit.

# What a launcher passes on of each stream, in bytes. The validator's result document may not be
# longer either (run-sandboxed.sh's verify_single_result). The environment may lower or raise it
# for a test.
OUTPUT_LIMIT_BYTES="${MENGER_OUTPUT_LIMIT_BYTES:-$((16 * 1024 * 1024))}"

# capped_copy: stdin to stdout, at most OUTPUT_LIMIT_BYTES of it. What is past the cap is read and
# dropped (not left unread: the writer would block, or die of SIGPIPE, with the container still
# running), after a marker line says that the output was cut. GNU `head -c` reads no more of a
# pipe than it writes, so the byte after the cap is still there to be seen; where `head` reads
# ahead, the cap holds and the marker may be missing.
#
# `head -c` is run unbuffered (stdbuf, GNU coreutils): its stdio otherwise holds the output back
# until its input ends, which for a window that runs for hours is no output at all.
capped_copy() {
  local past unbuffered=()
  ! command -v stdbuf >/dev/null || unbuffered=(stdbuf -o0)
  "${unbuffered[@]}" head -c "$OUTPUT_LIMIT_BYTES"
  past="$(head -c 1 | wc -c)"
  if [ "$past" -gt 0 ]; then
    printf '\n[menger: output truncated after %s bytes]\n' "$OUTPUT_LIMIT_BYTES"
    cat > /dev/null
  fi
}

# run_capped <fifo-dir> <stdout-file or -> <command...>: runs the command with its stdout (into
# the file, or to this process's stdout when `-`) and its stderr (to this process's stderr) both
# through capped_copy, and returns the command's own exit status once both copies have finished.
# <fifo-dir> is an empty directory the caller owns and removes.
run_capped() {
  local dir="$1" out="$2"; shift 2
  local out_pid err_pid status=0
  mkfifo "$dir/out" "$dir/err"
  if [ "$out" = - ]; then capped_copy < "$dir/out" & else capped_copy < "$dir/out" > "$out" & fi
  out_pid=$!
  capped_copy < "$dir/err" >&2 &
  err_pid=$!
  "$@" > "$dir/out" 2> "$dir/err" || status=$?
  wait "$out_pid" "$err_pid" || true
  return "$status"
}

# The line prefix with which the window (WindowEvents.Marker, menger-app) prints each of its
# events on stdout when MENGER_WINDOW_EVENTS_STDOUT=1: it cannot write them next to its scene.
WINDOW_EVENT_MARKER="menger-window-event "

# split_window_events <events-file>: stdin to stdout, line by line and unbuffered (the window runs
# for hours and the scene agent polls the file), except that a line with the marker is written,
# without it, to the end of <events-file> instead. What reaches it has passed capped_copy, so the
# events file is bounded by the stdout cap with everything else the window prints. A marked line
# that does not end in `}` is most likely one the cap cut off: dropped. That is a heuristic, not a
# guarantee of whole JSON lines (a scene's own output can print a line that has the marker and ends
# in `}`), so a reader of the file parses line by line and skips what is not JSON.
# The window prints a newline before each marked line (WindowEvents.writeMarked), so that a scene's
# output without a final newline cannot glue its text to the front of an event.
# GNU sed's -u flushes each line and each `w` (mawk, the usual awk, holds a pipe's input back).
split_window_events() {
  sed -u -n \
    -e "/^$WINDOW_EVENT_MARKER/{" \
    -e '/}$/{' \
    -e "s/^$WINDOW_EVENT_MARKER//" \
    -e "w $1" \
    -e '}' \
    -e 'd' \
    -e '}' \
    -e 'p'
}
