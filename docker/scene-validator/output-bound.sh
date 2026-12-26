# shellcheck shell=bash
# Sourced by run-render-window.sh: what the window's container may write, and how that gets to the
# host (menger#78). The container used to get the scene's whole directory read-write, so generated
# scene code could fill the host's disk and write next to the scene and the session's files. A guard
# that measured the host directory (du) did not hold either: a subdirectory with mode 000 counts as
# empty, and a file that was unlinked while open is not in the directory at all.
#
# Now the scene's directory is mounted read-only, and `export/` beside it (the scene agent's own
# export directory, adapters/scene_export.py) is a tmpfs inside the container, of a fixed size:
# the kernel refuses what does not fit, however it was written. Its pages count against the
# container's memory (`--memory`), so the limit has to fit into it next to the window's heap, its
# /tmp and some native memory (check_output_limit).
#
# A tmpfs cannot be `docker cp`ed, and what is in it is gone with the container. So the window's
# shell does not end when the app does (EXPORT_HAND_OVER): it says so and waits until this launcher
# has read the directory (collect_export): one `docker exec` of a fixed `tar -c`, whose stream
# collect-export.py extracts itself, entry by entry, regular files and directories only, below the
# host's `export/`. The container waits EXPORT_HOLD_SECONDS for the copy to begin and, once it has,
# as long as a copy may take (EXPORT_COPY_SECONDS), which the copy itself is held to. A launcher
# killed together with everything it started leaves a container that ends by itself, and no copy.
# On TERM, INT or HUP the launcher copies first, then stops the container (copy_on_signal).
#
# The window's state (`MENGER_WINDOW_STATE_FILE`, in the container's /tmp, not in `export/`) is
# read the same way every second, checked, and written next to the scene, where the agent looks.
# A copy that fails says why on stderr (report_lost_export): this is the user's data.

OUTPUT_DIR_NAME=export
OUTPUT_LIMIT_MIB="${MENGER_RENDER_OUTPUT_LIMIT_MIB:-1024}"
OUTPUT_MAX_FILES=100000        # an export of 36000 frames and its video fit (tmpfs nr_inodes)
OUTPUT_LIMIT_MAX_DIGITS=7
# What the window needs in its memory besides the export directory: the heap (-J-Xmx8g of
# menger-app/build.sbt), /tmp (the tmpfs of run-render-window.sh) and native memory, drivers and
# the OptiX cache copy.
WINDOW_HEAP_MIB=8192
WINDOW_TMP_MIB=2048            # = the size of /tmp in run-render-window.sh
NATIVE_HEADROOM_MIB=1024
EXPORT_HOLD_SECONDS=60         # how long the container waits for the copy to begin
EXPORT_COPY_SECONDS=300        # the longest a copy (tar and extraction) may take
EXPORT_COMMAND_SECONDS=10      # the longest any one docker command that only asks may take
EXPORT_DONE_MARK=/tmp/.window-exited       # the window's shell: the app has ended
EXPORT_PULLING_MARK=/tmp/.export-pulling   # the pack: the directory is being read
EXPORT_RELEASE_MARK=/tmp/.export-released  # this launcher: the copy is done
WINDOW_STATE_PATH=/tmp/.window-state.json  # in the container
WINDOW_STATE_MAX_BYTES=65536   # a state is a few hundred bytes
OUTPUT_BOUND_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
EXPORT_POLL_SECONDS=0.2
# The container's own programs, by absolute path: what the scene put in a PATH is not run.
CONTAINER_PATH=/usr/bin:/bin

# What the window's shell runs after the app: the marker the launcher waits for, then the wait.
# shellcheck disable=SC2016  # the variables are the container shell's
EXPORT_HAND_OVER=': > '$EXPORT_DONE_MARK'
n=0
while [ ! -e '$EXPORT_RELEASE_MARK' ]; do
  limit='$((EXPORT_HOLD_SECONDS * 5))'
  [ ! -e '$EXPORT_PULLING_MARK' ] || limit='$(((EXPORT_COPY_SECONDS + 30) * 5))'
  [ "$n" -lt "$limit" ] || break
  sleep '$EXPORT_POLL_SECONDS'; n=$((n + 1))
done'
# What `docker exec` runs in the container to read the directory.
# shellcheck disable=SC2016
EXPORT_PACK='PATH='$CONTAINER_PATH'
: > '$EXPORT_PULLING_MARK'
exec timeout '$EXPORT_COPY_SECONDS' /bin/tar -c -f - -C "$1" .'

# bytes_of <docker memory size>: 12g -> bytes; fails for what docker would not take either.
bytes_of() {
  local unit=1
  [[ "$1" =~ ^([0-9]{1,12})([bBkKmMgG]?)$ ]] || return 1
  case "${BASH_REMATCH[2]}" in
    k|K) unit=1024 ;; m|M) unit=$((1 << 20)) ;; g|G) unit=$((1 << 30)) ;;
  esac
  echo $((10#${BASH_REMATCH[1]} * unit))
}

# check_output_limit <memory>: MENGER_RENDER_OUTPUT_LIMIT_MIB is a whole number of MiB,
# 1 or more, and the export directory fits into the container's memory (its pages are counted
# there) together with the heap, the /tmp tmpfs and NATIVE_HEADROOM_MIB. A tmpfs bigger than that
# would be a limit the window is OOM-killed at instead of a write error.
check_output_limit() {
  local message="render window: MENGER_RENDER_OUTPUT_LIMIT_MIB must be a whole number of MiB,"
  local memory_bytes needed
  [[ "$OUTPUT_LIMIT_MIB" =~ ^[0-9]{1,$OUTPUT_LIMIT_MAX_DIGITS}$ ]] &&
    [ "$((10#$OUTPUT_LIMIT_MIB))" -ge 1 ] || refuse "$message got '$OUTPUT_LIMIT_MIB'"
  OUTPUT_LIMIT_BYTES_TOTAL=$((10#$OUTPUT_LIMIT_MIB * 1024 * 1024))
  [ "${MENGER_TEST_ONLY_NO_MEMORY_BUDGET:-}" != 1 ] || return 0
  needed=$((WINDOW_HEAP_MIB + WINDOW_TMP_MIB + NATIVE_HEADROOM_MIB + 10#$OUTPUT_LIMIT_MIB))
  message="render window: the window needs $needed MiB of memory with an export directory of"
  message="$message $OUTPUT_LIMIT_MIB MiB (heap $WINDOW_HEAP_MIB, /tmp $WINDOW_TMP_MIB, native"
  message="$message headroom $NATIVE_HEADROOM_MIB) but MENGER_RENDER_MEMORY is $1 (defaults: 12g"
  message="$message and 1024 MiB): lower MENGER_RENDER_OUTPUT_LIMIT_MIB or raise"
  message="$message MENGER_RENDER_MEMORY"
  if memory_bytes="$(bytes_of "$1")" && [ $((needed << 20)) -gt "$memory_bytes" ]; then
    refuse "$message"
  fi
}

# prepare_output_dir <scene dir>: OUTPUT_DIR, made (not through a link) under the scene's
# directory: the host side of the export, and the mount point of the container's tmpfs.
prepare_output_dir() {
  OUTPUT_DIR="$1/$OUTPUT_DIR_NAME"
  [ ! -L "$OUTPUT_DIR" ] || refuse "render window: $OUTPUT_DIR may not be a symlink"
  mkdir -p -- "$OUTPUT_DIR" || refuse "render window: cannot create $OUTPUT_DIR"
}

# output_tmpfs: the value of `--tmpfs` for OUTPUT_DIR: the owner's alone, no program run from it.
output_tmpfs() {
  printf '%s:rw,noexec,nosuid,nodev,size=%s,nr_inodes=%s,mode=0700,uid=%s,gid=%s\n' \
    "$OUTPUT_DIR" "$OUTPUT_LIMIT_BYTES_TOTAL" "$OUTPUT_MAX_FILES" "$(id -u)" "$(id -g)"
}

# alive <pid>...: all of them are still running.
alive() {
  local pid
  for pid in "$@"; do kill -0 "$pid" 2>/dev/null || return 1; done
}

# in_container <container> <seconds> <command>...: `docker exec`, ended after <seconds>.
in_container() {
  local name="$1" seconds="$2"; shift 2
  timeout --kill-after=5 "$seconds" docker exec "$name" "$@"
}

# container_state <container>: "<running> <oom killed>" as docker has it, empty when it has no
# such container.
container_state() {
  timeout "$EXPORT_COMMAND_SECONDS" docker inspect \
    -f '{{.State.Running}} {{.State.OOMKilled}}' "$1" 2>/dev/null || true
}

# copy_window_state <container> <to>: the container's state file, if it is a JSON object of at
# most WINDOW_STATE_MAX_BYTES, to <to>, atomically. The container writes it; nothing it makes is
# trusted until it is checked here. `dd` with a non-blocking open reads a FIFO as empty.
copy_window_state() {
  in_container "$1" "$EXPORT_COMMAND_SECONDS" /bin/dd if="$WINDOW_STATE_PATH" \
    bs=$((WINDOW_STATE_MAX_BYTES + 1)) count=1 iflag=nonblock status=none 2>/dev/null |
  python3 -c '
import json, os, sys
target, limit = sys.argv[1], int(sys.argv[2])
data = sys.stdin.buffer.read(limit + 1)
try:
    if not data or len(data) > limit or not isinstance(json.loads(data), dict):
        sys.exit(0)
except ValueError:
    sys.exit(0)
temporary = f"{target}.tmp{os.getpid()}"
with open(temporary, "wb") as out:
    out.write(data)
os.replace(temporary, target)' "$2" "$WINDOW_STATE_MAX_BYTES" 2>/dev/null || true
}

# report_lost_export <what happened> <container state> [docker's own words]: the user's exports did
# not arrive; say so and why, as far as it is known.
report_lost_export() {
  local reason="$1" state="$2" said="${3:-}"
  case "$state" in
    *" true") reason="$reason; the container was OOM-killed (MENGER_RENDER_MEMORY)" ;;
  esac
  [ -z "$said" ] || reason="$reason: $said"
  echo "render window: export not copied: $reason (last state '${state:-unknown}')" >&2
}

# collect_export <container> <state file target> <launcher pid> <docker client pid> <work dir>: for
# as long as the docker client runs, the state file is copied every second (while the launcher
# runs); when the window's app has ended (EXPORT_DONE_MARK, or the launcher made it on a signal),
# the container's export directory is copied to OUTPUT_DIR (collect-export.py), the state file
# is read one last time, and the container is told to end. A copy that has started is finished even
# if the launcher was killed meanwhile. Runs in the background: a failing command ends no part
# of it.
collect_export() {
  local name="$1" state_target="$2" launcher="$3" client="$4" work="$5"
  local state="" last="" started="" seen_done="" status said
  set +e
  while alive "$client"; do
    state="$(container_state "$name")"
    case "$state" in
      "true "*)
        started=1; last="$state"
        alive "$launcher" && copy_window_state "$name" "$state_target"
        in_container "$name" "$EXPORT_COMMAND_SECONDS" /usr/bin/test -e "$EXPORT_DONE_MARK" \
          >/dev/null 2>&1 && { seen_done=1; break; }
        sleep 1 ;;
      *) [ -z "$started" ] || break
        sleep "$EXPORT_POLL_SECONDS" ;;
    esac
  done
  if [ -z "$seen_done" ]; then
    [ -z "$started" ] || report_lost_export "the container ended before its export could be read" \
      "$last"
    return 0
  fi
  timeout --kill-after=5 "$EXPORT_COPY_SECONDS" docker exec "$name" /bin/sh -c "$EXPORT_PACK" sh \
    "$OUTPUT_DIR" 2> "$work/export.err" |
    timeout --kill-after=5 "$((EXPORT_COPY_SECONDS + 10))" python3 \
      "$OUTPUT_BOUND_DIR/collect-export.py" "$OUTPUT_DIR" "$OUTPUT_LIMIT_BYTES_TOTAL" \
      "$OUTPUT_MAX_FILES" "$EXPORT_COPY_SECONDS" >&2
  status="${PIPESTATUS[0]}"
  said="$(head -c 300 "$work/export.err" | tr '\n' ' ')"
  # tar says 0, 1 (a file changed as it was read) or 2 (a file it could not read: mode 000, say).
  if [ "$status" -gt 2 ]; then
    state="$(container_state "$name")"
    report_lost_export "docker exec failed (exit $status)" "${state:-$last}" "$said"
  elif [ -n "$said" ]; then
    echo "render window: export: the container's tar said: $said" >&2
  fi
  copy_window_state "$name" "$state_target"
  in_container "$name" "$EXPORT_COMMAND_SECONDS" /usr/bin/touch "$EXPORT_RELEASE_MARK" \
    >/dev/null 2>&1
}

# copy_on_signal <container> <collector pid>: the launcher was told to end (TERM, INT, HUP). The
# exports are the user's: ask for the copy at once (the app is not waited for), and wait for it,
# for at most as long as a copy may take. The container is stopped by the caller afterwards.
copy_on_signal() {
  local name="$1" collector="$2" waited=0
  alive "$collector" || return 0
  echo "render window: ending; copying the export directory first" >&2
  in_container "$name" "$EXPORT_COMMAND_SECONDS" /usr/bin/touch "$EXPORT_DONE_MARK" \
    >/dev/null 2>&1
  while alive "$collector" && [ "$waited" -lt $((EXPORT_COPY_SECONDS + 15)) ]; do
    sleep 1; waited=$((waited + 1))
  done
}
