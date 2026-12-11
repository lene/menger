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
# container's memory (`--memory`), which is why MENGER_RENDER_OUTPUT_LIMIT_MIB must be smaller than
# MENGER_RENDER_MEMORY, and why it defaults to 1 GiB, not more.
#
# A tmpfs cannot be `docker cp`ed, and what is in it is gone with the container. So the window's
# shell does not end when the app does (EXPORT_HAND_OVER): it says so and waits, up to
# EXPORT_HOLD_SECONDS, until this launcher has read the directory (collect_export): one
# `docker exec` of a fixed `tar -c`, whose stream collect-export.py extracts itself, entry by entry,
# regular files and directories only, below the host's `export/`. A launcher that is killed leaves
# a container that ends by itself EXPORT_HOLD_SECONDS after its window is closed, and no copy.
#
# The window's state (`MENGER_WINDOW_STATE_FILE`, in the container's /tmp, not in `export/`) is
# read the same way every second, checked, and written next to the scene, where the agent looks.

OUTPUT_DIR_NAME=export
OUTPUT_LIMIT_MIB="${MENGER_RENDER_OUTPUT_LIMIT_MIB:-1024}"
OUTPUT_MAX_FILES=100000        # an export of 36000 frames and its video fit (tmpfs nr_inodes)
OUTPUT_LIMIT_MAX_DIGITS=7
EXPORT_HOLD_SECONDS=60         # how long the container waits for the copy after the app ended
EXPORT_DONE_MARK=/tmp/.window-exited       # the window's shell: the app has ended
EXPORT_RELEASE_MARK=/tmp/.export-released  # this launcher: the copy is done
WINDOW_STATE_PATH=/tmp/.window-state.json  # in the container
WINDOW_STATE_MAX_BYTES=65536   # a state is a few hundred bytes
OUTPUT_BOUND_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
EXPORT_POLL_SECONDS=0.2

# What the window's shell runs after the app: the marker the collector waits for, then the wait.
# shellcheck disable=SC2016  # the variables are the container shell's
EXPORT_HAND_OVER=': > '$EXPORT_DONE_MARK'
n=0
while [ ! -e '$EXPORT_RELEASE_MARK' ] && [ "$n" -lt '$((EXPORT_HOLD_SECONDS * 5))' ]; do
  sleep '$EXPORT_POLL_SECONDS'; n=$((n + 1))
done'
# What `docker exec` runs in the container to read the directory: as soon as the app has ended.
# shellcheck disable=SC2016
EXPORT_PACK='until [ -e '$EXPORT_DONE_MARK' ]; do sleep '$EXPORT_POLL_SECONDS'; done
exec tar -c -f - -C "$1" .'

# bytes_of <docker memory size>: 12g -> bytes; fails for what docker would not take either.
bytes_of() {
  local unit=1
  [[ "$1" =~ ^([0-9]{1,12})([bBkKmMgG]?)$ ]] || return 1
  case "${BASH_REMATCH[2]}" in
    k|K) unit=1024 ;; m|M) unit=$((1 << 20)) ;; g|G) unit=$((1 << 30)) ;;
  esac
  echo $((10#${BASH_REMATCH[1]} * unit))
}

# check_output_limit <memory>: MENGER_RENDER_OUTPUT_LIMIT_MIB is a whole number of MiB, 1 or more,
# and below the container's memory, which its pages count against.
check_output_limit() {
  local message="render window: MENGER_RENDER_OUTPUT_LIMIT_MIB must be a whole number of MiB,"
  local memory_bytes
  [[ "$OUTPUT_LIMIT_MIB" =~ ^[0-9]{1,$OUTPUT_LIMIT_MAX_DIGITS}$ ]] &&
    [ "$((10#$OUTPUT_LIMIT_MIB))" -ge 1 ] || refuse "$message got '$OUTPUT_LIMIT_MIB'"
  OUTPUT_LIMIT_BYTES_TOTAL=$((10#$OUTPUT_LIMIT_MIB * 1024 * 1024))
  message="render window: MENGER_RENDER_OUTPUT_LIMIT_MIB ($OUTPUT_LIMIT_MIB) must be below"
  message="$message MENGER_RENDER_MEMORY ($1): the export directory is in the container's memory"
  if memory_bytes="$(bytes_of "$1")" && [ "$OUTPUT_LIMIT_BYTES_TOTAL" -ge "$memory_bytes" ]; then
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

# copy_window_state <container> <to>: the container's state file, if it is a JSON object of at
# most WINDOW_STATE_MAX_BYTES, to <to>, atomically. The container writes it; nothing it makes is
# trusted until it is checked here. `dd` with a non-blocking open reads a FIFO as empty.
copy_window_state() {
  docker exec "$1" dd if="$WINDOW_STATE_PATH" bs=$((WINDOW_STATE_MAX_BYTES + 1)) count=1 \
    iflag=nonblock status=none 2>/dev/null |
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

# sync_window_state <container> <to> <pid>...: copy_window_state every second, for as long as all
# the pids (the docker client and the launcher) run.
sync_window_state() {
  local name="$1" to="$2"; shift 2
  while alive "$@"; do
    copy_window_state "$name" "$to"
    sleep 1
  done
}

# collect_export <container> <to> <state file target> <pid>...: when the window's app has ended,
# the container's export directory is copied to OUTPUT_DIR (collect-export.py), the state file
# is read one last time, and the container is told to end. Gives up if a pid is gone before the
# container runs. A copy that has started is finished even if the launcher was killed meanwhile.
collect_export() {
  local name="$1" state_target="$2"; shift 2
  until [ "$(docker inspect -f '{{.State.Running}}' "$name" 2>/dev/null)" = true ]; do
    alive "$@" || return 0
    sleep "$EXPORT_POLL_SECONDS"
  done
  docker exec "$name" /bin/sh -c "$EXPORT_PACK" sh "$OUTPUT_DIR" 2>/dev/null |
    python3 "$OUTPUT_BOUND_DIR/collect-export.py" "$OUTPUT_DIR" "$OUTPUT_LIMIT_BYTES_TOTAL" \
      "$OUTPUT_MAX_FILES" >&2 || true
  copy_window_state "$name" "$state_target"
  docker exec "$name" touch "$EXPORT_RELEASE_MARK" >/dev/null 2>&1 || true
}
