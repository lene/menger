# shellcheck shell=bash
# Sourced by run-render-window.sh: what bounds what the window's container may write to the host
# (menger#78). The container used to get the scene's whole directory read-write, for two reasons:
# the window writes `<scene>.window-state.json` next to the scene (the scene agent reads it), and
# an export (`--save-name`, `--video`) writes where the agent points it. Generated scene code
# could therefore fill the host's disk, and write next to the scene and the session's files.
#
# Now the scene's directory is mounted read-only, and the one directory the container may write is
# its `export/` (the scene agent's own export directory, adapters/scene_export.py), bounded by:
#   * `--ulimit fsize`: no single file longer than the limit (the write fails with EFBIG);
#   * a guard that stops the container (`docker kill`) when the directory holds more than the
#     limit: many files add up. The guard polls, so what a scene can write past the limit is what
#     it writes in one poll interval (at most OUTPUT_POLL_SECONDS of the disk's speed).
# The window state goes to `export/.window-state.json` (MENGER_WINDOW_STATE_FILE), and the
# launcher copies it, validated, next to the scene, where the agent looks for it.

OUTPUT_DIR_NAME=export
OUTPUT_LIMIT_MIB="${MENGER_RENDER_OUTPUT_LIMIT_MIB:-4096}"   # per file, and for the directory
OUTPUT_POLL_SECONDS=0.1
OUTPUT_MAX_NEW_FILES=100000    # an export of 36000 frames and its video fit
WINDOW_STATE_NAME=.window-state.json
WINDOW_STATE_MAX_BYTES=65536   # a state is a few hundred bytes
OUTPUT_LIMIT_MAX_DIGITS=7

# check_output_limit: MENGER_RENDER_OUTPUT_LIMIT_MIB is a whole number of MiB, 1 or more.
check_output_limit() {
  local message="render window: MENGER_RENDER_OUTPUT_LIMIT_MIB must be a whole number of MiB,"
  [[ "$OUTPUT_LIMIT_MIB" =~ ^[0-9]{1,$OUTPUT_LIMIT_MAX_DIGITS}$ ]] &&
    [ "$((10#$OUTPUT_LIMIT_MIB))" -ge 1 ] || refuse "$message got '$OUTPUT_LIMIT_MIB'"
  OUTPUT_LIMIT_BYTES_TOTAL=$((10#$OUTPUT_LIMIT_MIB * 1024 * 1024))
}

# prepare_output_dir <scene dir>: OUTPUT_DIR, made (not through a link) under the scene's directory.
prepare_output_dir() {
  OUTPUT_DIR="$1/$OUTPUT_DIR_NAME"
  [ ! -L "$OUTPUT_DIR" ] || refuse "render window: $OUTPUT_DIR may not be a symlink"
  mkdir -p -- "$OUTPUT_DIR" || refuse "render window: cannot create $OUTPUT_DIR"
}

# guard_output_dir <dir> <container>: ends the container when <dir> has grown by more than the
# limit (in bytes, or by OUTPUT_MAX_NEW_FILES files) since the guard started; what earlier exports
# left there does not count.
guard_output_dir() {
  local dir="$1" name="$2" bytes files
  bytes="$(du -sb -- "$dir" 2>/dev/null | cut -f1)"
  files="$(du -s --inodes -- "$dir" 2>/dev/null | cut -f1)"
  local used_bytes used_files
  while sleep "$OUTPUT_POLL_SECONDS"; do
    used_bytes="$(du -sb -- "$dir" 2>/dev/null | cut -f1)"
    used_files="$(du -s --inodes -- "$dir" 2>/dev/null | cut -f1)"
    if [ $((${used_bytes:-0} - ${bytes:-0})) -gt "$OUTPUT_LIMIT_BYTES_TOTAL" ] ||
       [ $((${used_files:-0} - ${files:-0})) -gt "$OUTPUT_MAX_NEW_FILES" ]; then
      echo "render window: $dir grew by more than $OUTPUT_LIMIT_MIB MiB or $OUTPUT_MAX_NEW_FILES" \
        "files; the window is stopped (MENGER_RENDER_OUTPUT_LIMIT_MIB)" >&2
      docker kill "$name" >/dev/null 2>&1 || true
      return 0
    fi
  done
}

# copy_window_state <from> <to>: <from>, if it is a plain file (not a link) of at most
# WINDOW_STATE_MAX_BYTES holding a JSON object, to <to>, atomically. The container writes <from>;
# nothing it makes is trusted until it is checked here.
copy_window_state() {
  python3 - "$1" "$2" "$WINDOW_STATE_MAX_BYTES" <<'PY' 2>/dev/null || true
import json, os, sys
source, target, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    fd = os.open(source, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    data = os.read(fd, limit + 1)
    os.close(fd)
    if len(data) > limit or not isinstance(json.loads(data), dict):
        sys.exit(0)
except (OSError, ValueError):
    sys.exit(0)
temporary = f"{target}.tmp{os.getpid()}"
with open(temporary, "wb") as out:
    out.write(data)
os.replace(temporary, target)
PY
}

# sync_window_state <from> <to>: copy_window_state every second.
sync_window_state() {
  while sleep 1; do copy_window_state "$1" "$2"; done
}
