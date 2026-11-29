#!/usr/bin/env bash
# Shared by render-cycle.sh and render-cycle-spot.sh: the global frame naming of a cycle's
# frames directory and what is missing from it. Sourced, never run; it sets no shell options.

GLOBAL_FRAME_PATTERN='f_%05d.png'

# missing_frame_ranges <frames dir> <from> <to>: the frames FROM (inclusive) to TO (exclusive) that
# do not exist as non-empty files, as contiguous half-open ranges "A:B", one per line; nothing if all exist.
missing_frame_ranges() {
  local dir="$1" from="$2" to="$3" i name run_start=""
  for ((i = from; i < to; i++)); do
    # shellcheck disable=SC2059
    printf -v name "$GLOBAL_FRAME_PATTERN" "$i"
    if [ -s "$dir/$name" ]; then
      if [ -n "$run_start" ]; then echo "$run_start:$i"; run_start=""; fi
    elif [ -z "$run_start" ]; then
      run_start="$i"
    fi
  done
  if [ -n "$run_start" ]; then echo "$run_start:$to"; fi
}

# count_frames_in_ranges: the number of frames in the "A:B" ranges read from stdin.
count_frames_in_ranges() {
  awk -F: '{ n += $2 - $1 } END { print n + 0 }'
}

# cycle_frame_count <seconds> <fps>: F = round(seconds x fps), the number of frames of a cycle.
cycle_frame_count() { awk -v t="$1" -v fps="$2" 'BEGIN { print int(t * fps + 0.5) }'; }
