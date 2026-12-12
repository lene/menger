# shellcheck shell=bash
# Sourced by run-render-window.sh: the render caps of menger.dsl.ResourceLimits (decided by the
# user 2026-12-10: "8K, 36k frames"; menger#140), applied before the host X server is started.
# The server (Xvfb/Xephyr) is sized from --width/--height outside any cgroup, so the app's own
# check, inside the container and later, comes too late. test-containment.sh holds these numbers
# to ResourceLimits'.
# shellcheck source=refused-result.sh
. "$(dirname "${BASH_SOURCE[0]}")/refused-result.sh"   # refuse

RENDER_UHD_8K_WIDTH=7680
RENDER_UHD_8K_HEIGHT=4320
RENDER_MAX_WIDTH=$RENDER_UHD_8K_WIDTH
RENDER_MAX_HEIGHT=$RENDER_UHD_8K_WIDTH
RENDER_MAX_PIXELS=$((RENDER_UHD_8K_WIDTH * RENDER_UHD_8K_HEIGHT))
RENDER_MAX_FRAMES=36000
RENDER_MAX_DIGITS=9   # more digits than any cap has: refused before the shell does arithmetic on it

# check_render_value <option> <value> <max>: <value> is a whole number from 1 to <max>. Each value
# alone: tested as one string with its neighbour, "800" and "" passed as 800.
check_render_value() {
  local option="$1" value="$2" max="$3"
  [[ "$value" =~ ^[0-9]{1,$RENDER_MAX_DIGITS}$ ]] && [ "$((10#$value))" -ge 1 ] &&
    [ "$((10#$value))" -le "$max" ] ||
    refuse "render window: $option must be a whole number from 1 to $max, got '$value'"
}

# animate_frames_total <spec>...: the frames of all --animate specs ("frames=N:rot-y=0-90"), added
# up as CliValidation does, in ANIMATE_FRAMES. A spec without frames=N counts as none (the app
# refuses it); a frames value that is no number is refused here, before any arithmetic on it.
animate_frames_total() {
  local spec part
  ANIMATE_FRAMES=0
  for spec in "$@"; do
    for part in ${spec//:/ }; do
      [[ "$part" == frames=* ]] || continue
      check_render_value "--animate frames" "${part#frames=}" "$RENDER_MAX_FRAMES"
      ANIMATE_FRAMES=$((ANIMATE_FRAMES + 10#${part#frames=}))
    done
  done
}

# check_render_caps <width> <height> <frames or empty> <--animate spec>...
check_render_caps() {
  local width="$1" height="$2" frames="$3"; shift 3
  check_render_value --width "$width" "$RENDER_MAX_WIDTH"
  check_render_value --height "$height" "$RENDER_MAX_HEIGHT"
  local message="render window: --width x --height may be at most $RENDER_MAX_PIXELS pixels"
  message+=" (8K UHD, $RENDER_UHD_8K_WIDTH x $RENDER_UHD_8K_HEIGHT), got $width x $height"
  [ "$((10#$width * 10#$height))" -le "$RENDER_MAX_PIXELS" ] || refuse "$message"
  [ -z "$frames" ] || check_render_value --frames "$frames" "$RENDER_MAX_FRAMES"
  animate_frames_total "$@"
  message="render window: --animate's frames=N parts may be at most $RENDER_MAX_FRAMES together,"
  [ "$ANIMATE_FRAMES" -le "$RENDER_MAX_FRAMES" ] || refuse "$message got $ANIMATE_FRAMES"
}
