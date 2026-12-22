#!/usr/bin/env bash
# The render window the scene agent shows accepted scenes in, run inside the same containment as
# validation (review 2026-10-14, menger#77). The window compiles and runs the generated scene, so
# running it on the host made "generated code only runs in the sandbox" false on the main path.
#
# A drop-in for menger-app's launcher: the same arguments, `--scene <file>` required. Adds what a
# window needs and nothing more: the GPU (CDI), a nested X display of its own (Xephyr, below)
# with a cookie for it only, and the scene's own directory, read-only, at its host path (the agent
# replaces `current.scala` atomically, so a single-file mount would go stale). Point the scene
# there from a directory holding nothing else -- the agent uses `<session>/window/`.
#
# Environment:
#   MENGER_RENDER_IMAGE                image (default menger-render-window:latest, see build.sh)
#   MENGER_RENDER_EXPECT_DSL_REVISION  refuse unless the image's DSL revision label matches
#   MENGER_TEXTURE_DIR                 mounted read-only at its host path, if set
#   MENGER_RENDER_MEMORY / _CPUS / _PIDS_LIMIT   resource bounds (12g / 4 / 1024)
#   MENGER_RENDER_OUTPUT_LIMIT_MIB     the size of the container's export/ directory (1024): a
#                                      tmpfs, so a hard limit, counted against MENGER_RENDER_MEMORY:
#                                      the heap (8 GiB), /tmp (2 GiB), 1 GiB for native memory and
#                                      this limit have to fit into it, or the launcher refuses
#   MENGER_OUTPUT_LIMIT_BYTES          what is passed on of each of the window's stdout and stderr
#                                      (16 MiB; output-cap.sh)
#   MENGER_TEST_ONLY_NO_MEMORY_BUDGET  =1: do not check that the export limit fits the memory
#                                      limit; for the containment test that lowers the latter
#   XDG_RUNTIME_DIR                    where the render lock lives (default /tmp, as the app's)
#   MENGER_RENDER_CACHE_DIR            parent of the OptiX shader caches, one per image id (default
#                                      $XDG_CACHE_HOME/menger-render-window); see optix-seed.sh
#
# Refuses (tagged `refused` result, exit 2, nothing started) a --width/--height/--frames beyond the
# caps of menger.dsl.ResourceLimits (render-caps.sh): the X server below is sized from them.
#
# The scene's directory is mounted read-only. Its `export/` directory (the scene agent's export
# directory) is a tmpfs of MENGER_RENDER_OUTPUT_LIMIT_MIB (1024) inside the container: an export's
# `--save-name`/`--video` must point into it, and what is in it is copied to the host's `export/`
# when the window has been closed (output-bound.sh), also when this launcher is told to end with
# TERM, INT or HUP (the copy comes first, then the container is stopped). The window's state file,
# which used to sit next to the scene, is read from the container every second and written there
# by this launcher.
#
# The window's events (`<scene file>.events.jsonl`, contracts/process-result.json windowEvents)
# cannot be written by the window into that read-only directory. It is started with
# MENGER_WINDOW_EVENTS_STDOUT=1 and prints each event on stdout as a line with the marker
# `menger-window-event ` before the JSON. The launcher splits its stdout (split_window_events,
# output-cap.sh): marked lines, stripped of the marker, go to `<scene file>.events.jsonl` on the
# host, written by this launcher, every other line is passed on as before. The file is created
# empty (or emptied) at launch, as the window used to (not for --headless, which has no window),
# and written line by line while the window runs. It is bounded by the stdout cap
# (MENGER_OUTPUT_LIMIT_BYTES, 16 MiB), shared with everything else the window prints: past it no
# more events arrive, and a line the cap cut is dropped. The container still writes nothing to the host but that stream and the export copy.
#
# The render lock (SA-AD-16, one interactive session) is held here, on the host: a flock on
# `$XDG_RUNTIME_DIR/menger-render-<user>.lock` (mode 0600), the app's own default lock file
# (MengerCLIOptions.defaultRenderLockPath), so that a window here and an app run directly exclude
# each other. It is taken exactly when the app takes it (Main.shouldLock): not for --headless, not
# for the frame export of an animated scene (--frames without --preview). A preview, a frozen t and
# a saved single image are windows to the app, and a static scene cannot be told from an animated
# one here, so they are locked. The lock is held around the container and the first start's OptiX
# seed run (optix-seed.sh), which may take minutes. It is not mounted into the container, so the
# app's own --render-lock-path is neither passed nor needed there. A `--render-lock-path <file>`
# given to this launcher names the host lock file instead.
#
# No time limit: the window is an interactive session, and an export may take hours. What bounds it
# is the memory/pids limits and --init. A launcher that is killed with SIGKILL leaves the container
# to the daemon, but its X server ends with it, which closes the window (the window is theirs,
# unlike the validator's run, which nobody watches and which has a deadline inside the container).
# The copier it started goes on and takes the export directory over; if that is killed too, the
# container ends EXPORT_HOLD_SECONDS after its app, and what was exported is lost with it.
#
# `--attest` (the only argument) prints one JSON line saying how this script runs its container
# (sandbox, network, root file system, image, image digest, and that the scene vocabulary check,
# menger#135, is on, which only the sandbox tests' --test-only-no-vocabulary turns off) and starts
# nothing, not even an X server: the scene agent asserts it instead of trusting the script's name (menger-scene-agent#58;
# contracts/process-result.json, launcherAttestation).
set -euo pipefail

IMAGE="${MENGER_RENDER_IMAGE:-menger-render-window:latest}"
MEMORY="${MENGER_RENDER_MEMORY:-12g}"   # the launcher's -Xmx8g plus native and driver memory
CPUS="${MENGER_RENDER_CPUS:-4}"
PIDS="${MENGER_RENDER_PIDS_LIMIT:-1024}"

# shellcheck source=refused-result.sh
. "$(dirname "$(readlink -f "$0")")/refused-result.sh"   # refuse <message>: tagged JSON, exit 2
# shellcheck source=attestation.sh
. "$(dirname "$(readlink -f "$0")")/attestation.sh"      # containment_flags, attestation
# shellcheck source=output-cap.sh
. "$(dirname "$(readlink -f "$0")")/output-cap.sh"       # OUTPUT_LIMIT_BYTES, run_capped
# shellcheck source=render-caps.sh
. "$(dirname "$(readlink -f "$0")")/render-caps.sh"      # check_render_caps
# shellcheck source=optix-seed.sh
. "$(dirname "$(readlink -f "$0")")/optix-seed.sh"       # optix_cache_dir, seed_optix_cache
# shellcheck source=output-bound.sh
. "$(dirname "$(readlink -f "$0")")/output-bound.sh"     # OUTPUT_DIR, collect_export, ...

# /tmp is exec: LWJGL and optix-jni extract their native libraries there.
containment_flags "$MEMORY" "$CPUS" "$PIDS" rw,exec,nosuid,size=2g

if [ "${1:-}" = "--attest" ]; then
  [ $# -eq 1 ] || refuse "render window: --attest takes no other argument"
  attestation "$IMAGE" "${CONTAINMENT[@]}"
  exit 0
fi

scene="" display="${DISPLAY:-}" lock="" width=800 height=600 frames="" headless="" preview=""
animate_specs=()   # the --animate values: "frames=N:rot-y=0-90" ...
args=("$@") container_args=()
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[i]}" in
    --scene) scene="${args[i + 1]:-}" ;;
    --headless) headless=1 ;;
    --preview) preview=1 ;;
    --display) display="${args[i + 1]:-}"; i=$((i + 1)); continue ;;   # the host's, not the window's
    # The host's lock file (see the header), not the container's: dropped from its arguments.
    --render-lock-path) lock="${args[i + 1]:-}"; i=$((i + 1)); continue ;;
    --render-lock-path=*) lock="${args[i]#*=}"; continue ;;
    "$TEST_ONLY_NO_VOCABULARY") turn_vocabulary_off; continue ;;
    --width|-w) width="${args[i + 1]:-}" ;;
    --width=*|-w=*) width="${args[i]#*=}" ;;
    --height|-h) height="${args[i + 1]:-}" ;;
    --height=*|-h=*) height="${args[i]#*=}" ;;
    --frames) frames="${args[i + 1]:-}" ;;
    --frames=*) frames="${args[i]#*=}" ;;
    # A list option: every value up to the next option (scallop's ArgType.LIST).
    --animate)
      for ((j = i + 1; j < ${#args[@]}; j++)); do
        [[ "${args[j]}" != -* ]] || break
        animate_specs+=("${args[j]}")
      done ;;
    --animate=*) animate_specs+=("${args[i]#*=}") ;;
  esac
  container_args+=("${args[i]}")
done
check_render_caps "$width" "$height" "$frames" ${animate_specs[@]+"${animate_specs[@]}"}
check_output_limit "$MEMORY"

# hold_render_lock <file or "">: the exclusive, non-blocking flock of SA-AD-16 ("a second request
# is refused, never queued"), on file descriptor 9 until this launcher ends. Nothing it starts
# inherits the descriptor (`9>&-`): a helper that outlives the launcher by a second must not make
# the next window start look like a second window.
hold_render_lock() {
  local file="$1"
  # The app's default: MengerCLIOptions.renderLockPath (an empty XDG_RUNTIME_DIR is unset).
  [ -n "$file" ] || file="${XDG_RUNTIME_DIR:-/tmp}/menger-render-$(id -un).lock"
  command -v flock >/dev/null || refuse "render window: flock not found (apt install util-linux)"
  # A link planted in a shared directory would make the chmod below follow it.
  [ ! -L "$file" ] || refuse "render window: the render lock may not be a symlink: $file"
  { (umask 077; : >> "$file") && chmod 600 "$file"; } 2>/dev/null \
    || refuse "render window: cannot create the render lock $file (XDG_RUNTIME_DIR set?)"
  exec 9>> "$file"
  flock -n 9 || refuse \
    "render window: another render window holds the render lock $file; close it first"
}
# A window gets a nested Xephyr on the user's display; a headless run (an export) an invisible Xvfb.
if [ -n "$headless" ]; then xserver=Xvfb package=xvfb; else xserver=Xephyr package=xserver-xephyr; fi
command -v "$xserver" >/dev/null || refuse "render window: $xserver not found (apt install $package)"
[ -f "$scene" ] || refuse "render window: scene file not found: $scene"
# The window mounts the scene's directory, and the compiler would read whatever a link points at
# (menger#142): a symlinked scene file is refused, as by run-sandboxed.sh.
[ ! -L "$scene" ] || refuse "render window: scene file may not be a symlink: $scene"
# The directory is mounted read-only but the agent replaces files in it, so it cannot be copied
# (see the header). It is resolved (`pwd -P`), mounted and handed to the window at its real path,
# so that a symlink in the path to it (/home -> /var/home, /tmp on macOS) is followed once and the
# mount source names what was checked. That narrows the window for swapping a link in before the
# mount; it does not close it, as a directory the agent writes to cannot be made immutable.
scene_dir="$(cd "$(dirname "$scene")" && pwd -P)"
scene_real="$scene_dir/$(basename "$scene")"
# The export directory is passed to --tmpfs, whose argument is split at ':'.
case "$scene_dir" in
  *:*) refuse "render window: the scene's directory $scene_dir contains ':', which the export \
directory's mount cannot be named with; move the scene to a directory without one" ;;
esac
prepare_output_dir "$scene_dir"
for ((i = 0; i < ${#container_args[@]}; i++)); do
  [ "${container_args[i]}" != "$scene" ] || container_args[i]="$scene_real"
done

display_number="${display#*:}"; display_number="${display_number%%.*}"
[[ "$display_number" =~ ^[0-9]+$ ]] || refuse "render window: no X display (DISPLAY='$display')"
socket="/tmp/.X11-unix/X$display_number"
[ -S "$socket" ] || refuse "render window: X socket $socket not found"

# The image is looked up once, here: the seed and the window run the id this gives (optix-seed.sh).
# ',' and '=' cannot be passed to --mount; refused now, before anything is created or started.
resolve_optix_image "$IMAGE" || refuse \
  "render window: image $IMAGE not found (build it: menger/docker/scene-validator/build.sh)"
case "$scene_dir${MENGER_TEXTURE_DIR:-}$OPTIX_CACHE_DIR" in
  *,*|*=*) refuse "render window: paths may not contain ',' or '='" ;;
esac

if [ -n "${MENGER_RENDER_EXPECT_DSL_REVISION:-}" ]; then
  label="$(docker inspect -f '{{index .Config.Labels "menger.dsl-content-revision"}}' "$IMAGE_ID" \
    2>/dev/null || true)"
  [ "$label" = "$MENGER_RENDER_EXPECT_DSL_REVISION" ] || refuse \
    "render image $IMAGE was built from a different DSL manifest (image: ${label:-<no label>}); rebuild it: menger/docker/scene-validator/build.sh"
fi

# The app's rule (`Main.shouldLock`, see the header): not a headless run, not a frame export.
if [ -z "$headless" ] && { [ -n "$preview" ] || [ -z "$frames" ]; }; then
  hold_render_lock "$lock"
fi

work="$(mktemp -d)"
name="menger-render-window-$$-$(date +%s)"
xserver_pid="" title_pid="" collect_pid="" reaper_pid="" splitter_pid=""
cleanup() {
  trap '' TERM INT HUP   # a second signal does not cut the copy of the user's exports short
  [ -z "$collect_pid" ] || copy_on_signal "$name" "$collect_pid"
  docker kill "$name" >/dev/null 2>&1 || true
  docker rm -f "$name" >/dev/null 2>&1 || true
  docker kill "$name-seed" >/dev/null 2>&1 || true
  [ -z "$title_pid" ] || kill "$title_pid" 2>/dev/null || true
  [ -z "$collect_pid" ] || kill "$collect_pid" 2>/dev/null || true
  [ -z "$reaper_pid" ] || kill "$reaper_pid" 2>/dev/null || true
  [ -z "$splitter_pid" ] || kill "$splitter_pid" 2>/dev/null || true
  [ -z "$xserver_pid" ] || kill "$xserver_pid" 2>/dev/null || true
  rm -rf "$work"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP

# The window gets an X server of its own, never the user's display. Any client holding the
# user's cookie can use XTEST and read input, i.e. type into a host terminal: generated scene code
# with that cookie could leave the container (menger#77 residual). An untrusted cookie would block
# that but also GLX. Xephyr is a trusted host process drawing into one window on the user's
# display; the container sees only its socket, with XTEST switched off, and a cookie for it.
key="$(mcookie)"
touch "$work/xserver.auth" "$work/xauth"
xauth -f "$work/xserver.auth" add :0 . "$key"   # the server accepts it whatever display it gets
xephyr_title="menger-render-window-$$"
if [ -n "$headless" ]; then
  server_args=(-screen 0 "${width}x${height}x24")
else
  server_args=(-screen "${width}x${height}" -no-host-grab -title "$xephyr_title")
fi
DISPLAY="$display" "$xserver" -displayfd 3 -auth "$work/xserver.auth" -extension XTEST \
  -nolisten tcp "${server_args[@]}" 3> "$work/display" 2> "$work/xserver.log" 9>&- &
xserver_pid=$!
# The X server is this launcher's: if the launcher is killed without a chance to clean up (SIGKILL),
# the X server ends too, and so does the window that was using it. Nothing is left on the display.
( while alive $$; do sleep 1; done; kill "$xserver_pid" 2>/dev/null ) 9>&- &
reaper_pid=$!
for _ in $(seq 100); do [ -s "$work/display" ] && break; sleep 0.1; done
nested="$(tr -d '[:space:]' < "$work/display")"
[[ "$nested" =~ ^[0-9]+$ ]] && [ -S "/tmp/.X11-unix/X$nested" ] \
  || refuse "render window: $xserver did not start: $(head -c 300 "$work/xserver.log")"
xauth -f "$work/xauth" add ":$nested" . "$key"
# The hostname wildcarded: the container has its own.
xauth -f "$work/xauth" nlist | sed -e 's/^..../ffff/' > "$work/xauth.list"
rm -f "$work/xauth"; touch "$work/xauth"
xauth -f "$work/xauth" nmerge "$work/xauth.list"
chmod 644 "$work/xauth"
cookie="$work/xauth"
socket="/tmp/.X11-unix/X$nested"

# No window manager runs inside Xephyr, so the window's title (render progress, the 4D rotation)
# would be invisible: copy it to the Xephyr window, as plain text.
if [ -z "$headless" ] && command -v xdotool >/dev/null; then
  (
    set +eu +o pipefail   # an empty search (no window yet) is the normal case, not an error
    outer="" shown=""
    while alive $$ && sleep 1; do
      [ -n "$outer" ] \
        || outer="$(DISPLAY="$display" xdotool search --name "^$xephyr_title\$" 2>/dev/null | head -1)"
      inner="$(DISPLAY=":$nested" XAUTHORITY="$cookie" xdotool search --name . 2>/dev/null | head -1)"
      [ -n "$outer" ] && [ -n "$inner" ] || continue
      title="$(DISPLAY=":$nested" XAUTHORITY="$cookie" xdotool getwindowname "$inner" 2>/dev/null \
        | tr -d '[:cntrl:]' | cut -c1-200)"
      [ -n "$title" ] && [ "$title" != "$shown" ] || continue
      DISPLAY="$display" xdotool set_window --name "$title" "$outer" && shown="$title"
    done
  ) 9>&- &
  title_pid=$!
fi

seed_optix_cache "$OPTIX_CACHE_DIR" "$name-seed" "$work/seed" "$IMAGE_ID" "$socket" "$cookie" \
  "$nested"

mounts=(
  --mount "type=bind,source=$scene_dir,target=$scene_dir,readonly"
  --mount "type=bind,source=$OPTIX_CACHE_DIR,target=$OPTIX_SEED_TARGET,readonly"
  --mount "type=bind,source=$socket,target=$socket,readonly"
  --mount "type=bind,source=$cookie,target=/xauth/cookie,readonly"
)
[ -z "${MENGER_TEXTURE_DIR:-}" ] \
  || mounts+=(--mount "type=bind,source=$MENGER_TEXTURE_DIR,target=$MENGER_TEXTURE_DIR,readonly")

# The events file, created or emptied here before the window can write to it. Refused when it is a
# link: the launcher writes it, and a link in the (agent-writable) directory could point anywhere.
# A headless run (an export) has no window to report on: its events go nowhere (/dev/null), and no
# file appears next to the scene.
events_file="$scene_real.events.jsonl"
if [ -n "$headless" ]; then
  events_file=/dev/null
else
  [ ! -L "$events_file" ] || refuse "render window: the events file may not be a symlink: $events_file"
  : > "$events_file" 2>/dev/null || refuse "render window: cannot create the events file $events_file"
fi
mkfifo "$work/events"
split_window_events "$events_file" < "$work/events" 9>&- &
splitter_pid=$!

window_entry "${container_args[@]}"   # WINDOW_ENTRY: the app, started after the cache is copied

# Containment: as run-sandboxed.sh (no network, no capabilities, immutable root, bounded
# resources, never pull; CONTAINMENT, attestation.sh), plus the GPU and the display the window
# exists for. What the window prints passes through a cap (output-cap.sh).
run_capped "$work" "$work/events" docker run --rm --name "$name" \
  "${CONTAINMENT[@]}" \
  --device nvidia.com/gpu=all \
  `# no SysV/POSIX shared memory shared with anyone; MIT-SHM is not needed by GLFW/GLX` \
  `# (live-tested)` \
  --ipc none \
  --user "$(id -u):$(id -g)" \
  `# the one directory it may write: a tmpfs, copied out when the window is closed` \
  `# (output-bound.sh)` \
  --tmpfs "$(output_tmpfs)" \
  -e MENGER_WINDOW_STATE_FILE="$WINDOW_STATE_PATH" \
  `# the events go to stdout, marked: the scene's directory is read-only (see the header)` \
  -e MENGER_WINDOW_EVENTS_STDOUT=1 \
  `# the check the validator makes, for what it never saw: a hand edit, a scene saved earlier` \
  -e "MENGER_SCENE_VOCABULARY=$SCENE_VOCABULARY" \
  -e DISPLAY=":$nested" -e XAUTHORITY=/xauth/cookie \
  -e __GL_THREADED_OPTIMIZATIONS=0 \
  `# OptiX compiles its shaders on the first frame and caches them on disk. The cache was` \
  `# filled by a trusted run (optix-seed.sh) and is mounted read-only; the window works on a` \
  `# copy of it in its tmpfs, so code in this container cannot plant entries for a later` \
  `# window (menger#140).` \
  -e MENGER_OPTIX_CACHE="$OPTIX_CACHE_TARGET" \
  `# hybrid laptops: GLX on the NVIDIA GPU when the X server runs on the integrated one` \
  ${__NV_PRIME_RENDER_OFFLOAD:+-e __NV_PRIME_RENDER_OFFLOAD="$__NV_PRIME_RENDER_OFFLOAD"} \
  ${__GLX_VENDOR_LIBRARY_NAME:+-e __GLX_VENDOR_LIBRARY_NAME="$__GLX_VENDOR_LIBRARY_NAME"} \
  "${mounts[@]}" \
  --entrypoint /bin/sh "$IMAGE_ID" "${WINDOW_ENTRY[@]}" 9>&- &
docker_pid=$!
# Ends when the docker client does. It outlives a launcher that was killed with SIGKILL, to take
# the export directory over; it stops copying the state file then.
collect_export "$name" "$scene_real.window-state.json" $$ "$docker_pid" "$work" 9>&- &
collect_pid=$!
status=0
wait "$docker_pid" || status=$?
wait "$collect_pid" || true
wait "$splitter_pid" || true
exit "$status"
