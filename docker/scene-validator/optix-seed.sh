# shellcheck shell=bash
# Sourced by run-render-window.sh: the window's OptiX shader cache, seeded by a trusted run
# (menger#140). OptiX compiles its shaders on the first frame (35 s idle, over two minutes under
# GPU load) and keeps the result in a disk cache. A cache directory that the container can write
# to lets the scene's code plant entries in it, and carry them into the next window; a container
# without a cache compiles in every window. So the cache is filled once per window image, here, by
# the image's own app with fixed arguments and no scene (a trusted step: nothing the user or the
# agent wrote runs in it), and the window gets that directory read-only.
#
# The seed run starts after the render lock is taken (a window that stays open): a first start
# holds the lock for the seed's minutes, and a second window is refused meanwhile, as it would be
# for a window that is up. A headless run seeds without the lock, under the seed's own.

# The seed run's arguments: a built-in scene, closed after a second. The app compiles the shaders
# before it opens a window (OptiXWarmUp, menger#146), which is all the seed run is for.
OPTIX_SEED_ARGS=(--objects type=sphere --width 200 --height 150 --timeout 1)
OPTIX_SEEDED_MARK=.seeded
# A cold compile takes up to a few minutes; the seed is killed after this (SIGTERM, then SIGKILL
# after the grace), and a window that waits for another's seed gives up after the same time.
OPTIX_SEED_SECONDS="${MENGER_OPTIX_SEED_SECONDS:-600}"
OPTIX_SEED_KILL_GRACE_SECONDS=15

# resolve_optix_image <image>: sets IMAGE_ID, the id of <image> now, and OPTIX_CACHE_DIR, the host
# directory of its cache. The seed and the window both run IMAGE_ID, not the tag: the cache is
# trusted because of the id it is keyed by, and a tag moved between the two runs would otherwise
# run an image the cache was not seeded for. A rebuilt image has a new id, so it starts with an
# empty cache (its PTX may differ; a stale entry is not trusted for it).
resolve_optix_image() {
  IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$1" 2>/dev/null)" || return 1
  [[ "$IMAGE_ID" =~ ^sha256:[0-9a-f]+$ ]] || return 1
  OPTIX_CACHE_DIR="${MENGER_RENDER_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/menger-render-window}"
  OPTIX_CACHE_DIR+="/optix-${IMAGE_ID#sha256:}"
}

# seed_optix_cache <cache-dir> <name> <fifo-dir> <image id> <socket> <cookie> <display-number>:
# fills <cache-dir> unless an earlier run did, under a lock (two windows starting at once seed
# once). The seed container is the window's own containment with the GPU and the nested display,
# the cache directory read-write, and no scene directory. A failure is reported and leaves the
# directory unmarked: the window then compiles into its own tmpfs, and the next start tries again.
seed_optix_cache() {
  local dir="$1" name="$2" fifos="$3" image="$4" socket="$5" cookie="$6" display_number="$7"
  [ ! -e "$dir/$OPTIX_SEEDED_MARK" ] || return 0
  # Private, with every directory made on the way: the cache is trusted for being private.
  (umask 077; mkdir -p "$dir"; : >> "$dir.lock")
  (
    if ! flock -w "$OPTIX_SEED_SECONDS" 8; then
      echo "render window: another window is still seeding the OptiX cache ($dir.lock);" \
        "this window compiles its own shaders" >&2
      exit 0
    fi
    [ ! -e "$dir/$OPTIX_SEEDED_MARK" ] || exit 0
    echo "render window: seeding the OptiX shader cache for this image" \
      "(once; up to a few minutes)" >&2
    mkdir "$fifos"
    if run_capped "$fifos" - timeout --kill-after="$OPTIX_SEED_KILL_GRACE_SECONDS" \
         "$OPTIX_SEED_SECONDS" docker run --rm --name "$name" "${CONTAINMENT[@]}" \
         --device nvidia.com/gpu=all --ipc none --user "$(id -u):$(id -g)" \
         -e DISPLAY=":$display_number" -e XAUTHORITY=/xauth/cookie \
         -e __GL_THREADED_OPTIMIZATIONS=0 -e MENGER_OPTIX_CACHE=/optix-cache \
         ${__NV_PRIME_RENDER_OFFLOAD:+-e __NV_PRIME_RENDER_OFFLOAD="$__NV_PRIME_RENDER_OFFLOAD"} \
         ${__GLX_VENDOR_LIBRARY_NAME:+-e __GLX_VENDOR_LIBRARY_NAME="$__GLX_VENDOR_LIBRARY_NAME"} \
         --mount "type=bind,source=$dir,target=/optix-cache" \
         --mount "type=bind,source=$socket,target=$socket,readonly" \
         --mount "type=bind,source=$cookie,target=/xauth/cookie,readonly" \
         "$image" "${OPTIX_SEED_ARGS[@]}" > /dev/null 9>&-
    then touch "$dir/$OPTIX_SEEDED_MARK"
    else
      # The CLI was killed at the deadline, which leaves the container to the daemon: stop it.
      docker kill "$name" >/dev/null 2>&1 || true
      echo "render window: the OptiX cache could not be seeded;" \
        "this window compiles its own shaders" >&2
    fi
  ) 8> "$dir.lock"
}

# OptiX will not start on a cache directory it cannot write to (live: "Failed to initialize
# OptiX renderer"), so the window cannot use the read-only seed itself. Its shell copies the seed
# into the container's tmpfs before the app starts, and a miss then compiles into that copy, which
# is lost with the container. OPTIX_WINDOW_APP is the image's own launcher (ENTRYPOINT in the
# Dockerfile), run through `--entrypoint /bin/sh`.
OPTIX_WINDOW_APP=/opt/menger-app/bin/menger-app
OPTIX_SEED_TARGET=/optix-seed
OPTIX_CACHE_TARGET=/tmp/optix-cache
# $0 is the seed, $1 the cache, then the app and its arguments. The app is not exec'ed: the shell
# stays to hand its export directory over (EXPORT_HAND_OVER, output-bound.sh) and ends with the
# app's status.
# shellcheck disable=SC2016  # the variables are the container shell's
OPTIX_COPY_AND_RUN='mkdir -p "$1" && cp -a "$0"/. "$1"/ || exit 1
shift
"$@"
status=$?'

# window_entry <app args...>: sets WINDOW_ENTRY, the arguments after the image name (and
# `--entrypoint /bin/sh`) that start the window with its cache copied from the seed.
window_entry() {
  WINDOW_ENTRY=(-c "$OPTIX_COPY_AND_RUN
$EXPORT_HAND_OVER
"'exit "$status"' "$OPTIX_SEED_TARGET" "$OPTIX_CACHE_TARGET" "$OPTIX_WINDOW_APP" "$@")
}
