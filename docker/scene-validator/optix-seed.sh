# shellcheck shell=bash
# Sourced by run-render-window.sh: the window's OptiX shader cache, seeded by a trusted run
# (menger#140). OptiX compiles its shaders on the first frame (35 s idle, over two minutes under
# GPU load) and keeps the result in a disk cache. A cache directory that the container can write to
# lets the scene's code plant entries in it, and carry them into the next window; a container
# without a cache compiles in every window. So the cache is filled once per window image, here, by
# the image's own app with fixed arguments and no scene (a trusted step: nothing the user or the
# agent wrote runs in it), and the window gets that directory read-only.

# The seed run's arguments: a built-in scene, closed after a second. The app compiles the shaders
# before it opens a window (OptiXWarmUp, menger#146), which is all the seed run is for.
OPTIX_SEED_ARGS=(--objects type=sphere --width 200 --height 150 --timeout 1)
OPTIX_SEEDED_MARK=.seeded

# optix_cache_dir <image>: the host directory of the cache for <image>'s id, so that a rebuilt
# image starts with an empty cache (its PTX may differ; a stale entry is not trusted for it).
optix_cache_dir() {
  local id
  id="$(docker image inspect --format '{{.Id}}' "$1" 2>/dev/null)" || return 1
  printf '%s/optix-%s\n' \
    "${MENGER_RENDER_CACHE_DIR:-${XDG_CACHE_HOME:-$HOME/.cache}/menger-render-window}" "${id#sha256:}"
}

# seed_optix_cache <cache-dir> <name> <fifo-dir> <image> <socket> <cookie> <display-number>: fills
# <cache-dir> unless an earlier run did, under a lock (two windows starting at once seed once). The
# seed container is the window's own containment with the GPU and the nested display, the cache
# directory read-write, and no scene directory. A failure is reported and leaves the directory
# unmarked: the window then compiles into its own tmpfs, and the next start tries again.
seed_optix_cache() {
  local dir="$1" name="$2" fifos="$3" image="$4" socket="$5" cookie="$6" display_number="$7"
  [ ! -e "$dir/$OPTIX_SEEDED_MARK" ] || return 0
  mkdir -p -m 700 "$dir"
  (
    flock 8
    [ ! -e "$dir/$OPTIX_SEEDED_MARK" ] || exit 0
    echo "render window: seeding the OptiX shader cache for this image (once; up to a few minutes)" >&2
    mkdir "$fifos"
    if run_capped "$fifos" - docker run --rm --name "$name" "${CONTAINMENT[@]}" \
         --device nvidia.com/gpu=all --ipc none --user "$(id -u):$(id -g)" \
         -e DISPLAY=":$display_number" -e XAUTHORITY=/xauth/cookie \
         -e __GL_THREADED_OPTIMIZATIONS=0 -e MENGER_OPTIX_CACHE=/optix-cache \
         ${__NV_PRIME_RENDER_OFFLOAD:+-e __NV_PRIME_RENDER_OFFLOAD="$__NV_PRIME_RENDER_OFFLOAD"} \
         ${__GLX_VENDOR_LIBRARY_NAME:+-e __GLX_VENDOR_LIBRARY_NAME="$__GLX_VENDOR_LIBRARY_NAME"} \
         --mount "type=bind,source=$dir,target=/optix-cache" \
         --mount "type=bind,source=$socket,target=$socket,readonly" \
         --mount "type=bind,source=$cookie,target=/xauth/cookie,readonly" \
         "$image" "${OPTIX_SEED_ARGS[@]}" > /dev/null
    then touch "$dir/$OPTIX_SEEDED_MARK"
    else echo "render window: the OptiX cache could not be seeded; this window compiles its own shaders" >&2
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
# $0 is the seed, $1 the cache, then the app and its arguments.
# shellcheck disable=SC2016  # the variables are the container shell's
OPTIX_COPY_AND_RUN='mkdir -p "$1" && cp -a "$0"/. "$1"/ && shift && exec "$@"'

# window_entry <app args...>: sets WINDOW_ENTRY, the arguments after the image name (and
# `--entrypoint /bin/sh`) that start the window with its cache copied from the seed.
window_entry() {
  WINDOW_ENTRY=(-c "$OPTIX_COPY_AND_RUN" "$OPTIX_SEED_TARGET" "$OPTIX_CACHE_TARGET"
    "$OPTIX_WINDOW_APP" "$@")
}
