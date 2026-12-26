#!/bin/sh
# Entrypoint prefix of the scene-validator image: runs its arguments under a deadline of its own.
# run-sandboxed.sh ends a run with `timeout docker run`, which dies with the wrapper; a wrapper
# killed with SIGKILL (the caller's own timeout, an OOM kill) used to leave a container running
# its whole budget (menger#140). The wrapper passes MENGER_DEADLINE_SECONDS, a little above its own
# limit, and this kills the validator then; the container started with --init ends with it.
set -eu

DEFAULT_DEADLINE_SECONDS=300   # a run started by anything but run-sandboxed.sh

exec timeout --signal=KILL "${MENGER_DEADLINE_SECONDS:-$DEFAULT_DEADLINE_SECONDS}s" "$@"
