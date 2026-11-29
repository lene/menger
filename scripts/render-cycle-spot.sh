#!/usr/bin/env bash
# One canonical render cycle (menger#185) on N spot instances at once (menger#189): the frames
# are split into N contiguous parts, each part is rendered by render-cycle.sh on a g4dn.xlarge
# spot instance, the frames are brought home while they are made, and the video is made locally.
#
# Usage:
#   scripts/render-cycle-spot.sh BIN SCENE --seconds T --out DIR
#       [--instances 4] [--fps 30] [--chunk 60] [--width 1920] [--height 1080]
#       [--timeout-per-frame SECONDS] [--texture-dir DIR] [--hdri RELPATH] [--video FILE]
#       [--cost-profile FILE] [--price-per-hour 0.31] [--region eu-central-1]
#       [--availability-zone AZ] [--aws-profile NAME] [--sync-seconds 60] [--max-attempts 3]
#       [--retry-delay 60] [--launch-timeout 1800] [--max-hours 24] [--dry-run]
#   scripts/render-cycle-spot.sh --reap --out DIR
#
#   BIN SCENE --seconds --fps --chunk --width --height --timeout-per-frame --texture-dir --hdri
#                  --video   as for render-cycle.sh. BIN is the staged launcher
#                  (menger-app/target/universal/stage/bin/menger-app); its whole stage directory
#                  is shipped to the instances, so what renders is the build you made locally
#                  (its optix-jni jar included), not a build on the instance
#   --out DIR      the frames (frames/f_%05d.png, global numbering) and run.params as for
#                  render-cycle.sh, and spot/ for this launcher: spot/tf/<part>/ the terraform
#                  state of each instance, spot/part_<part>.log and spot/part_<part>/attempt<a>/
#                  (launch.log, run.sh, the instance's logs), spot/attempts.tsv
#   --instances N  parts and instances (positive integer, default 4); the parts are contiguous,
#                  their borders on chunk borders (a part is at least one chunk)
#   --cost-profile FILE  per-frame render times by t (lines "t ms" or the table rows of
#                  frame-budget.sh, "| scene | t | ms |"): the parts get equal cost instead of
#                  equal frame counts, so that the instances finish together
#   --price-per-hour P   the spot price for the cost estimate (default 0.31, eu-central-1a on
#                  2026-11-28; the real price is on the AWS bill)
#   --region R     (default eu-central-1, where the AMI in scripts/ami-registry.tsv is);
#                  --availability-zone, --aws-profile as for nvidia-spot.sh
#   --sync-seconds S  bring the finished frames home every S seconds (default 60): an
#                  interruption loses at most the chunk being rendered and S seconds of finished ones
#   --max-attempts N  launches per part (default 3, --retry-delay S apart): a part whose instance
#                  was interrupted or lost, or whose render failed, goes again on a new instance
#                  and renders only the frames that are not home yet
#   --launch-timeout S  one launch (spot request, boot, ssh) may take S seconds (default 1800)
#   --max-hours H  each instance shuts itself down after H hours (default 24), in case this
#                  script dies without terminating it: a dead-man timer, best effort
#   --dry-run      print the parts, the estimates and the commands, launch nothing
#   --reap         terminate every instance with a state under DIR/spot/tf (after this script was
#                  killed with SIGKILL, or the power went); nothing else
#
# Every instance is terminated on every way out: a part that ends, fails or gives up terminates
# its own; INT, TERM and HUP (Ctrl-C) stop the workers, bring home what is finished, terminate
# all and exit 128 plus the signal (130 for Ctrl-C); the exit trap does the same for any other
# exit. A termination that fails is reported with the command that does it by hand and makes the
# exit status 1. Running it again with the same --out continues: a part with all its frames home
# launches nothing.
#
# At the end all F frames are checked (render-cycle.sh --assemble) and the video is made. The
# summary lists every instance's wall time and its estimated cost.
#
# Needs: ssh and rsync; terraform and AWS credentials (via nvidia-spot.sh); a spot vCPU quota
# for N x 4 vCPUs of G instances; the AMI of scripts/ami-registry.tsv in --region.
# Environment (for the offline test): SPOT_LAUNCHER (default scripts/nvidia-spot.sh),
# SPOT_TRANSPORT=ssh|local (local: an instance is a directory that serves as its home).
# Exit 1: a part gave up, a termination failed, or the assembly failed. Exit 2: bad arguments.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_FILE="${BASH_SOURCE[0]}"
# shellcheck disable=SC2034  # read by die_usage
SCRIPT_NAME="$(basename "$SCRIPT_FILE")"
# shellcheck source-path=SCRIPTDIR source=lib/render-lock.sh
source "$SCRIPT_DIR/lib/render-lock.sh"
# shellcheck source-path=SCRIPTDIR source=lib/frame-ranges.sh
source "$SCRIPT_DIR/lib/frame-ranges.sh"

DEFAULT_INSTANCES=4
DEFAULT_FPS=30
DEFAULT_CHUNK=60
DEFAULT_WIDTH=1920
DEFAULT_HEIGHT=1080
DEFAULT_TIMEOUT_PER_FRAME=3600
DEFAULT_PRICE_PER_HOUR=0.31
DEFAULT_REGION=eu-central-1
DEFAULT_SYNC_SECONDS=60
DEFAULT_MAX_ATTEMPTS=3
DEFAULT_RETRY_DELAY=60
DEFAULT_LAUNCH_TIMEOUT=1800
DEFAULT_MAX_HOURS=24
# The mean of the T4 on the dimension ladder (frame-budget.md, 2026-11-28), for the estimate
# when there is no --cost-profile.
ESTIMATE_SECONDS_PER_FRAME=14.0
BOOT_OVERHEAD_HOURS=0.2
UNREACHABLE_LIMIT=5
SECONDS_PER_HOUR=3600
TERMINATE_TRIES=3
TERMINATE_RETRY_SECONDS="${TERMINATE_RETRY_SECONDS:-10}"   # the offline test shortens it
SSH_USER=ubuntu
REMOTE_ROOT="split"
SPOT_LAUNCHER="${SPOT_LAUNCHER:-$SCRIPT_DIR/nvidia-spot.sh}"
SPOT_TRANSPORT="${SPOT_TRANSPORT:-ssh}"
SSH_OPTIONS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
  -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)

# ---- arguments ----

parse_args() {
  case "${1:-}" in -h | --help) usage 0 ;; esac
  REAP=false
  if [ "${1:-}" = "--reap" ]; then
    REAP=true; shift
  else
    [ "$#" -ge 2 ] || usage 2
    BIN="$1"; SCENE="$2"; shift 2
  fi
  SECONDS_TOTAL=""; OUT_DIR=""; VIDEO=""; HDRI=$DEFAULT_HDRI; COST_PROFILE=""; DRY_RUN=false
  INSTANCES=$DEFAULT_INSTANCES; FPS=$DEFAULT_FPS; CHUNK=$DEFAULT_CHUNK; WIDTH=$DEFAULT_WIDTH
  HEIGHT=$DEFAULT_HEIGHT; TIMEOUT_PER_FRAME=$DEFAULT_TIMEOUT_PER_FRAME
  PRICE_PER_HOUR=$DEFAULT_PRICE_PER_HOUR; REGION=$DEFAULT_REGION; AVAILABILITY_ZONE=""
  AWS_PROFILE_NAME=""; SYNC_SECONDS=$DEFAULT_SYNC_SECONDS; MAX_ATTEMPTS=$DEFAULT_MAX_ATTEMPTS
  RETRY_DELAY=$DEFAULT_RETRY_DELAY; LAUNCH_TIMEOUT=$DEFAULT_LAUNCH_TIMEOUT; MAX_HOURS=$DEFAULT_MAX_HOURS
  TEXTURE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
  while [ "$#" -gt 0 ]; do
    parse_option "$@"
    shift "$OPTION_ARGS"
  done
  [ -n "$OUT_DIR" ] || die_usage "give --out"
  $REAP && return 0
  [ -n "$SECONDS_TOTAL" ] || die_usage "give --seconds"
  TOTAL_FRAMES="$(cycle_frame_count "$SECONDS_TOTAL" "$FPS")"
  [ "$TOTAL_FRAMES" -ge 1 ] || die_usage "--seconds $SECONDS_TOTAL at $FPS fps is less than one frame"
}

# Sets one option from "$@" and OPTION_ARGS, the number of arguments it used.
parse_option() {
  OPTION_ARGS=2
  case "$1" in
    --seconds) positive_number "$@"; SECONDS_TOTAL="$2" ;;
    --fps) positive_number "$@"; FPS="$2" ;;
    --price-per-hour) positive_number "$@"; PRICE_PER_HOUR="$2" ;;
    --instances) positive_integer "$@"; INSTANCES="$2" ;;
    --chunk) positive_integer "$@"; CHUNK="$2" ;;
    --width) positive_integer "$@"; WIDTH="$2" ;;
    --height) positive_integer "$@"; HEIGHT="$2" ;;
    --timeout-per-frame) positive_integer "$@"; TIMEOUT_PER_FRAME="$2" ;;
    --sync-seconds) positive_integer "$@"; SYNC_SECONDS="$2" ;;
    --max-attempts) positive_integer "$@"; MAX_ATTEMPTS="$2" ;;
    --launch-timeout) positive_integer "$@"; LAUNCH_TIMEOUT="$2" ;;
    --max-hours) positive_integer "$@"; MAX_HOURS="$2" ;;
    --retry-delay) need_values 1 "$@"; [[ "$2" =~ ^[0-9]+$ ]] || die_usage "--retry-delay must be seconds, got '$2'"
      RETRY_DELAY="$2" ;;
    --out) need_values 1 "$@"; OUT_DIR="$2" ;;
    --texture-dir) need_values 1 "$@"; TEXTURE_DIR="$2" ;;
    --video) need_values 1 "$@"; VIDEO="$2" ;;
    --cost-profile) need_values 1 "$@"; COST_PROFILE="$2" ;;
    --region) need_values 1 "$@"; REGION="$2" ;;
    --availability-zone) need_values 1 "$@"; AVAILABILITY_ZONE="$2" ;;
    --aws-profile) need_values 1 "$@"; AWS_PROFILE_NAME="$2" ;;
    --hdri)
      need_values 1 "$@"
      case "$2" in /* | *..*) die_usage "--hdri must be a relative path without '..', got '$2'" ;; esac
      HDRI="$2" ;;
    --dry-run) DRY_RUN=true; OPTION_ARGS=1 ;;
    *) die_usage "unknown option: $1" ;;
  esac
}

positive_number() { # positive_number <flag> <value...>
  need_values 1 "$@"
  is_positive_number "$2" || die_usage "$1 must be a positive number, got '$2'"
}
positive_integer() { # positive_integer <flag> <value...>
  need_values 1 "$@"
  is_positive_integer "$2" || die_usage "$1 must be a positive integer, got '$2'"
}

check_environment() {
  [ -x "$BIN" ] || fail "launcher not found or not executable: $BIN (run: sbt mengerApp/stage)"
  [ "$(basename "$(dirname "$BIN")")" = bin ] || fail "$BIN is not in a stage directory's bin/"
  STAGE_DIR="$(cd "$(dirname "$BIN")/.." && pwd)"
  [ -d "$STAGE_DIR/lib" ] || fail "$STAGE_DIR/lib is missing: $BIN is not a staged launcher"
  case "$SCENE" in
    *.scala) fail "$SCENE: a scene file is not shipped; give a scene name the build resolves" ;;
  esac
  [ -f "$TEXTURE_DIR/$HDRI" ] || fail "$TEXTURE_DIR/$HDRI is missing; run scripts/fetch-kiara-hdri.sh"
  [ -z "$COST_PROFILE" ] || [ -f "$COST_PROFILE" ] || fail "--cost-profile $COST_PROFILE is not a file"
  [ -z "$VIDEO" ] || command -v ffmpeg > /dev/null || fail "ffmpeg is not installed (needed for --video)"
  [ "$SPOT_TRANSPORT" = local ] || command -v rsync > /dev/null || fail "rsync is not installed"
  [ -x "$SPOT_LAUNCHER" ] || fail "launcher not found or not executable: $SPOT_LAUNCHER"
  case "$SPOT_TRANSPORT" in ssh | local) ;; *) fail "SPOT_TRANSPORT must be ssh or local" ;; esac
}

make_output_directories() {
  mkdir -p "$OUT_DIR/frames" "$OUT_DIR/spot/tf" 2> /dev/null && [ -w "$OUT_DIR" ] \
    || fail "$OUT_DIR is not writable"
}

# ---- the split ----

# split_ranges <total frames> <chunk> <parts> <fps> <profile file or ""> <seconds per frame without one>:
# one line per part, "FROM TO ESTIMATED_SECONDS" (TO excluded). The borders are chunk borders of
# the global grid, chosen so that the parts' summed cost (the profile's ms per frame, else the frame
# count) is as equal as the chunks allow; a part has at least one chunk.
split_ranges() {
  awk -v total="$1" -v chunk="$2" -v parts="$3" -v fps="$4" -v profile="$5" -v default_s="$6" '
    BEGIN {
      samples = 0
      if (profile != "") {
        while ((getline line < profile) > 0) {
          gsub(/\|/, " ", line)
          count = split(line, field, " ")
          if (count >= 2 && field[count] ~ /^[0-9.]+$/ && field[count - 1] ~ /^[0-9.]+$/) {
            samples++; sample_t[samples] = field[count - 1] + 0; sample_ms[samples] = field[count] + 0
          }
        }
        if (samples == 0) { print "no samples in " profile > "/dev/stderr"; exit 3 }
      }
      chunks = int((total + chunk - 1) / chunk)
      cumulative[0] = 0
      for (c = 0; c < chunks; c++) {
        cost = 0
        for (g = c * chunk; g < (c + 1) * chunk && g < total; g++) cost += frame_cost(g)
        cumulative[c + 1] = cumulative[c] + cost
      }
      border[0] = 0
      for (k = 1; k < parts; k++) {
        target = k * cumulative[chunks] / parts
        best = border[k - 1] + 1; limit = chunks - (parts - k)
        for (b = best; b <= limit; b++)
          if (abs(cumulative[b] - target) < abs(cumulative[best] - target)) best = b
        border[k] = best
      }
      border[parts] = chunks
      for (k = 0; k < parts; k++) {
        from = border[k] * chunk; to = border[k + 1] * chunk; if (to > total) to = total
        estimate = profile != "" ? (cumulative[border[k + 1]] - cumulative[border[k]]) / 1000 : (to - from) * default_s
        printf "%d %d %.0f\n", from, to, estimate
      }
    }
    function abs(x) { return x < 0 ? -x : x }
    function frame_cost(g,   t, i, ms) {
      if (profile == "") return 1
      t = g / fps; ms = sample_ms[1]
      for (i = 1; i <= samples; i++) if (sample_t[i] <= t) ms = sample_ms[i]
      return ms
    }' < /dev/null
}

compute_parts() {
  local chunks i from to estimate
  chunks=$(((TOTAL_FRAMES + CHUNK - 1) / CHUNK))
  [ "$INSTANCES" -le "$chunks" ] \
    || die_usage "--instances $INSTANCES is more than the $chunks chunks of $TOTAL_FRAMES frames at --chunk $CHUNK"
  PART_FROM=(); PART_TO=(); PART_ESTIMATE=()
  i=0
  while read -r from to estimate; do
    PART_FROM[i]=$from; PART_TO[i]=$to; PART_ESTIMATE[i]=$estimate
    i=$((i + 1))
  done < <(split_ranges "$TOTAL_FRAMES" "$CHUNK" "$INSTANCES" "$FPS" "$COST_PROFILE" "$ESTIMATE_SECONDS_PER_FRAME")
  [ "${#PART_FROM[@]}" -eq "$INSTANCES" ] || fail "could not split the frames (is $COST_PROFILE a table of t and ms?)"
}

# ---- paths and logging ----

spot_dir() { echo "$OUT_DIR/spot"; }
tf_dir() { echo "$OUT_DIR/spot/tf/$1"; }
live_marker() { echo "$OUT_DIR/spot/part_$1.live"; }
host_file() { echo "$OUT_DIR/spot/part_$1.host"; }
part_log() { echo "$OUT_DIR/spot/part_$1.log"; }
attempt_dir() { echo "$OUT_DIR/spot/part_$1/attempt$2"; }
frames_dir() { echo "$OUT_DIR/frames"; }

say() { # say <part> <message...>: to the terminal and the part's log
  local part="$1" line
  shift
  line="[part $part $(date +%H:%M:%S)] $*"
  echo "$line"
  echo "$line" >> "$(part_log "$part")"
}

part_missing() { missing_frame_ranges "$(frames_dir)" "${PART_FROM[$1]}" "${PART_TO[$1]}"; }

# ---- the instance: launcher and transport ----

spot_launcher() { # spot_launcher <part> <launcher arguments...>
  local part="$1"
  shift
  NVIDIA_SPOT_TERRAFORM_DIR="$(tf_dir "$part")" "$SPOT_LAUNCHER" "$@"
}

# Launches the part's instance, ready and without a build; sets HOST and INSTANCE_ID.
spot_launch() { # spot_launch <part> <launch log>
  local part="$1" log="$2" arguments ready
  arguments=(--launch-only --no-build --no-auto-restore --region "$REGION")
  [ -z "$AVAILABILITY_ZONE" ] || arguments+=(--availability-zone "$AVAILABILITY_ZONE")
  [ -z "$AWS_PROFILE_NAME" ] || arguments+=(--aws-profile "$AWS_PROFILE_NAME")
  mkdir -p "$(tf_dir "$part")"
  : > "$(live_marker "$part")"   # from before the request: a launch that failed halfway may leave resources
  timeout "$LAUNCH_TIMEOUT" env NVIDIA_SPOT_TERRAFORM_DIR="$(tf_dir "$part")" "$SPOT_LAUNCHER" \
    "${arguments[@]}" > "$log" 2>&1 || return 1
  ready="$(grep '^INSTANCE_READY ' "$log" | tail -n 1)"
  [ -n "$ready" ] || return 1
  read -r _ HOST INSTANCE_ID <<< "$ready"
  echo "$HOST" > "$(host_file "$part")"
}

# Terminates the part's instance, tries a few times; removes the live marker when it is gone.
spot_terminate() { # spot_terminate <part>
  local part="$1" try
  [ -e "$(live_marker "$part")" ] || return 0
  for ((try = 1; try <= TERMINATE_TRIES; try++)); do
    if spot_launcher "$part" --terminate > "$OUT_DIR/spot/part_$part.terminate.log" 2>&1; then
      rm -f "$(live_marker "$part")" "$(host_file "$part")"
      return 0
    fi
    sleep "$TERMINATE_RETRY_SECONDS"
  done
  echo "ERROR: could not terminate the instance of part $part; do it by hand:" >&2
  echo "  NVIDIA_SPOT_TERRAFORM_DIR=$(tf_dir "$part") $SPOT_LAUNCHER --terminate" >&2
  : > "$OUT_DIR/spot/terminate_failed"
  return 1
}

# The instance's home as rsync names it: a directory for the local transport (the test), else user@host.
host_spec() { # host_spec <host> <path relative to home>
  case "$SPOT_TRANSPORT" in
    local) echo "$1/$2" ;;
    *) echo "$SSH_USER@$1:$2" ;;
  esac
}

host_reachable() { # the local transport's "instance is gone" is a file named .gone in its home
  [ "$SPOT_TRANSPORT" != local ] || [ ! -e "$1/.gone" ]
}

# remote_run <host> <bash command>: on the instance, in its home. Over ssh the command goes to
# `bash -s` on stdin: the instance's login shell is fish (user-data.sh), which would not parse it.
# Each local "instance" has a GPU lock of its own, as every real one has its own /tmp.
remote_run() {
  case "$SPOT_TRANSPORT" in
    local)
      host_reachable "$1" || return 255
      (cd "$1" && env HOME="$1" GPU_LOCK="$1/gpu.lock" RUNNER_PROBE=false bash -c "$2") ;;
    *) printf '%s\n' "$2" | ssh "${SSH_OPTIONS[@]}" "$SSH_USER@$1" bash -s ;;
  esac
}

rsync_to() { # rsync_to <host> <local path> <path on the instance>
  host_reachable "$1" || return 255
  rsync -a -e "ssh ${SSH_OPTIONS[*]}" "$2" "$(host_spec "$1" "$3")"
}

rsync_from() { # rsync_from <host> <path on the instance> <local dir> [rsync options...]
  local host="$1" remote="$2" local_dir="$3"
  shift 3
  host_reachable "$host" || return 255
  mkdir -p "$local_dir"
  rsync -a "$@" -e "ssh ${SSH_OPTIONS[*]}" "$(host_spec "$host" "$remote")" "$local_dir/"
}

# A dead-man timer: should this script die, the instance ends itself. Real instances only.
arm_deadman() { # arm_deadman <host>
  [ "$SPOT_TRANSPORT" = ssh ] || return 0
  remote_run "$1" "sudo -n shutdown -h +$((MAX_HOURS * 60)) > /dev/null 2>&1 < /dev/null || true"
}

ship_build() { # ship_build <host>
  local host="$1"
  remote_run "$host" "mkdir -p $REMOTE_ROOT/scripts/lib $REMOTE_ROOT/stage $REMOTE_ROOT/out $REMOTE_ROOT/tex/$(dirname "$HDRI")" \
    && rsync_to "$host" "$STAGE_DIR/" "$REMOTE_ROOT/stage/" \
    && rsync_to "$host" "$SCRIPT_DIR/render-cycle.sh" "$REMOTE_ROOT/scripts/" \
    && rsync_to "$host" "$SCRIPT_DIR/lib/" "$REMOTE_ROOT/scripts/lib/" \
    && rsync_to "$host" "$TEXTURE_DIR/$HDRI" "$REMOTE_ROOT/tex/$HDRI"
}

# ---- one part on one instance ----

# Writes the script the instance runs: render-cycle.sh over each missing range, then a status file.
write_run_script() { # write_run_script <file> <missing ranges, one A:B per line>
  local file="$1" range
  {
    echo '#!/usr/bin/env bash'
    echo "cd \"\$HOME/$REMOTE_ROOT\""
    echo 'echo $$ > pid'
    # shellcheck disable=SC2016  # these lines are the instance's code
    echo 'finish() { echo "$1" > status.tmp; mv status.tmp status; exit "$1"; }'
    while read -r range; do
      [ -n "$range" ] || continue
      printf 'scripts/render-cycle.sh stage/bin/%q %q --seconds %q --fps %q --chunk %q --width %q --height %q' \
        "$(basename "$BIN")" "$SCENE" "$SECONDS_TOTAL" "$FPS" "$CHUNK" "$WIDTH" "$HEIGHT"
      # shellcheck disable=SC2016
      printf ' --timeout-per-frame %q --texture-dir "$HOME/%s/tex" --hdri %q --out out --frames %q' \
        "$TIMEOUT_PER_FRAME" "$REMOTE_ROOT" "$HDRI" "$range"
      echo ' || finish $?'
    done <<< "$2"
    echo 'finish 0'
  } > "$file"
}

start_remote_run() { # start_remote_run <host> <run script>
  rsync_to "$1" "$2" "$REMOTE_ROOT/run.sh" \
    && remote_run "$1" "cd $REMOTE_ROOT && rm -f status pid && (setsid nohup bash run.sh > run.log 2>&1 < /dev/null &) \
      && for _ in \$(seq 1 100); do [ -s pid ] && break; sleep 0.1; done"
}

# Prints "running", "done <exit status>" or "died" (the script is gone without a status).
remote_state() { # remote_state <host>
  remote_run "$1" "cd $REMOTE_ROOT && if [ -f status ]; then echo \"done \$(cat status)\"; \
    elif [ -s pid ] && kill -0 \"\$(cat pid)\" 2> /dev/null; then echo running; else echo died; fi"
}

# Brings the finished frames home; a frame that is home is never fetched again or replaced.
sync_frames() { # sync_frames <host>
  rsync_from "$1" "$REMOTE_ROOT/out/frames/" "$(frames_dir)" --ignore-existing
}

sync_logs() { # sync_logs <host> <part> <attempt>
  local dir
  dir="$(attempt_dir "$2" "$3")"
  rsync_from "$1" "$REMOTE_ROOT/out/logs/" "$dir/logs" || true
  rsync_from "$1" "$REMOTE_ROOT/run.log" "$dir" || true
}

# Starts the render and follows it until it ends or the instance is lost; sets ATTEMPT_OUTCOME
# (ok, failed <status>, died, lost, ship-failed, start-failed).
drive_instance() { # drive_instance <part> <attempt> <host> <missing ranges>
  local part="$1" attempt="$2" host="$3" state unreachable=0 dir
  dir="$(attempt_dir "$part" "$attempt")"
  arm_deadman "$host" || true
  say "$part" "shipping the build and the map"
  ship_build "$host" > "$dir/ship.log" 2>&1 || { ATTEMPT_OUTCOME=ship-failed; return 0; }
  write_run_script "$dir/run.sh" "$4"
  start_remote_run "$host" "$dir/run.sh" > "$dir/start.log" 2>&1 || { ATTEMPT_OUTCOME=start-failed; return 0; }
  say "$part" "rendering $(count_frames_in_ranges <<< "$4") frames"
  while true; do
    if state="$(remote_state "$host" 2> /dev/null)"; then
      unreachable=0
      case "$state" in
        "done 0") ATTEMPT_OUTCOME=ok; return 0 ;;
        done*) ATTEMPT_OUTCOME="failed ${state#done }"; return 0 ;;
        died) ATTEMPT_OUTCOME=died; return 0 ;;
      esac
      sync_frames "$host" > /dev/null 2>&1 || say "$part" "frame sync failed, will try again"
    else
      unreachable=$((unreachable + 1))
      say "$part" "instance not reachable ($unreachable of $UNREACHABLE_LIMIT)"
      if [ "$unreachable" -ge "$UNREACHABLE_LIMIT" ]; then ATTEMPT_OUTCOME=lost; return 0; fi
    fi
    sleep "$SYNC_SECONDS"
  done
}

record_attempt() { # record_attempt <part> <attempt> <instance id> <start epoch> <frames brought home> <outcome>
  awk -v part="$1" -v attempt="$2" -v id="$3" -v seconds="$(($(date +%s) - $4))" -v price="$PRICE_PER_HOUR" \
    -v frames="$5" -v outcome="$6" -v hour="$SECONDS_PER_HOUR" 'BEGIN {
      printf "%s\t%s\t%s\t%d\t%.2f\t%d\t%s\n", part, attempt, id, seconds, seconds / hour * price, frames, outcome
    }' >> "$OUT_DIR/spot/attempts.tsv"
}

# One launch of a part: the instance is ended here, whatever happened.
run_attempt() { # run_attempt <part> <attempt>
  local part="$1" attempt="$2" started missing before after
  started="$(date +%s)"
  HOST=""; INSTANCE_ID="none"; ATTEMPT_OUTCOME="launch-failed"
  mkdir -p "$(attempt_dir "$part" "$attempt")"
  missing="$(part_missing "$part")"
  before="$(count_frames_in_ranges <<< "$missing")"
  say "$part" "attempt $attempt of $MAX_ATTEMPTS: launching an instance for $before frames"
  if spot_launch "$part" "$(attempt_dir "$part" "$attempt")/launch.log"; then
    say "$part" "instance $INSTANCE_ID is ready at $HOST"
    drive_instance "$part" "$attempt" "$HOST" "$missing"
    sync_frames "$HOST" > /dev/null 2>&1 || say "$part" "the last frame sync failed"
    sync_logs "$HOST" "$part" "$attempt"
  else
    say "$part" "the launch failed: $(tail -n 3 "$(attempt_dir "$part" "$attempt")/launch.log" | paste -sd' ')"
  fi
  spot_terminate "$part" || true
  after="$(count_frames_in_ranges <<< "$(part_missing "$part")")"
  record_attempt "$part" "$attempt" "$INSTANCE_ID" "$started" "$((before - after))" "$ATTEMPT_OUTCOME"
  say "$part" "attempt $attempt ended: $ATTEMPT_OUTCOME; $((before - after)) frames home, $after missing"
}

# Renders the part until its frames are home or the attempts are used up; runs as a worker.
run_part() { # run_part <part>
  local part="$1" attempt
  for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
    if [ -z "$(part_missing "$part")" ]; then
      say "$part" "frames ${PART_FROM[$part]} to $((PART_TO[part] - 1)) are home"
      return 0
    fi
    if [ "$attempt" -gt 1 ]; then sleep "$RETRY_DELAY"; fi
    run_attempt "$part" "$attempt"
  done
  [ -z "$(part_missing "$part")" ] && return 0
  say "$part" "gave up after $MAX_ATTEMPTS attempts; missing: $(part_missing "$part" | paste -sd' ')"
  return 1
}

# ---- every way out ----

descendants() { # descendants <pid>: its children, their children...
  local child
  for child in $(pgrep -P "$1" 2> /dev/null || true); do
    echo "$child"
    descendants "$child"
  done
}

# Stops the workers and everything they started (terraform finishes what it is doing and exits).
stop_workers() {
  local pid victims
  for pid in "${WORKER_PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    victims="$(descendants "$pid") $pid"
    # shellcheck disable=SC2086  # a list of pids
    kill -TERM $victims 2> /dev/null || true
  done
  for pid in "${WORKER_PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    wait "$pid" 2> /dev/null || true
  done
}

# On the way out for any reason: stop the workers, bring home what is finished, terminate every
# instance that may exist. Not interruptible, or the instances would run on.
cleanup() {
  local status=$? part
  trap '' INT TERM HUP
  trap - EXIT
  if [ "${CLEANING:-false}" = true ]; then exit "$status"; fi
  CLEANING=true
  if [ -n "${WORKER_PIDS[*]:-}" ]; then
    echo "stopping: terminating all instances (do not interrupt)" >&2
    stop_workers
  fi
  for ((part = 0; part < INSTANCES; part++)); do
    [ -e "$(live_marker "$part")" ] || continue
    bring_home_before_terminate "$part"
    spot_terminate "$part" &
  done
  wait || true
  if [ -e "$OUT_DIR/spot/terminate_failed" ]; then status=1; fi
  exit "$status"
}

# A part whose worker was stopped still has its host in host_file: fetch what is finished.
bring_home_before_terminate() { # bring_home_before_terminate <part>
  [ -s "$(host_file "$1")" ] || return 0
  sync_frames "$(cat "$(host_file "$1")")" > /dev/null 2>&1 || true
}

reap() {
  local dir part failed=0
  [ -d "$OUT_DIR/spot/tf" ] || fail "$OUT_DIR/spot/tf does not exist: nothing to reap"
  INSTANCES=0
  for dir in "$OUT_DIR"/spot/tf/*/; do
    [ -d "$dir" ] || continue
    part="$(basename "$dir")"
    : > "$(live_marker "$part")"
    spot_terminate "$part" || failed=1
  done
  exit "$failed"
}

# ---- reports ----

print_plan() {
  local part
  echo "Cycle: $TOTAL_FRAMES frames ($SECONDS_TOTAL s at $FPS fps, ${WIDTH}x$HEIGHT), chunks of $CHUNK, $INSTANCES instances in $REGION"
  echo "Build shipped: $STAGE_DIR; map: $TEXTURE_DIR/$HDRI"
  for ((part = 0; part < INSTANCES; part++)); do
    awk -v part="$part" -v from="${PART_FROM[$part]}" -v to="${PART_TO[$part]}" -v seconds="${PART_ESTIMATE[$part]}" \
      -v boot="$BOOT_OVERHEAD_HOURS" -v price="$PRICE_PER_HOUR" -v hour="$SECONDS_PER_HOUR" 'BEGIN {
        hours = seconds / hour + boot
        printf "  part %d: frames %d to %d (%d frames), about %.1f h, about $%.2f\n", part, from, to - 1, to - from, hours, hours * price
      }'
  done
  awk -v boot="$BOOT_OVERHEAD_HOURS" -v price="$PRICE_PER_HOUR" -v hour="$SECONDS_PER_HOUR" -v estimates="${PART_ESTIMATE[*]}" 'BEGIN {
    n = split(estimates, e, " ")
    for (i = 1; i <= n; i++) { h = e[i] / hour + boot; if (h > longest) longest = h; sum += h }
    printf "Estimated: wall time about %.1f h, instance cost about $%.2f at $%.2f/h (%s)\n", longest, sum * price, price,
      "the render time of the parts from " (ENVIRON["COST_PROFILE_NAME"] != "" ? ENVIRON["COST_PROFILE_NAME"] : "the T4 mean of 14 s/frame")
  }'
  echo "Part 0's commands on its instance (run.sh):"
  write_run_script /dev/stdout "$(printf '%s:%s' "${PART_FROM[0]}" "${PART_TO[0]}")" | sed 's/^/    /'
}

print_summary() {
  local wall="$1"
  echo
  echo "Instances (cost is wall time x ${PRICE_PER_HOUR}/h, an estimate; the AWS bill has the real one):"
  if [ -s "$OUT_DIR/spot/attempts.tsv" ]; then
    awk -F'\t' 'BEGIN { printf "  %-5s %-7s %-22s %9s %8s %7s  %s\n", "part", "attempt", "instance", "wall", "cost", "frames", "outcome" }
      { printf "  %-5s %-7s %-22s %8.2fh %7.2f$ %7d  %s\n", $1, $2, $3, $4 / 3600, $5, $6, $7; seconds += $4; cost += $5 }
      END { printf "  %d instance launches, %.2f instance hours, about $%.2f\n", NR, seconds / 3600, cost }' \
      "$OUT_DIR/spot/attempts.tsv"
  else
    echo "  none launched"
  fi
  awk -v wall="$wall" 'BEGIN { printf "  wall time of this run: %.2f h\n", wall / 3600 }'
}

# ---- the run ----

assemble() {
  local arguments=("$BIN" "$SCENE" --seconds "$SECONDS_TOTAL" --fps "$FPS" --width "$WIDTH" --height "$HEIGHT"
    --hdri "$HDRI" --out "$OUT_DIR" --assemble)
  [ -z "$VIDEO" ] || arguments+=(--video "$VIDEO")
  "$SCRIPT_DIR/render-cycle.sh" "${arguments[@]}"
}

run_workers() {
  local part failed=0
  WORKER_PIDS=()
  for ((part = 0; part < INSTANCES; part++)); do
    run_part "$part" &
    WORKER_PIDS[part]=$!
  done
  for ((part = 0; part < INSTANCES; part++)); do
    wait "${WORKER_PIDS[$part]}" || failed=1
  done
  WORKER_PIDS=()
  return "$failed"
}

main() {
  parse_args "$@"
  if $REAP; then reap; fi
  check_environment
  compute_parts
  export COST_PROFILE_NAME="${COST_PROFILE:+the profile $COST_PROFILE}"
  if $DRY_RUN; then
    print_plan
    echo "Dry run: nothing was launched."
    return 0
  fi
  make_output_directories
  check_run_params "$OUT_DIR/run.params" "$OUT_DIR" "scene=$SCENE" "seconds=$SECONDS_TOTAL" \
    "fps=$FPS" "width=$WIDTH" "height=$HEIGHT" "hdri=$HDRI"
  rm -f "$OUT_DIR/spot/terminate_failed"
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
  print_plan
  local started status=0
  started="$(date +%s)"
  run_workers || status=1
  print_summary "$(($(date +%s) - started))"
  if [ "$status" -ne 0 ]; then
    echo "ERROR: not all frames are home (see the part logs in $OUT_DIR/spot/); rerun the same command to continue" >&2
    return 1
  fi
  assemble
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
