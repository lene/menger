#!/usr/bin/env bash
# One canonical render cycle (menger#185) on N spot instances at once (menger#189): the frames
# are split into N contiguous parts, each part is rendered by render-cycle.sh on a g4dn.xlarge
# spot instance, the frames are brought home while they are made, and the video is made locally.
#
# Usage:
#   scripts/render-cycle-spot.sh BIN SCENE --seconds T --hdri RELPATH --out DIR
#       [--instances 4] [--fps 30] [--chunk 60] [--width 1920] [--height 1080]
#       [--timeout-per-frame SECONDS] [--texture-dir DIR] [--video FILE]
#       [--cost-profile FILE] [--price-per-hour 0.31] [--region eu-central-1]
#       [--availability-zones a,b,c] [--aws-profile NAME] [--sync-seconds 60]
#       [--instance-type g4dn.xlarge] [--max-price 0.50] [--keep-ami-copy-days 14]
#       [--max-attempts 3] [--retry-delay 60] [--launch-timeout 1800] [--max-minutes N]
#       [--no-disk-check] [--dry-run]
#   scripts/render-cycle-spot.sh --reap --out DIR [--discard-stranded]
#   scripts/render-cycle-spot.sh --deadman-test MINUTES --out DIR [--region R] [--aws-profile P]
#
#   BIN SCENE --seconds --fps --chunk --width --height --timeout-per-frame --texture-dir --hdri
#                  --video   as for render-cycle.sh; --hdri must be given (the default of
#                  render-cycle.sh is the 4k sunrise map, which is never what the ladder needs).
#                  BIN is the staged launcher (menger-app/target/universal/stage/bin/menger-app);
#                  its whole stage directory is shipped to the instances, so what renders is the
#                  build you made locally (its optix-jni jar included), not a build on the instance
#   --out DIR      the frames (frames/f_%05d.png, global numbering) and run.params as for
#                  render-cycle.sh, and spot/ for this launcher: spot/tf/<part>/ the terraform
#                  state of each instance, spot/run.log, spot/part_<part>.log and
#                  spot/part_<part>/attempt<a>/ (launch.log, run.sh, the instance's logs),
#                  spot/attempts.tsv, spot/run-ids, spot/target (region, zones, profile, instance
#                  type and price cap of the first run: a rerun with others is refused), spot/lock,
#                  spot/ami-copy (the temporary AMI copy of another region, see below)
#   --instances N  parts and instances (positive integer, default 4); the parts are contiguous,
#                  their borders on chunk borders (a part is at least one chunk)
#   --cost-profile FILE  per-frame render times by t (lines "t ms" or the table rows of
#                  frame-budget.sh, "| scene | t | ms |"): the parts get equal cost instead of
#                  equal frame counts, so that the instances finish together
#   --price-per-hour P   the spot price for the cost estimate (default 0.31, eu-central-1a on
#                  2026-11-28; the real price is on the AWS bill)
#   --region R     (default eu-central-1, where the AMI in scripts/ami-registry.tsv is);
#                  --availability-zones deals the zones out to the parts round robin, a
#                  retry moving to the next zone (and sets the region); --aws-profile reaches every terraform and aws call, the
#                  terminations included. A region without an entry in the registry gets a
#                  temporary copy of the registry's newest AMI (see "Another region" below)
#   --instance-type T, --max-price P  the instance type (default g4dn.xlarge) and the spot price
#                  cap in $/h (default 0.50) of every launch; stamped in spot/target, so a rerun
#                  with another type or cap is refused. --price-per-hour is only the estimate
#   --keep-ami-copy-days N  how long the temporary AMI copy of another region is kept after the last
#                  render (default 14; see "Another region"). 0: deleted right after a complete
#                  render; 1 is refused (a render takes hours: 0 or at least 2). Not stamped: it may
#                  change between runs
#   --sync-seconds S  bring the finished frames home every S seconds (default 60): an
#                  interruption loses at most the chunk being rendered and S seconds of finished ones
#   --max-attempts N  launches per part (default 3, --retry-delay S apart): a part whose instance
#                  was interrupted or lost, or whose render failed, goes again on a new instance
#                  and renders only the frames that are not home yet
#   --launch-timeout S  one launch (spot request, boot, ssh) may take S seconds (default 1800);
#                  the spot request itself expires after that and ten minutes
#   --max-minutes N  the most an instance may live: it shuts itself down N minutes after boot
#                  (a dead-man timer armed in user-data, so it exists without any ssh; the spot
#                  request terminates on shutdown) and the wait for its render ends then.
#                  Default per part: twice its estimate and an hour
#   --no-disk-check  do not require free space for the frames still to come (about 4 MB each at 1080p)
#   --dry-run      print the parts, the estimates and the commands, launch nothing
#   --reap         terminate every instance with a state or a marker under DIR/spot, then look
#                  AWS-side for spot requests and instances tagged with a run of this DIR and
#                  cancel and terminate those, then delete the recorded AMI copy (see below);
#                  refuses while a run holds spot/lock, and while a
#                  part has frames stranded on its instance (fetch them, or --discard-stranded)
#   --deadman-test MINUTES  launch one instance with the timer set to MINUTES, ship nothing, wait
#                  for it to end itself and say whether AWS shows it terminated or stopped: run
#                  it once before the first real render (about $0.05)
#
# Every instance is ended on every way out. A part that ends, fails or gives up terminates its own.
# Each worker is a subshell with an exit trap that terminates its instance, so a worker that dies
# for any reason does not leave one billing; it also stops when the launcher is gone (kill -9),
# at its next poll (a launch or an upload in progress finishes first). INT, TERM and HUP (Ctrl-C,
# a closed terminal) signal each worker once, wait for its whole process tree (terraform stops gracefully on one TERM and loses its state on two),
# terminate what is left, check AWS-side by the run's tag, and exit 128 plus the signal (130 for
# Ctrl-C). All output goes to spot/run.log first and cannot fail, so a vanished terminal cannot
# end the cleanup early. A second run on the same --out is refused while the first holds
# spot/lock; at its start a run terminates the leftovers of earlier ones, whatever their part
# numbers. A termination that fails is reported with the command to do it by hand and makes the
# exit status 1. Running it again with the same --out continues: a part with all its frames home
# launches nothing.
#
# Frames are brought home before an instance is terminated, counted against the instance's own;
# if some will not come home the instance is kept (the only copy of hours of rendering), named
# loudly, the run ends with exit 1, and the dead-man timer ends the instance in the end.
#
# Another region: an AMI is regional, scripts/ami-registry.tsv has one in eu-central-1 only. In a
# region without an entry the run first looks for a copy of the registry's newest AMI that an earlier
# run (any --out) made there (tags MengerTemporaryAmiCopy=true and SourceAmi=<that AMI>, state
# available) and reuses it; else it copies the AMI there (aws ec2 copy-image, about 25 GB, 10 to 30
# minutes, about $0.50 once between EU regions), tagged at creation, the AMI and its snapshots alike
# (Project, MengerRun, MengerTemporaryAmiCopy, SourceAmi, DeleteAfter), waits for it (at most
# AMI_COPY_TIMEOUT_SECONDS) and passes it to every launch. Its ids go to spot/ami-copy right after
# copy-image returns, before the wait; a rerun into the same --out reuses a copy that still exists (and
# makes none when no frame is missing). AWS may not know a new copy for a while: NotFound right after
# copy-image is waited out.
#
# The copy is kept --keep-ami-copy-days (14) after the last render and deleted by AWS, not by later runs
# of this script: right after copy-image two one-time EventBridge Scheduler schedules are made in the
# copy's region (deregister the AMI at T, delete each snapshot at T + 1 hour, under the role
# menger-ami-copy-expiry that may only touch resources tagged MengerTemporaryAmiCopy=true), checked with
# get-schedule and recorded in spot/ami-copy; the snapshots' schedules as soon as the snapshots are
# known. When a run that uses the copy starts, and when it ends (complete or not), the schedules and the
# DeleteAfter tag move to now + 14 days: the clock starts at the last render's end. If a schedule cannot
# be made or checked (the role is missing...) the copy is deleted by the script right after the render
# and the output says so: a copy is never kept with a missing schedule (any id's; if the instances are
# not verified gone it is kept and the output says to delete it by hand). Costs: about $0.044 a day to keep
# it (about $1.33 a month).
#
# The script deletes the copy itself (deregister, delete the snapshots, delete the schedules, all
# verified) with --keep-ami-copy-days 0 when every frame is home and every instance verified gone, in the
# fallback above, and with --reap --keep-ami-copy-days 0 (--reap alone leaves a scheduled copy to its
# schedule and says when it goes). Only the ids in spot/ami-copy are ever deleted, and only if the AMI
# carries this script's name, tag and run id and the snapshots belong to it, and never an AMI or
# snapshot of the registry (guards in code, not only by construction); --reap deletes only after the
# instances are verified gone, as the end of a run does.
#
# At the end all F frames are checked (render-cycle.sh --assemble) and the video is made. The
# summary lists every instance's wall time and its estimated cost.
#
# Needs: ssh and rsync; terraform and AWS credentials (via nvidia-spot.sh); a spot vCPU quota
# for N x 4 vCPUs of G instances (a warning if it can be read and is less); the AMI of
# scripts/ami-registry.tsv in --region (or the permission to copy it there); free disk space for the frames.
# For another region the AWS user needs ec2:CopyImage, DescribeImages, DescribeSnapshots, CreateTags,
# DeregisterImage, DeleteSnapshot, sts:GetCallerIdentity, scheduler:CreateSchedule, GetSchedule,
# UpdateSchedule, DeleteSchedule and iam:PassRole on the role menger-ami-copy-expiry (a refusal shows as
# the loud fallback: the copy is deleted after the render).
# Environment (for the offline test): AMI_REGISTRY (default scripts/ami-registry.tsv), SPOT_LAUNCHER (default scripts/nvidia-spot.sh), AWS_CLI
# (default aws), SPOT_TRANSPORT=ssh|local (local: an instance is a directory that serves as its
# home), and the timings named at the top of the script.
# Exit 1: a part gave up, frames stranded, a termination failed, or the assembly failed.
# Exit 2: bad arguments.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_FILE="${BASH_SOURCE[0]}"
# shellcheck disable=SC2034  # read by die_usage
SCRIPT_NAME="$(basename "$SCRIPT_FILE")"
# shellcheck source-path=SCRIPTDIR source=lib/render-lock.sh
source "$SCRIPT_DIR/lib/render-lock.sh"
# shellcheck source-path=SCRIPTDIR source=lib/frame-ranges.sh
source "$SCRIPT_DIR/lib/frame-ranges.sh"
# shellcheck source-path=SCRIPTDIR source=lib/spot-ids.sh
source "$SCRIPT_DIR/lib/spot-ids.sh"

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
DEFAULT_INSTANCE_TYPE=g4dn.xlarge
DEFAULT_MAX_PRICE=0.50
# The AMI of the project (scripts/ami-registry.tsv) and its snapshot are permanent: no code path
# of the AMI copy may delete them, whatever spot/ami-copy says.
PROTECTED_AMI=ami-01deaa78f9f013083
PROTECTED_SNAPSHOT=snap-0744e2682a8089336
GUARD_REGISTRY="$SCRIPT_DIR/ami-registry.tsv"      # what the guard reads, whatever AMI_REGISTRY says
AMI_REGISTRY="${AMI_REGISTRY:-$GUARD_REGISTRY}"
AMI_COPY_NAME_PREFIX=menger-ami-copy-
TEMPORARY_COPY_TAG=MengerTemporaryAmiCopy
PROJECT_TAG=menger-nvidia-dev          # the Project tag of the instances (terraform's project_name)
AMI_SNAPSHOT_GB=25.1                   # the snapshot of the registry's AMI
AMI_STORAGE_USD_PER_GB_MONTH=0.053     # eu-west-3
AMI_TRANSFER_USD_PER_GB=0.02           # between EU regions
DAYS_PER_MONTH=30
SECONDS_PER_DAY=86400
DEFAULT_KEEP_AMI_COPY_DAYS=14
KEEP_AMI_COPY_DAYS=$DEFAULT_KEEP_AMI_COPY_DAYS
# EventBridge Scheduler deletes a copy this long after the last render, under this role (it may only
# deregister images and delete snapshots tagged MengerTemporaryAmiCopy=true); the account id is asked at run time.
AMI_EXPIRY_ROLE=menger-ami-copy-expiry
AMI_SCHEDULE_PREFIX=menger-ami-copy-    # + the AMI or snapshot id: one schedule per id, found again by its name
SNAPSHOT_SCHEDULE_DELAY_SECONDS=3600    # a snapshot can only be deleted after its AMI is deregistered
AMI_SCHEDULE_FAILED=false               # no deletion schedule could be made: the copy goes right after the render
AMI_DELETE_TRIES=5                     # delete-snapshot and the check afterwards are tried this often,
AMI_RETRY_SECONDS="${AMI_RETRY_SECONDS:-6}"   # this far apart
AMI_VISIBLE_GRACE_SECONDS="${AMI_VISIBLE_GRACE_SECONDS:-180}"   # describe may not know a new copy for a while
AMI_COPY_TIMEOUT_SECONDS="${AMI_COPY_TIMEOUT_SECONDS:-3600}"   # the offline test shortens these
AMI_COPY_POLL_SECONDS="${AMI_COPY_POLL_SECONDS:-30}"
# The mean of the T4 on the dimension ladder (frame-budget.md, 2026-11-28), for the estimate
# when there is no --cost-profile.
ESTIMATE_SECONDS_PER_FRAME=14.0
BOOT_OVERHEAD_HOURS=0.2
UNREACHABLE_LIMIT=5
SYNC_FAIL_LIMIT=5
SYNC_RETRIES=3
SYNC_RETRY_SECONDS="${SYNC_RETRY_SECONDS:-10}"           # the offline test shortens these
STRAND_GRACE_SECONDS="${STRAND_GRACE_SECONDS:-120}"
DEADLINE_SLACK_SECONDS="${DEADLINE_SLACK_SECONDS:-1800}"
WORKER_STOP_SECONDS="${WORKER_STOP_SECONDS:-180}"
DEADMAN_POLL_SECONDS="${DEADMAN_POLL_SECONDS:-20}"
RSYNC_TIMEOUT_SECONDS=120
SPOT_VALID_SLACK_MINUTES=10
# A 1080p PNG of the ladder is a few MB; the disk check wants 120 % of this per frame still to come.
ESTIMATED_FRAME_BYTES_1080P=4194304
DISK_MARGIN_PERCENT=120
SPOT_VCPUS_PER_INSTANCE=4
SPOT_QUOTA_CODE=L-3819A6DF
AWS_CLI="${AWS_CLI:-aws}"
SECONDS_PER_HOUR=3600
TERMINATE_TRIES=3
TERMINATE_RETRY_SECONDS="${TERMINATE_RETRY_SECONDS:-10}"
SSH_USER=ubuntu
REMOTE_ROOT="split"
SPOT_LAUNCHER="${SPOT_LAUNCHER:-$SCRIPT_DIR/nvidia-spot.sh}"
SPOT_TRANSPORT="${SPOT_TRANSPORT:-ssh}"
SSH_OPTIONS=(-o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null -o LogLevel=ERROR
  -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30 -o ServerAliveCountMax=4)

# ---- arguments ----

parse_args() {
  case "${1:-}" in -h | --help) usage 0 ;; esac
  MODE=run
  case "${1:-}" in
    --reap) MODE=reap; shift ;;
    --deadman-test)
      need_values 1 "$@"; positive_integer "$@"
      MODE=deadman; DEADMAN_MINUTES="$2"; shift 2 ;;
    *)
      [ "$#" -ge 2 ] || usage 2
      BIN="$1"; SCENE="$2"; shift 2 ;;
  esac
  SECONDS_TOTAL=""; OUT_DIR=""; VIDEO=""; HDRI=$DEFAULT_HDRI; HDRI_GIVEN=false; COST_PROFILE=""; DRY_RUN=false
  INSTANCES=$DEFAULT_INSTANCES; FPS=$DEFAULT_FPS; CHUNK=$DEFAULT_CHUNK; WIDTH=$DEFAULT_WIDTH
  HEIGHT=$DEFAULT_HEIGHT; TIMEOUT_PER_FRAME=$DEFAULT_TIMEOUT_PER_FRAME
  PRICE_PER_HOUR=$DEFAULT_PRICE_PER_HOUR; REGION=$DEFAULT_REGION; ZONES=""; MAX_MINUTES=""
  INSTANCE_TYPE=$DEFAULT_INSTANCE_TYPE; MAX_PRICE=$DEFAULT_MAX_PRICE; KEEP_AMI_COPY_DAYS=$DEFAULT_KEEP_AMI_COPY_DAYS
  AWS_PROFILE_NAME="${AWS_PROFILE:-}"; SYNC_SECONDS=$DEFAULT_SYNC_SECONDS; MAX_ATTEMPTS=$DEFAULT_MAX_ATTEMPTS
  RETRY_DELAY=$DEFAULT_RETRY_DELAY; LAUNCH_TIMEOUT=$DEFAULT_LAUNCH_TIMEOUT
  CHECK_DISK=true; DISCARD_STRANDED=false
  TEXTURE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
  while [ "$#" -gt 0 ]; do
    parse_option "$@"
    shift "$OPTION_ARGS"
  done
  [ -n "$OUT_DIR" ] || die_usage "give --out"
  RUN_LOG="$OUT_DIR/spot/run.log"
  [ -z "$AWS_PROFILE_NAME" ] || export AWS_PROFILE="$AWS_PROFILE_NAME"   # every terraform and aws call, the terminations included
  set_zones
  [ "$MODE" = run ] || return 0
  [ -n "$SECONDS_TOTAL" ] || die_usage "give --seconds"
  $HDRI_GIVEN || die_usage "give --hdri (the default is the 4k sunrise map; the dimension ladder needs assets/hdri/kiara_4_mid-morning_8k.hdr)"
  TOTAL_FRAMES="$(cycle_frame_count "$SECONDS_TOTAL" "$FPS")"
  [ "$TOTAL_FRAMES" -ge 1 ] || die_usage "--seconds $SECONDS_TOTAL at $FPS fps is less than one frame"
}

# ZONE_LIST from --availability-zones; the region is the zones' (their letter dropped).
set_zones() {
  ZONE_LIST=()
  [ -n "$ZONES" ] || return 0
  IFS=',' read -r -a ZONE_LIST <<< "$ZONES"
  local zone
  for zone in "${ZONE_LIST[@]}"; do
    [ "${zone%?}" = "${ZONE_LIST[0]%?}" ] || die_usage "--availability-zones $ZONES: the zones are in different regions"
  done
  REGION="${ZONE_LIST[0]%?}"
}

# Sets one option from "$@" and OPTION_ARGS, the number of arguments it used.
parse_option() {
  OPTION_ARGS=2
  case "$1" in
    --seconds) positive_number "$@"; SECONDS_TOTAL="$2" ;;
    --fps) positive_number "$@"; FPS="$2" ;;
    --price-per-hour) positive_number "$@"; PRICE_PER_HOUR="$2" ;;
    --max-price) positive_number "$@"; MAX_PRICE="$2" ;;
    --keep-ami-copy-days)
      need_values 1 "$@"
      [[ "$2" =~ ^[0-9]+$ ]] || die_usage "--keep-ami-copy-days must be a number of days (0: delete right after the render), got '$2'"
      KEEP_AMI_COPY_DAYS=$((10#$2))   # decimal: 014 is fourteen
      [ "$KEEP_AMI_COPY_DAYS" -ne 1 ] \
        || die_usage "--keep-ami-copy-days 1 is too short: 0 (delete after the render) or at least 2 (a render on 4 instances takes about 6 hours of wall time; the clock moves at its start and end only)" ;;
    --instance-type)
      need_values 1 "$@"
      [[ "$2" =~ ^[a-z0-9]+\.[a-z0-9]+$ ]] || die_usage "--instance-type must look like g4dn.xlarge, got '$2'"
      INSTANCE_TYPE="$2" ;;
    --instances) positive_integer "$@"; INSTANCES="$2" ;;
    --chunk) positive_integer "$@"; CHUNK="$2" ;;
    --width) positive_integer "$@"; WIDTH="$2" ;;
    --height) positive_integer "$@"; HEIGHT="$2" ;;
    --timeout-per-frame) positive_integer "$@"; TIMEOUT_PER_FRAME="$2" ;;
    --sync-seconds) positive_integer "$@"; SYNC_SECONDS="$2" ;;
    --max-attempts) positive_integer "$@"; MAX_ATTEMPTS="$2" ;;
    --launch-timeout) positive_integer "$@"; LAUNCH_TIMEOUT="$2" ;;
    --max-minutes) positive_integer "$@"; MAX_MINUTES="$2" ;;
    --retry-delay) need_values 1 "$@"; [[ "$2" =~ ^[0-9]+$ ]] || die_usage "--retry-delay must be seconds, got '$2'"
      RETRY_DELAY="$2" ;;
    --out) need_values 1 "$@"; OUT_DIR="$2" ;;
    --texture-dir) need_values 1 "$@"; TEXTURE_DIR="$2" ;;
    --video) need_values 1 "$@"; VIDEO="$2" ;;
    --cost-profile) need_values 1 "$@"; COST_PROFILE="$2" ;;
    --region) need_values 1 "$@"; REGION="$2" ;;
    --availability-zone | --availability-zones) need_values 1 "$@"; ZONES="$2" ;;
    --aws-profile) need_values 1 "$@"; AWS_PROFILE_NAME="$2" ;;
    --hdri)
      need_values 1 "$@"
      case "$2" in /* | *..*) die_usage "--hdri must be a relative path without '..', got '$2'" ;; esac
      HDRI="$2"; HDRI_GIVEN=true ;;
    --dry-run) DRY_RUN=true; OPTION_ARGS=1 ;;
    --no-disk-check) CHECK_DISK=false; OPTION_ARGS=1 ;;
    --discard-stranded) DISCARD_STRANDED=true; OPTION_ARGS=1 ;;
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

tf_dir() { echo "$OUT_DIR/spot/tf/$1"; }
live_marker() { echo "$OUT_DIR/spot/part_$1.live"; }
stranded_marker() { echo "$OUT_DIR/spot/part_$1.stranded"; }
host_file() { echo "$OUT_DIR/spot/part_$1.host"; }
part_log() { echo "$OUT_DIR/spot/part_$1.log"; }
attempt_dir() { echo "$OUT_DIR/spot/part_$1/attempt$2"; }
frames_dir() { echo "$OUT_DIR/frames"; }

# Output that cannot fail. After a hangup the terminal is gone and a write to it fails; under
# errexit that ended the cleanup at its first message, before any instance was terminated. The run
# log gets every line first, the terminal what it still takes.
emit() {
  { printf '%s\n' "$1" >> "$RUN_LOG"; } 2> /dev/null || true
  printf '%s\n' "$1" 2> /dev/null || true
  return 0
}
warn() {
  { printf '%s\n' "$1" >> "$RUN_LOG"; } 2> /dev/null || true
  printf '%s\n' "$1" >&2 2> /dev/null || true
  return 0
}
emit_lines() {
  local line
  while IFS= read -r line; do emit "$line"; done
}

say() { # say <part> <message...>: to the terminal, the run log and the part's log
  local part="$1" line
  shift
  line="[part $part $(date +%H:%M:%S)] $*"
  { printf '%s\n' "$line" >> "$(part_log "$part")"; } 2> /dev/null || true
  emit "$line"
}

# ---- children: one at a time, waited for, so that a signal is handled at once ----

CHILD_PID=""

# run_child <command...>: the command in the background and waited for. A trap runs as soon as the
# signal comes, not when a foreground command ends. Its stdin is the caller's.
run_child() {
  local status=0
  "$@" <&0 &
  CHILD_PID=$!
  wait "$CHILD_PID" || status=$?
  CHILD_PID=""
  return "$status"
}

nap() { run_child sleep "$1"; }

process_running() { [ -r "/proc/$1/status" ] && ! grep -q '^State:[[:space:]]*Z' "/proc/$1/status"; }

any_running() {
  local pid
  for pid in "$@"; do process_running "$pid" && return 0; done
  return 1
}

descendants() { # descendants <pid>: its children, their children...
  local child
  for child in $(pgrep -P "$1" 2> /dev/null || true); do
    echo "$child"
    descendants "$child"
  done
}

# Signals the current child once (timeout passes it on to its group: terraform stops gracefully
# on one TERM and loses its state on two), waits for the child and everything below it, KILLs
# what is left after WORKER_STOP_SECONDS.
stop_child() {
  local pid="$CHILD_PID" tree waited=0
  [ -n "$pid" ] || return 0
  tree="$(descendants "$pid" | paste -sd' ')"
  kill -TERM "$pid" 2> /dev/null || true
  # shellcheck disable=SC2086  # a list of pids
  while any_running "$pid" $tree && [ "$waited" -lt "$WORKER_STOP_SECONDS" ]; do
    sleep 1
    waited=$((waited + 1))
  done
  # shellcheck disable=SC2086
  kill -KILL "$pid" $tree 2> /dev/null || true
  wait "$pid" 2> /dev/null || true
  CHILD_PID=""
}

# ---- the instance: launcher, termination, the AWS-side backstop ----

# The zones are dealt out round robin, and each retry of a part moves to the next zone: a zone
# without spot capacity ("capacity-not-available") then costs one attempt, not all of them.
zone_for_part() { # zone_for_part <part>, in the current attempt (CURRENT_ATTEMPT, from 1)
  [ "${#ZONE_LIST[@]}" -gt 0 ] || return 0
  echo "${ZONE_LIST[$((($1 + ${CURRENT_ATTEMPT:-1} - 1) % ${#ZONE_LIST[@]}))]}"
}

# SPOT_ARGS: region, zone and profile, for every launcher call (the terminations included).
spot_args() { # spot_args <part>
  local zone
  SPOT_ARGS=(--region "$REGION")
  zone="$(zone_for_part "$1")"
  [ -z "$zone" ] || SPOT_ARGS+=(--availability-zone "$zone")
  [ -z "$AWS_PROFILE_NAME" ] || SPOT_ARGS+=(--aws-profile "$AWS_PROFILE_NAME")
}

# The most an instance may live: --max-minutes, else twice the part's estimate and an hour. It
# arms the dead-man timer in user-data and bounds the wait for the render.
part_max_seconds() { # part_max_seconds <part>
  if [ -n "${SPLIT_MAX_INSTANCE_SECONDS:-}" ]; then echo "$SPLIT_MAX_INSTANCE_SECONDS"
  elif [ -n "$MAX_MINUTES" ]; then echo "$((MAX_MINUTES * 60))"
  else echo "$((2 * ${PART_ESTIMATE[$1]:-0} + SECONDS_PER_HOUR))"
  fi
}
part_max_minutes() { echo "$((($(part_max_seconds "$1") + 59) / 60))"; }

# Launches the part's instance, ready and without a build; sets HOST and INSTANCE_ID.
spot_launch() { # spot_launch <part> <launch log>
  local part="$1" log="$2" arguments ready
  spot_args "$part"
  arguments=(--launch-only --no-build --no-auto-restore "${SPOT_ARGS[@]}" --run-id "$RUN_ID"
    --max-minutes "$(part_max_minutes "$part")" --spot-valid-minutes "$((LAUNCH_TIMEOUT / 60 + SPOT_VALID_SLACK_MINUTES))"
    --instance-type "$INSTANCE_TYPE" --max-price "$MAX_PRICE")
  [ "$INSTANCES" -le 1 ] || arguments+=(--no-subnet-creation)
  [ -z "${AMI_COPY_ID:-}" ] || arguments+=(--ami-id "$AMI_COPY_ID")
  mkdir -p "$(tf_dir "$part")"
  : > "$(live_marker "$part")"   # from before the request: a launch that failed halfway may leave resources
  local launched=true
  run_child timeout "$LAUNCH_TIMEOUT" env NVIDIA_SPOT_TERRAFORM_DIR="$(tf_dir "$part")" "$SPOT_LAUNCHER" \
    "${arguments[@]}" > "$log" 2>&1 || launched=false
  record_launch_ids "$part" "$log"   # whatever happened: a launch killed after fulfilment left an instance behind
  $launched || return 1
  ready="$(grep '^INSTANCE_READY ' "$log" | tail -n 1)"
  [ -n "$ready" ] || return 1
  read -r _ HOST INSTANCE_ID _ <<< "$ready"
  echo "$HOST" > "$(host_file "$part")"
}

# Writes the ids of this launch to spot/instances.tsv (part, instance id, request id; "none" for an
# id that is not there), after every launch attempt, successful or not: from the terraform state
# (which has them from the moment the request was fulfilled, also after an interrupted apply), from
# the launcher's READY line and from its "Instance ID:" line. Each pair once.
record_launch_ids() { # record_launch_ids <part> <launch log>
  local part="$1" log="$2" instance request
  {
    state_spot_ids "$(tf_dir "$part")/terraform.tfstate"
    grep '^INSTANCE_READY ' "$log" | tail -n 1 | awk '{ printf "%s\t%s\n", $3, ($4 == "" ? "-" : $4) }'
    grep -m1 '^Instance ID: ' "$log" | awk '{ printf "%s\t-\n", $3 }'
  } 2> /dev/null | while IFS=$'\t' read -r instance request; do
    [ -n "$instance" ] || continue
    [ "$instance" != - ] || [ "$request" != - ] || continue
    [ "$instance" != - ] || instance=none
    [ "$request" != - ] || request=none
    # an instance already recorded, seen again without a request id, is not a new row
    if [ "$instance" != none ] && [ "$request" = none ] && grep -qF "	$instance	" "$OUT_DIR/spot/instances.tsv" 2> /dev/null; then continue; fi
    grep -qxF "$part	$instance	$request" "$OUT_DIR/spot/instances.tsv" 2> /dev/null \
      || printf '%s\t%s\t%s\n' "$part" "$instance" "$request" >> "$OUT_DIR/spot/instances.tsv"
  done
  return 0
}

# Terminates the part's instance, tries a few times; removes the live marker when it is gone.
spot_terminate() { # spot_terminate <part>
  local part="$1" try
  [ -e "$(live_marker "$part")" ] || return 0
  record_launch_ids "$part" /dev/null   # a worker stopped inside its launch never got to record what the state holds
  spot_args "$part"
  for ((try = 1; try <= TERMINATE_TRIES; try++)); do
    if NVIDIA_SPOT_TERRAFORM_DIR="$(tf_dir "$part")" "$SPOT_LAUNCHER" --terminate "${SPOT_ARGS[@]}" \
      > "$OUT_DIR/spot/part_$part.terminate.log" 2>&1; then
      rm -f "$(live_marker "$part")" "$(host_file "$part")"
      return 0
    fi
    sleep "$TERMINATE_RETRY_SECONDS"
  done
  warn "ERROR: could not terminate the instance of part $part; do it by hand:"
  warn "  NVIDIA_SPOT_TERRAFORM_DIR=$(tf_dir "$part") AWS_PROFILE=$AWS_PROFILE_NAME $SPOT_LAUNCHER --terminate ${SPOT_ARGS[*]}"
  : > "$OUT_DIR/spot/terminate_failed"
  return 1
}

# Independent of terraform's state, and of tags: terraform destroy was seen (2026-11-29) to strip an
# instance's tags and leave the instance running. So the instances and requests of this run are
# looked up twice: by the MengerRun tag, and by the ids recorded locally at each launch
# (spot/instances.tsv), which no tag removal can hide. What still exists is cancelled or
# terminated and named; instances kept on purpose for stranded frames are spared. Returns 1 if
# anything was found (2 if AWS could not be asked).
BACKSTOP_CANCEL=()
BACKSTOP_KILL=()
BACKSTOP_UNKNOWN=false
BACKSTOP_STRANDED=" "

backstop_add() { # backstop_add CANCEL|KILL <id>: once, and not a stranded instance
  local list="$1" id="$2"
  [ -n "$id" ] && [ "$id" != None ] && [ "$id" != none ] || return 0
  [[ "$BACKSTOP_STRANDED" != *" $id "* ]] || return 0
  if [ "$list" = CANCEL ]; then
    [[ " ${BACKSTOP_CANCEL[*]:-} " == *" $id "* ]] || BACKSTOP_CANCEL+=("$id")
  else
    [[ " ${BACKSTOP_KILL[*]:-} " == *" $id "* ]] || BACKSTOP_KILL+=("$id")
  fi
}

backstop_by_tag() {
  local ids requests instances request instance
  [ -s "$OUT_DIR/spot/run-ids" ] || return 0
  ids="$(paste -sd, "$OUT_DIR/spot/run-ids")"
  requests="$("$AWS_CLI" ec2 describe-spot-instance-requests --region "$REGION" \
    --filters "Name=tag:MengerRun,Values=$ids" "Name=state,Values=open,active" \
    --query 'SpotInstanceRequests[].[SpotInstanceRequestId,InstanceId]' --output text 2>&1)" \
    || { warn "WARNING: the AWS-side check of spot requests failed: $requests"; BACKSTOP_UNKNOWN=true; return 0; }
  instances="$("$AWS_CLI" ec2 describe-instances --region "$REGION" \
    --filters "Name=tag:MengerRun,Values=$ids" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[].Instances[].InstanceId' --output text 2>&1)" \
    || { warn "WARNING: the AWS-side check of instances failed: $instances"; BACKSTOP_UNKNOWN=true; return 0; }
  while read -r request instance; do
    [ -n "$request" ] || continue
    [[ "$BACKSTOP_STRANDED" != *" ${instance:-none} "* ]] || continue
    backstop_add CANCEL "$request"
    backstop_add KILL "${instance:-}"
  done <<< "$requests"
  for instance in $instances; do backstop_add KILL "$instance"; done
}

# Every instance and request ever launched for this --out, by id: a state that is not a terminated
# or terminating one is a leftover. An id AWS no longer knows is gone.
backstop_by_id() {
  local part instance request state
  [ -s "$OUT_DIR/spot/instances.tsv" ] || return 0
  while IFS=$'\t' read -r part instance request; do
    if [ -n "$instance" ] && [ "$instance" != none ] && [[ "$BACKSTOP_STRANDED" != *" $instance "* ]]; then
      state="$("$AWS_CLI" ec2 describe-instances --region "$REGION" --instance-ids "$instance" \
        --query 'Reservations[0].Instances[0].State.Name' --output text 2>&1)" || true
      case "$state" in
        terminated | shutting-down | *NotFound*) ;;
        pending | running | stopping | stopped) backstop_add KILL "$instance" ;;
        *) warn "WARNING: the state of instance $instance (part $part) could not be read: $state"; BACKSTOP_UNKNOWN=true ;;
      esac
    fi
    if [ -n "$request" ] && [ "$request" != none ]; then
      state="$("$AWS_CLI" ec2 describe-spot-instance-requests --region "$REGION" --spot-instance-request-ids "$request" \
        --query 'SpotInstanceRequests[0].State' --output text 2>&1)" || true
      case "$state" in
        open | active) backstop_add CANCEL "$request" ;;
      esac
    fi
  done < "$OUT_DIR/spot/instances.tsv"
}

aws_backstop() {
  local found=false
  BACKSTOP_CANCEL=(); BACKSTOP_KILL=(); BACKSTOP_UNKNOWN=false
  BACKSTOP_STRANDED=" $(stranded_instance_ids | paste -sd' ') "   # kept on purpose: their frames are not home
  [ -s "$OUT_DIR/spot/run-ids" ] || [ -s "$OUT_DIR/spot/instances.tsv" ] || return 0
  if ! command -v "$AWS_CLI" > /dev/null 2>&1; then
    warn "WARNING: $AWS_CLI is not installed: the AWS-side check for leftovers was not made"
    return 0
  fi
  backstop_by_tag
  backstop_by_id
  if [ "${#BACKSTOP_CANCEL[@]}" -gt 0 ]; then
    found=true
    warn "ERROR: spot requests of this run still exist: ${BACKSTOP_CANCEL[*]}; cancelling"
    "$AWS_CLI" ec2 cancel-spot-instance-requests --region "$REGION" --spot-instance-request-ids "${BACKSTOP_CANCEL[@]}" > /dev/null 2>&1 \
      || warn "  cancelling failed; do it by hand: aws ec2 cancel-spot-instance-requests --region $REGION --spot-instance-request-ids ${BACKSTOP_CANCEL[*]}"
  fi
  if [ "${#BACKSTOP_KILL[@]}" -gt 0 ]; then
    found=true
    warn "ERROR: instances of this run still exist: ${BACKSTOP_KILL[*]}; terminating"
    "$AWS_CLI" ec2 terminate-instances --region "$REGION" --instance-ids "${BACKSTOP_KILL[@]}" > /dev/null 2>&1 \
      || warn "  terminating failed; do it by hand: aws ec2 terminate-instances --region $REGION --instance-ids ${BACKSTOP_KILL[*]}"
  fi
  if $BACKSTOP_UNKNOWN; then return 2; fi
  if $found; then return 1; fi
  emit "AWS-side check: no spot request or instance of this run is left (by tag and by recorded id)"
}

# ---- the instance: transport ----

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
# shellcheck disable=SC2029  # the command is meant to expand on this side
remote_run() {
  local status=0
  case "$SPOT_TRANSPORT" in
    local)
      host_reachable "$1" || return 255
      # shellcheck disable=SC2016  # the script is for the inner shell
      run_child bash -c 'cd "$1" && shift && exec env "$@"' _ "$1" HOME="$1" GPU_LOCK="$1/gpu.lock" \
        RUNNER_PROBE=false bash -c "$2" || status=$?
      host_reachable "$1" || return 255   # as ssh does when the instance goes away during the command
      return "$status" ;;
    *) run_child ssh "${SSH_OPTIONS[@]}" "$SSH_USER@$1" bash -s <<< "$2" ;;
  esac
}

rsync_to() { # rsync_to <host> <local path> <path on the instance>
  host_reachable "$1" || return 255
  run_child rsync -a --timeout="$RSYNC_TIMEOUT_SECONDS" -e "ssh ${SSH_OPTIONS[*]}" "$2" "$(host_spec "$1" "$3")"
}

rsync_from() { # rsync_from <host> <path on the instance> <local dir> [rsync options...]
  local host="$1" remote="$2" local_dir="$3"
  shift 3
  host_reachable "$host" || return 255
  mkdir -p "$local_dir"
  run_child rsync -a --timeout="$RSYNC_TIMEOUT_SECONDS" "$@" -e "ssh ${SSH_OPTIONS[*]}" "$(host_spec "$host" "$remote")" "$local_dir/"
}

ship_build() { # ship_build <host>
  local host="$1"
  remote_run "$host" "mkdir -p $REMOTE_ROOT/scripts/lib $REMOTE_ROOT/stage $REMOTE_ROOT/out $(printf '%q' "$REMOTE_ROOT/tex/$(dirname "$HDRI")")" \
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

# Prints "running", "done <exit status>" or "died": the last line that starts with "STATE: ", so
# that what a login shell prints on its own (motd, config.fish) cannot be taken for the state.
# Returns 255 if the instance is unreachable, 1 if there was no such line.
remote_state() { # remote_state <host>
  local out
  out="$(remote_run "$1" "cd $REMOTE_ROOT && if [ -f status ]; then echo \"STATE: done \$(cat status)\"; \
    elif [ -s pid ] && kill -0 \"\$(cat pid)\" 2> /dev/null; then echo 'STATE: running'; else echo 'STATE: died'; fi")" \
    || return 255
  printf '%s\n' "$out" | grep '^STATE: ' | tail -n 1 | sed 's/^STATE: //' | grep .
}

# Brings the finished frames home; a frame that is home is never fetched again or replaced.
sync_frames() { # sync_frames <host>
  # An empty local frame is not data, and --ignore-existing would keep it for ever.
  find "$(frames_dir)" -maxdepth 1 -name 'f_[0-9][0-9][0-9][0-9][0-9].png' -size 0 -delete 2> /dev/null || true
  rsync_from "$1" "$REMOTE_ROOT/out/frames/" "$(frames_dir)" --ignore-existing
}

sync_logs() { # sync_logs <host> <part> <attempt>
  local dir
  dir="$(attempt_dir "$2" "$3")"
  rsync_from "$1" "$REMOTE_ROOT/out/logs/" "$dir/logs" || true
  rsync_from "$1" "$REMOTE_ROOT/run.log" "$dir" || true
}

# The number of the part's frames that are on the instance and not home (255: unreachable).
unsynced_count() { # unsynced_count <host> <part>
  local out name index count=0
  out="$(remote_run "$1" "ls $REMOTE_ROOT/out/frames 2> /dev/null")" || return 255
  while IFS= read -r name; do
    [[ "$name" =~ ^f_([0-9]{5})\.png$ ]] || continue
    index=$((10#${BASH_REMATCH[1]}))
    if [ "$index" -ge "${PART_FROM[$2]}" ] && [ "$index" -lt "${PART_TO[$2]}" ] && [ ! -s "$(frames_dir)/$name" ]; then
      count=$((count + 1))
    fi
  done <<< "$out"
  echo "$count"
}

# Before an instance is terminated: every frame it holds is home, after a few syncs with a pause
# between. Fails (1) if some are not; an unreachable instance has nothing more to give (0).
ensure_frames_home() { # ensure_frames_home <part> <host>
  local part="$1" host="$2" try unsynced status unreachable=0
  for ((try = 1; try <= SYNC_RETRIES; try++)); do
    sync_frames "$host" > /dev/null 2>&1 || true
    unsynced="$(unsynced_count "$host" "$part")" && status=0 || status=$?
    if [ "$status" -eq 255 ]; then
      # one failed ssh is not a lost instance: ask again before giving the frames up
      unreachable=$((unreachable + 1))
      if [ "$unreachable" -ge "$SYNC_RETRIES" ]; then
        say "$part" "the instance is not reachable ($unreachable tries): no more frames to fetch"
        return 0
      fi
      say "$part" "no answer from the instance ($unreachable of $SYNC_RETRIES); asking again"
      nap "$SYNC_RETRY_SECONDS"
      continue
    fi
    unreachable=0
    [ "$unsynced" -eq 0 ] && return 0
    say "$part" "$unsynced frames are on the instance and not home yet (sync $try of $SYNC_RETRIES)"
    nap $((SYNC_RETRY_SECONDS * try))
  done
  return 1
}

parent_alive() { process_running "$MAIN_PID"; }   # not kill -0: a launcher nobody reaped is a zombie that still answers

# Starts the render and follows it until it ends, the instance is lost, the deadline passes or the
# parent is gone; sets ATTEMPT_OUTCOME (ok, failed <status>, died, lost, timeout, orphaned,
# sync-failing, ship-failed, start-failed).
drive_instance() { # drive_instance <part> <attempt> <host> <missing ranges>
  local part="$1" attempt="$2" host="$3" state status unreachable=0 sync_failures=0 dir deadline frames
  dir="$(attempt_dir "$part" "$attempt")"
  frames="$(count_frames_in_ranges <<< "$4")"
  say "$part" "shipping the build and the map"
  ship_build "$host" > "$dir/ship.log" 2>&1 || { ATTEMPT_OUTCOME=ship-failed; return 0; }
  write_run_script "$dir/run.sh" "$4"
  start_remote_run "$host" "$dir/run.sh" > "$dir/start.log" 2>&1 || { ATTEMPT_OUTCOME=start-failed; return 0; }
  say "$part" "rendering $frames frames"
  deadline=$(($(date +%s) + frames * TIMEOUT_PER_FRAME + DEADLINE_SLACK_SECONDS))
  local limit=$(($(date +%s) + $(part_max_seconds "$part")))
  [ "$deadline" -le "$limit" ] || deadline=$limit
  while true; do
    if ! parent_alive; then ATTEMPT_OUTCOME=orphaned; say "$part" "the launcher is gone"; return 0; fi
    if [ "$(date +%s)" -ge "$deadline" ]; then ATTEMPT_OUTCOME=timeout; return 0; fi
    state="$(remote_state "$host" 2> /dev/null)" && status=0 || status=$?
    if [ "$status" -eq 0 ]; then
      case "$state" in
        "done 0") ATTEMPT_OUTCOME=ok; return 0 ;;
        "done "[0-9]*) ATTEMPT_OUTCOME="failed ${state#done }"; return 0 ;;
        died) ATTEMPT_OUTCOME=died; return 0 ;;
        running)
          unreachable=0
          if sync_frames "$host" > /dev/null 2>&1; then
            sync_failures=0
          else
            sync_failures=$((sync_failures + 1))
            say "$part" "frame sync failed ($sync_failures of $SYNC_FAIL_LIMIT)"
            if [ "$sync_failures" -ge "$SYNC_FAIL_LIMIT" ]; then ATTEMPT_OUTCOME=sync-failing; return 0; fi
          fi ;;
        *) status=1 ;;
      esac
    fi
    if [ "$status" -ne 0 ]; then
      unreachable=$((unreachable + 1))
      say "$part" "no usable answer from the instance ($unreachable of $UNREACHABLE_LIMIT)"
      if [ "$unreachable" -ge "$UNREACHABLE_LIMIT" ]; then ATTEMPT_OUTCOME=lost; return 0; fi
    fi
    nap "$SYNC_SECONDS"
  done
}

CURRENT_ATTEMPT=""
CURRENT_ATTEMPT_START=""
CURRENT_BEFORE=0

record_attempt() { # record_attempt <part> <instance id> <outcome>: once per attempt
  [ -n "$CURRENT_ATTEMPT_START" ] || return 0
  local after
  after="$(count_frames_in_ranges <<< "$(part_missing "$1")")"
  awk -v part="$1" -v attempt="$CURRENT_ATTEMPT" -v id="$2" -v seconds="$(($(date +%s) - CURRENT_ATTEMPT_START))" \
    -v price="$PRICE_PER_HOUR" -v frames="$((CURRENT_BEFORE - after))" -v outcome="$3" -v hour="$SECONDS_PER_HOUR" 'BEGIN {
      printf "%s\t%s\t%s\t%d\t%.2f\t%d\t%s\n", part, attempt, id, seconds, seconds / hour * price, frames, outcome
    }' >> "$OUT_DIR/spot/attempts.tsv"
  CURRENT_ATTEMPT_START=""
}

part_missing() { missing_frame_ranges "$(frames_dir)" "${PART_FROM[$1]}" "${PART_TO[$1]}"; }

# The instance's last minutes: its frames home (a bounded number of syncs, then a pause and one
# more round), then terminated. Frames that will not come home keep the instance alive: it is the
# only copy of hours of rendering. The dead-man timer still ends it.
retire_instance() { # retire_instance <part> <host>
  local part="$1" host="$2"
  sync_logs "$host" "$part" "$CURRENT_ATTEMPT"
  if ! ensure_frames_home "$part" "$host"; then
    say "$part" "frames are not home; waiting $STRAND_GRACE_SECONDS s for one more round"
    nap "$STRAND_GRACE_SECONDS"
    if ! ensure_frames_home "$part" "$host"; then
      echo "$INSTANCE_ID" > "$(stranded_marker "$part")"   # the backstop must not terminate it
      ATTEMPT_OUTCOME="frames-stranded"
      warn "ERROR: part $part: frames are on instance $INSTANCE_ID ($host) and cannot be brought home. The instance is NOT terminated."
      warn "  fetch them: rsync -a $SSH_USER@$host:$REMOTE_ROOT/out/frames/ $(frames_dir)/ ; then: $SCRIPT_FILE --reap --discard-stranded --out $OUT_DIR"
      warn "  the dead-man timer ends it at the latest $(part_max_minutes "$part") minutes after its boot"
      return 1
    fi
  fi
  spot_terminate "$part"
}

# One launch of a part: the instance is ended here (or, if its frames cannot be fetched, kept and named).
run_attempt() { # run_attempt <part> <attempt>
  local part="$1" attempt="$2" missing
  CURRENT_ATTEMPT="$attempt"
  CURRENT_ATTEMPT_START="$(date +%s)"
  HOST=""; INSTANCE_ID="none"; ATTEMPT_OUTCOME="launch-failed"
  mkdir -p "$(attempt_dir "$part" "$attempt")"
  missing="$(part_missing "$part")"
  CURRENT_BEFORE="$(count_frames_in_ranges <<< "$missing")"
  say "$part" "attempt $attempt of $MAX_ATTEMPTS: launching an instance for $CURRENT_BEFORE frames"
  if spot_launch "$part" "$(attempt_dir "$part" "$attempt")/launch.log"; then
    WORKER_HOST="$HOST"
    say "$part" "instance $INSTANCE_ID is ready at $HOST"
    drive_instance "$part" "$attempt" "$HOST" "$missing"
    retire_instance "$part" "$HOST" || true
  else
    say "$part" "the launch failed: $(tail -n 3 "$(attempt_dir "$part" "$attempt")/launch.log" | paste -sd' ')"
    spot_terminate "$part" || true
  fi
  WORKER_HOST=""
  record_attempt "$part" "$INSTANCE_ID" "$ATTEMPT_OUTCOME"
  say "$part" "attempt $attempt ended: $ATTEMPT_OUTCOME; $(count_frames_in_ranges <<< "$(part_missing "$part")") frames missing"
}

# Renders the part until its frames are home or the attempts are used up.
run_part() { # run_part <part>
  local part="$1" attempt
  for ((attempt = 1; attempt <= MAX_ATTEMPTS; attempt++)); do
    if [ -z "$(part_missing "$part")" ]; then
      say "$part" "frames ${PART_FROM[$part]} to $((PART_TO[part] - 1)) are home"
      return 0
    fi
    parent_alive || { say "$part" "the launcher is gone: no new instance"; return 1; }
    if [ "$attempt" -gt 1 ]; then nap "$RETRY_DELAY"; fi
    run_attempt "$part" "$attempt"
    [ ! -e "$(stranded_marker "$part")" ] || return 1
  done
  [ -z "$(part_missing "$part")" ] && return 0
  say "$part" "gave up after $MAX_ATTEMPTS attempts; missing: $(part_missing "$part" | paste -sd' ')"
  return 1
}

# ---- the worker: a subshell of its own that ends its instance whatever ends it ----

WORKER_PART=""
WORKER_HOST=""

worker_exit() {
  set +e
  trap '' INT TERM HUP
  local part="$WORKER_PART"
  [ -e "$(live_marker "$part")" ] || return 0
  [ ! -e "$(stranded_marker "$part")" ] || return 0
  if [ -n "$WORKER_HOST" ]; then
    say "$part" "the worker ends with its instance alive: bringing frames home, then terminating"
    sync_frames "$WORKER_HOST" > /dev/null 2>&1
    sync_logs "$WORKER_HOST" "$part" "${CURRENT_ATTEMPT:-0}"
  fi
  spot_terminate "$part"
  record_attempt "$part" "${INSTANCE_ID:-none}" interrupted
}

worker_signal() {
  trap '' INT TERM HUP
  stop_child
  exit 143
}

run_worker() { # run_worker <part>
  WORKER_PART="$1"
  set +e
  trap worker_exit EXIT
  trap worker_signal INT TERM HUP
  run_part "$1"
}

# ---- every way out ----

leftover_state() { # leftover_state <state dir>: a terraform state that still holds resources
  [ -s "$1/terraform.tfstate" ] && ! grep -Eq '"resources": *\[\]' "$1/terraform.tfstate"
}

# The numbers of the parts with a live marker or a state that holds resources, whatever --instances is.
leftover_parts() {
  local file dir name
  for file in "$OUT_DIR"/spot/part_*.live; do
    [ -e "$file" ] || continue
    name="${file##*/part_}"
    echo "${name%.live}"
  done
  for dir in "$OUT_DIR"/spot/tf/*/; do
    [ -d "$dir" ] || continue
    if leftover_state "${dir%/}"; then basename "$dir"; fi
  done
}

stranded_instance_ids() { cat "$OUT_DIR"/spot/part_*.stranded 2> /dev/null || true; }

stranded_parts() {
  local file name
  for file in "$OUT_DIR"/spot/part_*.stranded; do
    [ -e "$file" ] || continue
    name="${file##*/part_}"
    echo "${name%.stranded}"
  done
}

# Stops the workers: one TERM each (they end their instances themselves), then waits for each tree.
stop_workers() {
  local pid waited=0 tree
  for pid in "${WORKER_PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    kill -TERM "$pid" 2> /dev/null || true
  done
  for pid in "${WORKER_PIDS[@]:-}"; do
    [ -n "$pid" ] || continue
    tree="$pid $(descendants "$pid" | paste -sd' ')"
    # shellcheck disable=SC2086  # a list of pids
    while any_running $tree && [ "$waited" -lt "$((WORKER_STOP_SECONDS * 2))" ]; do
      sleep 1
      waited=$((waited + 1))
    done
    # shellcheck disable=SC2086
    kill -KILL $tree 2> /dev/null || true
  done
}

# A part whose worker is gone still has its host in host_file: fetch what is finished, then end it.
retire_leftover() { # retire_leftover <part>
  local part="$1"
  if [ -s "$(host_file "$part")" ]; then sync_frames "$(cat "$(host_file "$part")")" > /dev/null 2>&1 || true; fi
  : > "$(live_marker "$part")"
  spot_terminate "$part"
}

# On the way out for any reason: stop the workers, terminate every instance that may exist, look
# AWS-side for what is left. Never ends early (no errexit), never writes where it cannot (see
# emit), not interruptible: or the instances would run on.
cleanup() {
  local status=$? part
  set +e
  trap '' INT TERM HUP
  trap - EXIT
  if [ "${CLEANING:-false}" = true ]; then exit "$status"; fi
  CLEANING=true
  if [ -n "${WORKER_PIDS[*]:-}" ]; then
    warn "stopping: the workers end their instances (do not interrupt)"
    stop_workers
  fi
  for part in $(leftover_parts | sort -un); do
    [ ! -e "$(stranded_marker "$part")" ] || continue
    retire_leftover "$part" &
  done
  wait
  [ ! -e "$OUT_DIR/spot/terminate_failed" ] || status=1
  if [ -n "$(stranded_parts)" ]; then status=1; fi
  local backstop=0
  aws_backstop || { backstop=$?; status=1; }
  settle_ami_copy "$backstop" || status=1
  exit "$status"
}

# The leftovers of earlier runs of this --out, all part numbers: terminated before anything is launched.
scan_leftovers() {
  local part stranded
  stranded="$(stranded_parts | paste -sd' ')"
  [ -z "$stranded" ] || fail "parts $stranded of an earlier run have frames stranded on a live instance (see $OUT_DIR/spot/part_*.log); fetch them, then: $SCRIPT_FILE --reap --discard-stranded --out $OUT_DIR"
  for part in $(leftover_parts | sort -un); do
    emit "terminating the instance of part $part, left by an earlier run"
    retire_leftover "$part" || fail "could not terminate the instance of part $part (see $OUT_DIR/spot/part_$part.terminate.log); not starting"
  done
  aws_backstop || emit "(the leftovers named above were cancelled or terminated)"
  return 0
}

take_lock() {
  mkdir -p "$OUT_DIR/spot"
  exec 9> "$OUT_DIR/spot/lock"
  flock -n 9 || fail "another run uses $OUT_DIR (pid $(cat "$OUT_DIR/spot/run.pid" 2> /dev/null || echo unknown)); if it was killed, its workers stop by themselves when they next look (a launch in progress can take up to --launch-timeout)"
  echo "$$" > "$OUT_DIR/spot/run.pid"
}

# The region, zones, profile, instance type and price cap of the first run: a rerun with others
# would put new instances next to a state whose instance is somewhere else.
stamp_target() {
  local stamp="$OUT_DIR/spot/target"
  # a stamp from before the type and the cap were options: every such run used the defaults
  if [ -f "$stamp" ] && ! grep -q '^instance_type=' "$stamp"; then
    printf 'instance_type=%s\nmax_price=%s\n' "$DEFAULT_INSTANCE_TYPE" "$(price_text "$DEFAULT_MAX_PRICE")" >> "$stamp"
  fi
  check_run_params "$stamp" "$OUT_DIR/spot" "region=$REGION" "zones=$ZONES" "profile=$AWS_PROFILE_NAME" \
    "instance_type=$INSTANCE_TYPE" "max_price=$(price_text "$MAX_PRICE")"
}

price_text() { awk -v price="$1" 'BEGIN { printf "%g", price }'; }   # 0.50 and 0.5 are one price

new_run_id() {
  RUN_ID="$(date +%Y%m%d-%H%M%S)-$$"
  echo "$RUN_ID" >> "$OUT_DIR/spot/run-ids"
}

load_target() { # load_target: region, zones and profile of the first run, for --reap
  local stamp="$OUT_DIR/spot/target"
  [ -f "$stamp" ] || return 0
  REGION="$(grep -m1 '^region=' "$stamp" | cut -d= -f2-)"
  ZONES="$(grep -m1 '^zones=' "$stamp" | cut -d= -f2-)"
  AWS_PROFILE_NAME="$(grep -m1 '^profile=' "$stamp" | cut -d= -f2-)"
  [ -z "$AWS_PROFILE_NAME" ] || export AWS_PROFILE="$AWS_PROFILE_NAME"
  set_zones
}

reap() {
  local part failed=0
  [ -d "$OUT_DIR/spot" ] || fail "$OUT_DIR/spot does not exist: nothing to reap"
  take_lock
  load_target
  INSTANCES=1
  if [ -n "$(stranded_parts)" ] && ! $DISCARD_STRANDED; then
    fail "parts $(stranded_parts | paste -sd' ') have frames stranded on a live instance; fetch them first, or give --discard-stranded"
  fi
  for part in $(leftover_parts | sort -un); do
    emit "terminating the instance of part $part"
    retire_leftover "$part" || failed=1
    rm -f "$(stranded_marker "$part")"
  done
  local backstop=0
  aws_backstop || backstop=$?   # leftovers found and ended (1) are what --reap is for
  [ "$backstop" -ne 2 ] || failed=1
  if [ "$failed" -eq 0 ] && [ "$backstop" -eq 0 ]; then
    if [ -n "$(copy_field schedules)" ] && [ -n "$(copy_field delete_after)" ] && [ "$KEEP_AMI_COPY_DAYS" -gt 0 ]; then
      emit "The AMI copy $(copy_field ami) is left to its schedule: EventBridge Scheduler deletes it on $(utc_text "$(copy_field delete_after)" +%Y-%m-%d). To delete it now: $SCRIPT_FILE --reap --keep-ami-copy-days 0 --out $OUT_DIR"
    else
      [ -z "$(copy_field ami)" ] || [ "$KEEP_AMI_COPY_DAYS" -le 0 ] || emit "The AMI copy $(copy_field ami) has no verified deletion schedule: deleting it now"
      delete_ami_copy || failed=1
    fi
  elif [ -s "$(ami_copy_file)" ]; then
    warn "The AMI copy $(copy_field ami) is kept: the instances are not verified gone (see above). Run --reap again, then it is deleted."
    failed=1
  fi
  exit "$failed"
}

# ---- before the run ----

# ---- the AMI: the registry's in its own region, in another a temporary copy ----

ami_copy_file() { echo "$OUT_DIR/spot/ami-copy"; }

# copy_field <name>: a value of spot/ami-copy (ami, region, snapshots (comma separated), source_ami,
# source_region, run_id, created (epoch seconds), seen (true once AWS showed the copy))
copy_field() { grep -m1 "^$1=" "$(ami_copy_file)" 2> /dev/null | cut -d= -f2- || true; }

set_copy_field() { # set_copy_field <name> <value>
  local file tmp
  file="$(ami_copy_file)"; tmp="$file.tmp"
  { grep -v "^$1=" "$file" 2> /dev/null || true; printf '%s=%s\n' "$1" "$2"; } > "$tmp" && mv "$tmp" "$file"
}

# COPY_AMI, COPY_REGION, COPY_RUN and the array COPY_SNAPSHOTS: what spot/ami-copy records
load_copy_record() {
  COPY_REFUSED=false; GUARD_LOOKUP_FAILED=false
  COPY_AMI="$(copy_field ami)"; COPY_REGION="$(copy_field region)"; COPY_RUN="$(copy_field run_id)"
  COPY_SNAPSHOTS=()
  IFS=, read -r -a COPY_SNAPSHOTS <<< "$(copy_field snapshots)" || true
}

copy_age_seconds() { echo $(($(date +%s) - $(copy_field created | grep . || echo 0))); }

# usd <expression> <decimals>: an amount for the "about" of the cost notes
usd() { awk -v decimals="$2" "BEGIN { printf \"%.\" decimals \"f\", $1 }"; }
AMI_KEEP_USD_PER_MONTH="$(usd "$AMI_SNAPSHOT_GB * $AMI_STORAGE_USD_PER_GB_MONTH" 2)"
AMI_KEEP_USD_PER_DAY="$(usd "$AMI_SNAPSHOT_GB * $AMI_STORAGE_USD_PER_GB_MONTH / $DAYS_PER_MONTH" 3)"
AMI_COPY_ONCE_USD="$(usd "$AMI_SNAPSHOT_GB * $AMI_TRANSFER_USD_PER_GB" 2)"

# aws_ami <aws arguments...>: the answer on stdout. stderr is kept apart (a warning next to a good
# answer is not part of it) in spot/ami-aws.err, and appended to spot/ami-aws.log.
aws_ami() {
  local status=0 error_file="$OUT_DIR/spot/ami-aws.err"
  "$AWS_CLI" "$@" 2> "$error_file" < /dev/null || status=$?
  if [ -s "$error_file" ]; then { echo "\$ aws $*"; cat "$error_file"; } >> "$OUT_DIR/spot/ami-aws.log" 2> /dev/null || true; fi
  return "$status"
}
ami_error() { cat "$OUT_DIR/spot/ami-aws.err" 2> /dev/null || true; }   # stderr of the last aws_ami
not_found_error() { [[ "$(ami_error)" == *NotFound* ]]; }

registry_ami_for_region() { awk -F'\t' -v region="$1" '/^#/ { next } $1 == region { id = $2 } END { print id }' "$AMI_REGISTRY" 2> /dev/null || true; }
registry_newest() { awk -F'\t' '/^#/ || NF < 2 { next } { region = $1; id = $2 } END { if (id != "") print region "\t" id }' "$AMI_REGISTRY" 2> /dev/null || true; }

# Sets AMI_COPY_NEEDED, REGISTRY_AMI (the region's own) or AMI_SOURCE_REGION and AMI_SOURCE_ID (what is copied).
resolve_ami() {
  REGISTRY_AMI="$(registry_ami_for_region "$REGION")"
  AMI_COPY_NEEDED=false
  [ -n "$REGISTRY_AMI" ] && return 0
  IFS=$'\t' read -r AMI_SOURCE_REGION AMI_SOURCE_ID <<< "$(registry_newest)" || true
  [ -n "${AMI_SOURCE_ID:-}" ] || fail "$AMI_REGISTRY has no AMI for $REGION and none to copy there (scripts/build-ami.sh builds one)"
  AMI_COPY_NEEDED=true
}

# image_state <region> <ami>: available, pending, failed..., gone, or "error: <message>"
image_state() {
  local out
  out="$(aws_ami ec2 describe-images --region "$1" --image-ids "$2" --query 'Images[0].State' --output text)" \
    || { if not_found_error; then echo gone; else echo "error: $(ami_error)"; fi; return 0; }
  case "$out" in None | "") echo gone ;; *) echo "$out" ;; esac
}

# image_snapshots <region> <ami>: its snapshot ids, one per line (none for an image that is not
# there); 1 if AWS could not be asked.
image_snapshots() {
  local out
  out="$(aws_ami ec2 describe-images --region "$1" --image-ids "$2" \
    --query 'Images[0].BlockDeviceMappings[].Ebs.SnapshotId' --output text)" || { not_found_error; return "$?"; }   # not a bare return: in a trap handler (cleanup) that gives the status from before the trap
  tr '\t' '\n' <<< "$out" | grep '^snap-' || true
}

# image_ownership <region> <ami>: "name<TAB>temporary-copy tag<TAB>MengerRun tag" of the image
image_ownership() {
  aws_ami ec2 describe-images --region "$1" --image-ids "$2" --output text --query \
    "Images[0].[Name,Tags[?Key==\`$TEMPORARY_COPY_TAG\`].Value|[0],Tags[?Key==\`MengerRun\`].Value|[0]]"
}

snapshot_gone() { # snapshot_gone <region> <snapshot>
  local out
  out="$(aws_ami ec2 describe-snapshots --region "$1" --snapshot-ids "$2" --query 'Snapshots[0].SnapshotId' --output text)" \
    || { not_found_error; return "$?"; }   # not a bare return: in a trap handler (cleanup) that gives the status from before the trap
  [ "$out" = None ] || [ -z "$out" ]
}

# The ids the AMI copy must never delete: the registry's AMIs and their snapshots, and the project's
# own AMI and snapshot by name. The registry is the script's own file (an AMI_REGISTRY override can
# add protection, never remove it). Fails (1) if the snapshots of a registry AMI cannot be looked up:
# the guard does not guess.
protected_ids() {
  local registry region ami
  echo "$PROTECTED_AMI"; echo "$PROTECTED_SNAPSHOT"
  for registry in "$GUARD_REGISTRY" "$AMI_REGISTRY"; do
    [ -r "$registry" ] || continue
    while IFS=$'\t' read -r region ami _; do
      [ -n "$ami" ] || continue
      echo "$ami"
      image_snapshots "$region" "$ami" || return 1
    done < <(grep -v '^#' "$registry" | grep . || true)
  done
}

COPY_REFUSED=false   # the record named ids that are not a copy of this script: no delete commands are printed for it
GUARD_LOOKUP_FAILED=false   # the checks could not ask AWS (expired token, a missing permission): not a verdict about the record
refuse_copy() { # refuse_copy <reason> [lookup]: with "lookup" the reason is that AWS could not be asked
  if [ "${2:-}" = lookup ]; then GUARD_LOOKUP_FAILED=true; else COPY_REFUSED=true; fi
  warn "REFUSED: $1; nothing is deleted and the copy is not used. $(ami_copy_file) (if there is one) is kept: fix it or remove it by hand."
  return 1
}

# 1, with a message, if the record names an id of the registry or the project's AMI or snapshot.
refuse_protected_copy() {
  local id protected
  protected="$(protected_ids)" || { refuse_copy "the snapshots of the registry's AMIs could not be looked up, so what is protected is not known" lookup; return 1; }
  for id in "$COPY_AMI" "${COPY_SNAPSHOTS[@]}"; do
    if grep -qxF -- "$id" <<< "$protected"; then refuse_copy "$id belongs to the registry or is the project's AMI"; return 1; fi
  done
}

snapshot_belongs_to_copy() { # snapshot_belongs_to_copy <snapshot>: listed by the copy, or made for it by copy-image
  local listed description
  listed="$(image_snapshots "$COPY_REGION" "$COPY_AMI")" || listed=""
  ! grep -qxF -- "$1" <<< "$listed" || return 0
  description="$(aws_ami ec2 describe-snapshots --region "$COPY_REGION" --snapshot-ids "$1" --query 'Snapshots[0].Description' --output text)" || return 1
  [[ "$description" == *"DestinationAmi $COPY_AMI"* ]]
}

# The allow-list: the record names an AMI that this script copied (its name, its temporary-copy tag
# and the MengerRun of the record) and snapshots that belong to it. A snapshot that is already gone
# is nothing to delete. 1, with a message, otherwise.
refuse_foreign_copy() {
  local snapshot name tag run
  [[ "$COPY_AMI" =~ ^ami-[0-9a-f]+$ ]] && [ -n "$COPY_REGION" ] && [ -n "$COPY_RUN" ] \
    || { refuse_copy "$(ami_copy_file) holds no usable AMI id, region and run id"; return 1; }
  for snapshot in "${COPY_SNAPSHOTS[@]}"; do
    [[ "$snapshot" =~ ^snap-[0-9a-f]+$ ]] || { refuse_copy "'$snapshot' is not a snapshot id"; return 1; }
  done
  if [ "$(image_state "$COPY_REGION" "$COPY_AMI")" != gone ]; then
    IFS=$'\t' read -r name tag run <<< "$(image_ownership "$COPY_REGION" "$COPY_AMI")" \
      || { refuse_copy "the name and tags of $COPY_AMI could not be read" lookup; return 1; }
    [[ "$name" == "$AMI_COPY_NAME_PREFIX"* ]] && [ "$tag" = true ] && [ "$run" = "$COPY_RUN" ] \
      || { refuse_copy "$COPY_AMI is not a copy made by this script (name '$name', $TEMPORARY_COPY_TAG '$tag', MengerRun '$run', recorded run '$COPY_RUN')"; return 1; }
  fi
  for snapshot in "${COPY_SNAPSHOTS[@]}"; do
    snapshot_gone "$COPY_REGION" "$snapshot" || snapshot_belongs_to_copy "$snapshot" \
      || { refuse_copy "snapshot $snapshot does not belong to $COPY_AMI"; return 1; }
  done
}

# Adds the snapshots the copy has by now (they may show only after a while) to the recorded ones,
# which stay: the checks must see what the record named. 1 if AWS could not be asked.
refresh_copy_snapshots() {
  local found all
  found="$(image_snapshots "$(copy_field region)" "$(copy_field ami)")" || return 1
  all="$({ copy_field snapshots | tr , '\n'; echo "$found"; } | grep . | sort -u | paste -sd, || true)"
  [ -z "$all" ] || [ "$all" = "$(copy_field snapshots)" ] || set_copy_field snapshots "$all"
  return 0
}

copy_delete_commands() { # by hand, with the run's profile
  local snapshot schedule region profile commands
  if $COPY_REFUSED; then echo "(none: $(ami_copy_file) names ids that are not a copy of this script)"; return 0; fi
  region="$(copy_field region)"; profile="${AWS_PROFILE_NAME:+ --profile $AWS_PROFILE_NAME}"
  commands="aws ec2 deregister-image --region $region$profile --image-id $(copy_field ami)"
  while read -r snapshot; do
    [ -z "$snapshot" ] || commands+=" ; aws ec2 delete-snapshot --region $region$profile --snapshot-id $snapshot"
  done < <(copy_field snapshots | tr , '\n')
  while read -r schedule; do
    [ -z "$schedule" ] || commands+=" ; aws scheduler delete-schedule --region $region$profile --name $schedule"
  done < <(copy_field schedules | tr , '\n')
  echo "$commands"
}

# ---- the copy's expiry: EventBridge Scheduler deletes it KEEP_AMI_COPY_DAYS after the last render ----

now_epoch() { if [ -n "${SPOT_NOW_FILE:-}" ]; then cat "$SPOT_NOW_FILE"; else date +%s; fi; }   # the file: the offline test's clock
utc_text() { date -u -d "@$1" "$2"; }   # utc_text <epoch> <+format>

expiry_role_arn() {
  local account
  account="$(aws_ami sts get-caller-identity --query Account --output text)" && [ -n "$account" ] || return 1
  echo "arn:aws:iam::$account:role/$AMI_EXPIRY_ROLE"
}

schedule_name() { echo "$AMI_SCHEDULE_PREFIX$1"; }
schedule_action() { case "$1" in ami-*) echo "deregisterImage ImageId" ;; *) echo "deleteSnapshot SnapshotId" ;; esac; }   # the aws-sdk call and its input key
schedule_arn() { echo "arn:aws:scheduler:::aws-sdk:ec2:$(schedule_action "$1" | cut -d' ' -f1)"; }
schedule_input() { echo "{\"$(schedule_action "$1" | cut -d' ' -f2)\":\"$1\"}"; }
schedule_time() { # schedule_time <id> <expiry epoch>: the AMI at the expiry, its snapshots after it
  case "$1" in ami-*) echo "$2" ;; *) echo $(($2 + SNAPSHOT_SCHEDULE_DELAY_SECONDS)) ;; esac
}
schedule_expression() { echo "at($(utc_text "$(schedule_time "$1" "$2")" +%Y-%m-%dT%H:%M:%S))"; }   # <id> <expiry epoch>

# schedule_target <id> <role arn>: the Target of the schedule, as JSON
schedule_target() {
  printf '{"Arn":"%s","RoleArn":"%s","Input":"%s"}' "$(schedule_arn "$1")" "$2" "$(schedule_input "$1" | sed 's/"/\\"/g')"
}

put_schedule() { # put_schedule <create|update> <id> <expiry epoch> <role arn>: update needs the whole definition
  aws_ami scheduler "$1-schedule" --region "$COPY_REGION" --name "$(schedule_name "$2")" \
    --schedule-expression "$(schedule_expression "$2" "$3")" --schedule-expression-timezone UTC \
    --flexible-time-window Mode=OFF --action-after-completion DELETE --target "$(schedule_target "$2" "$4")" > /dev/null
}

verify_schedule() { # verify_schedule <id> <expiry epoch> <role arn>: AWS has it with this time and this call
  local got want
  got="$(aws_ami scheduler get-schedule --region "$COPY_REGION" --name "$(schedule_name "$1")" \
    --query '[ScheduleExpression,Target.Arn,Target.RoleArn,Target.Input]' --output text)" || return 1
  want="$(printf '%s\t%s\t%s\t%s' "$(schedule_expression "$1" "$2")" "$(schedule_arn "$1")" "$3" "$(schedule_input "$1")")"
  [ "$got" != "$want" ] || return 0
  printf 'AWS shows the schedule as "%s" where "%s" was set\n' "${got//$'\t'/ | }" "${want//$'\t'/ | }" > "$OUT_DIR/spot/ami-aws.err"
  return 1
}

ensure_schedule() { # ensure_schedule <id> <expiry epoch> <role arn>: made or moved, and checked
  local verb=create
  if aws_ami scheduler get-schedule --region "$COPY_REGION" --name "$(schedule_name "$1")" --query Name --output text > /dev/null; then
    verb=update
  elif ! not_found_error; then
    return 1
  fi
  put_schedule "$verb" "$1" "$2" "$3" && verify_schedule "$1" "$2" "$3"
}

tag_delete_after() { # tag_delete_after <expiry epoch>: for whoever looks in the console
  local resources=("$COPY_AMI" "${COPY_SNAPSHOTS[@]}")
  aws_ami ec2 create-tags --region "$COPY_REGION" --resources "${resources[@]}" \
    --tags "Key=DeleteAfter,Value=$(utc_text "$1" +%Y-%m-%d)" > /dev/null \
    || warn "WARNING: could not set the DeleteAfter tag on the AMI copy ($(ami_error))"
}

# The schedule names the record holds, comma separated, and whether it holds one for an id.
has_schedule() { [[ ",$(copy_field schedules)," == *",$(schedule_name "$1"),"* ]]; }

schedules_cover_copy() { # every id of the recorded copy has its schedule (trivially so when nothing is to be scheduled)
  local id
  [ "$KEEP_AMI_COPY_DAYS" -gt 0 ] || return 0
  load_copy_record
  for id in "$COPY_AMI" "${COPY_SNAPSHOTS[@]}"; do has_schedule "$id" || return 1; done
}

# Makes or moves the schedules of the recorded copy to now + KEEP_AMI_COPY_DAYS and records them. Run at
# the copy's start, whenever snapshots show up, when a run starts and when it ends: the clock starts at
# the last render's end. 1 if one could not be made or checked; if the AMI has no schedule then,
# AMI_SCHEDULE_FAILED says the copy must go right after the render: it is never kept with a missing one.
push_schedules() {
  local expiry role id
  [ "$KEEP_AMI_COPY_DAYS" -gt 0 ] || return 0
  load_copy_record
  if ! { refuse_protected_copy && refuse_foreign_copy; }; then   # only a copy of this script gets schedules; a refused record is kept as it is
    # but a lookup that failed says nothing about the record: this run's copy has no schedule then
    ! $GUARD_LOOKUP_FAILED || schedule_failed "the checks before scheduling could not ask AWS, so $COPY_AMI got no schedule"
    return 1
  fi
  expiry=$(($(now_epoch) + KEEP_AMI_COPY_DAYS * SECONDS_PER_DAY))
  role="$(expiry_role_arn)" || { schedule_failed "the account id for the role $AMI_EXPIRY_ROLE could not be read: $(ami_error)"; return 1; }
  for id in "${COPY_SNAPSHOTS[@]}" "$COPY_AMI"; do   # the snapshots first: the AMI is never scheduled later than one of them
    ensure_schedule "$id" "$expiry" "$role" || { schedule_failed "the schedule $(schedule_name "$id") could not be made or checked: $(ami_error)"; return 1; }
    add_schedule_name "$id"
  done
  set_copy_field delete_after "$expiry"   # only from verified schedules
  tag_delete_after "$expiry"
}

add_schedule_name() { # the id's schedule is verified: recorded
  set_copy_field schedules "$({ copy_field schedules | tr , '\n'; schedule_name "$1"; } | grep . | sort -u | paste -sd, || true)"
}

# An id of the copy has no verified schedule: the copy is not kept for its schedules. It is deleted
# when the run ends and every instance is verified gone (else it is kept and the output says so).
schedule_failed() {
  AMI_SCHEDULE_FAILED=true
  warn "ERROR: $1"
  warn "ERROR: the AMI copy $COPY_AMI and its snapshots do not all have a verified deletion schedule (role $AMI_EXPIRY_ROLE missing, or EventBridge Scheduler refused); the copy is deleted right after the render"
}

# The schedules of a copy that is deleted by the script: gone with it (not found is fine).
delete_copy_schedules() {
  local id
  for id in "$COPY_AMI" "${COPY_SNAPSHOTS[@]}"; do
    aws_ami scheduler delete-schedule --region "$COPY_REGION" --name "$(schedule_name "$id")" > /dev/null \
      || not_found_error || warn "WARNING: could not delete the schedule $(schedule_name "$id") ($(ami_error))"
  done
}

deregister_copy() {
  [ "$(image_state "$COPY_REGION" "$COPY_AMI")" != gone ] || return 0
  aws_ami ec2 deregister-image --region "$COPY_REGION" --image-id "$COPY_AMI" > /dev/null \
    || { warn "ERROR: deregistering $COPY_AMI failed ($(ami_error)); do it by hand: $(copy_delete_commands)"; return 1; }
}

# delete-snapshot answers InvalidSnapshot.InUse for a moment after the deregistration: tries a few times.
delete_copy_snapshots() {
  local snapshot try
  for snapshot in "${COPY_SNAPSHOTS[@]}"; do
    for ((try = 1; try <= AMI_DELETE_TRIES; try++)); do
      snapshot_gone "$COPY_REGION" "$snapshot" && break
      aws_ami ec2 delete-snapshot --region "$COPY_REGION" --snapshot-id "$snapshot" > /dev/null && break
      warn "WARNING: deleting $snapshot failed ($(ami_error)); try $try of $AMI_DELETE_TRIES"
      [ "$try" -eq "$AMI_DELETE_TRIES" ] || nap "$AMI_RETRY_SECONDS"
    done
  done
}

copy_gone_in_aws() { # 0 if the AMI and every snapshot of the record are gone
  local snapshot
  [ "$(image_state "$COPY_REGION" "$COPY_AMI")" = gone ] || return 1
  for snapshot in "${COPY_SNAPSHOTS[@]}"; do snapshot_gone "$COPY_REGION" "$snapshot" || return 1; done
}

# Describe calls after a deletion can still show the object for a moment: asks again a few times.
verify_copy_gone() {
  local try
  for ((try = 1; try <= AMI_DELETE_TRIES; try++)); do
    copy_gone_in_aws && return 0
    [ "$try" -eq "$AMI_DELETE_TRIES" ] || nap "$AMI_RETRY_SECONDS"
  done
  warn "ERROR: the AMI copy $COPY_AMI or its snapshots still exist in $COPY_REGION; do it by hand: $(copy_delete_commands)"
  return 1
}

# Deregisters the recorded AMI copy, deletes its snapshots, checks that both are gone and removes the
# record. 1 if the guard or the allow-list refused or any step failed; the record stays then.
delete_ami_copy() {
  [ -s "$(ami_copy_file)" ] || return 0
  load_copy_record
  refuse_protected_copy && refuse_foreign_copy || return 1   # before the refresh writes anything into the record
  if [ "$(image_state "$COPY_REGION" "$COPY_AMI")" != gone ]; then
    refresh_copy_snapshots || { warn "ERROR: could not read the snapshots of $COPY_AMI ($(ami_error)); the copy is kept"; return 1; }
    load_copy_record
    refuse_protected_copy && refuse_foreign_copy || return 1   # and for the snapshots it added
  fi
  deregister_copy && delete_copy_snapshots && verify_copy_gone || return 1
  delete_copy_schedules
  emit "AMI copy $COPY_AMI and its snapshot(s) ${COPY_SNAPSHOTS[*]:-(none recorded)} deleted in $COPY_REGION, and verified gone"
  rm -f "$(ami_copy_file)"
}

report_kept_copy() {
  local ami region
  ami="$(copy_field ami)"; region="$(copy_field region)"
  if $AMI_SCHEDULE_FAILED; then
    warn "ERROR: the AMI copy $ami in $region is kept but has NO deletion schedule: delete it by hand (about \$$AMI_KEEP_USD_PER_DAY a day): $(copy_delete_commands)"
  elif [ "$KEEP_AMI_COPY_DAYS" -gt 0 ] && [ -n "$(copy_field delete_after)" ]; then
    warn "The temporary AMI copy $ami in $region is kept until $(utc_text "$(copy_field delete_after)" +%Y-%m-%d) (snapshots: $(copy_field snapshots)); EventBridge Scheduler deletes it then, under the role $AMI_EXPIRY_ROLE. A run in $region reuses it, from any --out."
    warn "  keeping it costs about \$$AMI_KEEP_USD_PER_DAY a day (about \$$AMI_KEEP_USD_PER_MONTH a month: $AMI_SNAPSHOT_GB GB at \$$AMI_STORAGE_USD_PER_GB_MONTH per GB-month)."
    warn "  delete it earlier: $SCRIPT_FILE --reap --keep-ami-copy-days 0 --out $OUT_DIR   (or by hand: $(copy_delete_commands))"
  else
    warn "The temporary AMI copy $ami in $region is kept (snapshots: $(copy_field snapshots)); a rerun of the same command reuses it."
    warn "  keeping it costs about \$$AMI_KEEP_USD_PER_MONTH a month ($AMI_SNAPSHOT_GB GB of snapshot at \$$AMI_STORAGE_USD_PER_GB_MONTH per GB-month)."
    warn "  delete it: $SCRIPT_FILE --reap --out $OUT_DIR   (or by hand: $(copy_delete_commands))"
  fi
}

# At the very end of a run the copy's schedules move to now + KEEP_AMI_COPY_DAYS (the clock starts at the
# last render's end). The script deletes the copy itself only if every instance is verified gone (the
# AWS-side check found nothing, no termination failed, nothing stranded) and either every frame is home
# and --keep-ami-copy-days is 0, or an id of the copy has no verified deletion schedule (it is never kept with one missing).
# Only a run that has frames to wait for settles (not --deadman-test).
settle_ami_copy() { # settle_ami_copy <the AWS-side check's status>
  local clean=false complete=false
  [ -s "$(ami_copy_file)" ] && [ -n "${TOTAL_FRAMES:-}" ] || return 0
  [ "$KEEP_AMI_COPY_DAYS" -le 0 ] || $AMI_SCHEDULE_FAILED || push_schedules || true
  if [ "$1" -eq 0 ] && [ ! -e "$OUT_DIR/spot/terminate_failed" ] && [ -z "$(stranded_parts)" ]; then clean=true; fi
  if [ -z "$(missing_frame_ranges "$(frames_dir)" 0 "$TOTAL_FRAMES")" ]; then complete=true; fi
  if $clean && { $AMI_SCHEDULE_FAILED || { $complete && [ "$KEEP_AMI_COPY_DAYS" -eq 0 ]; }; }; then
    delete_ami_copy || { report_kept_copy; return 1; }
  else
    report_kept_copy
  fi
}

# How to look for a copy this run may have made (tagged at creation with this run's id), and delete it.
copy_lookup_hint() {
  echo "aws ec2 describe-images --owners self --region $REGION${AWS_PROFILE_NAME:+ --profile $AWS_PROFILE_NAME} --filters Name=tag:MengerRun,Values=$RUN_ID --query 'Images[].[ImageId,Name,State]' (name $AMI_COPY_NAME_PREFIX$RUN_ID); delete what it shows with deregister-image and delete-snapshot"
}

start_ami_copy() {
  local image tags
  emit "copying AMI $AMI_SOURCE_ID from $AMI_SOURCE_REGION to $REGION (10 to 30 minutes; $(copy_lifetime_text))"
  # tagged at creation, the AMI and its snapshots alike: no second call that can fail or not happen
  tags="Tags=[{Key=Project,Value=$PROJECT_TAG},{Key=MengerRun,Value=$RUN_ID},{Key=$TEMPORARY_COPY_TAG,Value=true},{Key=SourceAmi,Value=$AMI_SOURCE_ID}"
  [ "$KEEP_AMI_COPY_DAYS" -le 0 ] \
    || tags+=",{Key=DeleteAfter,Value=$(utc_text $(($(now_epoch) + KEEP_AMI_COPY_DAYS * SECONDS_PER_DAY)) +%Y-%m-%d)}"
  tags+="]"
  image="$(aws_ami ec2 copy-image --source-region "$AMI_SOURCE_REGION" --source-image-id "$AMI_SOURCE_ID" --region "$REGION" \
    --name "$AMI_COPY_NAME_PREFIX$RUN_ID" --description "temporary copy of $AMI_SOURCE_ID for the render run $RUN_ID" \
    --tag-specifications "ResourceType=image,$tags" "ResourceType=snapshot,$tags" --query ImageId --output text)" \
    || fail "copying the AMI failed: $(ami_error). A copy may still exist (the call can fail after AWS accepted it): $(copy_lookup_hint)"
  image="$(grep -o 'ami-[0-9a-f]\+' <<< "$image" | head -n 1)" || true
  [ -n "$image" ] || fail "copy-image answered without an AMI id; it may have made a copy: $(copy_lookup_hint)"
  printf 'ami=%s\nregion=%s\nsnapshots=\nsource_ami=%s\nsource_region=%s\nrun_id=%s\ncreated=%s\n' \
    "$image" "$REGION" "$AMI_SOURCE_ID" "$AMI_SOURCE_REGION" "$RUN_ID" "$(date +%s)" > "$(ami_copy_file)"
  AMI_COPY_ID="$image"
  push_schedules || true   # at once, so that not even an abandoned run can leave an orphan
}

copy_lifetime_text() {
  if [ "$KEEP_AMI_COPY_DAYS" -gt 0 ]; then
    echo "kept $KEEP_AMI_COPY_DAYS days after the last render, deleted by EventBridge Scheduler (role $AMI_EXPIRY_ROLE)"
  else
    echo "deleted after the render"
  fi
}

# An available copy of the newest registry AMI in this region, made by an earlier run (any --out), found
# by its tags: recorded for this run. 1 if there is none.
find_existing_copy() {
  local found ami name tag run snapshots
  found="$(aws_ami ec2 describe-images --owners self --region "$REGION" --filters "Name=tag:$TEMPORARY_COPY_TAG,Values=true" \
    "Name=tag:SourceAmi,Values=$AMI_SOURCE_ID" Name=state,Values=available --query 'Images[].ImageId' --output text)" || return 1
  ami="$(grep -o 'ami-[0-9a-f]\+' <<< "$found" | head -n 1)" || true
  [ -n "$ami" ] || return 1
  IFS=$'\t' read -r name tag run <<< "$(image_ownership "$REGION" "$ami")" || return 1
  [[ "$name" == "$AMI_COPY_NAME_PREFIX"* ]] && [ "$tag" = true ] && [ -n "$run" ] && [ "$run" != None ] || return 1
  snapshots="$(image_snapshots "$REGION" "$ami" | paste -sd,)" || return 1
  COPY_AMI="$ami"; COPY_REGION="$REGION"; COPY_RUN="$run"; IFS=, read -r -a COPY_SNAPSHOTS <<< "$snapshots" || true
  refuse_protected_copy && refuse_foreign_copy || { COPY_REFUSED=false; return 1; }   # as for a recorded copy, before it is used; the candidate is not this run's
  printf 'ami=%s\nregion=%s\nsnapshots=%s\nsource_ami=%s\nsource_region=%s\nrun_id=%s\ncreated=%s\nseen=true\n' \
    "$ami" "$REGION" "$snapshots" "$AMI_SOURCE_ID" "$AMI_SOURCE_REGION" "$run" "$(date +%s)" > "$(ami_copy_file)"
  AMI_COPY_ID="$ami"
  emit "reusing the AMI copy $ami of an earlier run in $REGION (found by its tags)"
}

# The copy is not known to AWS yet (not seen, and younger than the grace): the describe calls
# right after copy-image can answer NotFound for a while.
copy_not_visible_yet() {
  [ "$(copy_field seen)" != true ] && [ "$(copy_age_seconds)" -lt "$AMI_VISIBLE_GRACE_SECONDS" ]
}

# Waits until the copy is available; fails on a failed copy, a copy that is gone after it was seen
# or does not show within the grace, and after AMI_COPY_TIMEOUT_SECONDS.
wait_for_ami_copy() {
  local waited=0 state
  while true; do
    state="$(image_state "$REGION" "$AMI_COPY_ID")"
    case "$state" in
      available | pending)
        [ "$(copy_field seen)" = true ] || set_copy_field seen true
        refresh_copy_snapshots || true
        $AMI_SCHEDULE_FAILED || schedules_cover_copy || push_schedules || true   # the snapshots are known now
        [ "$state" != available ] || { emit "AMI copy $AMI_COPY_ID is available"; return 0; } ;;
      gone) copy_not_visible_yet || fail "the AMI copy $AMI_COPY_ID is gone (or never showed); see $(ami_copy_file) and look for the name $AMI_COPY_NAME_PREFIX$(copy_field run_id) in $REGION" ;;
      error*) ;;
      *) fail "the AMI copy $AMI_COPY_ID is '$state'; it is recorded in $(ami_copy_file); delete it with: $SCRIPT_FILE --reap --out $OUT_DIR" ;;
    esac
    [ "$waited" -lt "$AMI_COPY_TIMEOUT_SECONDS" ] \
      || fail "the AMI copy $AMI_COPY_ID is still '$state' after $((waited / 60)) minutes; it is kept: rerun the same command to wait again, or $SCRIPT_FILE --reap --out $OUT_DIR to delete it"
    nap "$AMI_COPY_POLL_SECONDS"
    waited=$((waited + AMI_COPY_POLL_SECONDS))
  done
}

# The recorded copy of an earlier run: used if AWS has it, cleared (with any snapshots it left) if it
# failed or is gone for sure, kept untouched if it may only not be visible yet.
reuse_recorded_copy() {
  load_copy_record
  [ "$COPY_REGION" = "$REGION" ] || fail "$(ami_copy_file) is a copy in $COPY_REGION, this run is in $REGION"
  refuse_protected_copy && refuse_foreign_copy || fail "not using the copy recorded in $(ami_copy_file)"
  case "$(image_state "$REGION" "$COPY_AMI")" in
    available | pending)
      [ "$(copy_field source_ami)" = "$AMI_SOURCE_ID" ] \
        || fail "the copy recorded in $(ami_copy_file) is of $(copy_field source_ami), the registry's newest AMI is $AMI_SOURCE_ID: not using it. Delete it ($SCRIPT_FILE --reap --keep-ami-copy-days 0 --out $OUT_DIR), then run again"
      AMI_COPY_ID="$COPY_AMI"
      emit "reusing the AMI copy $AMI_COPY_ID recorded in $(ami_copy_file)"
      wait_for_ami_copy
      return 0 ;;
    gone)
      ! copy_not_visible_yet || fail "the recorded AMI copy $COPY_AMI was made $(copy_age_seconds) s ago and AWS does not show it yet; it is kept: rerun the same command in a few minutes"
      emit "the recorded AMI copy $COPY_AMI no longer exists; clearing its record (and any snapshots it left)" ;;
    failed | invalid)
      emit "the recorded AMI copy $COPY_AMI failed; deleting it and copying again" ;;
    *) fail "could not read the state of the recorded AMI copy $COPY_AMI; look at $(ami_copy_file)" ;;
  esac
  delete_ami_copy || fail "could not clear $(ami_copy_file)"
  return 1
}

# Sets AMI_COPY_ID (empty when the registry has the region's AMI): reuses the recorded copy if it
# still exists, else a copy of an earlier run found by its tags, else makes one.
prepare_ami() {
  AMI_COPY_ID=""; AMI_SCHEDULE_FAILED=false
  $AMI_COPY_NEEDED || return 0
  if [ -s "$(ami_copy_file)" ] && reuse_recorded_copy; then :
  elif find_existing_copy; then :
  else
    start_ami_copy
    wait_for_ami_copy
  fi
  push_schedules || true   # a run that uses the copy starts: its clock moves to now
}

# ---- checks before the run ----

# Refuses to launch with credentials that do not work (an expired SSO session would otherwise show
# only at the end, when every termination fails). Needs the aws CLI.
check_credentials() {
  local identity
  command -v "$AWS_CLI" > /dev/null 2>&1 || fail "the aws CLI ($AWS_CLI) was not found: instances could not be checked or ended by id"
  identity="$("$AWS_CLI" sts get-caller-identity --region "$REGION" --query Arn --output text 2>&1)" \
    || fail "the AWS credentials do not work (aws sts get-caller-identity${AWS_PROFILE_NAME:+ with profile $AWS_PROFILE_NAME} failed: $identity): log in, then run again; nothing was launched"
  emit "AWS identity: $identity"
}

preflight() {
  local missing_frames need available
  if $CHECK_DISK; then
    missing_frames="$(missing_frame_ranges "$(frames_dir)" 0 "$TOTAL_FRAMES" | count_frames_in_ranges)"
    need="$(awk -v n="$missing_frames" -v w="$WIDTH" -v h="$HEIGHT" -v b="$ESTIMATED_FRAME_BYTES_1080P" -v m="$DISK_MARGIN_PERCENT" \
      'BEGIN { printf "%.0f", n * b * (w * h) / (1920 * 1080) * m / 100 }')"
    available="$(df --output=avail -B1 "$OUT_DIR" | tail -n 1 | tr -d ' ')"
    [ "$available" -ge "$need" ] \
      || fail "$OUT_DIR has $((available / 1048576)) MB free, the $missing_frames frames still to come need about $((need / 1048576)) MB; free space, or --no-disk-check"
  fi
  if [ "$SPOT_TRANSPORT" = ssh ] && command -v "$AWS_CLI" > /dev/null 2>&1; then
    local quota
    quota="$("$AWS_CLI" service-quotas get-service-quota --service-code ec2 --quota-code "$SPOT_QUOTA_CODE" \
      --region "$REGION" --query Quota.Value --output text 2> /dev/null)" || quota=""
    if [ -z "$quota" ]; then
      emit "(the spot vCPU quota could not be read; $INSTANCES instances need $((INSTANCES * SPOT_VCPUS_PER_INSTANCE)) vCPUs)"
    elif awk -v q="$quota" -v need="$((INSTANCES * SPOT_VCPUS_PER_INSTANCE))" 'BEGIN { exit !(q < need) }'; then
      emit "WARNING: the spot quota for G instances in $REGION is $quota vCPUs, $INSTANCES instances need $((INSTANCES * SPOT_VCPUS_PER_INSTANCE))"
    fi
  fi
}

# ---- reports ----

ami_plan_line() {
  local until=""
  if ! $AMI_COPY_NEEDED; then
    echo "AMI: uses $REGISTRY_AMI (scripts/ami-registry.tsv, $REGION); no copy, nothing deleted"
  elif [ -s "$(ami_copy_file)" ]; then
    [ -z "$(copy_field delete_after)" ] || until=" (deleted on $(utc_text "$(copy_field delete_after)" +%Y-%m-%d))"
    echo "AMI: reuses copy $(copy_field ami) in $REGION recorded in $(ami_copy_file)$until"
  else
    echo "AMI: copies AMI $AMI_SOURCE_ID from $AMI_SOURCE_REGION to $REGION, $(copy_lifetime_text); a copy of it that is already there is reused (the copy: about \$$AMI_COPY_ONCE_USD once at \$$AMI_TRANSFER_USD_PER_GB/GB between EU regions; keeping it about \$$AMI_KEEP_USD_PER_DAY a day, \$$AMI_KEEP_USD_PER_MONTH a month)"
  fi
}

print_plan() {
  local part
  echo "Cycle: $TOTAL_FRAMES frames ($SECONDS_TOTAL s at $FPS fps, ${WIDTH}x$HEIGHT), chunks of $CHUNK, $INSTANCES instances in $REGION${ZONES:+ ($ZONES)}"
  echo "Build shipped: $STAGE_DIR; map: $TEXTURE_DIR/$HDRI"
  echo "Instances: $INSTANCE_TYPE in $REGION, spot price cap \$$MAX_PRICE/h"
  ami_plan_line
  for ((part = 0; part < INSTANCES; part++)); do
    awk -v part="$part" -v from="${PART_FROM[$part]}" -v to="${PART_TO[$part]}" -v seconds="${PART_ESTIMATE[$part]}" \
      -v boot="$BOOT_OVERHEAD_HOURS" -v price="$PRICE_PER_HOUR" -v hour="$SECONDS_PER_HOUR" -v max="$(part_max_minutes "$part")" 'BEGIN {
        hours = seconds / hour + boot
        printf "  part %d: frames %d to %d (%d frames), about %.1f h, about $%.2f, dead-man timer %d min\n", part, from, to - 1, to - from, hours, hours * price, max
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
    run_worker "$part" &
    WORKER_PIDS[part]=$!
  done
  for ((part = 0; part < INSTANCES; part++)); do
    wait "${WORKER_PIDS[$part]}" || failed=1
  done
  WORKER_PIDS=()
  return "$failed"
}

install_exit_traps() {
  trap '' PIPE   # a write to a vanished terminal fails (see emit) and does not kill the script
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  trap 'exit 129' HUP
}

begin_run() { # the steps every mode that launches takes before it launches
  make_output_directories
  take_lock
  stamp_target
  scan_leftovers
  new_run_id
  MAIN_PID=$$
  rm -f "$OUT_DIR/spot/terminate_failed"
}

# Verifies that the dead-man timer ends a one-time spot instance (terminated, not stopped): one
# instance, no render, the timer set to the given minutes. The real run's first step.
deadman_test() {
  local state="" waited=0 limit=$((DEADMAN_MINUTES * 60 + 600)) result=1
  INSTANCES=1; ESTIMATE_SECONDS_PER_FRAME=0; PART_ESTIMATE=(0); MAX_MINUTES="$DEADMAN_MINUTES"
  check_credentials
  begin_run
  install_exit_traps
  mkdir -p "$(attempt_dir 0 1)"
  emit "launching one instance with a dead-man timer of $DEADMAN_MINUTES minutes"
  spot_launch 0 "$(attempt_dir 0 1)/launch.log" || fail "the launch failed: $(tail -n 3 "$(attempt_dir 0 1)/launch.log" | paste -sd' ')"
  emit "instance $INSTANCE_ID is up at $HOST; waiting for it to end itself (at most $((limit / 60)) minutes)"
  while [ "$waited" -lt "$limit" ]; do
    state="$("$AWS_CLI" ec2 describe-instances --region "$REGION" --instance-ids "$INSTANCE_ID" \
      --query 'Reservations[0].Instances[0].State.Name' --output text 2> /dev/null)" || state="unknown"
    case "$state" in terminated | stopped | stopping) break ;; esac
    sleep "$DEADMAN_POLL_SECONDS"
    waited=$((waited + DEADMAN_POLL_SECONDS))
  done
  case "$state" in
    terminated) emit "OK: the dead-man timer terminated the instance after about $((waited / 60)) minutes"; result=0 ;;
    stopped | stopping) emit "FAIL: the dead-man timer STOPPED the instance (its volume keeps billing): do not rely on it" ;;
    *) emit "FAIL: after $((waited / 60)) minutes the instance is '$state', not terminated" ;;
  esac
  spot_terminate 0 || true
  return "$result"
}

main() {
  parse_args "$@"
  case "$MODE" in
    reap) reap ;;
    deadman) deadman_test; return ;;
  esac
  check_environment
  compute_parts
  resolve_ami
  export COST_PROFILE_NAME="${COST_PROFILE:+the profile $COST_PROFILE}"
  if $DRY_RUN; then
    print_plan | emit_lines
    emit "Dry run: nothing was launched."
    return 0
  fi
  check_credentials
  begin_run
  check_run_params "$OUT_DIR/run.params" "$OUT_DIR" "scene=$SCENE" "seconds=$SECONDS_TOTAL" \
    "fps=$FPS" "width=$WIDTH" "height=$HEIGHT" "hdri=$HDRI"
  preflight
  install_exit_traps
  print_plan | emit_lines
  if [ -n "$(missing_frame_ranges "$(frames_dir)" 0 "$TOTAL_FRAMES")" ]; then
    prepare_ami
  else
    emit "all $TOTAL_FRAMES frames are home: nothing to launch, no AMI copy needed"
  fi
  local started status=0
  started="$(date +%s)"
  run_workers || status=1
  print_summary "$(($(date +%s) - started))" | emit_lines
  if [ -n "$(stranded_parts)" ]; then
    warn "ERROR: frames are stranded on a live instance (see above); the run is not complete"
    return 1
  fi
  if [ "$status" -ne 0 ]; then
    warn "ERROR: not all frames are home (see the part logs in $OUT_DIR/spot/); rerun the same command to continue"
    return 1
  fi
  assemble
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then main "$@"; fi
