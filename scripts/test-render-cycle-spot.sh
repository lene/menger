#!/usr/bin/env bash
# Tests scripts/render-cycle-spot.sh offline, with no AWS and no GPU: the split of the frames, and
# whole runs against a fake launcher (instances are directories: SPOT_TRANSPORT=local) and a fake
# menger-app: the split, the frames brought home, resume after an interruption, the termination on
# every way out, the assembly. The runs need ImageMagick and ffmpeg.
# Run: scripts/test-render-cycle-spot.sh
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT="$SCRIPTS/render-cycle-spot.sh"
# shellcheck source=/dev/null
source "$SCRIPT"   # for split_ranges and DEFAULT_HDRI; main does not run
set +e             # the sourced script's set -e would end this run at the first expected failure
FAILURES=0

TEST_DIR="$(mktemp -d)"
cleanup_test() {
    pkill -TERM -f "$TEST_DIR" 2> /dev/null   # whatever a test left running
    rm -rf "$TEST_DIR"
}
trap cleanup_test EXIT

report() { # report <description> <exit-status>
    if [ "$2" -eq 0 ]; then echo "PASS: $1"; else echo "FAIL: $1"; FAILURES=$((FAILURES + 1)); fi
}
holds() { "$@"; }
expect_equal() { # expect_equal <description> <actual> <expected>
    local status=0
    [ "$2" = "$3" ] || { status=1; echo "  expected '$3', got '$2'"; }
    report "$1" "$status"
}

# ---- the split ----

expect_equal "5,400 frames, chunks of 60, 4 parts, equal frame counts, on chunk borders" \
    "$(split_ranges 5400 60 4 30 "" 14 | awk '{ printf "%s:%s ", $1, $2 }')" "0:1320 1320:2700 2700:4020 4020:5400 "
expect_equal "...estimated at 14 s/frame without a profile" \
    "$(split_ranges 5400 60 4 30 "" 14 | awk '{ print $3 }' | paste -sd' ')" "18480 19320 18480 19320"
expect_equal "a last chunk that is short: 10 frames, chunks of 4, 3 parts: 4+4+2 frames" \
    "$(split_ranges 10 4 3 10 "" 1 | awk '{ printf "%s:%s ", $1, $2 }')" "0:4 4:8 8:10 "

# 40 frames at 10 fps: t < 1 s costs 100 ms a frame, the rest 300 ms; the parts get equal cost
printf '0 100\n1 300\n' > "$TEST_DIR/profile.txt"
expect_equal "a cost profile moves the border so that both parts cost the same (cost 5,200 and 4,800)" \
    "$(split_ranges 40 2 2 10 "$TEST_DIR/profile.txt" 1 | awk '{ printf "%s:%s:%s ", $1, $2, $3 }')" "0:24:5 24:40:5 "
cat > "$TEST_DIR/table.md" <<'EOF'
Frame budget 2026-11-28 18:00

| scene | t | warm ms/frame |
|---|---|---|
| DimensionLadder | 0 | 100 |
| DimensionLadder | 1 | 300 |

Mean: 200.0 ms/frame.
EOF
expect_equal "the table of frame-budget.sh is a profile too" \
    "$(split_ranges 40 2 2 10 "$TEST_DIR/table.md" 1 | awk '{ printf "%s:%s ", $1, $2 }')" "0:24 24:40 "
! split_ranges 40 2 2 10 "$TEST_DIR/nothing.txt" 1 > /dev/null 2>&1; report "a profile that is not there fails" $?

# ---- the tools the whole runs need: a missing one fails the test, it does not skip it to green ----

missing_tools=""
for tool in convert ffmpeg rsync flock python3 mkfifo terraform; do
    command -v "$tool" > /dev/null || missing_tools+=" $tool"
done
if [ -n "$missing_tools" ]; then
    echo "FAIL: missing tools:$missing_tools: the whole-run tests cannot run (install them; do not skip)"
    exit 1
fi
REAL_RSYNC="$(command -v rsync)"
export REAL_RSYNC
unset AWS_PROFILE

# ---- argument checks (exit 2) ----

mkdir -p "$TEST_DIR/stage/bin" "$TEST_DIR/stage/lib" "$TEST_DIR/tex/assets/hdri" "$TEST_DIR/bin"
touch "$TEST_DIR/stage/lib/app.jar" "$TEST_DIR/tex/$DEFAULT_HDRI"
FAKE_APP="$TEST_DIR/stage/bin/menger-app"
FAKE_SPOT="$TEST_DIR/fake-spot"
echo '#!/bin/sh' > "$FAKE_APP"; chmod +x "$FAKE_APP"
echo '#!/bin/sh' > "$FAKE_SPOT"; chmod +x "$FAKE_SPOT"
COMMON=(--texture-dir "$TEST_DIR/tex" --hdri "$DEFAULT_HDRI" --width 16 --height 9 --seconds 4 --fps 10 --chunk 2)

expect_usage_error() { # expect_usage_error <description> <message fragment> <arguments after BIN SCENE>
    local description="$1" fragment="$2" out status=0
    shift 2
    out="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene "$@" 2>&1)" || status=$?
    if [ "$status" -eq 2 ] && grep -qF -- "$fragment" <<< "$out"; then status=0; else status=1; fi
    report "$description" "$status"
}
expect_usage_error "no --out" "give --out" --seconds 4
expect_usage_error "no --seconds" "give --seconds" --out "$TEST_DIR/o"
expect_usage_error "no --hdri" "give --hdri" --out "$TEST_DIR/o" --seconds 4
expect_usage_error "--instances 0" "--instances must be a positive integer" --out "$TEST_DIR/o" --seconds 4 --instances 0
expect_usage_error "--price-per-hour x" "--price-per-hour must be a positive number" \
    --out "$TEST_DIR/o" --seconds 4 --price-per-hour x
expect_usage_error "zones in two regions" "different regions" --out "$TEST_DIR/o" "${COMMON[@]}" \
    --availability-zones eu-central-1a,us-east-1b
expect_usage_error "unknown option" "unknown option: --bogus" --bogus
expect_usage_error "more instances than chunks" "more than the 20 chunks" \
    --out "$TEST_DIR/o" "${COMMON[@]}" --instances 21
holds [ ! -e "$TEST_DIR/o" ]; report "...none of them created --out" $?
out="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$TEST_DIR/no-such-app" Scene --out "$TEST_DIR/o" "${COMMON[@]}" 2>&1)"
[ "$?" -eq 1 ] && grep -qF "launcher not found" <<< "$out"; report "a missing launcher: exit 1" $?
out="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene.scala --out "$TEST_DIR/o" "${COMMON[@]}" 2>&1)"
[ "$?" -eq 1 ] && grep -qF "a scene file is not shipped" <<< "$out"; report "a .scala scene: exit 1, not shipped" $?

# ---- whole runs: a fake launcher, a fake instance per directory, a fake menger-app, a fake aws ----

export FAKE_DIR="$TEST_DIR/fake" KILL_GRACE_SECONDS=1 SPOT_TRANSPORT=local TERMINATE_RETRY_SECONDS=1
export SYNC_RETRY_SECONDS=1 STRAND_GRACE_SECONDS=1 DEADMAN_POLL_SECONDS=1 WORKER_STOP_SECONDS=30
export AWS_CLI="$TEST_DIR/bin/aws"
# The registry of the runs: eu-west-1 has an AMI of its own (the older tests run there and copy
# nothing), eu-central-1 the project's, which is the newest, so the one a copy is made of.
printf '# Format: region<TAB>ami-id<TAB>name<TAB>timestamp-UTC\neu-west-1\tami-0e1e5101\tolder\t2026-11-01T00:00:00Z\neu-central-1\tami-01deaa78f9f013083\tmenger-nvidia-dev-20261128-195656\t2026-11-28T19:18:04Z\n' > "$TEST_DIR/registry.tsv"
export AMI_REGISTRY="$TEST_DIR/registry.tsv" AMI_COPY_POLL_SECONDS=1 AMI_RETRY_SECONDS=1 AMI_VISIBLE_GRACE_SECONDS=20
# the clock of the expiry dates: a file, advanced by the fake app
SPOT_NOW_FILE="$TEST_DIR/clock"; export SPOT_NOW_FILE
date -u -d 2026-12-10T10:00:00Z +%s > "$SPOT_NOW_FILE"
export PATH="$TEST_DIR/bin:$PATH"
mkdir -p "$FAKE_DIR"

# --launch-only: makes an instance (a directory, "the ip"), a state that holds resources, prints
# INSTANCE_READY; --terminate ends it (and its render) and empties the state. Everything it is
# called with and its AWS_PROFILE go to the events log. FAKE_DIR/fail_launch_<part> fails that
# part's first launch; FAKE_DIR/launch_delay (seconds) makes a launch slow, and gracefully stoppable
# by one TERM, like terraform's.
cat > "$FAKE_SPOT" <<'EOF'
#!/bin/bash
state_dir="$NVIDIA_SPOT_TERRAFORM_DIR"
part="$(basename "$state_dir")"
case " $* " in
  *" --terminate "*)
    echo "terminate $part profile=${AWS_PROFILE:-} args=$*" >> "$FAKE_DIR/events"
    if [ -s "$state_dir/launch.pid" ] && kill -0 "$(cat "$state_dir/launch.pid")" 2> /dev/null; then
      echo "RACE terminate-while-launching $part" >> "$FAKE_DIR/events"
    fi
    [ ! -e "$FAKE_DIR/fail_terminate" ] || exit 1
    for pid_file in "$state_dir"/home.*/split/pid; do
      [ -s "$pid_file" ] && kill -TERM -- "-$(cat "$pid_file")" 2> /dev/null
    done
    echo '{"resources": []}' > "$state_dir/terraform.tfstate"
    if [ -e "$FAKE_DIR/leave_instance" ]; then
      # the 2026-11-29 defect: destroy "succeeds", strips the tags and the request, leaves the instance running
      mkdir -p "$FAKE_DIR/stripped_tags"
      for live in "$FAKE_DIR"/live_instances/i-"$part"-*; do [ -e "$live" ] && : > "$FAKE_DIR/stripped_tags/${live##*/}"; done
    else
      rm -f "$FAKE_DIR"/live_instances/i-"$part"-*
    fi
    exit 0 ;;
  *" --launch-only "*)
    echo "launch $part $state_dir profile=${AWS_PROFILE:-} args=$*" >> "$FAKE_DIR/events"
    mkdir -p "$state_dir"
    echo $$ > "$state_dir/launch.pid"
    echo '{"resources": [{"type": "aws_spot_instance_request"}]}' > "$state_dir/terraform.tfstate"
    state_with_ids() {
      printf '{"resources":[{"type":"aws_spot_instance_request","instances":[{"attributes":{"id":"sir-%s-%s","spot_instance_id":"i-%s-%s"}}]}]}' \
        "$part" "$$" "$part" "$$" > "$state_dir/terraform.tfstate"
      mkdir -p "$FAKE_DIR/live_instances"
      : > "$FAKE_DIR/live_instances/i-$part-$$"
    }
    # fulfilled: the request is fulfilled (the state has the ids, the instance runs) before the apply is interrupted
    if [ -e "$FAKE_DIR/launch_fulfilled" ]; then state_with_ids; mkdir -p "$FAKE_DIR/stripped_tags"; : > "$FAKE_DIR/stripped_tags/i-$part-$$"; fi
    if [ -e "$FAKE_DIR/launch_delay" ]; then
      trap '[ -e "$state_dir/got-term" ] && exit 143; touch "$state_dir/got-term"
            echo "launcher-got-term $part" >> "$FAKE_DIR/events"; sleep 2
            echo "launcher-stopped $part" >> "$FAKE_DIR/events"; rm -f "$state_dir/launch.pid"; exit 143' TERM
      echo "launcher-waiting $part" >> "$FAKE_DIR/events"
      sleep "$(cat "$FAKE_DIR/launch_delay")" &
      wait $!
    fi
    if [ -e "$FAKE_DIR/fail_launch_$part" ]; then
      rm -f "$FAKE_DIR/fail_launch_$part" "$state_dir/launch.pid"; echo "no capacity" >&2; exit 1
    fi
    home="$state_dir/home.$(date +%s%N)"
    mkdir -p "$home"
    rm -f "$state_dir/launch.pid"
    state_with_ids
    echo "INSTANCE_READY $home i-$part-$$ sir-$part-$$"
    exit 0 ;;
esac
exit 2
EOF
# Writes --frames PNGs like the app; FAKE_DIR/error_at, die_at, hang_at (one or more lines), slow_at
# name a --start-t at which it logs an ERROR (exit 0), takes the instance down for good (once, when the
# file named in die_after is there), hangs (hang_for seconds, default 60), or is slow: it goes on when
# part 0 is terminated, or after a minute (and says when it ends).
cat > "$FAKE_APP" <<'EOF'
#!/bin/bash
frames=""; start=""; end=""; pattern=""
while [ $# -gt 0 ]; do
  case "$1" in
    --frames) frames="$2" ;; --start-t) start="$2" ;; --end-t) end="$2" ;; --save-name) pattern="$2" ;;
  esac
  shift
done
echo "$start $end $frames" >> "$FAKE_DIR/calls"
if [ -e "$FAKE_DIR/clock_advance" ]; then   # time passes while it renders; the parts share the clock, hence the lock
  ( flock 9
    now=$(($(cat "$SPOT_NOW_FILE") + $(cat "$FAKE_DIR/clock_advance")))
    echo "$now" > "$SPOT_NOW_FILE.new"; mv "$SPOT_NOW_FILE.new" "$SPOT_NOW_FILE" ) 9> "$SPOT_NOW_FILE.lock"
fi
until_true() { for ((n = 0; n < 600; n++)); do "$@" && return 0; sleep 0.1; done; }   # at most a minute
write=$frames
if [ "$start" = "$(cat "$FAKE_DIR/error_at" 2> /dev/null)" ]; then
  echo "10:00:00.000 ERROR x.WithAnimation - frame failed" >&2
  write=0
fi
if [ "$start" = "$(cat "$FAKE_DIR/die_at" 2> /dev/null)" ] && [ ! -e "$FAKE_DIR/died" ]; then
  until_true [ -s "$(cat "$FAKE_DIR/die_after")" ]
  touch "$FAKE_DIR/died" "$HOME/.gone"
  kill -TERM -- "-$(cat "$HOME/split/pid")"
  sleep 30
fi
if grep -qxF -- "$start" "$FAKE_DIR/hang_at" 2> /dev/null; then
  echo "$HOME" >> "$FAKE_DIR/hanging"
  sleep "$(cat "$FAKE_DIR/hang_for" 2> /dev/null || echo 60)" &
  wait
fi
if [ "$start" = "$(cat "$FAKE_DIR/slow_at" 2> /dev/null)" ]; then until_true grep -q '^terminate 0 ' "$FAKE_DIR/events"; fi
i=0
while [ "$i" -lt "$write" ]; do
  convert "$FAKE_DIR/base.png" -set comment "start=$start i=$i" "$(printf "$pattern" "$i")"
  i=$((i + 1))
done
if [ "$start" = "$(cat "$FAKE_DIR/slow_at" 2> /dev/null)" ]; then echo "app-end $start" >> "$FAKE_DIR/events"; fi
EOF
# A fake aws: logs its call, answers the describe calls from files, "terminates" what it is told.
cat > "$TEST_DIR/bin/aws" <<'EOF'
#!/bin/sh
echo "aws $*" >> "$FAKE_DIR/events"
id=""; image=""; snap=""; region=""; name=""; expr=""; target=""; prev=""
for arg in "$@"; do
  case "$prev" in
    --region) region="$arg" ;;
    --name) name="$arg" ;;
    --schedule-expression) expr="$arg" ;;
    --target) target="$arg" ;;
    --instance-ids) id="$arg" ;;
    --image-ids | --image-id) image="$arg" ;;
    --snapshot-ids | --snapshot-id) snap="$arg" ;;
  esac
  prev="$arg"
done
noise() { [ ! -e "$FAKE_DIR/aws_stderr_noise" ] || echo "WARNING: urllib3 noise on stderr, next to a good answer" >&2; }
image_region() { case "$1" in ami-01deaa78f9f013083) echo eu-central-1 ;; ami-0e1e5101) echo eu-west-1 ;; *) cat "$FAKE_DIR/amis/$1/region" 2> /dev/null ;; esac; }
snapshot_region() { case "$1" in snap-0744e2682a8089336) echo eu-central-1 ;; snap-e0e1) echo eu-west-1 ;; *) head -n 1 "$FAKE_DIR/snapshots/$1" 2> /dev/null ;; esac; }
# the image exists in --region, and is not hidden (right after copy-image, describe may not know it for a few calls)
image_visible() {
  [ "$(image_region "$image")" = "$region" ] || return 1
  if [ -e "$FAKE_DIR/amis/$image/hidden_left" ]; then
    left="$(cat "$FAKE_DIR/amis/$image/hidden_left")"
    if [ "$left" -gt 0 ]; then echo $((left - 1)) > "$FAKE_DIR/amis/$image/hidden_left"; return 1; fi
  fi
}
not_found() { echo "An error occurred (InvalidAMIID.NotFound/InvalidSnapshot.NotFound) when calling the operation: $1 does not exist" >&2; exit 254; }
case "$*" in
  *sts*get-caller-identity*)
    if [ -e "$FAKE_DIR/fake_no_creds" ]; then echo "ExpiredToken: the security token is expired" >&2; exit 255; fi
    case "$*" in *Account*) echo 123456789012 ;; *) echo arn:aws:iam::123456789012:user/test ;; esac ;;
  # EventBridge Scheduler: FAKE_DIR/schedules/<region>/<name>/{expr,target,args}
  *scheduler*create-schedule* | *scheduler*update-schedule*)
    if [ -e "$FAKE_DIR/scheduler_role_missing" ]; then
      echo "An error occurred (ValidationException) when calling the CreateSchedule operation: The execution role you provide must allow AWS EventBridge Scheduler to assume the role." >&2; exit 254
    fi
    dir="$FAKE_DIR/schedules/$region/$name"
    case "$name" in menger-ami-copy-snap-*)   # snapshot schedules only: a create that fails; updates that work N times and then fail
      case "$*" in *create-schedule*) [ ! -e "$FAKE_DIR/scheduler_snap_create_fails" ] || { echo "An error occurred (ThrottlingException) when calling the CreateSchedule operation: Rate exceeded" >&2; exit 254; } ;; esac
      if [ -e "$FAKE_DIR/scheduler_snap_updates_ok" ]; then
        case "$*" in *update-schedule*)
          left="$(cat "$FAKE_DIR/scheduler_snap_updates_ok")"
          [ "$left" -gt 0 ] || { echo "An error occurred (ThrottlingException) when calling the UpdateSchedule operation: Rate exceeded" >&2; exit 254; }
          echo $((left - 1)) > "$FAKE_DIR/scheduler_snap_updates_ok" ;; esac
      fi ;;
    esac
    case "$*" in
      *create-schedule*)
        [ ! -e "$FAKE_DIR/scheduler_create_fails" ] || { echo "An error occurred (InternalFailure) when calling the CreateSchedule operation" >&2; exit 254; }
        [ ! -d "$dir" ] || { echo "An error occurred (ConflictException) when calling the CreateSchedule operation: $name exists" >&2; exit 254; } ;;
      *) [ -d "$dir" ] || { echo "An error occurred (ResourceNotFoundException) when calling the UpdateSchedule operation: $name does not exist" >&2; exit 254; } ;;
    esac
    mkdir -p "$dir"; echo "$expr" > "$dir/expr"; echo "$target" > "$dir/target"; echo "$*" > "$dir/args" ;;
  *scheduler*get-schedule*)
    dir="$FAKE_DIR/schedules/$region/$name"
    [ -d "$dir" ] || { echo "An error occurred (ResourceNotFoundException) when calling the GetSchedule operation: Schedule $name does not exist." >&2; exit 254; }
    case "$*" in
      *Target.Arn*)
        shown="$(cat "$dir/expr")"; [ ! -e "$FAKE_DIR/scheduler_get_wrong" ] || shown="at(1999-01-01T00:00:00)"
        shown_role="$(sed -n 's/.*"RoleArn":"\([^"]*\)".*/\1/p' "$dir/target")"; [ ! -e "$FAKE_DIR/scheduler_get_wrong_role" ] || shown_role="arn:aws:iam::1:role/other"
        shown_input="$(sed -n 's/.*"Input":"\(.*\)"}$/\1/p' "$dir/target" | sed 's/\\"/"/g')"; [ ! -e "$FAKE_DIR/scheduler_get_wrong_input" ] || shown_input='{"ImageId":"ami-other"}'
        printf '%s\t%s\t%s\t%s\n' "$shown" "$(sed -n 's/.*"Arn":"\([^"]*\)".*/\1/p' "$dir/target")" "$shown_role" "$shown_input" ;;
      *) echo "$name" ;;
    esac ;;
  *scheduler*delete-schedule*)
    [ -d "$FAKE_DIR/schedules/$region/$name" ] || { echo "An error occurred (ResourceNotFoundException) when calling the DeleteSchedule operation: Schedule $name does not exist." >&2; exit 254; }
    rm -rf "$FAKE_DIR/schedules/$region/$name" ;;
  # AMIs: FAKE_DIR/amis/<id>/{region,name,temporary,run,snapshot,pending_left,hidden_left}, snapshots:
  # FAKE_DIR/snapshots/<id> (the region, then the description); the registry's two AMIs and snapshots are always there
  *copy-image*)
    noise
    [ ! -e "$FAKE_DIR/ami_copy_fails" ] || { echo "An error occurred (InvalidParameter) when calling the CopyImage operation: refused" >&2; exit 254; }
    if [ -e "$FAKE_DIR/ami_copy_tag_fails" ]; then
      case "$*" in *--tag-specifications*) echo "An error occurred (UnauthorizedOperation) when calling the CopyImage operation: ec2:CreateTags" >&2; exit 254 ;; esac
    fi
    n=$(($(cat "$FAKE_DIR/ami_counter" 2> /dev/null || echo 0) + 1)); echo "$n" > "$FAKE_DIR/ami_counter"
    new="ami-c0ffee$n"
    mkdir -p "$FAKE_DIR/amis/$new" "$FAKE_DIR/snapshots"
    echo "$region" > "$FAKE_DIR/amis/$new/region"; echo "$name" > "$FAKE_DIR/amis/$new/name"
    case "$*" in *"ResourceType=image,Tags="*"MengerTemporaryAmiCopy,Value=true"*) echo true > "$FAKE_DIR/amis/$new/temporary" ;; esac
    echo "$*" | sed -n 's/.*ResourceType=image,Tags=.*Key=MengerRun,Value=\([^},]*\).*/\1/p' > "$FAKE_DIR/amis/$new/run"
    echo "$*" | sed -n 's/.*ResourceType=image,Tags=.*Key=SourceAmi,Value=\([^},]*\).*/\1/p' > "$FAKE_DIR/amis/$new/source"
    echo "snap-c0ffee$n" > "$FAKE_DIR/amis/$new/snapshot"
    printf '%s\nCopied for DestinationAmi %s from SourceAmi ami-source for SourceSnapshot snap-source\n' "$region" "$new" > "$FAKE_DIR/snapshots/snap-c0ffee$n"
    cat "$FAKE_DIR/ami_pending_polls" 2> /dev/null > "$FAKE_DIR/amis/$new/pending_left" || echo 0 > "$FAKE_DIR/amis/$new/pending_left"
    [ ! -e "$FAKE_DIR/ami_notfound_polls" ] || cp "$FAKE_DIR/ami_notfound_polls" "$FAKE_DIR/amis/$new/hidden_left"
    echo "$new" ;;
  *describe-images*--owners*)   # the available copies in the region that carry the SourceAmi tag asked for
    noise
    wanted="$(echo "$*" | sed -n 's/.*Name=tag:SourceAmi,Values=\([^ ]*\).*/\1/p')"
    for dir in "$FAKE_DIR"/amis/*/; do
      [ -d "$dir" ] || continue
      if [ -e "$dir/temporary" ] && [ "$(cat "$dir/region")" = "$region" ] && [ "$(cat "$dir/source" 2> /dev/null)" = "$wanted" ]; then
        case "$*" in *Name=state,Values=available*) [ "$(cat "$dir/pending_left")" = 0 ] && [ ! -e "$FAKE_DIR/ami_failed" ] || continue ;; esac   # only if asked for
        printf '%s\t' "$(basename "$dir")"
      fi
    done
    echo ;;
  *describe-images*)
    noise
    case "$image" in ami-01deaa78f9f013083 | ami-0e1e5101)
      [ ! -e "$FAKE_DIR/aws_registry_lookup_fails" ] || { echo "An error occurred (AuthFailure) when calling the DescribeImages operation: expired" >&2; exit 254; } ;;
    esac
    image_visible || not_found "$image"
    case "$*" in
      *MengerRun*)
        case "$image" in ami-01deaa78f9f013083 | ami-0e1e5101) printf 'registry-ami\tNone\tNone\n' ;;
          *) printf '%s\t%s\t%s\n' "$(cat "$FAKE_DIR/amis/$image/name")" "$(cat "$FAKE_DIR/amis/$image/temporary" 2> /dev/null || echo None)" \
            "$(cat "$FAKE_DIR/amis/$image/run" 2> /dev/null | grep . || echo None)" ;;
        esac ;;
      *BlockDeviceMappings*)
        case "$image" in
          ami-01deaa78f9f013083) echo snap-0744e2682a8089336 ;;
          ami-0e1e5101) echo snap-e0e1 ;;
          *) cat "$FAKE_DIR/amis/$image/snapshot" ;;
        esac ;;
      *)
        case "$image" in
          ami-01deaa78f9f013083 | ami-0e1e5101) echo available ;;
          *)
            left="$(cat "$FAKE_DIR/amis/$image/pending_left")"
            if [ -e "$FAKE_DIR/ami_failed" ]; then echo failed
            elif [ "$left" -gt 0 ]; then echo $((left - 1)) > "$FAKE_DIR/amis/$image/pending_left"; echo pending
            else echo available; fi ;;
        esac ;;
    esac ;;
  *deregister-image*) noise; image_visible || not_found "$image"; rm -rf "$FAKE_DIR/amis/$image" ;;
  *delete-snapshot*)
    noise
    [ "$(snapshot_region "$snap")" = "$region" ] || not_found "$snap"
    if [ -e "$FAKE_DIR/delete_snapshot_fails" ]; then   # "always", or a count of failures left
      left="$(cat "$FAKE_DIR/delete_snapshot_fails")"
      if [ "$left" = always ] || [ "$left" -gt 0 ]; then
        [ "$left" = always ] || echo $((left - 1)) > "$FAKE_DIR/delete_snapshot_fails"
        echo "An error occurred (RequestLimitExceeded) when calling the DeleteSnapshot operation: try later" >&2; exit 254
      fi
    fi
    if grep -qsx -- "$snap" "$FAKE_DIR"/amis/*/snapshot; then   # a snapshot of a registered AMI
      echo "An error occurred (InvalidSnapshot.InUse) when calling the DeleteSnapshot operation: $snap is in use by an AMI" >&2; exit 254
    fi
    rm -f "$FAKE_DIR/snapshots/$snap" ;;
  *describe-snapshots*)
    noise
    [ "$(snapshot_region "$snap")" = "$region" ] || not_found "$snap"
    case "$*" in
      *Description*) tail -n +2 "$FAKE_DIR/snapshots/$snap" 2> /dev/null || echo "registry snapshot" ;;
      *) echo "$snap" ;;
    esac ;;
  *" wait "*)
    [ ! -e "$FAKE_DIR/aws_wait_hangs" ] || exec sleep 30
    [ ! -e "$FAKE_DIR/live_instances/$id" ] || exit 255 ;;
  *"describe-instances"*"--instance-ids"*)
    if [ -e "$FAKE_DIR/aws_notfound" ]; then echo "An error occurred (InvalidInstanceID.NotFound) when calling the DescribeInstances operation" >&2; exit 254
    elif [ -f "$FAKE_DIR/aws_state" ]; then cat "$FAKE_DIR/aws_state"
    elif [ -e "$FAKE_DIR/live_instances/$id" ]; then echo running
    else echo terminated; fi ;;
  *describe-spot-instance-requests*--spot-instance-request-ids*) cat "$FAKE_DIR/aws_request_state" 2> /dev/null || echo cancelled ;;
  *describe-spot-instance-requests*) cat "$FAKE_DIR/aws_requests" 2> /dev/null ;;
  *describe-instances*)
    for file in "$FAKE_DIR"/live_instances/*; do
      [ -e "$file" ] || continue
      [ ! -e "$FAKE_DIR/stripped_tags/${file##*/}" ] && printf '%s ' "${file##*/}"
    done
    cat "$FAKE_DIR/aws_instances" 2> /dev/null; echo ;;
  *cancel-spot-instance-requests*) rm -f "$FAKE_DIR/aws_requests" ;;
  *terminate-instances*)
    [ ! -e "$FAKE_DIR/aws_terminate_ignored" ] || exit 0
    for id in ${*#*--instance-ids}; do rm -f "$FAKE_DIR/live_instances/$id"; done
    rm -f "$FAKE_DIR/aws_instances" ;;
  *service-quotas*) echo 16 ;;
esac
exit 0
EOF
# A fake rsync: FAKE_DIR/rsync_fail_<part> (a count, or "always") fails the pulls of that part's frames.
cat > "$TEST_DIR/bin/rsync" <<'EOF'
#!/bin/bash
for file in "$FAKE_DIR"/rsync_fail_*; do
  [ -e "$file" ] || continue
  part="${file##*_}"
  case "$*" in
    *"/tf/$part/home."*"/split/out/frames/"*)
      left="$(cat "$file")"
      if [ "$left" = always ]; then exit 23; fi
      if [ "$left" -gt 0 ]; then echo $((left - 1)) > "$file"; exit 23; fi ;;
  esac
done
exec "$REAL_RSYNC" "$@"
EOF
# The fake app needs no display. The real xvfb-run -a fails now and then when several start at once
# (two pick the same number): here four "instances" share a machine, a real one renders alone.
cat > "$TEST_DIR/bin/xvfb-run" <<'EOF'
#!/bin/bash
[ "$1" != -a ] || shift
exec "$@"
EOF
chmod +x "$FAKE_SPOT" "$FAKE_APP" "$TEST_DIR/bin/aws" "$TEST_DIR/bin/rsync" "$TEST_DIR/bin/xvfb-run"
convert -size 8x8 xc:red "$FAKE_DIR/base.png"

events() { local n; n="$(grep -c "^$1 " "$FAKE_DIR/events" 2> /dev/null)"; echo "${n:-0}"; }
event_line() { grep -n "$1" "$FAKE_DIR/events" | head -n 1 | cut -d: -f1; }
calls() { wc -l < "$FAKE_DIR/calls" 2> /dev/null || echo 0; }
frame_names() { (cd "$1/frames" && ls) | paste -sd' '; }
frame_comment() { identify -format '%c' "$1"; }
ALL_FRAMES="$(printf 'f_%05d.png ' $(seq 0 39))"
reset_fake() {
    rm -rf "$FAKE_DIR/events" "$FAKE_DIR/calls" "$FAKE_DIR"/{error_at,die_at,hang_at,hang_for,slow_at,died,hanging,live_instances,stripped_tags,leave_instance,aws_terminate_ignored,aws_request_state,launch_fulfilled,fake_no_creds,aws_wait_hangs,aws_notfound,fail_terminate,launch_delay,aws_state,aws_requests,aws_instances,amis,snapshots,ami_counter,ami_pending_polls,ami_copy_fails,ami_failed,ami_notfound_polls,delete_snapshot_fails,aws_stderr_noise,ami_copy_tag_fails,aws_registry_lookup_fails,schedules,scheduler_role_missing,scheduler_create_fails,scheduler_get_wrong,scheduler_get_wrong_role,scheduler_get_wrong_input,scheduler_snap_create_fails,scheduler_snap_updates_ok,clock_advance}
    rm -f "$FAKE_DIR"/fail_launch_* "$FAKE_DIR"/rsync_fail_*
}
wait_until() { # wait_until <seconds> <command...>
    local tries=$(($1 * 10)) i
    shift
    for ((i = 0; i < tries; i++)); do "$@" && return 0; sleep 0.1; done
    return 1
}
file_has_content() { [ -s "$1" ]; }
balanced() { [ "$(events launch)" -eq "$(events terminate)" ]; }
no_live_markers() { ! ls "$1"/spot/part_*.live > /dev/null 2>&1; }
launched_four() { [ "$(events launch)" -ge 4 ]; }
waiting_four() { [ "$(events launcher-waiting)" -ge 4 ]; }   # every launcher is in its launch_delay, its TERM trap set
frames_home() { [ "$(find "$1/frames" -name 'f_*.png' | wc -l)" -ge "$2" ]; }   # frames_home <out dir> <at least>
nothing_running() { ! pgrep -f "$1" > /dev/null 2>&1; }

run_spot() { # run_spot <out dir> <arguments...>: sets RUN_OUT and RC
    local out_dir="$1"
    shift
    RUN_OUT="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene --out "$out_dir" "${COMMON[@]}" \
        --instances 4 --sync-seconds 1 --retry-delay 0 --launch-timeout 60 "$@" 2>&1)"
    RC=$?
}
start_spot() { # start_spot <out dir> <arguments...>: in the background, SCRIPT_PID; output in <out dir>.out
    local out_dir="$1"
    shift
    SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene --out "$out_dir" "${COMMON[@]}" \
        --instances 4 --sync-seconds 1 --retry-delay 0 --launch-timeout 60 "$@" > "$out_dir.out" 2>&1 &
    SCRIPT_PID=$!
}

# --dry-run: the plan and the commands, nothing launched, nothing created
reset_fake
run_spot "$TEST_DIR/dry" --dry-run
expect_equal "--dry-run: exit 0" "$RC" 0
grep -qF "part 0: frames 0 to 9 (10 frames)" <<< "$RUN_OUT" && grep -qF "part 3: frames 30 to 39 (10 frames)" <<< "$RUN_OUT" \
    && grep -qF -- "--frames 0:10" <<< "$RUN_OUT" && grep -qF "Dry run: nothing was launched." <<< "$RUN_OUT" \
    && grep -qF "dead-man timer" <<< "$RUN_OUT"
report "...it prints the four parts, the instance's command, the timer, and says nothing was launched" $?
! grep -q "No such file" <<< "$RUN_OUT"; report "...no complaint about a missing run log (the output directory does not exist yet)" $?
holds [ ! -e "$FAKE_DIR/events" ] && holds [ ! -e "$TEST_DIR/dry" ]
report "...no instance was launched and no directory was made" $?

# a whole cycle on 4 instances, with the video; part 3 is slow, which shows when part 0 is ended
reset_fake
echo "3.000000" > "$FAKE_DIR/slow_at"
GOOD="$TEST_DIR/good"
run_spot "$GOOD" --video "$TEST_DIR/good.mp4"
expect_equal "4 instances: exit 0" "$RC" 0
expect_equal "...4 launches" "$(events launch)" 4
expect_equal "...4 terminations" "$(events terminate)" 4
expect_equal "...four terraform states of their own" "$(grep '^launch' "$FAKE_DIR/events" | awk '{ print $3 }' | sort -u | wc -l)" 4
expect_equal "...all 40 frames are home, nothing else" "$(frame_names "$GOOD")" "${ALL_FRAMES% }"
expect_equal "...every chunk was rendered once (20 calls)" "$(calls)" 20
expect_equal "...f_00025.png is chunk 12's local frame 1: the global time grid" \
    "$(frame_comment "$GOOD/frames/f_00025.png")" "start=2.400000 i=1"
holds [ -s "$TEST_DIR/good.mp4" ]; report "...the video exists" $?
grep -qF "scene=Scene" "$GOOD/run.params"; report "...run.params is stamped" $?
grep -qE "4 instance launches" <<< "$RUN_OUT" && grep -qE "wall time of this run" <<< "$RUN_OUT" \
    && grep -qE "instance hours, about \\$" <<< "$RUN_OUT"
report "...the summary has the launches, the instance hours and the estimated cost" $?
holds no_live_markers "$GOOD"; report "...no instance is marked live" $?
holds [ -f "$GOOD/spot/part_0/attempt1/logs/chunk_0.log" ]; report "...the instance's chunk logs came home" $?
holds [ "$(event_line '^terminate 0 ')" -lt "$(event_line '^app-end 3.000000')" ] \
    && holds [ "$(event_line '^terminate 3 ')" -gt "$(event_line '^app-end 3.000000')" ]
report "...part 0 is terminated when it ends, long before the slow part 3 (not at the end of the run)" $?
RUN_ID_OF_RUN="$(tail -n 1 "$GOOD/spot/run-ids")"
grep '^launch' "$FAKE_DIR/events" | grep -qF -- "--run-id $RUN_ID_OF_RUN" && holds [ "$(grep -c -- "--run-id $RUN_ID_OF_RUN" "$FAKE_DIR/events")" -ge 4 ]
report "...every launch carries the run id" $?
grep '^launch' "$FAKE_DIR/events" | grep -qF -- "--no-subnet-creation" && grep '^launch' "$FAKE_DIR/events" | grep -qF -- "--spot-valid-minutes 11" \
    && grep '^launch' "$FAKE_DIR/events" | grep -qE -- "--max-minutes [0-9]+"
report "...and the subnet refusal (4 instances), the request expiry and the dead-man minutes" $?
grep -qF "Name=tag:MengerRun,Values=$RUN_ID_OF_RUN" "$FAKE_DIR/events" && grep -qF "no spot request or instance of this run is left" <<< "$RUN_OUT"
report "...the run ends with an AWS-side check by its tag, which finds nothing" $?

# a rerun with everything home launches nothing
: > "$FAKE_DIR/events"
run_spot "$GOOD" --video "$TEST_DIR/good2.mp4"
expect_equal "a rerun into the same --out: exit 0" "$RC" 0
expect_equal "...it launches nothing" "$(events launch)" 0
holds [ -s "$TEST_DIR/good2.mp4" ]; report "...the video is made again" $?
run_spot "$GOOD" --fps 20 --seconds 2
expect_equal "a rerun with other parameters: exit 2" "$RC" 2
run_spot "$GOOD" --region eu-west-1
expect_equal "a rerun in another region: exit 2" "$RC" 2
grep -qF "region was 'eu-central-1', now 'eu-west-1'" <<< "$RUN_OUT"; report "...the message names the region" $?

# --aws-profile and --region reach the launch and the termination; the zones go round robin
reset_fake
PROF="$TEST_DIR/prof"
run_spot "$PROF" --instances 3 --aws-profile prof1 --availability-zones eu-west-1a,eu-west-1b
expect_equal "profile prof1, zones eu-west-1a/b: exit 0" "$RC" 0
expect_equal "...3 launches, 3 terminations" "$(events launch) $(events terminate)" "3 3"
expect_equal "...every launch and termination has --aws-profile prof1 and --region eu-west-1" \
    "$(grep -E '^(launch|terminate) ' "$FAKE_DIR/events" | grep -c -- '--aws-profile prof1 .*--region eu-west-1\|--region eu-west-1 .*--aws-profile prof1')" 6
expect_equal "...every termination has the profile in its environment" \
    "$(grep '^terminate ' "$FAKE_DIR/events" | grep -c 'profile=prof1')" 3
expect_equal "...the zones: part 0 a, part 1 b, part 2 a" \
    "$(grep '^launch ' "$FAKE_DIR/events" | sort | sed -E 's/.*--availability-zone (eu-west-1[ab]).*/\1/' | paste -sd' ')" "eu-west-1a eu-west-1b eu-west-1a"
grep -E '^aws ' "$FAKE_DIR/events" | grep -q -- "--region eu-west-1"; report "...the AWS-side check uses the region" $?

# A retry moves to the next zone: part 0's first launch fails (no capacity in its zone)
reset_fake
ROTATE="$TEST_DIR/rotate"
touch "$FAKE_DIR/fail_launch_0"
run_spot "$ROTATE" --instances 2 --availability-zones eu-west-1a,eu-west-1b,eu-west-1c
expect_equal "a failed launch, zones eu-west-1a/b/c: exit 0" "$RC" 0
expect_equal "...part 0 tries a, then b; part 1 b" \
    "$(grep '^launch ' "$FAKE_DIR/events" | sed -E 's/.*--availability-zone (eu-west-1[abc]).*/\1/' | sort | paste -sd' ')" "eu-west-1a eu-west-1b eu-west-1b"

# --reap with no flags uses the first run's region and profile (the stamp)
reset_fake
STAMPED="$TEST_DIR/stamped"
touch "$FAKE_DIR/fail_terminate"
run_spot "$STAMPED" --instances 1 --aws-profile prof2 --region eu-west-1
expect_equal "terminate fails: exit 1" "$RC" 1
grep -qF "could not terminate the instance of part 0" <<< "$RUN_OUT" && grep -qF -- "--terminate" <<< "$RUN_OUT"
report "...it names the command to do it by hand" $?
holds [ -e "$STAMPED/spot/part_0.live" ]; report "...the instance stays marked live" $?
rm -f "$FAKE_DIR/fail_terminate"; : > "$FAKE_DIR/events"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$STAMPED" > /dev/null 2>&1
expect_equal "--reap terminates it: exit 0" "$?" 0
grep -q "^terminate 0 profile=prof2 .*--region eu-west-1" "$FAKE_DIR/events"; report "...with the profile and region of the first run" $?
holds no_live_markers "$STAMPED"; report "...it is not live any more" $?

# an instance is lost in the middle of its part: the part goes again, for the missing frames only
reset_fake
LOST="$TEST_DIR/lost"
echo "2.400000" > "$FAKE_DIR/die_at"; echo "$LOST/frames/f_00023.png" > "$FAKE_DIR/die_after"   # chunk 11's last frame is home
run_spot "$LOST"
expect_equal "the instance of part 2 dies during chunk 12: exit 0" "$RC" 0
expect_equal "...5 launches and 5 terminations" "$(events launch) $(events terminate)" "5 5"
expect_equal "...all 40 frames are home" "$(frame_names "$LOST")" "${ALL_FRAMES% }"
holds [ -f "$LOST/spot/part_2/attempt2/run.sh" ] && grep -qF -- "--frames 24:30" "$LOST/spot/part_2/attempt2/run.sh" \
    && ! grep -qF -- "--frames 20:" "$LOST/spot/part_2/attempt2/run.sh"
report "...the second instance is asked for frames 24:30 only" $?
expect_equal "...chunks 10 and 11 were rendered once (the frames came home before the instance died)" \
    "$(grep -c '^2.000000\|^2.200000' "$FAKE_DIR/calls")" 2
expect_equal "...21 calls: 20, chunk 12 twice, chunks 13 and 14 once, minus 13 and 14 of the first instance" "$(calls)" 21
grep -q "lost" "$LOST/spot/attempts.tsv" && grep -q "ok" "$LOST/spot/attempts.tsv"
report "...the summary records the lost attempt and the good one" $?

# a render that fails every time: the part gives up after its attempts, the others finish, nothing is left running
reset_fake
echo "1.400000" > "$FAKE_DIR/error_at"
BAD="$TEST_DIR/bad"
run_spot "$BAD" --max-attempts 2 --video "$TEST_DIR/bad.mp4"
expect_equal "chunk 7 (part 1) fails on every instance: exit 1" "$RC" 1
expect_equal "...part 1 launched twice, the others once, all terminated" "$(events launch) $(events terminate)" "5 5"
grep -qF "gave up after 2 attempts; missing: 14:20" <<< "$RUN_OUT"; report "...the message names the missing range" $?
holds [ ! -e "$TEST_DIR/bad.mp4" ]; report "...no video" $?
expect_equal "...frames 0 to 13 and 20 to 39 are home" "$(frame_names "$BAD" | wc -w)" 34
# the cause is fixed, the same command goes on: one instance, for the missing frames only
rm -f "$FAKE_DIR/error_at"
: > "$FAKE_DIR/events"
run_spot "$BAD" --video "$TEST_DIR/bad.mp4"
expect_equal "the same command after the fix: exit 0" "$RC" 0
expect_equal "...it launches one instance only" "$(events launch)" 1
expect_equal "...all 40 frames are home" "$(frame_names "$BAD")" "${ALL_FRAMES% }"
holds [ -s "$TEST_DIR/bad.mp4" ]; report "...the video exists" $?

# a launch that fails: its instance is terminated anyway (a failed apply leaves resources), then it goes again
reset_fake
touch "$FAKE_DIR/fail_launch_3"
LAUNCH="$TEST_DIR/launch"
run_spot "$LAUNCH"
expect_equal "the first launch of part 3 fails: exit 0" "$RC" 0
expect_equal "...5 launches, 5 terminations" "$(events launch) $(events terminate)" "5 5"
grep -qF "the launch failed: no capacity" <<< "$RUN_OUT"; report "...the message has the launcher's last lines" $?

# the render outlives its deadline (the part's maximum): the attempt ends "timeout", the instance is terminated
reset_fake
echo "1.000000" > "$FAKE_DIR/hang_at"
SLOW="$TEST_DIR/deadline"
SPLIT_MAX_INSTANCE_SECONDS=5 run_spot "$SLOW" --instances 2 --max-attempts 1
expect_equal "a hung render, deadline 5 s: exit 1" "$RC" 1
grep -q "timeout" "$SLOW/spot/attempts.tsv"; report "...the attempt is recorded as timeout" $?
holds balanced; report "...every instance was terminated" $?
rm -f "$FAKE_DIR/hanging"

# login-shell noise on the instance (a motd, config.fish) must not be taken for a state: it even claims "STATE: done 0"
reset_fake
printf 'echo "Welcome to the instance"\necho "STATE: done 0"\n' > "$FAKE_DIR/noise.sh"
NOISY="$TEST_DIR/noisy"
BASH_ENV="$FAKE_DIR/noise.sh" run_spot "$NOISY" --instances 2
expect_equal "noise before every answer: exit 0" "$RC" 0
expect_equal "...all 40 frames are home, rendered once each" "$(frame_names "$NOISY") $(calls)" "${ALL_FRAMES% } 20"

# a frame sync that fails twice and then works: no harm; one that never works strands the frames, the instance is kept
reset_fake
echo 2 > "$FAKE_DIR/rsync_fail_1"
FLAKY="$TEST_DIR/flaky"
run_spot "$FLAKY" --instances 2
expect_equal "two failed frame syncs of part 1: exit 0" "$RC" 0
expect_equal "...all 40 frames are home" "$(frame_names "$FLAKY")" "${ALL_FRAMES% }"
reset_fake
echo always > "$FAKE_DIR/rsync_fail_1"
STRAND="$TEST_DIR/strand"
run_spot "$STRAND" --instances 2 --max-attempts 1
expect_equal "frame syncs of part 1 never work: exit 1" "$RC" 1
grep -q "ERROR: part 1: frames are on instance i-1-" <<< "$RUN_OUT" && grep -qF "is NOT terminated" <<< "$RUN_OUT" \
    && grep -qF "rsync -a ubuntu@" <<< "$RUN_OUT"
report "...it names the instance, says it is not terminated and how to fetch the frames" $?
expect_equal "...part 1's instance was not terminated (1 launch of 2 has no terminate)" "$(events launch) $(events terminate)" "2 1"
STRANDED_ID="$(cat "$STRAND/spot/part_1.stranded")"
grep -q '^i-1-' <<< "$STRANDED_ID" && holds [ -e "$FAKE_DIR/live_instances/$STRANDED_ID" ]
report "...AWS still lists it ($STRANDED_ID), the stranded marker holds its id"  $?
! grep -q "terminate-instances.*$STRANDED_ID" "$FAKE_DIR/events"; report "...and the AWS-side check did not terminate it (it holds the only copy of the frames)" $?
holds [ -e "$STRAND/spot/part_1.stranded" ] && holds [ -e "$STRAND/spot/part_1.live" ]; report "...it stays marked live and stranded" $?
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$STRAND" > "$TEST_DIR/reap.out" 2>&1
expect_equal "--reap refuses while frames are stranded: exit 1" "$?" 1
grep -qF "stranded" "$TEST_DIR/reap.out"; report "...and says why" $?
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene --out "$STRAND" "${COMMON[@]}" --instances 2 > "$TEST_DIR/restart.out" 2>&1
expect_equal "a new run refuses to start on a stranded part: exit 1" "$?" 1
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --discard-stranded --out "$STRAND" > /dev/null 2>&1
expect_equal "--reap --discard-stranded: exit 0" "$?" 0
holds balanced; report "...the instance is terminated now" $?

# leftovers of an earlier run, with part numbers beyond --instances: terminated before anything is launched
reset_fake
LEFT="$TEST_DIR/left"
mkdir -p "$LEFT/spot/tf/7" "$LEFT/spot/tf/5"
echo '{"resources": [{"type": "x"}]}' > "$LEFT/spot/tf/7/terraform.tfstate"
echo '{"resources": [{"type": "x"}]}' > "$LEFT/spot/tf/5/terraform.tfstate"
touch "$LEFT/spot/part_7.live"
run_spot "$LEFT" --instances 2
expect_equal "leftover parts 5 and 7, --instances 2: exit 0" "$RC" 0
holds [ "$(event_line '^terminate 7 ')" -lt "$(event_line '^launch ')" ] && holds [ "$(event_line '^terminate 5 ')" -lt "$(event_line '^launch ')" ]
report "...both are terminated before the first launch" $?
expect_equal "...2 launches, 4 terminations" "$(events launch) $(events terminate)" "2 4"

# the AWS-side backstop: what the tags find is cancelled and terminated, the run says so and fails
reset_fake
printf 'sir-1\ti-ghost\nsir-2\tNone\n' > "$FAKE_DIR/aws_requests"
echo "i-other" > "$FAKE_DIR/aws_instances"
GHOST="$TEST_DIR/ghost"
run_spot "$GHOST" --instances 2
expect_equal "spot requests and instances tagged with the run still exist: exit 1" "$RC" 1
grep -qF "cancel-spot-instance-requests --region eu-central-1 --spot-instance-request-ids sir-1 sir-2" "$FAKE_DIR/events" \
    && grep -qF "terminate-instances --region eu-central-1 --instance-ids i-ghost i-other" "$FAKE_DIR/events"
report "...the requests are cancelled and the instances terminated" $?
grep -qF "still exist" <<< "$RUN_OUT"; report "...and named" $?

# the disk check
reset_fake
run_spot "$TEST_DIR/disk" --width 400000 --height 400000
expect_equal "frames that cannot fit: exit 1" "$RC" 1
grep -qF "free" <<< "$RUN_OUT" && holds [ "$(events launch)" -eq 0 ]; report "...it says so and launches nothing" $?

# ---- another region: a temporary copy of the registry's AMI, deleted after the render ----

copy_events() { local n; n="$(grep -c "^aws ec2 $1 " "$FAKE_DIR/events" 2> /dev/null)"; echo "${n:-0}"; }   # copy_events copy-image
launches_with() { grep '^launch ' "$FAKE_DIR/events" | grep -cF -- "$1"; }
polls_before_first_launch() { awk '/^launch /{ exit } /describe-images.*State/{ n++ } END { print n + 0 }' "$FAKE_DIR/events"; }
# the AMI and its snapshot of the copy exist in the fake AWS
copy_exists() { [ -d "$FAKE_DIR/amis/ami-c0ffee1" ] || [ -e "$FAKE_DIR/snapshots/snap-c0ffee1" ]; }
copy_gone() { ! copy_exists; }
deletions() { echo "$(copy_events deregister-image) $(copy_events delete-snapshot)"; }   # "0 0": nothing was deleted

# fake_copy <ami> <snapshot> <region> <run id> [name] [temporary tag]: an AMI of the fake AWS as copy-image makes it
fake_copy() {
    mkdir -p "$FAKE_DIR/amis/$1" "$FAKE_DIR/snapshots"
    echo "$3" > "$FAKE_DIR/amis/$1/region"; echo "${5:-menger-ami-copy-$4}" > "$FAKE_DIR/amis/$1/name"
    [ "${6:-true}" != true ] || echo true > "$FAKE_DIR/amis/$1/temporary"
    echo "${7:-ami-01deaa78f9f013083}" > "$FAKE_DIR/amis/$1/source"
    echo "$4" > "$FAKE_DIR/amis/$1/run"; echo "$2" > "$FAKE_DIR/amis/$1/snapshot"; echo 0 > "$FAKE_DIR/amis/$1/pending_left"
    printf '%s\nCopied for DestinationAmi %s from SourceAmi ami-source for SourceSnapshot snap-source\n' "$3" "$1" > "$FAKE_DIR/snapshots/$2"
}
# write_record <out dir> <ami> <region> <snapshots> <run id> [created epoch]: a spot/ami-copy
write_record() {
    mkdir -p "$1/spot"
    printf 'ami=%s\nregion=%s\nsnapshots=%s\nsource_ami=ami-01deaa78f9f013083\nsource_region=eu-central-1\nrun_id=%s\ncreated=%s\n' \
        "$2" "$3" "$4" "$5" "${6:-1}" > "$1/spot/ami-copy"
}
run_reap() { local dir="$1"; shift; RUN_OUT="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$dir" "$@" 2>&1)"; RC=$?; }   # sets RC and RUN_OUT

# the dry run: the region, the type, the cap, and the copy it would make (and none made)
reset_fake
run_spot "$TEST_DIR/dry-paris" --dry-run --region eu-west-3 --instance-type g5.xlarge --max-price 0.4
expect_equal "--dry-run in eu-west-3 (no registry entry): exit 0" "$RC" 0
grep -qF "g5.xlarge in eu-west-3, spot price cap \$0.4/h" <<< "$RUN_OUT" \
    && grep -qF "copies AMI ami-01deaa78f9f013083 from eu-central-1 to eu-west-3, kept 14 days after the last render, deleted by EventBridge Scheduler (role menger-ami-copy-expiry)" <<< "$RUN_OUT" \
    && grep -qF "about \$0.50 once" <<< "$RUN_OUT"
report "...it shows the region, the type, the price cap, the copy to be made and its cost" $?
holds [ ! -e "$FAKE_DIR/events" ] && holds [ ! -e "$TEST_DIR/dry-paris" ]; report "...it called no aws (no copy-image) and made no directory" $?
run_spot "$TEST_DIR/dry-frankfurt" --dry-run
grep -qF "AMI: uses ami-01deaa78f9f013083" <<< "$RUN_OUT" && ! grep -qF "copies AMI" <<< "$RUN_OUT"
report "--dry-run in eu-central-1: the registry's AMI is used, no copy" $?
AMI_REGISTRY=/nonexistent/registry.tsv run_spot "$TEST_DIR/dry-noregistry" --dry-run --region ap-south-1
expect_equal "a region without an entry and no registry to copy from: exit 1" "$RC" 1

# a whole run in eu-west-3: one copy, its id on every launch, deleted after the frames are home
reset_fake
PARIS="$TEST_DIR/paris"
run_spot "$PARIS" --instances 2 --region eu-west-3 --instance-type g5.xlarge --max-price 0.75 --keep-ami-copy-days 0
expect_equal "a run in eu-west-3: exit 0" "$RC" 0
expect_equal "...one copy-image" "$(copy_events copy-image)" 1
grep -q "^aws ec2 copy-image --source-region eu-central-1 --source-image-id ami-01deaa78f9f013083 --region eu-west-3 --name menger-ami-copy-$(tail -n 1 "$PARIS/spot/run-ids")" "$FAKE_DIR/events"
report "...from the registry's AMI and region, named with the run id" $?
PARIS_TAGS="Tags=[{Key=Project,Value=menger-nvidia-dev},{Key=MengerRun,Value=$(tail -n 1 "$PARIS/spot/run-ids")},{Key=MengerTemporaryAmiCopy,Value=true},{Key=SourceAmi,Value=ami-01deaa78f9f013083}]"
grep '^aws ec2 copy-image' "$FAKE_DIR/events" | grep -qF -- "--tag-specifications ResourceType=image,$PARIS_TAGS ResourceType=snapshot,$PARIS_TAGS"
report "...the AMI and its snapshots are tagged by copy-image itself (Project, MengerRun, temporary)" $?
expect_equal "...with no create-tags call afterwards" "$(copy_events create-tags)" 0
expect_equal "...every launch has --ami-id of the copy" "$(launches_with "--ami-id ami-c0ffee1") $(events launch)" "2 2"
expect_equal "...and the instance type and the price cap" "$(launches_with "--instance-type g5.xlarge --max-price 0.75")" 2
expect_equal "...the copy was deregistered and its snapshot deleted" "$(copy_events deregister-image) $(copy_events delete-snapshot)" "1 1"
grep -qF "deregister-image --region eu-west-3 --image-id ami-c0ffee1" "$FAKE_DIR/events" && grep -qF "delete-snapshot --region eu-west-3 --snapshot-id snap-c0ffee1" "$FAKE_DIR/events"
report "...in the copy's region, by the copy's ids" $?
holds [ "$(event_line 'aws ec2 deregister-image')" -gt "$(grep -n '^terminate ' "$FAKE_DIR/events" | tail -n 1 | cut -d: -f1)" ] \
    && holds [ "$(event_line 'aws ec2 deregister-image')" -gt "$(event_line 'describe-instances.*Name=tag:MengerRun')" ]
report "...after the last termination and the AWS-side check" $?
holds [ ! -d "$FAKE_DIR/amis/ami-c0ffee1" ] && holds [ ! -e "$FAKE_DIR/snapshots/snap-c0ffee1" ] && holds [ ! -e "$PARIS/spot/ami-copy" ]
report "...AMI and snapshot are gone and the record is removed" $?
grep -qF "AMI copy ami-c0ffee1 and its snapshot(s) snap-c0ffee1 deleted in eu-west-3, and verified gone" <<< "$RUN_OUT"; report "...it says so" $?
! grep -q 'deregister-image.*ami-01deaa78f9f013083\|snap-0744e2682a8089336' "$FAKE_DIR/events"; report "...nothing of the registry's was touched" $?
run_spot "$PARIS" --instances 2 --region eu-west-3 --instance-type g4dn.xlarge --max-price 0.75 --keep-ami-copy-days 0
expect_equal "a rerun with another --instance-type: exit 2" "$RC" 2
grep -qF "instance_type was 'g5.xlarge', now 'g4dn.xlarge'" <<< "$RUN_OUT"; report "...the message names the type" $?
run_spot "$PARIS" --instances 2 --region eu-west-3 --instance-type g5.xlarge --max-price 0.6 --keep-ami-copy-days 0
expect_equal "a rerun with another --max-price: exit 2" "$RC" 2
: > "$FAKE_DIR/events"
run_spot "$PARIS" --instances 2 --region eu-west-3 --instance-type g5.xlarge --max-price 0.750 --keep-ami-copy-days 0
expect_equal "...the same price written differently (0.750), every frame home: exit 0" "$RC" 0
expect_equal "...nothing is launched, and no AMI is copied (nothing needs it)" "$(events launch) $(copy_events copy-image)" "0 0"
grep -qF "no AMI copy needed" <<< "$RUN_OUT"; report "...it says so" $?

# the defaults when nothing is given, and a stamp from before the type and the cap were options
reset_fake
run_spot "$TEST_DIR/defaults" --instances 2
expect_equal "a run in eu-central-1: exit 0" "$RC" 0
expect_equal "...no copy-image, no deregister-image, no --ami-id on any launch" \
    "$(copy_events copy-image) $(copy_events deregister-image) $(launches_with --ami-id)" "0 0 0"
expect_equal "...the defaults reach every launch (g4dn.xlarge, 0.50)" "$(launches_with "--instance-type g4dn.xlarge --max-price 0.50")" 2
grep -qF "AMI: uses ami-01deaa78f9f013083" <<< "$RUN_OUT"; report "...the plan says the registry's AMI is used" $?
mkdir -p "$TEST_DIR/legacy/spot"
printf 'region=eu-central-1\nzones=\nprofile=\n' > "$TEST_DIR/legacy/spot/target"
run_spot "$TEST_DIR/legacy" --instances 2
expect_equal "a spot/target without type and cap (an older run) counts as the defaults: exit 0" "$RC" 0

# frames missing: the copy is kept and described, the rerun reuses it
reset_fake
echo "1.400000" > "$FAKE_DIR/error_at"
KEPT="$TEST_DIR/kept"
run_spot "$KEPT" --instances 2 --region eu-west-3 --max-attempts 1 --keep-ami-copy-days 0
expect_equal "a run in eu-west-3 whose chunk 7 fails: exit 1" "$RC" 1
expect_equal "...the copy was not deregistered, its snapshot not deleted" "$(copy_events deregister-image) $(copy_events delete-snapshot)" "0 0"
holds copy_exists && grep -qF "ami=ami-c0ffee1" "$KEPT/spot/ami-copy" && grep -qF "snapshots=snap-c0ffee1" "$KEPT/spot/ami-copy" \
    && grep -qF "seen=true" "$KEPT/spot/ami-copy"
report "...it exists and spot/ami-copy has its ids, and that AWS showed it" $?
grep -qF "ami-c0ffee1 in eu-west-3 is kept" <<< "$RUN_OUT" && grep -qF "snap-c0ffee1" <<< "$RUN_OUT" && grep -qF '$1.33 a month' <<< "$RUN_OUT" \
    && grep -qF -- "--reap --out $KEPT" <<< "$RUN_OUT" && grep -qF "aws ec2 deregister-image --region eu-west-3 --image-id ami-c0ffee1" <<< "$RUN_OUT"
report "...the output names it, its region and snapshot, the cost of keeping it, and how to delete it" $?
rm -f "$FAKE_DIR/error_at"
: > "$FAKE_DIR/events"
run_spot "$KEPT" --instances 2 --region eu-west-3 --max-attempts 1 --keep-ami-copy-days 0
expect_equal "the rerun after the fix: exit 0" "$RC" 0
expect_equal "...no second copy-image" "$(copy_events copy-image)" 0
expect_equal "...its launches carry the first copy's id" "$(launches_with "--ami-id ami-c0ffee1") $(events launch)" "1 1"
grep -qF "reusing the AMI copy ami-c0ffee1" <<< "$RUN_OUT"; report "...it says it reuses it" $?
holds [ "$(copy_events deregister-image)" -eq 1 ] && holds [ ! -e "$KEPT/spot/ami-copy" ] && holds copy_gone
report "...and now that the frames are home the copy is deleted" $?

# a recorded copy that AWS no longer knows is cleared and copied again
reset_fake
mkdir -p "$TEST_DIR/stale/spot"
printf 'ami=ami-dead1\nregion=eu-west-3\nsnapshots=\nsource_ami=ami-01deaa78f9f013083\nsource_region=eu-central-1\nrun_id=old\n' > "$TEST_DIR/stale/spot/ami-copy"
printf 'region=eu-west-3\nzones=\nprofile=\n' > "$TEST_DIR/stale/spot/target"
run_spot "$TEST_DIR/stale" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a recorded copy that is gone from AWS: exit 0" "$RC" 0
expect_equal "...a new copy is made, the first is not used" "$(copy_events copy-image) $(launches_with "--ami-id ami-dead1")" "1 0"

# the copy is not ready in time: the run fails, the copy is recorded from the start and kept; waiting is bounded
reset_fake
echo 1000 > "$FAKE_DIR/ami_pending_polls"
SLOWCOPY="$TEST_DIR/slowcopy"
AMI_COPY_TIMEOUT_SECONDS=2 run_spot "$SLOWCOPY" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "an AMI copy that stays pending past the bound: exit 1" "$RC" 1
grep -qF "still 'pending'" <<< "$RUN_OUT" && grep -qF "it is kept" <<< "$RUN_OUT"; report "...it says so and that the copy is kept" $?
holds [ "$(events launch)" -eq 0 ]; report "...nothing was launched" $?
grep -qF "ami=ami-c0ffee1" "$SLOWCOPY/spot/ami-copy" && grep -qF "snapshots=snap-c0ffee1" "$SLOWCOPY/spot/ami-copy"; report "...spot/ami-copy has the copy's ids" $?
echo 0 > "$FAKE_DIR/amis/ami-c0ffee1/pending_left"
: > "$FAKE_DIR/events"
run_spot "$SLOWCOPY" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "the same command once the copy is available: exit 0" "$RC" 0
expect_equal "...it reused the copy (no second copy-image) and deleted it afterwards" "$(copy_events copy-image) $(copy_events deregister-image)" "0 1"
reset_fake
echo 2 > "$FAKE_DIR/ami_pending_polls"
run_spot "$TEST_DIR/pending" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "an AMI copy that is pending for two polls: exit 0" "$RC" 0
holds [ "$(polls_before_first_launch)" -eq 3 ]; report "...nothing was launched before it was available (3 polls)" $?
reset_fake
touch "$FAKE_DIR/ami_failed"
run_spot "$TEST_DIR/failedcopy" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "an AMI copy that fails: exit 1, nothing launched" "$RC $(events launch)" "1 0"
grep -qF "is 'failed'" <<< "$RUN_OUT"; report "...it says so" $?
reset_fake
touch "$FAKE_DIR/ami_copy_fails"
run_spot "$TEST_DIR/nocopy" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "copy-image refused: exit 1, nothing launched, no record" "$RC $(events launch) $([ -e "$TEST_DIR/nocopy/spot/ami-copy" ] && echo record)" "1 0 "
grep -qF "copying the AMI failed" <<< "$RUN_OUT" && grep -qF "A copy may still exist" <<< "$RUN_OUT" \
    && grep -qF "Name=tag:MengerRun,Values=$(tail -n 1 "$TEST_DIR/nocopy/spot/run-ids")" <<< "$RUN_OUT"
report "...it says so, that a copy may still exist, and how to look for it by the run's tag" $?

# an instance that cannot be verified gone keeps the copy even with every frame home
reset_fake
touch "$FAKE_DIR/fail_terminate"
UNVERIFIED="$TEST_DIR/unverified"
run_spot "$UNVERIFIED" --instances 2 --region eu-west-3 --max-attempts 1 --keep-ami-copy-days 0
expect_equal "terminations fail: exit 1" "$RC" 1
holds [ "$(copy_events deregister-image)" -eq 0 ] && holds copy_exists && holds [ -s "$UNVERIFIED/spot/ami-copy" ]
report "...the copy is kept, not deregistered" $?
run_reap "$UNVERIFIED"
expect_equal "--reap while the termination still fails: exit 1" "$RC" 1
holds [ "$(deletions)" = "0 0" ] && holds copy_exists && holds [ -s "$UNVERIFIED/spot/ami-copy" ] && grep -qF "not verified gone" <<< "$RUN_OUT"
report "...the copy is kept (the instances are not verified gone), and it says why" $?
rm -f "$FAKE_DIR/fail_terminate"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$UNVERIFIED" > /dev/null 2>&1
expect_equal "--reap after it: exit 0" "$?" 0
holds copy_gone; report "...it ended the instances and deleted the copy" $?

# --reap deletes a recorded copy
reset_fake
echo "1.400000" > "$FAKE_DIR/error_at"
REAPED="$TEST_DIR/reaped"
run_spot "$REAPED" --instances 2 --region eu-west-3 --max-attempts 1 --aws-profile prof4 --keep-ami-copy-days 0
holds copy_exists; report "a run that left a copy behind (setup)" $?
grep -qF "aws ec2 deregister-image --region eu-west-3 --profile prof4 --image-id ami-c0ffee1 ; aws ec2 delete-snapshot --region eu-west-3 --profile prof4 --snapshot-id snap-c0ffee1" <<< "$RUN_OUT"
report "...its by-hand commands carry the run's --profile" $?
: > "$FAKE_DIR/events"
RUN_OUT="$(SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$REAPED" 2>&1)"
expect_equal "--reap: exit 0" "$?" 0
expect_equal "...it deregistered the copy and deleted its snapshot" "$(copy_events deregister-image) $(copy_events delete-snapshot)" "1 1"
holds copy_gone && holds [ ! -e "$REAPED/spot/ami-copy" ]; report "...both are gone, verified, and the record is removed" $?
grep -qF "verified gone" <<< "$RUN_OUT"; report "...it says so" $?
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$REAPED" > /dev/null 2>&1
expect_equal "...a second --reap has nothing left to delete: exit 0" "$?" 0

# the guard: an id of the registry in spot/ami-copy is refused, nothing is deleted
guarded_reap() { # guarded_reap <dir> <ami> <snapshots>: a record naming these ids (and an AMI of its own, ami-c0ffee7), then --reap
    reset_fake
    fake_copy ami-c0ffee7 snap-c0ffee7 eu-central-1 x
    write_record "$1" "$2" eu-central-1 "$3" x
    run_reap "$1"
}
guard_held() { # the run refused, deleted nothing and kept the record
    [ "$RC" -eq 1 ] && grep -qF "REFUSED" <<< "$RUN_OUT" && [ "$(copy_events deregister-image) $(copy_events delete-snapshot)" = "0 0" ] && [ -s "$1/spot/ami-copy" ]
}
guarded_reap "$TEST_DIR/guard1" ami-01deaa78f9f013083 snap-c0ffee7
holds guard_held "$TEST_DIR/guard1"; report "the guard: a recorded AMI that is the project's is refused, nothing is deleted" $?
guarded_reap "$TEST_DIR/guard2" ami-c0ffee7 snap-0744e2682a8089336
holds guard_held "$TEST_DIR/guard2"; report "the guard: the project's snapshot among the recorded ones is refused" $?
guarded_reap "$TEST_DIR/guard3" ami-c0ffee7 snap-e0e1
holds guard_held "$TEST_DIR/guard3"; report "the guard: a snapshot of another registry AMI (found by asking AWS) is refused" $?
guarded_reap "$TEST_DIR/guard4" ami-0e1e5101 snap-c0ffee7
holds guard_held "$TEST_DIR/guard4"; report "the guard: any AMI of the registry is refused" $?
AMI_REGISTRY=/nonexistent/registry.tsv guarded_reap "$TEST_DIR/guard5" ami-01deaa78f9f013083 snap-c0ffee7
holds guard_held "$TEST_DIR/guard5"; report "the guard holds without a registry file: the project's AMI is named in the code" $?
guarded_reap "$TEST_DIR/ok" ami-c0ffee7 snap-c0ffee7
expect_equal "the guard does not stand in the way of an AMI of its own: exit" "$RC" 0
holds [ "$(copy_events deregister-image) $(copy_events delete-snapshot)" = "1 1" ]; report "...which is deleted" $?

# stderr next to a good answer is not part of it: a warning must not hide the id of a copy that was made
reset_fake
touch "$FAKE_DIR/aws_stderr_noise"
run_spot "$TEST_DIR/noisy-ami" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a warning on stderr with every AMI call: exit 0" "$RC" 0
expect_equal "...one copy, deleted afterwards (the answers were read from stdout alone)" "$(copy_events copy-image) $(deletions)" "1 1 1"
holds copy_gone && grep -qF "urllib3 noise" "$TEST_DIR/noisy-ami/spot/ami-aws.log"; report "...the warnings are in spot/ami-aws.log" $?

# describe calls right after copy-image may not know the copy yet: that is waited out, not "gone"
reset_fake
echo 3 > "$FAKE_DIR/ami_notfound_polls"
run_spot "$TEST_DIR/hidden-ami" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "NotFound for the first describe calls after copy-image: exit 0" "$RC" 0
expect_equal "...one copy, used and deleted" "$(copy_events copy-image) $(deletions)" "1 1 1"
# a rerun that still gets NotFound for a young record neither clears it nor copies again
reset_fake
YOUNG="$TEST_DIR/young"
mkdir -p "$YOUNG/spot"
printf 'region=eu-west-3\nzones=\nprofile=\ninstance_type=g4dn.xlarge\nmax_price=0.5\n' > "$YOUNG/spot/target"
write_record "$YOUNG" ami-c0ffeed eu-west-3 "" run9 "$(date +%s)"
run_spot "$YOUNG" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a record made seconds ago that AWS does not show yet: exit 1" "$RC" 1
grep -qF "does not show it yet" <<< "$RUN_OUT" && holds [ "$(copy_events copy-image) $(deletions)" = "0 0 0" ] && grep -qF "ami=ami-c0ffeed" "$YOUNG/spot/ami-copy"
report "...it is kept, nothing is copied or deleted, and it says so" $?

# the tags are given to copy-image: a copy-image that refuses them makes no copy, and the run says so
reset_fake
touch "$FAKE_DIR/ami_copy_tag_fails"
run_spot "$TEST_DIR/tagfail" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "copy-image refuses its tag specifications: exit 1, nothing launched" "$RC $(events launch)" "1 0"
grep -qF "copying the AMI failed" <<< "$RUN_OUT" && holds [ ! -e "$TEST_DIR/tagfail/spot/ami-copy" ] && holds [ "$(copy_events create-tags)" -eq 0 ]
report "...no record, no create-tags call, the error is shown" $?

# delete-snapshot answers errors for a while: tried again; if it never works the record stays and a --reap finishes it
reset_fake
echo 2 > "$FAKE_DIR/delete_snapshot_fails"
run_spot "$TEST_DIR/flaky-delete" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "delete-snapshot fails twice: exit 0" "$RC" 0
expect_equal "...it was tried three times, and the copy is gone" "$(copy_events delete-snapshot)" 3
holds copy_gone; report "...the AMI and the snapshot are gone" $?
reset_fake
echo always > "$FAKE_DIR/delete_snapshot_fails"
STUCK="$TEST_DIR/stuck-delete"
run_spot "$STUCK" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "delete-snapshot never works: exit 1" "$RC" 1
grep -qF "still exist in eu-west-3; do it by hand: aws ec2 deregister-image" <<< "$RUN_OUT" && holds [ -s "$STUCK/spot/ami-copy" ] && holds [ -e "$FAKE_DIR/snapshots/snap-c0ffee1" ]
report "...the record stays, the snapshot is still there, the by-hand commands are given" $?
rm -f "$FAKE_DIR/delete_snapshot_fails"
run_reap "$STUCK"
expect_equal "--reap after it (the AMI is gone, the snapshot is not): exit 0" "$RC" 0
holds copy_gone && holds [ ! -e "$STUCK/spot/ami-copy" ]; report "...the snapshot is deleted (it is the copy's by its description)" $?

# a record whose copy AWS lists but failed: deleted, copied again
reset_fake
fake_copy ami-c0ffee3 snap-c0ffee3 eu-west-3 r3
touch "$FAKE_DIR/ami_failed"
mkdir -p "$TEST_DIR/failed-record/spot"
printf 'region=eu-west-3\nzones=\nprofile=\ninstance_type=g4dn.xlarge\nmax_price=0.5\n' > "$TEST_DIR/failed-record/spot/target"
write_record "$TEST_DIR/failed-record" ami-c0ffee3 eu-west-3 snap-c0ffee3 r3
run_spot "$TEST_DIR/failed-record" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
grep -qF "failed; deleting it and copying again" <<< "$RUN_OUT" && holds [ "$(copy_events copy-image) $(copy_events deregister-image)" = "1 1" ] && holds [ ! -d "$FAKE_DIR/amis/ami-c0ffee3" ]
report "a recorded copy in state failed is deleted and copied again" $?

# the allow-list: only what this script made is deleted, whatever spot/ami-copy says
expect_refused() { # expect_refused <description> <out dir>: exit 1, a refusal, nothing deleted, the record kept
    local status=0
    [ "$RC" -eq 1 ] && grep -qF "REFUSED" <<< "$RUN_OUT" && [ "$(deletions)" = "0 0" ] && [ -s "$2/spot/ami-copy" ] || status=1
    report "$1" "$status"
}
reset_fake
fake_copy ami-c0ffeea snap-c0ffeea eu-west-3 other someones-ami none
write_record "$TEST_DIR/foreign1" ami-c0ffeea eu-west-3 snap-c0ffeea other
run_reap "$TEST_DIR/foreign1"
expect_refused "the allow-list: an AMI that is not named and tagged as a copy is refused" "$TEST_DIR/foreign1"
reset_fake
fake_copy ami-c0ffeea snap-c0ffeea eu-west-3 other menger-ami-copy-other false
write_record "$TEST_DIR/foreign2" ami-c0ffeea eu-west-3 snap-c0ffeea other
run_reap "$TEST_DIR/foreign2"
expect_refused "...an AMI with the copy's name but without the temporary-copy tag is refused" "$TEST_DIR/foreign2"
reset_fake
fake_copy ami-c0ffeea snap-c0ffeea eu-west-3 run-a
write_record "$TEST_DIR/foreign3" ami-c0ffeea eu-west-3 snap-c0ffeea run-b
run_reap "$TEST_DIR/foreign3"
expect_refused "...an AMI whose MengerRun is not the record's run is refused" "$TEST_DIR/foreign3"
reset_fake
write_record "$TEST_DIR/foreign4" ami-c0ffeeb eu-west-3 snap-c0ffeeb run-b   # the AMI is gone; the snapshot is somebody's
mkdir -p "$FAKE_DIR/snapshots"; printf 'eu-west-3\nCreated by CreateImage(i-0123) for ami-0123\n' > "$FAKE_DIR/snapshots/snap-c0ffeeb"
run_reap "$TEST_DIR/foreign4"
expect_refused "...a snapshot that does not belong to the copy (AMI gone, another description) is refused" "$TEST_DIR/foreign4"
holds [ -e "$FAKE_DIR/snapshots/snap-c0ffeeb" ]; report "...and it is still there" $?
reset_fake
write_record "$TEST_DIR/foreign5" ami-c0ffeeb eu-west-3 '*' run-b
run_reap "$TEST_DIR/foreign5"
expect_refused "...an id that is not a snapshot id (a glob) is refused" "$TEST_DIR/foreign5"
reset_fake
write_record "$TEST_DIR/foreign6" 'ami-zzz' eu-west-3 snap-c0ffeeb run-b
run_reap "$TEST_DIR/foreign6"
expect_refused "...an id that is not an AMI id is refused" "$TEST_DIR/foreign6"
reset_fake
fake_copy ami-c0ffeeb snap-c0ffeeb eu-west-3 run-b
fake_copy ami-c0ffeec snap-c0ffeec eu-west-3 run-c
write_record "$TEST_DIR/foreign7" ami-c0ffeeb eu-west-3 snap-c0ffeec run-b   # the record names another copy's snapshot
run_reap "$TEST_DIR/foreign7"
expect_refused "...a snapshot of another AMI in the record of an existing AMI is refused" "$TEST_DIR/foreign7"
holds [ -e "$FAKE_DIR/snapshots/snap-c0ffeec" ] && holds [ -e "$FAKE_DIR/snapshots/snap-c0ffeeb" ]; report "...both snapshots are still there" $?

# more of the allow-list, and the guards before a copy is used (second review)
reset_fake
fake_copy ami-c0ffeea snap-c0ffeea eu-west-3 run-a someones-ami true
write_record "$TEST_DIR/foreign8" ami-c0ffeea eu-west-3 snap-c0ffeea run-a
run_reap "$TEST_DIR/foreign8"
expect_refused "...an AMI with the temporary-copy tag and the run, but another name, is refused" "$TEST_DIR/foreign8"
reset_fake
fake_copy ami-c0ffeea snap-c0ffeea eu-west-3 other someones-ami none
write_record "$TEST_DIR/foreign9" ami-c0ffeea eu-west-3 "" other
run_reap "$TEST_DIR/foreign9"
expect_refused "...a foreign AMI whose snapshots the record lacks: refused" "$TEST_DIR/foreign9"
grep -qx "snapshots=" "$TEST_DIR/foreign9/spot/ami-copy"; report "...and its snapshot ids were not written into the record before the refusal" $?
# the guard reads the script's own registry, an AMI_REGISTRY can only add to it
GUARDCOPY="$TEST_DIR/guardcopy"
mkdir -p "$GUARDCOPY"; cp "$SCRIPTS/render-cycle-spot.sh" "$GUARDCOPY/"; cp -r "$SCRIPTS/lib" "$GUARDCOPY/"
cp "$TEST_DIR/registry.tsv" "$GUARDCOPY/ami-registry.tsv"
printf 'eu-central-1\tami-01deaa78f9f013083\tproject\t2026-11-28T19:18:04Z\n' > "$TEST_DIR/central-only.tsv"
reset_fake
fake_copy ami-c0ffee7 snap-e0e1 eu-central-1 x
write_record "$TEST_DIR/guard7" ami-c0ffee7 eu-central-1 snap-e0e1 x
RUN_OUT="$(AMI_REGISTRY="$TEST_DIR/central-only.tsv" SPOT_LAUNCHER="$FAKE_SPOT" "$GUARDCOPY/render-cycle-spot.sh" --reap --out "$TEST_DIR/guard7" 2>&1)"; RC=$?
holds guard_held "$TEST_DIR/guard7"; report "the guard: a snapshot of a row of the script's own registry is protected although AMI_REGISTRY names other rows" $?
# a record that is not a copy of this script is not used for the launches either
reset_fake
fake_copy ami-c0ffeea snap-c0ffeea eu-west-3 other someones-ami none
write_record "$TEST_DIR/reuse-foreign" ami-c0ffeea eu-west-3 snap-c0ffeea other "$(date +%s)"
echo seen=true >> "$TEST_DIR/reuse-foreign/spot/ami-copy"
printf 'region=eu-west-3\nzones=\nprofile=\ninstance_type=g4dn.xlarge\nmax_price=0.5\n' > "$TEST_DIR/reuse-foreign/spot/target"
run_spot "$TEST_DIR/reuse-foreign" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a recorded AMI that is not a copy of this script: exit 1, nothing launched or copied" "$RC $(events launch) $(copy_events copy-image)" "1 0 0"
grep -qF "REFUSED" <<< "$RUN_OUT" && holds [ "$(deletions)" = "0 0" ]; report "...it says why, and deleted nothing" $?
# a copy found by its tags that fails the checks is not used (here: it has a snapshot of the registry)
reset_fake
fake_copy ami-c0ffeed snap-0744e2682a8089336 eu-west-3 r7 menger-ami-copy-r7 true ami-01deaa78f9f013083
run_spot "$TEST_DIR/found-foreign" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a tagged copy that holds the registry's snapshot is found: exit 0" "$RC" 0
expect_equal "...it is not used: a copy is made and used, the other is left alone" \
    "$(copy_events copy-image) $(launches_with "--ami-id ami-c0ffee1") $([ -d "$FAKE_DIR/amis/ami-c0ffeed" ] && echo left)" "1 2 left"
# a record that was seen and is gone is cleared at once, even though it is young
reset_fake
mkdir -p "$TEST_DIR/seen-gone/spot"
printf 'region=eu-west-3\nzones=\nprofile=\ninstance_type=g4dn.xlarge\nmax_price=0.5\n' > "$TEST_DIR/seen-gone/spot/target"
write_record "$TEST_DIR/seen-gone" ami-c0ffeee eu-west-3 "" run8 "$(date +%s)"
echo seen=true >> "$TEST_DIR/seen-gone/spot/ami-copy"
run_spot "$TEST_DIR/seen-gone" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a young record that AWS showed once and no longer knows: exit 0" "$RC" 0
expect_equal "...it is cleared and a new copy is made" "$(copy_events copy-image)" 1

# the guard fails closed: when the registry's snapshots cannot be looked up, nothing is deleted
reset_fake
fake_copy ami-c0ffee7 snap-c0ffee7 eu-central-1 x
write_record "$TEST_DIR/guard6" ami-c0ffee7 eu-central-1 snap-c0ffee7 x
touch "$FAKE_DIR/aws_registry_lookup_fails"
run_reap "$TEST_DIR/guard6"
holds guard_held "$TEST_DIR/guard6"; report "the guard: a failing lookup of a registry AMI's snapshots refuses the deletion" $?

# the snapshots the record does not have yet are looked up before the AMI goes
reset_fake
fake_copy ami-c0ffee3 snap-c0ffee3 eu-west-3 r3
write_record "$TEST_DIR/norefresh" ami-c0ffee3 eu-west-3 "" r3
run_reap "$TEST_DIR/norefresh"
expect_equal "a copy whose snapshots were never recorded: --reap: exit 0" "$RC" 0
copy_gone_3() { [ ! -d "$FAKE_DIR/amis/ami-c0ffee3" ] && [ ! -e "$FAKE_DIR/snapshots/snap-c0ffee3" ]; }
holds copy_gone_3; report "...its snapshot is deleted too, not left behind" $?

# --deadman-test never settles a copy recorded in its --out
reset_fake
echo terminated > "$FAKE_DIR/aws_state"
fake_copy ami-c0ffee1 snap-c0ffee1 eu-west-3 d1
write_record "$TEST_DIR/deadman-copy" ami-c0ffee1 eu-west-3 snap-c0ffee1 d1
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --deadman-test 1 --out "$TEST_DIR/deadman-copy" > /dev/null 2>&1
expect_equal "--deadman-test in an --out with a recorded copy: exit 0" "$?" 0
holds [ "$(deletions)" = "0 0" ] && holds copy_exists; report "...the copy is not touched" $?

# settle_ami_copy, gate by gate: the copy goes only when every gate is clean
settle_case() { # settle_case <name> <backstop status> [setup function]: a finished out dir with a recorded copy
    reset_fake
    fake_copy ami-c0ffee5 snap-c0ffee5 eu-west-3 run5
    KEEP_AMI_COPY_DAYS=0; AMI_SCHEDULE_FAILED=false   # these settle the script-side deletion: the gates
    SETTLE_DIR="$TEST_DIR/settle-$1"
    mkdir -p "$SETTLE_DIR/frames"
    write_record "$SETTLE_DIR" ami-c0ffee5 eu-west-3 snap-c0ffee5 run5
    for i in 0 1; do cp "$FAKE_DIR/base.png" "$(printf '%s/frames/f_%05d.png' "$SETTLE_DIR" "$i")"; done
    OUT_DIR="$SETTLE_DIR"; RUN_LOG="$SETTLE_DIR/spot/run.log"; TOTAL_FRAMES=2
    [ -z "${3:-}" ] || "$3"
    settle_ami_copy "$2" > "$SETTLE_DIR/out" 2>&1
    SETTLE_RC=$?
}
mark_terminate_failed() { : > "$SETTLE_DIR/spot/terminate_failed"; }
mark_stranded() { echo i-1 > "$SETTLE_DIR/spot/part_0.stranded"; }
drop_frame() { rm -f "$SETTLE_DIR/frames/f_00001.png"; }
settle_kept() { # the copy stays, the output says it is kept
    [ "$SETTLE_RC" -eq 0 ] && [ "$(deletions)" = "0 0" ] && [ -s "$SETTLE_DIR/spot/ami-copy" ] && grep -qF "is kept" "$SETTLE_DIR/out"
}
settle_case clean 0
holds [ "$SETTLE_RC" -eq 0 ] && holds [ "$(deletions)" = "1 1" ] && holds [ ! -e "$SETTLE_DIR/spot/ami-copy" ]
report "settle: every gate clean: the copy is deleted" $?
settle_case leftovers 1
holds settle_kept; report "settle: the AWS-side check found leftovers (1): the copy is kept" $?
settle_case unknown 2
holds settle_kept; report "settle: the AWS-side check could not answer (2): the copy is kept" $?
settle_case termination 0 mark_terminate_failed
holds settle_kept; report "settle: a termination failed: the copy is kept" $?
settle_case stranded 0 mark_stranded
holds settle_kept; report "settle: frames stranded on an instance: the copy is kept" $?
settle_case missing 0 drop_frame
holds settle_kept; report "settle: a frame is missing: the copy is kept" $?
unset TOTAL_FRAMES

# ---- the expiry: the copy is kept after the render and deleted by EventBridge Scheduler ----

DAY=86400
SCHED_DIR="$FAKE_DIR/schedules/eu-west-3"
sched_calls() { local n; n="$(grep -c "^aws scheduler $1 " "$FAKE_DIR/events" 2> /dev/null)"; echo "${n:-0}"; }
sched_expr() { cat "$SCHED_DIR/menger-ami-copy-$1/expr" 2> /dev/null; }   # sched_expr <ami or snapshot id>
at_text() { echo "at($(date -u -d "@$1" +%Y-%m-%dT%H:%M:%S))"; }
day_text() { date -u -d "@$1" +%Y-%m-%d; }
no_schedules() { [ -z "$(ls "$SCHED_DIR" 2> /dev/null)" ]; }
T0="$(date -u -d 2026-12-10T10:00:00Z +%s)"
ROLE_ARN="arn:aws:iam::123456789012:role/menger-ami-copy-expiry"

expect_usage_error "--keep-ami-copy-days x" "--keep-ami-copy-days must be a number of days" --out "$TEST_DIR/o" --seconds 4 --keep-ami-copy-days x

# a new copy: its schedules exist before the render starts, and move to the end of the render + 14 days
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo $((DAY + DAY / 10)) > "$FAKE_DIR/clock_advance"
KEEP="$TEST_DIR/keep"
run_spot "$KEEP" --instances 2 --region eu-west-3
expect_equal "a run in eu-west-3 with the default 14 days: exit 0" "$RC" 0
CLOCK_END="$(cat "$SPOT_NOW_FILE")"
expect_equal "...(setup: each of the 20 chunks moved the clock, no update was lost)" "$CLOCK_END" "$((T0 + 20 * (DAY + DAY / 10)))"
first_create="$(grep -n '^aws scheduler create-schedule' "$FAKE_DIR/events" | head -n 1 | cut -d: -f1)"
snapshot_create="$(grep -n '^aws scheduler create-schedule.*menger-ami-copy-snap-c0ffee1' "$FAKE_DIR/events" | head -n 1 | cut -d: -f1)"
holds [ "$first_create" -lt "$(event_line '^launch ')" ] && holds [ -n "$snapshot_create" ] && holds [ "$snapshot_create" -lt "$(event_line '^launch ')" ]
report "...the AMI's and the snapshot's schedules were made before the first launch" $?
sed -n "${first_create}p" "$FAKE_DIR/events" | grep -qF -- "--region eu-west-3 --name menger-ami-copy-ami-c0ffee1 --schedule-expression $(at_text $((T0 + 14 * DAY))) --schedule-expression-timezone UTC --flexible-time-window Mode=OFF --action-after-completion DELETE"
report "...the first at now + 14 days, one-time, UTC, deleting itself after it ran" $?
sed -n "${snapshot_create}p" "$FAKE_DIR/events" | grep -qF -- "--schedule-expression $(at_text $((T0 + 14 * DAY + 3600)))"
report "...the snapshot's an hour later" $?
holds [ "$(sched_calls update-schedule)" -ge 2 ] && holds [ "$(grep -n '^aws scheduler update-schedule' "$FAKE_DIR/events" | head -n 1 | cut -d: -f1)" -lt "$(event_line '^launch ')" ]
report "...the schedules were moved again when the run started (before the first launch)" $?
expect_equal "...at the end both are at the end of the render + 14 days (the AMI)" "$(sched_expr ami-c0ffee1)" "$(at_text $((CLOCK_END + 14 * DAY)))"
expect_equal "...(the snapshot, an hour later)" "$(sched_expr snap-c0ffee1)" "$(at_text $((CLOCK_END + 14 * DAY + 3600)))"
grep -qF "\"Arn\":\"arn:aws:scheduler:::aws-sdk:ec2:deregisterImage\",\"RoleArn\":\"$ROLE_ARN\",\"Input\":\"{\\\"ImageId\\\":\\\"ami-c0ffee1\\\"}\"" "$SCHED_DIR/menger-ami-copy-ami-c0ffee1/target" \
    && grep -qF "\"Arn\":\"arn:aws:scheduler:::aws-sdk:ec2:deleteSnapshot\",\"RoleArn\":\"$ROLE_ARN\",\"Input\":\"{\\\"SnapshotId\\\":\\\"snap-c0ffee1\\\"}\"" "$SCHED_DIR/menger-ami-copy-snap-c0ffee1/target"
report "...with the right aws-sdk calls, inputs and the role (the account id asked of STS)" $?
grep -q "^aws ec2 copy-image.*Key=DeleteAfter,Value=$(day_text $((T0 + 14 * DAY)))" "$FAKE_DIR/events"; report "...the copy was tagged DeleteAfter at creation" $?
grep '^aws ec2 create-tags' "$FAKE_DIR/events" | tail -n 1 | grep -qF -- "--resources ami-c0ffee1 snap-c0ffee1 --tags Key=DeleteAfter,Value=$(day_text $((CLOCK_END + 14 * DAY)))"
report "...and the tag moved with the schedules" $?
expect_equal "...nothing was deleted, the copy stays" "$(deletions) $(sched_calls delete-schedule)" "0 0 0"
holds copy_exists && grep -qF "schedules=menger-ami-copy-ami-c0ffee1,menger-ami-copy-snap-c0ffee1" "$KEEP/spot/ami-copy"; report "...the record names the schedules" $?
grep -qF "kept until $(day_text $((CLOCK_END + 14 * DAY)))" <<< "$RUN_OUT" && grep -qF 'about $0.044 a day' <<< "$RUN_OUT" \
    && grep -qF -- "--reap --keep-ami-copy-days 0 --out $KEEP" <<< "$RUN_OUT" && grep -qF "aws scheduler delete-schedule --region eu-west-3 --name menger-ami-copy-ami-c0ffee1" <<< "$RUN_OUT"
report "...the output has the date, the cost per day, how to delete it earlier and the by-hand commands (schedules included)" $?

# --keep-ami-copy-days 0 as before: deleted after the render, and its schedules with it
: > "$FAKE_DIR/events"
run_spot "$KEEP" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "the same --out with --keep-ami-copy-days 0 (not refused): exit 0" "$RC" 0
expect_equal "...the copy and its two schedules are deleted" "$(deletions) $(sched_calls delete-schedule)" "1 1 2"
holds copy_gone && holds no_schedules && holds [ ! -e "$KEEP/spot/ami-copy" ]; report "...AMI, snapshot, schedules and record are gone" $?
reset_fake
run_spot "$TEST_DIR/keep0" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a new copy with --keep-ami-copy-days 0: exit 0" "$RC" 0
expect_equal "...no schedule made, read or moved, no DeleteAfter tag, the copy deleted after the render (and its schedule names tried, none exists)" \
    "$(grep '^aws scheduler' "$FAKE_DIR/events" | grep -vc 'delete-schedule') $(grep -c 'DeleteAfter' "$FAKE_DIR/events") $(deletions) $(sched_calls delete-schedule)" "0 0 1 1 2"

# the snapshot's schedule is made as soon as its id is known (the first look at the copy), the AMI's right after copy-image
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo 8 > "$FAKE_DIR/ami_pending_polls"
run_spot "$TEST_DIR/keep-pending" --instances 2 --region eu-west-3
first_refresh="$(grep -n 'describe-images --region eu-west-3 --image-ids ami-c0ffee1 .*BlockDeviceMappings' "$FAKE_DIR/events" | head -n 1 | cut -d: -f1)"   # the first look at the copy while waiting
snapshot_create="$(grep -n '^aws scheduler create-schedule.*menger-ami-copy-snap-c0ffee1' "$FAKE_DIR/events" | head -n 1 | cut -d: -f1)"
ami_create="$(grep -n '^aws scheduler create-schedule.*menger-ami-copy-ami-c0ffee1' "$FAKE_DIR/events" | head -n 1 | cut -d: -f1)"
polls_after="$(awk -v from="$snapshot_create" '/^launch /{ exit } NR > from && /describe-images --region eu-west-3 --image-ids ami-c0ffee1 .*State/{ n++ } END { print n + 0 }' "$FAKE_DIR/events")"
holds [ -n "$snapshot_create" ] && holds [ "$polls_after" -ge 3 ]
report "a copy that stays pending for a while: the snapshot's schedule is made at the first look at it, not when the wait ends (the copy was looked at $polls_after times after)" $?
holds [ -n "$ami_create" ] && holds [ "$ami_create" -lt "$first_refresh" ]
report "...and the AMI's right after copy-image, before the first look at the copy (an abandoned run leaves no orphan)" $?

# no schedule: never keep a copy without one: it is deleted after the render, complete or not
for failure in scheduler_role_missing scheduler_create_fails scheduler_get_wrong scheduler_get_wrong_role scheduler_get_wrong_input; do
    reset_fake
    touch "$FAKE_DIR/$failure"
    run_spot "$TEST_DIR/noschedule-$failure" --instances 2 --region eu-west-3
    expect_equal "$failure: the run still ends well: exit 0" "$RC" 0
    grep -qF "verified deletion schedule" <<< "$RUN_OUT" && grep -qF "the copy is deleted right after the render" <<< "$RUN_OUT"; report "...it says so loudly" $?
    case "$failure" in scheduler_get_wrong*) grep -qF "AWS shows the schedule as" <<< "$RUN_OUT" && grep -qF "was set" <<< "$RUN_OUT"; report "...and what differed" $? ;; esac
    holds [ "$(deletions)" = "1 1" ] && holds copy_gone && holds no_schedules; report "...and the copy is deleted after the render (no schedule is left either)" $?
done
reset_fake
touch "$FAKE_DIR/scheduler_role_missing" "$FAKE_DIR/error_at"; echo "1.400000" > "$FAKE_DIR/error_at"
run_spot "$TEST_DIR/noschedule-incomplete" --instances 2 --region eu-west-3 --max-attempts 1
expect_equal "no schedule and a chunk that fails: exit 1" "$RC" 1
holds [ "$(deletions)" = "1 1" ] && holds [ ! -e "$TEST_DIR/noschedule-incomplete/spot/ami-copy" ]; report "...the copy is deleted all the same, not kept without a schedule" $?

# a second run into another --out in the same region reuses the copy, and moves its schedules
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo "$DAY" > "$FAKE_DIR/clock_advance"
run_spot "$TEST_DIR/first-out" --instances 2 --region eu-west-3
T1=$((T0 + 30 * DAY)); echo "$T1" > "$SPOT_NOW_FILE"; rm -f "$FAKE_DIR/clock_advance"
: > "$FAKE_DIR/events"
run_spot "$TEST_DIR/second-out" --instances 2 --region eu-west-3
expect_equal "a run into another --out, same region: exit 0" "$RC" 0
expect_equal "...no copy-image, every launch uses the first copy" "$(copy_events copy-image) $(launches_with "--ami-id ami-c0ffee1") $(events launch)" "0 2 2"
grep -qF "reusing the AMI copy ami-c0ffee1 of an earlier run" <<< "$RUN_OUT" && grep -qF "ami=ami-c0ffee1" "$TEST_DIR/second-out/spot/ami-copy"; report "...it says so and records it" $?
expect_equal "...its schedules were pushed to its clock + 14 days" "$(sched_expr ami-c0ffee1) $(sched_expr snap-c0ffee1)" "$(at_text $((T1 + 14 * DAY))) $(at_text $((T1 + 14 * DAY + 3600)))"
expect_equal "...nothing deleted" "$(deletions)" "0 0"
holds [ "$(grep -n '^aws scheduler update-schedule' "$FAKE_DIR/events" | head -n 1 | cut -d: -f1)" -lt "$(event_line '^launch ')" ]
report "...its schedules were moved when the run started, before the first launch" $?
# a copy of an older source AMI is not reused
reset_fake
fake_copy ami-c0ffee4 snap-c0ffee4 eu-west-3 old1 menger-ami-copy-old1 true ami-older
run_spot "$TEST_DIR/older-source" --instances 2 --region eu-west-3
expect_equal "an available copy of an older AMI is there: exit 0" "$RC" 0
expect_equal "...it is not reused: a copy is made, the launches use that, the older one is left to its own schedule" \
    "$(copy_events copy-image) $(launches_with "--ami-id ami-c0ffee1") $([ -d "$FAKE_DIR/amis/ami-c0ffee4" ] && echo older)" "1 2 older"

# --reap leaves a scheduled copy to its schedule, unless it is told --keep-ami-copy-days 0
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo "1.400000" > "$FAKE_DIR/error_at"
SCHEDULED="$TEST_DIR/scheduled"
run_spot "$SCHEDULED" --instances 2 --region eu-west-3 --max-attempts 1
expect_equal "an incomplete run with the default days: exit 1" "$RC" 1
holds copy_exists && holds [ -n "$(ls "$SCHED_DIR")" ]; report "...the copy is kept, with its schedules" $?
: > "$FAKE_DIR/events"
run_reap "$SCHEDULED"
expect_equal "--reap: exit 0" "$RC" 0
grep -qF "left to its schedule" <<< "$RUN_OUT" && grep -qF "deletes it on $(day_text $((T0 + 14 * DAY)))" <<< "$RUN_OUT" && grep -qF -- "--reap --keep-ami-copy-days 0" <<< "$RUN_OUT"
report "...it says the copy is left to its schedule, when it goes and how to delete it now" $?
holds [ "$(deletions)" = "0 0" ] && holds copy_exists && holds [ -s "$SCHEDULED/spot/ami-copy" ]; report "...nothing is deleted" $?
run_reap "$SCHEDULED" --keep-ami-copy-days 0
expect_equal "--reap --keep-ami-copy-days 0: exit 0" "$RC" 0
holds [ "$(deletions)" = "1 1" ] && holds copy_gone && holds no_schedules; report "...the copy and its schedules are deleted" $?

# the dry run: no scheduler call, no copy-image, no aws at all
reset_fake
run_spot "$TEST_DIR/dry-keep" --dry-run --region eu-west-3
grep -qF "kept 14 days after the last render, deleted by EventBridge Scheduler (role menger-ami-copy-expiry)" <<< "$RUN_OUT" && grep -qF 'about $0.044 a day' <<< "$RUN_OUT"
report "--dry-run: the plan says how long the copy is kept and who deletes it" $?
holds [ ! -e "$FAKE_DIR/events" ]; report "...it called no aws (no scheduler, no copy-image)" $?
run_spot "$TEST_DIR/dry-keep0" --dry-run --region eu-west-3 --keep-ami-copy-days 0
grep -qF "to eu-west-3, deleted after the render" <<< "$RUN_OUT"; report "--dry-run with --keep-ami-copy-days 0: deleted after the render" $?

# third review: any id without a verified schedule is the fallback, not only the AMI
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; touch "$FAKE_DIR/scheduler_snap_create_fails"
run_spot "$TEST_DIR/snap-create-fails" --instances 2 --region eu-west-3
expect_equal "the snapshot's schedule cannot be made (the AMI's can): exit 0" "$RC" 0
grep -qF "verified deletion schedule" <<< "$RUN_OUT" && ! grep -qF "kept until" <<< "$RUN_OUT"; report "...it says so, and nowhere that the copy is kept until a date" $?
holds [ "$(deletions)" = "1 1" ] && holds copy_gone && holds no_schedules; report "...the copy is deleted after the render, with its AMI schedule" $?
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo 1 > "$FAKE_DIR/scheduler_snap_updates_ok"
run_spot "$TEST_DIR/snap-update-fails" --instances 2 --region eu-west-3
expect_equal "the snapshot's schedule cannot be moved at the end of the run (the AMI's can): exit 0" "$RC" 0
grep -qF "verified deletion schedule" <<< "$RUN_OUT" && ! grep -qF "kept until" <<< "$RUN_OUT"; report "...it says so, and nowhere that the copy is kept until a date" $?
holds [ "$(deletions)" = "1 1" ] && holds copy_gone && holds no_schedules; report "...the copy is deleted after the render" $?
holds [ "$(sched_calls update-schedule)" -ge 3 ]; report "...(the first move, at the start, worked; the one at the end did not)" $?

# the AMI is moved after the snapshots, so that a failure never leaves it scheduled later than one of them
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo "$DAY" > "$FAKE_DIR/clock_advance"; echo 1 > "$FAKE_DIR/scheduler_snap_updates_ok"; touch "$FAKE_DIR/fail_terminate"
run_spot "$TEST_DIR/snap-first" --instances 2 --region eu-west-3 --max-attempts 1
expect_equal "the snapshot's schedule cannot be moved and the terminations fail (the copy stays): exit 1" "$RC $(deletions)" "1 0 0"
expect_equal "...the AMI's schedule stayed an hour before the snapshot's, it was not moved past it" \
    "$(sched_expr ami-c0ffee1)" "$(at_text $(($(date -u -d "$(sched_expr snap-c0ffee1 | sed 's/^at(//;s/)$//')Z" +%s) - 3600)))"

# the fallback deletes only once every instance is verified gone
fail_schedule() { AMI_SCHEDULE_FAILED=true; }
fail_and_terminate_failed() { AMI_SCHEDULE_FAILED=true; : > "$SETTLE_DIR/spot/terminate_failed"; }
fail_and_stranded() { AMI_SCHEDULE_FAILED=true; echo i-1 > "$SETTLE_DIR/spot/part_0.stranded"; }
settle_case fallback-clean 0 fail_schedule
holds [ "$SETTLE_RC" -eq 0 ] && holds [ "$(deletions)" = "1 1" ]; report "settle with a missing schedule, instances verified gone, a frame missing: the copy is deleted" $?
settle_case fallback-leftovers 1 fail_schedule
holds settle_kept && grep -qF "NO deletion schedule" "$SETTLE_DIR/out"; report "settle with a missing schedule, the AWS-side check found leftovers: the copy is kept, loudly" $?
settle_case fallback-termination 0 fail_and_terminate_failed
holds settle_kept; report "settle with a missing schedule, a termination failed: the copy is kept" $?
settle_case fallback-stranded 0 fail_and_stranded
holds settle_kept; report "settle with a missing schedule, frames stranded: the copy is kept" $?
KEEP_AMI_COPY_DAYS=14

# a run's schedules move to its end whether or not the render was complete and the instances verified gone
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo "$DAY" > "$FAKE_DIR/clock_advance"; echo "1.400000" > "$FAKE_DIR/error_at"
run_spot "$TEST_DIR/end-incomplete" --instances 2 --region eu-west-3 --max-attempts 1
expect_equal "an incomplete render: exit 1" "$RC" 1
expect_equal "...its schedules are moved to the end of the render + 14 days" "$(sched_expr ami-c0ffee1)" "$(at_text $(($(cat "$SPOT_NOW_FILE") + 14 * DAY)))"
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; echo "$DAY" > "$FAKE_DIR/clock_advance"; touch "$FAKE_DIR/fail_terminate"
run_spot "$TEST_DIR/end-unclean" --instances 2 --region eu-west-3 --max-attempts 1
expect_equal "terminations that fail: exit 1" "$RC" 1
expect_equal "...its schedules are moved to the end of the render + 14 days all the same" "$(sched_expr ami-c0ffee1)" "$(at_text $(($(cat "$SPOT_NOW_FILE") + 14 * DAY)))"
holds [ "$(deletions)" = "0 0" ]; report "...and the copy is not deleted" $?

# a tagged copy that is not available is not found; one that is, with --keep-ami-copy-days 0, goes with its schedules
reset_fake
fake_copy ami-c0ffeef snap-c0ffeef eu-west-3 r9 menger-ami-copy-r9 true ami-01deaa78f9f013083
echo 1 > "$FAKE_DIR/amis/ami-c0ffeef/pending_left"
run_spot "$TEST_DIR/found-pending" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a tagged copy that is still pending is there: exit 0" "$RC" 0
expect_equal "...it is not used: a copy is made and used" "$(copy_events copy-image) $(launches_with "--ami-id ami-c0ffee1")" "1 2"
reset_fake
run_spot "$TEST_DIR/by-tag-first" --instances 2 --region eu-west-3
mkdir -p "$TEST_DIR/by-tag-second"
run_spot "$TEST_DIR/by-tag-second" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a run with --keep-ami-copy-days 0 that finds a copy by its tags: exit 0" "$RC" 0
holds copy_gone && holds no_schedules; report "...it deletes the copy and the schedules another run made" $?

# the guards of push_schedules: a record edited to the registry's AMI gets no schedule
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"
EDITED="$TEST_DIR/edited"
run_spot "$EDITED" --instances 2 --region eu-west-3
write_record "$EDITED" ami-01deaa78f9f013083 eu-west-3 snap-0744e2682a8089336 x
: > "$FAKE_DIR/events"
run_spot "$EDITED" --instances 2 --region eu-west-3
grep -qF "REFUSED" <<< "$RUN_OUT" && holds [ "$(grep -c '^aws scheduler.*\(ami-01deaa78f9f013083\|snap-0744e2682a8089336\)' "$FAKE_DIR/events")" -eq 0 ] \
    && holds [ "$(grep -c '^aws ec2 create-tags.*\(ami-01deaa78f9f013083\|snap-0744e2682a8089336\)' "$FAKE_DIR/events")" -eq 0 ]
report "a record edited to the registry's AMI and snapshot, every frame home: refused, no schedule, no tag" $?
! grep -q "deregister-image --region eu-west-3 .*ami-01deaa78f9f013083" <<< "$RUN_OUT"; report "...and the output offers no command that would delete them" $?

# a recorded copy of another source AMI than the registry's newest is not used
reset_fake
fake_copy ami-c0ffee3 snap-c0ffee3 eu-west-3 r3
write_record "$TEST_DIR/old-source" ami-c0ffee3 eu-west-3 snap-c0ffee3 r3 "$(date +%s)"
sed -i 's/^source_ami=.*/source_ami=ami-older/' "$TEST_DIR/old-source/spot/ami-copy"
echo seen=true >> "$TEST_DIR/old-source/spot/ami-copy"
printf 'region=eu-west-3\nzones=\nprofile=\ninstance_type=g4dn.xlarge\nmax_price=0.5\n' > "$TEST_DIR/old-source/spot/target"
run_spot "$TEST_DIR/old-source" --instances 2 --region eu-west-3 --keep-ami-copy-days 0
expect_equal "a recorded copy of an older AMI: exit 1, nothing launched" "$RC $(events launch)" "1 0"
grep -qF "the registry's newest AMI is ami-01deaa78f9f013083" <<< "$RUN_OUT"; report "...it says why" $?

# the days: decimal, and not 1
run_spot "$TEST_DIR/days-014" --dry-run --region eu-west-3 --keep-ami-copy-days 014
grep -qF "kept 14 days after" <<< "$RUN_OUT"; report "--keep-ami-copy-days 014 is fourteen days" $?
run_spot "$TEST_DIR/days-08" --dry-run --region eu-west-3 --keep-ami-copy-days 08
grep -qF "kept 8 days after" <<< "$RUN_OUT"; report "--keep-ami-copy-days 08 is eight days (not an octal error)" $?
expect_usage_error "--keep-ami-copy-days 1" "--keep-ami-copy-days 1 is too short" --out "$TEST_DIR/o" --seconds 4 --keep-ami-copy-days 1
run_spot "$TEST_DIR/days-2" --dry-run --region eu-west-3 --keep-ami-copy-days 2
expect_equal "--keep-ami-copy-days 2 is accepted" "$RC" 0

# the cleanup trap's status must not leak into the lookups: a registry row of an AMI AWS does not know, in a run that ends with exit 1
printf '%s\neu-west-2\tami-0dead000\tgone\t2026-10-01T00:00:00Z\n' "$(cat "$TEST_DIR/registry.tsv")" > "$TEST_DIR/registry-dead.tsv"
reset_fake
touch "$FAKE_DIR/scheduler_role_missing"; echo "1.400000" > "$FAKE_DIR/error_at"
AMI_REGISTRY="$TEST_DIR/registry-dead.tsv" run_spot "$TEST_DIR/dead-row" --instances 2 --region eu-west-3 --max-attempts 1
expect_equal "a registry row whose AMI is unknown to AWS, an incomplete render, no schedule: exit 1" "$RC" 1
holds [ "$(deletions)" = "1 1" ] && holds copy_gone; report "...the copy is deleted (the lookup of that row is not taken for a failure in the exit trap)" $?

# fourth review: a guard lookup that fails is not a verdict about the record
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"; touch "$FAKE_DIR/aws_registry_lookup_fails"
run_spot "$TEST_DIR/lookup-fails" --instances 2 --region eu-west-3
grep -qF "verified deletion schedule" <<< "$RUN_OUT" && grep -qF "could not ask AWS" <<< "$RUN_OUT" && holds [ "$(sched_calls create-schedule)" -eq 0 ]
report "the checks before scheduling cannot ask AWS: the run's own copy counts as unscheduled, loudly, and gets no schedule" $?
grep -qF "aws ec2 deregister-image --region eu-west-3 --image-id ami-c0ffee1" <<< "$RUN_OUT" && ! grep -qF "(none:" <<< "$RUN_OUT"; report "...and the by-hand delete commands are printed for it" $?
holds copy_exists && holds [ "$(deletions)" = "0 0" ]; report "...the copy is kept (the deletion guard fails closed as well), nothing deleted" $?

# a copy found by tag whose push fails while the instances cannot be verified gone: --reap must not call it scheduled
reset_fake
echo "$T0" > "$SPOT_NOW_FILE"
run_spot "$TEST_DIR/found-first" --instances 2 --region eu-west-3
touch "$FAKE_DIR/scheduler_role_missing" "$FAKE_DIR/fail_terminate"
run_spot "$TEST_DIR/found-second" --instances 2 --region eu-west-3 --max-attempts 1
expect_equal "a found copy, no schedule can be made, the terminations fail: exit 1" "$RC" 1
grep -qx "ami=ami-c0ffee1" "$TEST_DIR/found-second/spot/ami-copy" && ! grep -q '^schedules=' "$TEST_DIR/found-second/spot/ami-copy"; report "...its record claims no schedule" $?
rm -f "$FAKE_DIR/scheduler_role_missing" "$FAKE_DIR/fail_terminate"
run_reap "$TEST_DIR/found-second"
expect_equal "--reap: exit 0" "$RC" 0
! grep -qF "left to its schedule" <<< "$RUN_OUT" && ! grep -qF "invalid date" <<< "$RUN_OUT" && holds copy_gone && holds no_schedules
report "...it deletes the unscheduled copy (and the schedules of the earlier run), it does not say it is left to a schedule" $?
# a record with schedule names but no verified date is unscheduled too
reset_fake
fake_copy ami-c0ffee5 snap-c0ffee5 eu-west-3 r5
write_record "$TEST_DIR/no-date" ami-c0ffee5 eu-west-3 snap-c0ffee5 r5
echo "schedules=menger-ami-copy-ami-c0ffee5" >> "$TEST_DIR/no-date/spot/ami-copy"
run_reap "$TEST_DIR/no-date"
grep -qF "has no verified deletion schedule: deleting it now" <<< "$RUN_OUT" && ! grep -qF "left to its schedule" <<< "$RUN_OUT" && holds [ "$(deletions)" = "1 1" ]
report "--reap of a record that names schedules but has no date: no empty date is printed, the copy is deleted" $?

# ---- the exits: INT, HUP, TERM, a signal during a launch, kill -9, a dead worker ----

# TERM while the instances render: the workers end their instances, exit 143
reset_fake
echo "1.000000" > "$FAKE_DIR/hang_at"
SIG="$TEST_DIR/signalled"
start_spot "$SIG"
wait_until 60 file_has_content "$FAKE_DIR/hanging"
wait_until 60 launched_four
wait_until 60 frames_home "$SIG" 20
kill -TERM "$SCRIPT_PID"
wait "$SCRIPT_PID"
expect_equal "TERM during the render: exit 143" "$?" 143
expect_equal "...4 launches, 4 terminations" "$(events launch) $(events terminate)" "4 4"
holds no_live_markers "$SIG"; report "...no instance is marked live" $?
grep -qF "the workers end their instances" "$SIG.out"; report "...it says it is stopping" $?
holds frames_home "$SIG" 20; report "...the frames of the other parts are home (at least 20)" $?
grep -q "interrupted" "$SIG/spot/attempts.tsv"; report "...the interrupted attempt is in the summary" $?
holds [ -s "$SIG/spot/run.log" ]; report "...spot/run.log has the run" $?
wait_until 30 nothing_running "$SIG/spot/tf"; report "...nothing of the run is left" $?

# INT (SIGINT is ignored by a background job of a non-interactive shell: python hands the script the default)
reset_fake
echo "1.000000" > "$FAKE_DIR/hang_at"
rm -f "$FAKE_DIR/hanging"
SIGINT_OUT="$TEST_DIR/sigint"
mkdir -p "$SIGINT_OUT"
SPOT_LAUNCHER="$FAKE_SPOT" python3 -c 'import os, signal, sys; signal.signal(signal.SIGINT, signal.SIG_DFL); os.execv(sys.argv[1], sys.argv[1:])' \
    "$SCRIPT" "$FAKE_APP" Scene --out "$SIGINT_OUT" "${COMMON[@]}" --instances 4 --sync-seconds 1 --retry-delay 0 > "$SIGINT_OUT.out" 2>&1 &
SCRIPT_PID=$!
wait_until 60 file_has_content "$FAKE_DIR/hanging"
wait_until 60 launched_four
sleep 2
kill -INT "$SCRIPT_PID"
wait "$SCRIPT_PID"
expect_equal "INT (Ctrl-C) during the render: exit 130" "$?" 130
expect_equal "...4 launches, 4 terminations" "$(events launch) $(events terminate)" "4 4"

# HUP with the terminal gone: stderr closed, stdout a pipe whose reader dies. Before, errexit ended the cleanup at its first message.
reset_fake
echo "1.000000" > "$FAKE_DIR/hang_at"
rm -f "$FAKE_DIR/hanging"
HUP_OUT="$TEST_DIR/hup"
mkdir -p "$HUP_OUT"
mkfifo "$TEST_DIR/fifo"
cat "$TEST_DIR/fifo" > /dev/null &
READER=$!
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" "$FAKE_APP" Scene --out "$HUP_OUT" "${COMMON[@]}" --instances 4 --sync-seconds 1 \
    --retry-delay 0 > "$TEST_DIR/fifo" 2>&- &
SCRIPT_PID=$!
wait_until 60 file_has_content "$FAKE_DIR/hanging"
wait_until 60 launched_four
kill -KILL "$READER"
wait "$READER" 2> /dev/null
sleep 2
kill -HUP "$SCRIPT_PID"
wait "$SCRIPT_PID"
expect_equal "HUP with a dead terminal (stderr closed, stdout broken): exit 129" "$?" 129
expect_equal "...4 launches, 4 terminations all the same" "$(events launch) $(events terminate)" "4 4"
holds no_live_markers "$HUP_OUT"; report "...no instance is marked live" $?
grep -q "stopping" "$HUP_OUT/spot/run.log"; report "...the run log has what the terminal could not take" $?

# a signal while a launch is in progress: the launcher is signalled once, waited for, and only then is the instance destroyed
reset_fake
echo 30 > "$FAKE_DIR/launch_delay"
LAUNCHING="$TEST_DIR/launching"
start_spot "$LAUNCHING"
wait_until 60 waiting_four
kill -TERM "$SCRIPT_PID"
wait "$SCRIPT_PID"
expect_equal "TERM during the launches: exit 143" "$?" 143
expect_equal "...every launch got one TERM and stopped" "$(events launcher-got-term) $(events launcher-stopped)" "4 4"
holds [ "$(event_line '^launcher-stopped ')" -lt "$(event_line '^terminate ')" ]; report "...the first destroy came after the first launcher had stopped" $?
holds [ -z "$(grep -c '^RACE' "$FAKE_DIR/events" | grep -v '^0$')" ]; report "...no destroy ran while its launcher was still running" $?
expect_equal "...4 terminations" "$(events terminate)" 4
holds no_live_markers "$LAUNCHING"; report "...no instance is marked live" $?
rm -f "$FAKE_DIR/launch_delay"

# kill -9 of the launcher: a second run is refused while the workers live, they end their instances by themselves, then a rerun goes on
reset_fake
echo "1.000000" > "$FAKE_DIR/hang_at"
echo 600 > "$FAKE_DIR/hang_for"   # the render never ends by itself: the orphan can only stop through parent_alive
KILLED="$TEST_DIR/killed"
start_spot "$KILLED"
FIRST_PID="$SCRIPT_PID"
wait_until 60 file_has_content "$FAKE_DIR/hanging"
wait_until 60 launched_four
run_spot "$KILLED"
expect_equal "a second run on the same --out while the first runs: exit 1" "$RC" 1
grep -qF "another run uses" <<< "$RUN_OUT"; report "...it names the lock" $?
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$KILLED" > "$TEST_DIR/reap2.out" 2>&1
expect_equal "--reap while a run holds the lock: exit 1" "$?" 1
holds [ "$(events launch)" -eq 4 ] && holds [ "$(events terminate)" -lt 4 ]; report "...the second run and --reap launched and terminated nothing" $?
kill -KILL "$FIRST_PID"
wait "$FIRST_PID" 2> /dev/null
wait_until 120 balanced
holds balanced; report "kill -9 of the launcher: the orphaned workers terminate every instance (4 of 4), the render still hanging" $?
wait_until 30 no_live_markers "$KILLED"; report "...no instance is marked live" $?
rm -f "$FAKE_DIR/hang_at" "$FAKE_DIR/hanging" "$FAKE_DIR/hang_for"
wait_until 60 flock -n "$KILLED/spot/lock" true
: > "$FAKE_DIR/events"
run_spot "$KILLED"
expect_equal "...the same command again: exit 0" "$RC" 0
expect_equal "...all 40 frames are home" "$(frame_names "$KILLED")" "${ALL_FRAMES% }"

# one worker killed (TERM) while another keeps rendering: its instance is terminated by its own exit trap at once;
# the launcher's cleanup cannot be what does it, it has not started
reset_fake
printf '1.000000\n3.000000\n' > "$FAKE_DIR/hang_at"
echo 600 > "$FAKE_DIR/hang_for"
WORKER="$TEST_DIR/worker"
start_spot "$WORKER"
two_hung() { [ -f "$FAKE_DIR/hanging" ] && [ "$(wc -l < "$FAKE_DIR/hanging")" -ge 2 ]; }
two_workers() { [ "$(pgrep -P "$SCRIPT_PID" | wc -l)" -eq 2 ]; }
wait_until 60 two_hung
wait_until 60 two_workers
VICTIM="$(pgrep -P "$SCRIPT_PID" | sort -n | head -n 1)"   # the worker of part 1; part 3's is the other
terminate_1_seen() { grep -q '^terminate 1 ' "$FAKE_DIR/events"; }
kill -TERM "$VICTIM"
wait_until 30 terminate_1_seen
holds terminate_1_seen && holds kill -0 "$SCRIPT_PID" && ! grep -q '^terminate 3 ' "$FAKE_DIR/events"
report "a worker killed with TERM terminates its own instance at once, while the launcher runs and part 3 still renders" $?
kill -TERM "$SCRIPT_PID"
wait "$SCRIPT_PID"
holds balanced; report "...and at the end every instance is terminated" $?
rm -f "$FAKE_DIR/hang_for" "$FAKE_DIR/hanging"

# the instance that terraform destroy leaves running with its tags gone (seen on AWS, 2026-11-29): the tag
# query cannot see it, the ids recorded at launch can
reset_fake
echo yes > "$FAKE_DIR/leave_instance"
STRIPPED="$TEST_DIR/stripped"
run_spot "$STRIPPED" --instances 2
expect_equal "destroy leaves both instances running, untagged: exit 1" "$RC" 1
grep -qF "instances of this run still exist" <<< "$RUN_OUT"; report "...the backstop names them" $?
expect_equal "...and terminated them by their recorded ids (nothing is left running)" "$(find "$FAKE_DIR/live_instances" -type f | wc -l)" 0
expect_equal "...spot/instances.tsv has both ids and their requests" "$(awk -F'\t' '$2 ~ /^i-/ && $3 ~ /^sir-/' "$STRIPPED/spot/instances.tsv" | wc -l)" 2
reset_fake
REAPID="$TEST_DIR/reapid"
mkdir -p "$REAPID/spot" "$FAKE_DIR/live_instances" "$FAKE_DIR/stripped_tags"
printf '0\ti-orphan-9\tsir-orphan-9\n' > "$REAPID/spot/instances.tsv"
: > "$FAKE_DIR/live_instances/i-orphan-9"; : > "$FAKE_DIR/stripped_tags/i-orphan-9"
echo active > "$FAKE_DIR/aws_request_state"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$REAPID" > /dev/null 2>&1
expect_equal "--reap terminates an untagged instance by its recorded id: exit 0" "$?" 0
holds [ ! -e "$FAKE_DIR/live_instances/i-orphan-9" ] && grep -q "cancel-spot-instance-requests.*sir-orphan-9" "$FAKE_DIR/events"
report "...and cancels its request" $?

# nvidia-spot.sh --terminate for real (its terraform and aws are fakes): the instance is ended by id before the destroy, and checked after
FAKEBIN="$TEST_DIR/fakebin"
mkdir -p "$FAKEBIN"
cat > "$FAKEBIN/terraform" <<'EOF'
#!/bin/bash
# state in the current directory: fake.resources (non-empty = something to destroy), fake.instance_id, fake.request_id
case "$1" in
  state) [ -s fake.resources ] && echo aws_spot_instance_request.nvidia_dev ;;
  output)
    case "$3" in
      instance_id) cat fake.instance_id 2> /dev/null || exit 1 ;;
      spot_request_id) cat fake.request_id 2> /dev/null || exit 1 ;;
    esac ;;
  destroy)
    echo "terraform destroy" >> "$FAKE_DIR/events"
    id="$(cat fake.instance_id 2> /dev/null || cat fake.hidden_id)"
    : > fake.resources
    mkdir -p "$FAKE_DIR/stripped_tags"; : > "$FAKE_DIR/stripped_tags/$id"      # the request and the tags go
    if [ -e "$FAKE_DIR/live_instances/$id" ]; then echo "security group in use" >&2; exit 1; fi   # the instance holds the SG
    echo '{"resources": []}' > terraform.tfstate ;;
esac
exit 0
EOF
chmod +x "$FAKEBIN/terraform"
spot_terminate_real() { # spot_terminate_real <dir>: sets RC and RUN_OUT
    RUN_OUT="$(cd "$1" && PATH="$FAKEBIN:$PATH" NVIDIA_SPOT_TERRAFORM_DIR="$1" TERMINATE_WAIT_SECONDS=5 "$SCRIPTS/nvidia-spot.sh" --terminate --region eu-central-1 2>&1)"
    RC=$?
}
make_real_state() { # make_real_state <dir> <instance id> [outputs|state]: the ids in the terraform outputs and the state, or only one of them
    local where="${3:-both}"
    mkdir -p "$1" "$FAKE_DIR/live_instances"
    echo x > "$1/fake.resources"; echo "$2" > "$1/fake.hidden_id"
    printf 'region             = "eu-central-1"\n' > "$1/terraform.tfvars"
    if [ "$where" != outputs ]; then
        printf '{"resources":[{"type":"aws_spot_instance_request","instances":[{"attributes":{"id":"sir-%s","spot_instance_id":"%s"}}]}]}' "$2" "$2" > "$1/terraform.tfstate"
    else
        echo '{"resources": [{"type": "aws_spot_instance_request"}]}' > "$1/terraform.tfstate"
    fi
    if [ "$where" != state ]; then echo "$2" > "$1/fake.instance_id"; echo "sir-$2" > "$1/fake.request_id"; fi
    : > "$FAKE_DIR/live_instances/$2"
}
reset_fake
make_real_state "$TEST_DIR/real1" i-real-1
spot_terminate_real "$TEST_DIR/real1"
expect_equal "nvidia-spot.sh --terminate: a destroy that cannot remove the security group of a running instance: exit 0" "$RC" 0
holds [ ! -e "$FAKE_DIR/live_instances/i-real-1" ]; report "...the instance was ended by id" $?
grep -q "cancel-spot-instance-requests.*sir-i-real-1" "$FAKE_DIR/events"; report "...its request was cancelled" $?
holds [ "$(event_line 'terminate-instances.*i-real-1')" -lt "$(event_line '^terraform destroy')" ]; report "...before the destroy ran" $?
reset_fake
make_real_state "$TEST_DIR/real2" i-real-2
touch "$FAKE_DIR/aws_terminate_ignored"
spot_terminate_real "$TEST_DIR/real2"
expect_equal "an instance that stays running after the terminate call: exit 1" "$RC" 1
grep -qF "instance i-real-2 is 'running', not terminated" <<< "$RUN_OUT" && grep -qF "terminate-instances --region eu-central-1 --instance-ids i-real-2" <<< "$RUN_OUT"
report "...it says so and names the command" $?

# the ids come from the state, not only from the outputs (an interrupted apply has no outputs)
reset_fake
make_real_state "$TEST_DIR/real3" i-real-3 state
spot_terminate_real "$TEST_DIR/real3"
expect_equal "a state with the instance but no terraform outputs: exit 0" "$RC" 0
holds [ ! -e "$FAKE_DIR/live_instances/i-real-3" ] && grep -q "terminate-instances.*i-real-3" "$FAKE_DIR/events" && grep -q "cancel-spot-instance-requests.*sir-i-real-3" "$FAKE_DIR/events"
report "...the instance was ended by id and its request cancelled, from the state" $?
reset_fake
make_real_state "$TEST_DIR/real4" i-real-4 outputs
spot_terminate_real "$TEST_DIR/real4"
expect_equal "ids only in the outputs (the state names no instance): exit 0" "$RC" 0
holds [ ! -e "$FAKE_DIR/live_instances/i-real-4" ]; report "...it falls back to the outputs and ends the instance" $?

# the wait is bounded; a missing aws fails loudly and destroys nothing
reset_fake
make_real_state "$TEST_DIR/real5" i-real-5
touch "$FAKE_DIR/aws_wait_hangs"
SECONDS_BEFORE=$SECONDS
spot_terminate_real "$TEST_DIR/real5"
expect_equal "aws wait hangs, TERMINATE_WAIT_SECONDS=5: the terminate goes on and finishes (instance gone): exit 0" "$RC" 0
holds [ $((SECONDS - SECONDS_BEFORE)) -lt 20 ]; report "...within the bound, not after the 30 s of the hanging wait" $?
reset_fake
make_real_state "$TEST_DIR/real6" i-real-6
touch "$FAKE_DIR/aws_wait_hangs"
echo shutting-down > "$FAKE_DIR/aws_state"
spot_terminate_real "$TEST_DIR/real6"
expect_equal "aws wait hangs and the instance is still shutting down: exit 1" "$RC" 1
reset_fake
make_real_state "$TEST_DIR/real7" i-real-7
AWS_CLI=/nonexistent/aws spot_terminate_real "$TEST_DIR/real7"
expect_equal "no aws CLI: exit 1" "$RC" 1
grep -qF "the aws CLI (/nonexistent/aws) was not found" <<< "$RUN_OUT" && ! grep -q "terraform destroy" "$FAKE_DIR/events" 2> /dev/null
report "...it says so, and destroyed nothing" $?

# the region: from the state's terraform.tfvars when --region is absent, and NotFound is "gone" only where the region is known
reset_fake
make_real_state "$TEST_DIR/real8" i-real-8
RUN_OUT="$(cd "$TEST_DIR/real8" && env -u AWS_REGION PATH="$FAKEBIN:$PATH" NVIDIA_SPOT_TERRAFORM_DIR="$TEST_DIR/real8" TERMINATE_WAIT_SECONDS=5 "$SCRIPTS/nvidia-spot.sh" --terminate 2>&1)"; RC=$?
expect_equal "--terminate without --region, the state was launched in eu-central-1: exit 0" "$RC" 0
grep '^aws ' "$FAKE_DIR/events" | grep -q -- "--region eu-central-1" && ! grep '^aws ' "$FAKE_DIR/events" | grep -q -- "us-east-1"
report "...every aws call went to eu-central-1, none to the default us-east-1" $?
reset_fake
make_real_state "$TEST_DIR/real9" i-real-9
RUN_OUT="$(cd "$TEST_DIR/real9" && env -u AWS_REGION PATH="$FAKEBIN:$PATH" NVIDIA_SPOT_TERRAFORM_DIR="$TEST_DIR/real9" TERMINATE_WAIT_SECONDS=5 "$SCRIPTS/nvidia-spot.sh" --terminate --region us-east-1 2>&1)"; RC=$?
expect_equal "a --region that disagrees with the state: exit 0" "$RC" 0
grep -qF "the state was launched in eu-central-1, not us-east-1" <<< "$RUN_OUT" && ! grep '^aws ' "$FAKE_DIR/events" | grep -q -- "us-east-1"
report "...the state's region wins, and it says so" $?
reset_fake
make_real_state "$TEST_DIR/real10" i-real-10
rm -f "$TEST_DIR/real10/terraform.tfvars"
touch "$FAKE_DIR/aws_notfound"
RUN_OUT="$(cd "$TEST_DIR/real10" && env -u AWS_REGION PATH="$FAKEBIN:$PATH" NVIDIA_SPOT_TERRAFORM_DIR="$TEST_DIR/real10" TERMINATE_WAIT_SECONDS=5 "$SCRIPTS/nvidia-spot.sh" --terminate 2>&1)"; RC=$?
expect_equal "no region anywhere, and the default region does not know the instance: exit 1" "$RC" 1
grep -qF "the region it was launched in is not known" <<< "$RUN_OUT"; report "...NotFound is not taken for terminated" $?
RUN_OUT="$(cd "$TEST_DIR/real10" && env -u AWS_REGION PATH="$FAKEBIN:$PATH" NVIDIA_SPOT_TERRAFORM_DIR="$TEST_DIR/real10" TERMINATE_WAIT_SECONDS=5 "$SCRIPTS/nvidia-spot.sh" --terminate --region eu-central-1 2>&1)"; RC=$?
expect_equal "...with --region given, NotFound is gone: exit 0" "$RC" 0

# a launch killed after the request was fulfilled: no READY line, no outputs, the instance runs untagged and the destroy leaves it; the state has its id
reset_fake
echo yes > "$FAKE_DIR/leave_instance"; echo yes > "$FAKE_DIR/launch_fulfilled"; echo 30 > "$FAKE_DIR/launch_delay"
HALF="$TEST_DIR/half"
start_spot "$HALF"
wait_until 60 waiting_four
kill -TERM "$SCRIPT_PID"
wait "$SCRIPT_PID"
expect_equal "TERM after fulfilment, before READY: exit 1 (the backstop found untagged instances)" "$?" 1
expect_equal "...instances.tsv has all four instances, from the state alone" "$(awk -F'\t' '$2 ~ /^i-/ && $3 ~ /^sir-/' "$HALF/spot/instances.tsv" | sort -u | wc -l)" 4
expect_equal "...and the backstop ended the four untagged instances by their ids" "$(find "$FAKE_DIR/live_instances" -type f | wc -l)" 0
grep -q "terminate-instances.*i-0-" "$FAKE_DIR/events"; report "...terminate-instances named them" $?

# credentials: an expired session is refused before anything is launched
reset_fake
touch "$FAKE_DIR/fake_no_creds"
run_spot "$TEST_DIR/nocreds"
expect_equal "aws sts get-caller-identity fails: exit 1" "$RC" 1
grep -qF "the AWS credentials do not work" <<< "$RUN_OUT" && grep -qF "ExpiredToken" <<< "$RUN_OUT" && holds [ "$(events launch)" -eq 0 ]
report "...it says so and launched nothing" $?
rm -f "$FAKE_DIR/fake_no_creds"
AWS_CLI=/nonexistent/aws run_spot "$TEST_DIR/noaws"
expect_equal "no aws CLI: exit 1" "$RC" 1
grep -qF "the aws CLI (/nonexistent/aws) was not found" <<< "$RUN_OUT"; report "...it says so" $?
run_spot "$TEST_DIR/creds-ok" --instances 1
grep -qF "AWS identity: arn:aws:iam::123456789012:user/test" <<< "$RUN_OUT"; report "a run names the AWS identity it uses" $?

# ---- ensure_frames_home and sync_frames on a fake instance directory ----

reset_fake
UNIT_OUT="$TEST_DIR/unit"
UNIT_HOST="$TEST_DIR/unit-host"
# shellcheck disable=SC2034  # read by the functions of the sourced script
OUT_DIR="$UNIT_OUT"
# shellcheck disable=SC2034
RUN_LOG="$UNIT_OUT/spot/run.log"
# shellcheck disable=SC2034
PART_FROM=(0)
# shellcheck disable=SC2034
PART_TO=(4)
mkdir -p "$UNIT_OUT/spot" "$UNIT_OUT/frames" "$UNIT_HOST/split/out/frames"
for i in 0 1 2 3; do cp "$FAKE_DIR/base.png" "$(printf '%s/split/out/frames/f_%05d.png' "$UNIT_HOST" "$i")"; done
: > "$UNIT_OUT/frames/f_00000.png"
sync_frames "$UNIT_HOST"
holds [ -s "$UNIT_OUT/frames/f_00000.png" ]; report "a zero-length local frame is fetched again, --ignore-existing does not keep it" $?
rm -f "$UNIT_OUT"/frames/f_*.png
touch "$UNIT_HOST/.gone"
( naps=0
  # shellcheck disable=SC2317,SC2329  # called by ensure_frames_home: the instance is back after the second pause
  nap() { naps=$((naps + 1)); [ "$naps" -lt 2 ] || rm -f "$UNIT_HOST/.gone"; }
  ensure_frames_home 0 "$UNIT_HOST" > /dev/null )
expect_equal "an instance that does not answer once or twice is not 'gone': ensure_frames_home: status" "$?" 0
expect_equal "...it asked again and fetched the 4 frames" "$(find "$UNIT_OUT/frames" -name 'f_*.png' -size +0 | wc -l)" 4
rm -f "$UNIT_OUT"/frames/f_*.png
touch "$UNIT_HOST/.gone"
ensure_frames_home 0 "$UNIT_HOST" > /dev/null
expect_equal "an instance that never answers is given up after 3 tries (status 0: nothing more to fetch)" "$?" 0
grep -qF "not reachable (3 tries)" "$UNIT_OUT/spot/part_0.log"; report "...and says so" $?
rm -f "$UNIT_HOST/.gone"
# shellcheck disable=SC2016  # HOME is the "instance's"
remote_run "$UNIT_HOST" 'touch "$HOME/.gone"; echo "STATE: died"' > /dev/null
expect_equal "an instance that goes away while a command runs on it is unreachable (255, like ssh), its answer does not count" "$?" 255

# ---- the dead-man test mode, and a --reap on states a killed run left ----

reset_fake
echo terminated > "$FAKE_DIR/aws_state"
DEADMAN="$TEST_DIR/deadman"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --deadman-test 1 --out "$DEADMAN" > "$TEST_DIR/deadman.out" 2>&1
expect_equal "--deadman-test: the instance ends itself (terminated): exit 0" "$?" 0
grep -qF "OK: the dead-man timer terminated" "$TEST_DIR/deadman.out" && grep -q -- "--max-minutes 1 " "$FAKE_DIR/events"
report "...it set the timer to 1 minute and says OK" $?
expect_equal "...it terminated the state in the end" "$(events launch) $(events terminate)" "1 1"
reset_fake
echo stopped > "$FAKE_DIR/aws_state"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --deadman-test 1 --out "$TEST_DIR/deadman2" > "$TEST_DIR/deadman2.out" 2>&1
expect_equal "--deadman-test: the instance is stopped, not terminated: exit 1" "$?" 1
grep -qF "FAIL: the dead-man timer STOPPED" "$TEST_DIR/deadman2.out"; report "...it says so" $?

reset_fake
REAP="$TEST_DIR/reap"
mkdir -p "$REAP/spot/tf/0" "$REAP/spot/tf/1"
echo '{"resources": [{"type": "x"}]}' > "$REAP/spot/tf/0/terraform.tfstate"
echo '{"resources": [{"type": "x"}]}' > "$REAP/spot/tf/1/terraform.tfstate"
SPOT_LAUNCHER="$FAKE_SPOT" "$SCRIPT" --reap --out "$REAP" > /dev/null 2>&1
expect_equal "--reap: exit 0" "$?" 0
expect_equal "...it terminates both states" "$(events terminate)" 2

# ---- ssh: the command goes to `bash -s` on stdin; the state is the last STATE: line ----

cat > "$TEST_DIR/bin/ssh" <<'EOF'
#!/bin/bash
echo "$@" > "$FAKE_DIR/ssh.args"
echo "Welcome to Ubuntu (fish says hi)"
echo "STATE: done 0"
cd "$FAKE_DIR/ssh_home" || exit 255
HOME="$FAKE_DIR/ssh_home" exec bash -s
EOF
chmod +x "$TEST_DIR/bin/ssh"
mkdir -p "$FAKE_DIR/ssh_home/split"
# shellcheck disable=SC2016  # the command is meant to expand on the "instance"
SPOT_TRANSPORT=ssh remote_run 10.1.2.3 'for i in 1 2; do echo "$((i * 21))" > "$FAKE_DIR/ssh.out"; done' > /dev/null
expect_equal "ssh transport: the command ran as bash on stdin" "$(cat "$FAKE_DIR/ssh.out")" 42
grep -qF "ubuntu@10.1.2.3 bash -s" "$FAKE_DIR/ssh.args" && grep -qF "BatchMode=yes" "$FAKE_DIR/ssh.args" \
    && grep -qF "UserKnownHostsFile=/dev/null" "$FAKE_DIR/ssh.args"
report "...as ubuntu@host, without prompts, with bash -s" $?
sleep 30 &
LIVE_PID=$!
echo "$LIVE_PID" > "$FAKE_DIR/ssh_home/split/pid"
expect_equal "remote_state: junk before, and a junk 'STATE: done 0', and the real answer is 'running'" \
    "$(SPOT_TRANSPORT=ssh remote_state 10.1.2.3)" "running"
echo 3 > "$FAKE_DIR/ssh_home/split/status"
expect_equal "remote_state: the status file says 'done 3'" "$(SPOT_TRANSPORT=ssh remote_state 10.1.2.3)" "done 3"
kill "$LIVE_PID"
printf '#!/bin/bash\necho "no state in here"\nexit 0\n' > "$TEST_DIR/bin/ssh"
SPOT_TRANSPORT=ssh remote_state 10.1.2.3 > /dev/null
expect_equal "remote_state: an answer without a STATE: line is not a state (status 1)" "$?" 1
printf '#!/bin/bash\nexit 255\n' > "$TEST_DIR/bin/ssh"
SPOT_TRANSPORT=ssh remote_state 10.1.2.3 > /dev/null
expect_equal "remote_state: an unreachable instance is status 255" "$?" 255

# ---- what the real launcher gets: syntax, flags, and the user-data it renders ----

bash -n "$SCRIPTS/nvidia-spot.sh"; report "nvidia-spot.sh parses" $?
bash -n "$SCRIPT"; report "render-cycle-spot.sh parses" $?
bash -n "$0"; report "this test parses" $?
for flag in --launch-only --no-build --run-id --max-minutes --spot-valid-minutes --no-subnet-creation NVIDIA_SPOT_TERRAFORM_DIR "destroy -auto-approve -lock-timeout"; do
    grep -qF -- "$flag" "$SCRIPTS/nvidia-spot.sh"; report "...it has $flag" $?
done
mkdir -p "$TEST_DIR/tf"
cp "$SCRIPTS/../terraform/user-data.sh" "$TEST_DIR/tf/"
render_user_data() { # render_user_data <build_menger> <max_minutes>
    (cd "$TEST_DIR/tf" && echo "templatefile(\"user-data.sh\", {menger_branch=\"b\", build_menger=$1, max_minutes=$2})" \
        | terraform console 2> /dev/null)
}
grep -q "git clone" <<< "$(render_user_data true 0)"; report "user-data with build_menger=true clones" $?
! grep -q "git clone" <<< "$(render_user_data false 0)" && grep -q "Initialization complete" <<< "$(render_user_data false 0)"
report "...with build_menger=false there is no clone and the init still completes" $?
! grep -q "shutdown" <<< "$(render_user_data false 0)"; report "...without max_minutes there is no dead-man timer" $?
grep -q 'shutdown -h +7 ' <<< "$(render_user_data false 7)"; report "...with max_minutes=7 it arms 'shutdown -h +7' at boot" $?
grep -q "instance_initiated_shutdown_behavior *= *\"terminate\"" "$SCRIPTS/../terraform/main.tf"; report "...the spot request terminates on OS shutdown" $?
grep -q "valid_until" "$SCRIPTS/../terraform/main.tf" && grep -q "MengerRun" "$SCRIPTS/../terraform/main.tf"; report "...and expires, and is tagged with the run" $?

echo
if [ "$FAILURES" -eq 0 ]; then echo "All render-cycle-spot tests passed"; else echo "$FAILURES failed"; exit 1; fi
