#!/usr/bin/env bash
# Shared by nvidia-spot.sh and render-cycle-spot.sh: the instance and spot request ids that a
# terraform state holds. The state has them as soon as the resource was created; the outputs only
# exist after a complete apply, so an apply that was interrupted after the request was fulfilled
# leaves the instance in the state and nowhere else. Sourced, never run; it sets no shell options.

# state_spot_ids <terraform.tfstate>: one line per spot request in the state, "instance id<TAB>request id",
# "-" for an id that is not there yet (a request that is not fulfilled); nothing for no state.
state_spot_ids() {
  [ -s "$1" ] || return 0
  if command -v jq > /dev/null 2>&1; then
    jq -r '.resources[]? | select(.type == "aws_spot_instance_request") | .instances[]?
      | [.attributes.spot_instance_id, .attributes.id]
      | map(if . == null or . == "" then "-" else . end) | @tsv' "$1" 2> /dev/null || true
  else
    python3 - "$1" 2> /dev/null <<'PY' || true
import json, sys
state = json.load(open(sys.argv[1]))
for resource in state.get("resources", []):
    if resource.get("type") != "aws_spot_instance_request":
        continue
    for instance in resource.get("instances", []):
        attributes = instance.get("attributes", {})
        print("\t".join((attributes.get("spot_instance_id") or "-", attributes.get("id") or "-")))
PY
  fi
}
