#!/bin/bash
# Integration tests for Menger OptiX renderer
# Usage: ./scripts/integration-tests.sh <menger-binary-path> [--update-references] [--filter PATTERN ...]
#
# Runs comprehensive integration tests and prints summary.
# Exit code: 0 if all pass, 1 if any fail.
#
# Options:
#   --update-references  Regenerate reference images instead of comparing
#   --filter PATTERN     Run only tests whose name contains PATTERN.
#                        Repeatable; case-insensitive substring match. Empty = all tests.
#
# NOTE: Tests run SEQUENTIALLY on purpose. Parallel execution was tried and
# abandoned: concurrent OptiX renders on a single GPU produce unpredictable
# rendering errors (corrupted frames, wrong pixels) that are not reproducible
# in isolation. Do not add a parallel mode — the root cause is GPU context
# sharing under concurrent CUDA/OptiX load, not a code bug that can be fixed.

# Parse arguments
UPDATE_REFERENCES=false
FRAMING_REPORT=false
MENGER_BIN=""
FILTERS=()  # case-insensitive substrings; only tests matching ≥1 filter run (empty = all)

while [[ $# -gt 0 ]]; do
    case $1 in
        --update-references)
            UPDATE_REFERENCES=true
            shift
            ;;
        --framing-report)
            FRAMING_REPORT=true
            shift
            ;;
        --filter)
            shift
            if [[ $# -eq 0 ]]; then
                echo "Error: --filter requires a pattern argument" >&2
                exit 1
            fi
            FILTERS+=("$(echo "$1" | tr '[:upper:]' '[:lower:]')")
            shift
            ;;
        *)
            MENGER_BIN="$1"
            shift
            ;;
    esac
done

if [ -z "$MENGER_BIN" ] || [ ! -x "$MENGER_BIN" ]; then
    echo "Usage: $0 <menger-binary-path> [--update-references] [--filter PATTERN ...]"
    echo "  --filter PATTERN   Run only tests whose name contains PATTERN (repeatable, case-insensitive)"
    exit 1
fi

if [ ${#FILTERS[@]} -gt 0 ]; then
    echo "Filter active (case-insensitive substring): ${FILTERS[*]}"
fi

# Configuration
DEFAULT_TIMEOUT=0.1
CAUSTICS_TIMEOUT=1.0
# Caustics ladder C8 gate (Sprint 33.11): photon budget for the canonical + two-spheres
# pbrt-reference comparison at 400x300. Tuned to the lowest value that clears the loose
# whole-image MSE bound (caustics-validation/thresholds.txt) against the committed pbrt
# references while keeping pre-push wall-time bounded. Raise if the gate goes flaky; the
# full-ladder / high-budget comparison stays in compare-caustics.sh --full (manual/CI).
CAUSTICS_LADDER_PHOTONS=2000
CAUSTICS_LADDER_ITERS=2
SCRIPT_DIR="$(dirname "$0")"
TEST_ASSETS_DIR="$SCRIPT_DIR/test-assets"
REFERENCE_DIR="$SCRIPT_DIR/reference-images"
DIFF_DIR="$SCRIPT_DIR/test-diffs"
IMAGE_DIFF_THRESHOLD=0.001  # 0.1% pixel difference tolerance
TEST_WIDTH=200              # Render at 1/4 width (1/16 pixels) for fast test runs
TEST_HEIGHT=150

# Test tracking (global counters)
PASSED=0
FAILED=0
FAILED_TESTS=""
IMAGE_COMPARISON_FAILURES=0
FRAMING_RESULTS=()  # "name|percent" entries (Sprint 36 F1, O6), for --framing-report

# Scenario progress (Sprint 36 C4). Self-counted from the run_test*/run_ladder_scene
# invocation sites below rather than hardcoded, so it can't drift out of sync with the
# actual named-scenario count. Some scenarios (animation orbit/rotation checks) also
# verify individual rendered frames internally — those per-frame checks are not separate
# counted scenarios, so the final Passed+Failed total can exceed SCENARIO_TOTAL; this
# counter tracks position among named scenarios, not a promise of an exact final match.
SCENARIO_N=0
SCENARIO_TOTAL=$(grep -cE '(^|[^A-Za-z_])(run_test(_hd|_hires|_should_fail|_with_output)?|run_ladder_scene|run_ladder_sponge_gate)[[:space:]]+"' "$0")

# Colors
RED='\e[38;5;196m'
GREEN='\e[38;5;46m'
YELLOW='\e[38;5;226m'
RESET='\e[0m'

# Create directories if they don't exist
mkdir -p "$REFERENCE_DIR"
mkdir -p "$DIFF_DIR"

# Check for ImageMagick
if ! command -v compare &> /dev/null; then
    echo -e "${RED}ERROR: ImageMagick 'compare' command not found${RESET}"
    echo "Please install ImageMagick: sudo apt-get install imagemagick"
    exit 1
fi
if ! command -v convert &> /dev/null; then
    echo -e "${RED}ERROR: ImageMagick 'convert' command not found${RESET}"
    echo "Please install ImageMagick: sudo apt-get install imagemagick"
    exit 1
fi

# Compare images using ImageMagick
# Returns 0 if images match within threshold, 1 otherwise
# Sets global variable COMPARISON_RESULT with the comparison message
compare_images() {
    local test_name="$1"
    local actual_image="$2"
    local reference_image="$3"
    local diff_image="$4"

    if [ ! -f "$reference_image" ]; then
        COMPARISON_RESULT="no reference"
        return 0
    fi

    # Use ImageMagick compare with AE (Absolute Error) metric
    # Returns number of different pixels
    local diff_pixels
    diff_pixels=$(compare -metric AE "$actual_image" "$reference_image" "$diff_image" 2>&1) || true

    # Get total pixel count
    local total_pixels
    total_pixels=$(identify -format "%[fx:w*h]" "$actual_image" 2>/dev/null) || total_pixels=1

    # Calculate percentage difference
    local diff_percent
    diff_percent=$(echo "scale=6; $diff_pixels / $total_pixels" | bc)

    # Compare against threshold
    local is_below_threshold
    is_below_threshold=$(echo "$diff_percent <= $IMAGE_DIFF_THRESHOLD" | bc)

    if [ "$is_below_threshold" -eq 1 ]; then
        COMPARISON_RESULT="match (diff: ${diff_percent}%)"
        rm -f "$diff_image"  # Remove diff image if test passed
        return 0
    else
        COMPARISON_RESULT="MISMATCH (diff: ${diff_percent}%, saved to: $diff_image)"
        ((IMAGE_COMPARISON_FAILURES++))
        return 1
    fi
}

# Framing check (Sprint 36 F1, O6): non-background bounding box as % of frame. Only
# meaningful for a solid/flat background (no --plane* ground flag, no type=plane object,
# no env-map) — a ground plane, first-class plane geometry, or textured sky fills
# most/all of the frame, which would make -trim measure "plane + subject" (or, when the
# plane is edge-on/thin against a similarly-fuzzed background, defeat -trim entirely and
# read near-zero) rather than the actual subject. Those scenes are covered by the
# review-checklist line in docs/RENDERING.md instead, not this mechanized check.
FRAMING_MIN_PERCENT=40

compute_framing_percent() {
    local image="$1" trimmed tw th
    trimmed=$(convert "$image" -fuzz 5% -trim -format '%wx%h' info: 2>/dev/null) || { echo ""; return 1; }
    tw="${trimmed%x*}"; th="${trimmed#*x}"
    { [ -z "$tw" ] || [ -z "$th" ]; } && { echo ""; return 1; }
    echo "scale=1; 100 * ($tw * $th) / ($TEST_WIDTH * $TEST_HEIGHT)" | bc
}

# DSL scenes (--scene examples.dsl.X) can bake a floor plane straight into the Scala
# scene definition (planes = List(Plane(...))), invisible to a CLI-args check — same
# defeats-trim problem as --plane/type=plane, just not visible on the command line.
# Best-effort source grep: find the object matching the scene class and look for a
# non-empty planes list before the next top-level object or end of file.
dsl_scene_has_plane() {
    local scene_class="$1" src
    src=$(grep -rl "^object ${scene_class}[:[:space:]]" "$SCRIPT_DIR/../menger-app/src/main/scala/examples/dsl/" 2>/dev/null | head -1)
    [ -z "$src" ] && return 1
    awk -v obj="^object ${scene_class}[:[:space:]]" '
        $0 ~ obj { found=1; next }
        found && /^object / { exit }
        found && /planes[ \t]*=[ \t]*List\(\)/ { next }
        found && /planes[ \t]*=[ \t]*List\(/ { print "yes"; exit }
    ' "$src" | grep -q yes
}

# False if the scene's args include a full-frame-filling element that defeats -trim.
framing_check_applicable() {
    case "$*" in
        *--plane*|*type=plane*|*"env map background"*) return 1 ;;
    esac
    case "$*" in
        *"--scene examples.dsl."*)
            local scene_class
            scene_class=$(echo "$*" | grep -oP '(?<=--scene examples\.dsl\.)\S+')
            [ -n "$scene_class" ] && dsl_scene_has_plane "$scene_class" && return 1
            ;;
    esac
    return 0
}

sanitize_test_name() {
    echo "$1" | sed 's/[^a-zA-Z0-9-]/_/g' | sed 's/__*/_/g'
}

failure_log_file() {
    local sanitized_name
    sanitized_name=$(sanitize_test_name "$1")
    echo "$DIFF_DIR/${sanitized_name}_failure.log"
}

run_menger_to_log() {
    local log_file="$1"
    shift
    __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a "$MENGER_BIN" "$@" >"$log_file" 2>&1
}

print_failure_log() {
    local name="$1"
    local log_file="$2"

    if [ -s "$log_file" ]; then
        echo "    ${name} command output (last 40 lines):"
        tail -40 "$log_file" | sed 's/^/      /'
        echo "    full log: $log_file"
    else
        echo "    ${name} produced no command output; log: $log_file"
    fi
}

# --filter helper: return 0 (skip) when a filter is active and $1 matches none.
should_skip_test() {
    [ ${#FILTERS[@]} -eq 0 ] && return 1
    local lname f
    lname="$(echo "$1" | tr '[:upper:]' '[:lower:]')"
    for f in "${FILTERS[@]}"; do
        [[ "$lname" == *"$f"* ]] && return 1
    done
    return 0
}

# Succeed (0) when the asset exists. A test the --filter excludes fails (1) silently; one whose
# asset is missing prints "SKIP: <name> (missing <path>)" and fails too, so
# `require_asset <path> "<name>" && run_test "<name>" ...` skips the test either way.
# Usage: require_asset <path relative to the repository root> <test name>
require_asset() {
    local path="$1" name="$2"
    should_skip_test "$name" && return 1
    [ -f "$SCRIPT_DIR/../$path" ] && return 0
    echo "  SKIP: ${name} (missing ${path})"
    return 1
}

# Run a test, track result, clean up
run_test() {
    local name="$1"
    shift

    SCENARIO_N=$((SCENARIO_N + 1))
    echo "[$SCENARIO_N/$SCENARIO_TOTAL] $name"

    should_skip_test "$name" && return 0

    # Generate temporary output filename
    local temp_output="test_temp_$$_${RANDOM}_$(date +%N).png"
    local failure_log
    failure_log=$(failure_log_file "$name")
    rm -f "$temp_output"
    rm -f "$failure_log"

    # Run test in headless mode with output file
    local test_passed=false
    if run_menger_to_log "$failure_log" --headless --save-name "$temp_output" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" "$@" && [ -f "$temp_output" ]; then
        test_passed=true
        rm -f "$failure_log"
    fi

    if $test_passed; then
        # Sanitize test name for filename (replace spaces and special chars with underscores)
        local sanitized_name
        sanitized_name=$(sanitize_test_name "$name")
        local reference_file="$REFERENCE_DIR/${sanitized_name}.png"
        local diff_file="$DIFF_DIR/${sanitized_name}_diff.png"

        if [ "$UPDATE_REFERENCES" = true ]; then
            # Update reference image mode
            cp "$temp_output" "$reference_file"
            echo -e "  ${name} - reference updated ${YELLOW}⟳${RESET}"
            ((PASSED++))
        else
            # Normal test mode with image comparison
            local image_match=true
            local framing_line=""
            local fail_reason="image mismatch"
            COMPARISON_RESULT=""
            if [ -f "$reference_file" ]; then
                if ! compare_images "$name" "$temp_output" "$reference_file" "$diff_file"; then
                    image_match=false
                fi
                if framing_check_applicable "$@"; then
                    local pct
                    pct=$(compute_framing_percent "$temp_output")
                    if [ -n "$pct" ]; then
                        FRAMING_RESULTS+=("$name|$pct")
                        framing_line="  framing: ${pct}% of frame"
                    fi
                fi
            else
                COMPARISON_RESULT="no reference"
                # Framing gate (Sprint 36 F1, O6): a scene's first render, with no prior
                # reference to grade against, must still clear the minimum framing bar.
                if framing_check_applicable "$@"; then
                    local pct
                    pct=$(compute_framing_percent "$temp_output")
                    if [ -n "$pct" ]; then
                        FRAMING_RESULTS+=("$name|$pct")
                        if [ "$(echo "$pct < $FRAMING_MIN_PERCENT" | bc)" -eq 1 ]; then
                            image_match=false
                            fail_reason="framing gate: ${pct}% < ${FRAMING_MIN_PERCENT}% minimum"
                        else
                            framing_line="  framing: ${pct}% of frame"
                        fi
                    fi
                else
                    framing_line="  framing: n/a (plane/background scene — see docs/RENDERING.md)"
                fi
            fi

            if $image_match; then
                ((PASSED++))
                echo -e "  ${name} - ${COMPARISON_RESULT} ${GREEN}✓${RESET}"
            else
                ((FAILED++))
                FAILED_TESTS="$FAILED_TESTS\n  - $name ($fail_reason)"
                echo -e "  ${name} - ${COMPARISON_RESULT} ${RED}✗${RESET}"
            fi
            [ -n "$framing_line" ] && echo -e "$framing_line"
        fi
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - $name (execution failed)"
        echo -e "  ${name} - execution failed ${RED}✗${RESET}"
        print_failure_log "$name" "$failure_log"
    fi

    # Clean up temporary file
    rm -f "$temp_output"
}

# Run a test at 2x resolution (400x300) with antialiasing — for glass/refractive renders
# where 200x150 is too small to visually verify correctness.
run_test_hd() {
    local saved_w=$TEST_WIDTH saved_h=$TEST_HEIGHT
    TEST_WIDTH=400
    TEST_HEIGHT=300
    run_test "$1" --antialiasing "${@:2}"
    TEST_WIDTH=$saved_w
    TEST_HEIGHT=$saved_h
}

# Run a test at 4x resolution (800x600) — for complex geometry (e.g. 120-cell, 600-cell)
# where 200x150 is too small to verify fine structure.
run_test_hires() {
    local saved_w=$TEST_WIDTH saved_h=$TEST_HEIGHT
    TEST_WIDTH=800
    TEST_HEIGHT=600
    run_test "$@"
    TEST_WIDTH=$saved_w
    TEST_HEIGHT=$saved_h
}

# Run a test that should FAIL (uses --timeout unless --headless is present)
run_test_should_fail() {
    local name="$1"
    shift

    SCENARIO_N=$((SCENARIO_N + 1))
    echo "[$SCENARIO_N/$SCENARIO_TOTAL] $name"

    should_skip_test "$name" && return 0

    # These tests don't produce output anyway

    # Check if --headless is in the arguments (headless and timeout are mutually exclusive)
    local use_timeout=true
    for arg in "$@"; do
        if [ "$arg" = "--headless" ]; then
            use_timeout=false
            break
        fi
    done

    local cmd_result
    if $use_timeout; then
        __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --timeout $DEFAULT_TIMEOUT "$@" >/dev/null 2>&1
        cmd_result=$?
    else
        __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN "$@" >/dev/null 2>&1
        cmd_result=$?
    fi

    if [ $cmd_result -eq 0 ]; then
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - $name (expected failure but succeeded)"
        echo -e "  ${name} - expected failure but succeeded ${RED}✗${RESET}"
    else
        ((PASSED++))
        echo -e "  ${name} - failed as expected ${GREEN}✓${RESET}"
    fi
}

# Run a test that produces output file (uses --timeout unless --headless is present)
run_test_with_output() {
    local name="$1"
    local output_file="$2"
    shift 2

    SCENARIO_N=$((SCENARIO_N + 1))
    echo "[$SCENARIO_N/$SCENARIO_TOTAL] $name"

    should_skip_test "$name" && return 0

    local failure_log
    failure_log=$(failure_log_file "$name")
    rm -f "$output_file"
    rm -f "$failure_log"

    # Check if --headless is in the arguments (headless and timeout are mutually exclusive)
    local use_timeout=true
    for arg in "$@"; do
        if [ "$arg" = "--headless" ]; then
            use_timeout=false
            break
        fi
    done

    local test_passed=false
    if $use_timeout; then
        if run_menger_to_log "$failure_log" --timeout "$DEFAULT_TIMEOUT" "$@" && [ -f "$output_file" ]; then
            test_passed=true
            rm -f "$failure_log"
        fi
    else
        if run_menger_to_log "$failure_log" "$@" && [ -f "$output_file" ]; then
            test_passed=true
            rm -f "$failure_log"
        fi
    fi

    if $test_passed; then
        # Sanitize test name for filename (replace spaces and special chars with underscores)
        local sanitized_name
        sanitized_name=$(sanitize_test_name "$name")
        local reference_file="$REFERENCE_DIR/${sanitized_name}.png"
        local diff_file="$DIFF_DIR/${sanitized_name}_diff.png"

        if [ "$UPDATE_REFERENCES" = true ]; then
            # Update reference image mode
            cp "$output_file" "$reference_file"
            echo -e "  ${name} - reference updated ${YELLOW}⟳${RESET}"
            ((PASSED++))
        else
            # Normal test mode with image comparison
            local image_match=true
            COMPARISON_RESULT=""
            if [ -f "$reference_file" ]; then
                if ! compare_images "$name" "$output_file" "$reference_file" "$diff_file"; then
                    image_match=false
                fi
            else
                COMPARISON_RESULT="no reference"
            fi

            if $image_match; then
                ((PASSED++))
                echo -e "  ${name} - ${COMPARISON_RESULT} ${GREEN}✓${RESET}"
            else
                ((FAILED++))
                FAILED_TESTS="$FAILED_TESTS\n  - $name (image mismatch)"
                echo -e "  ${name} - ${COMPARISON_RESULT} ${RED}✗${RESET}"
            fi
        fi
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - $name (execution failed)"
        echo -e "  ${name} - execution failed ${RED}✗${RESET}"
        print_failure_log "$name" "$failure_log"
    fi

    rm -f "$output_file"
}


print_summary() {
    local total=$((PASSED + FAILED))
    echo ""
    echo "=== Integration Test Summary ==="
    if [ $FAILED -eq 0 ]; then
        echo -e "Passed: ${GREEN}${PASSED}/${total}${RESET}"
    else
        echo -e "Passed: ${PASSED}/${total}"
        echo -e "Failed: ${RED}${FAILED}/${total}${RESET}"
        echo -e "\nFailed tests:${FAILED_TESTS}"
    fi

    if [ $IMAGE_COMPARISON_FAILURES -gt 0 ]; then
        echo -e "\n${YELLOW}Image comparison failures: ${IMAGE_COMPARISON_FAILURES}${RESET}"
        echo -e "Review diff images in: ${DIFF_DIR}"
    fi

    if [ "$UPDATE_REFERENCES" = true ]; then
        echo -e "\n${YELLOW}Reference images updated in: ${REFERENCE_DIR}${RESET}"
    fi

    if [ "$FRAMING_REPORT" = true ]; then
        print_framing_report
    fi
}

# Survey mode (Sprint 36 F1, O6): sorted worst-first listing of every measured scene's
# subject-bbox %, for picking real re-framing candidates instead of guessing from source.
# Not part of the pass/fail gate — a working artifact, not committed suite output.
print_framing_report() {
    local report_file="$SCRIPT_DIR/framing-report.log"
    echo -e "\n=== Framing Report (Sprint 36 F1) ==="
    if [ ${#FRAMING_RESULTS[@]} -eq 0 ]; then
        echo "no measurable scenes (all skipped or filtered)"
        return
    fi
    printf '%s\n' "${FRAMING_RESULTS[@]}" \
        | sort -t'|' -k2 -n \
        | awk -F'|' '{printf "  %6.1f%%  %s\n", $2, $1}' \
        | tee "$report_file"
    echo "Full report written to: $report_file"
}

# ============================================
# Test Categories
# ============================================

test_basic_objects() {
    echo "Basic OptiX Objects:"
    run_test "sphere" --objects type=sphere:size=0.5 --plane y:-2
    run_test "cube" --objects type=cube:size=0.5 --plane y:-2
    run_test "sponge" --objects type=sponge:level=1:size=0.5 --plane y:-2
    run_test "sponge-recursive-ias" --objects type=sponge-recursive-ias:level=2:size=0.5 --plane y:-2
    # menger#55: a fractional level fades only the coarse level's hole caps
    # (seen from above a corner, so the half-faded level-2 holes on two faces show)
    run_test "sponge-recursive-ias fractional" --objects type=sponge-recursive-ias:level=1.5:size=1.2 --plane y:-2 \
        --camera-pos 1.6,1.2,2.4 --camera-lookat 0,0,0 --camera-up 0,1,0
    run_test "tesseract" --objects type=tesseract:size=0.5 --plane y:-2
}

test_multi_object() {
    echo "Multi-Object (IAS):"
    run_test "multiple spheres" --plane y:-2 \
        --objects type=sphere:pos=-1,0,0:size=0.5 \
        --objects type=sphere:pos=1,0,0:size=0.5
    run_test "multiple cubes" --plane y:-2 \
        --objects type=cube:pos=-1,0,0:size=0.5 \
        --objects type=cube:pos=1,0,0:size=0.5
    run_test "mixed sphere+cube" --plane y:-2 \
        --objects type=sphere:pos=-1,0,0:size=0.5 \
        --objects type=cube:pos=1,0,0:size=0.5
    run_test "object with color" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:color=#FF0000
    run_test "object with IOR" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:ior=1.5
    run_test "sponge instance" --plane y:-2 \
        --objects type=sponge:pos=0,0,0:size=0.5:level=1
}

test_antialiasing() {
    echo "Antialiasing:"
    run_test "AA basic" --objects type=sphere --antialiasing --plane y:-2
    run_test "AA custom depth" --objects type=sphere --antialiasing --aa-max-depth 2 --plane y:-2
    run_test "AA custom threshold" --objects type=sphere --antialiasing --aa-threshold 0.05 --plane y:-2
}

test_lighting() {
    echo "Lighting:"
    run_test "point light" --objects type=sphere --light point:0,3,0:2.0 --plane y:-2
    run_test "directional light" --objects type=sphere --light directional:1,-1,-1:1.5 --plane y:-2
    run_test "colored light" --objects type=sphere --light point:2,2,2:1.5:#FF0000 --plane y:-2
    run_test "shadows" --objects type=sphere --light directional:1,-1,-1:2.0 --plane y:-2
}

test_scene_options() {
    echo "Scene Options:"
    run_test "custom camera" --objects type=sphere --camera-pos 0,2,5 --camera-lookat 0,0,0 --plane y:-2
    run_test "plane color solid" --objects type=sphere --plane y:-2 --plane-color '#808080'
    run_test "plane color checkered" --objects type=sphere --plane y:-2 --plane-color '#FFFFFF:#000000'
    run_test "plane material chrome" --objects type=sphere --plane y:-2 --plane-material chrome
    run_test "plane material gold" --objects type=sphere --plane y:-2 --plane-material gold
    run_test "plane material matte" --objects type=sphere --plane y:-2 --plane-material matte
    run_test_with_output "custom size + save" "test_size.png" \
        --objects type=sphere --width 400 --height 300 --headless --save-name test_size.png --plane y:-2
}

test_materials() {
    echo "Materials:"
    run_test "material preset glass" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=glass
    run_test "material preset chrome" --plane y:-2 \
        --objects type=cube:pos=0,0,0:size=0.5:material=chrome
    run_test "material preset matte" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=matte
    run_test "material preset copper" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=copper
    run_test "material preset plastic" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=plastic
    run_test "material preset water" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=water
    run_test "material preset parchment" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=parchment
    run_test "material with color override" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=metal:color=#FFD700
}

test_film_materials() {
    echo "Film Materials (Thin-Film Interference):"
    # Default Film preset (500nm, IOR 1.33)
    run_test "film sphere default" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=film
    # Explicit thickness overrides
    run_test "film thickness 300nm" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=film:film-thickness=300
    run_test "film thickness 700nm" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=film:film-thickness=700
    # Coated metal (chrome with oily film)
    run_test "chrome with film coating 300nm" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=chrome:film-thickness=300
    # Three thicknesses side by side
    run_test "three film thicknesses" --plane y:-2 \
        --objects type=sphere:pos=-2,0,0:size=0.5:material=film:film-thickness=300 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=film \
        --objects type=sphere:pos=2,0,0:size=0.5:material=film:film-thickness=700
    # Regression: zero thickness behaves like standard dielectric
    run_test "film zero thickness (regression)" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:material=glass
    # Standalone film-thickness without material preset
    run_test "standalone film-thickness parameter" --plane y:-2 \
        --objects type=sphere:pos=0,0,0:size=0.5:film-thickness=500
    # Film on tesseract edges
    run_test "tesseract with film edge material" --plane y:-2 \
        --objects type=tesseract:size=0.8:edge-material=film:edge-radius=0.025
    # menger#132 (F124): edge tubes on 3D meshes -- a cube's 12 edges, a dodecahedron's 30
    # (not its pentagons' triangulation), and a sponge's edges without the grid between
    # coplanar sub-faces. The sponge is half transparent at ior 1, so its inner edges show
    # without refraction.
    run_test "cube with gold edge tubes" --plane y:-2 \
        --objects type=cube:size=0.8:material=film:edge-material=gold:edge-radius=0.02
    run_test "dodecahedron with gold edge tubes" --plane y:-2 \
        --objects type=dodecahedron:size=0.8:color=#3060c0:edge-material=gold:edge-radius=0.02
    run_test "transparent sponge level 2 with gold edge tubes" --plane y:-2 \
        --objects type=sponge:level=2:size=0.8:color=#3060c080:edge-material=gold:edge-radius=0.01
}

test_pbr_texture_sets() {
    echo "PBR Texture Sets:"
    run_test "pbr tiny set" --allow-uniform-render --plane y:-2 \
        --objects type=sphere:texture-set=tiny-pbr \
        --texture-dir scripts/test-assets/texture-sets
}

test_textures() {
    echo "Textures:"
    run_test "texture on cube" --plane y:-2 \
        --texture-dir "$TEST_ASSETS_DIR" \
        --objects type=cube:pos=0,0,0:size=0.5:texture=test_checker.png
    run_test "hdr texture on cube" --plane y:-2 \
        --texture-dir "$TEST_ASSETS_DIR" \
        --objects type=cube:pos=0,0,0:size=0.5:texture=test_hdr.hdr
    run_test "env map background" \
        --objects type=sphere:pos=0,0,0:size=0.3 \
        --env-map "$TEST_ASSETS_DIR/test_hdr.hdr"
    run_test "procedural noise sphere" \
        --objects "type=sphere:pos=0,0,0:size=0.5:color=#CCCCCC:procedural=value_noise:proc-scale=3.0" \
        --plane y:-2
    run_test "procedural wood sphere" \
        --objects "type=sphere:pos=0,0,0:size=0.5:color=#AA7744:procedural=wood:proc-scale=2.0" \
        --plane y:-2
    run_test "procedural marble sphere" \
        --objects "type=sphere:pos=0,0,0:size=0.5:color=#DDCCBB:procedural=marble:proc-scale=1.5" \
        --plane y:-2
    run_test "procedural xyz_rgb sponge" \
        --objects "type=sponge:level=1:pos=0,0,0:size=0.5:procedural=xyz_rgb:proc-scale=1.0" \
        --plane y:-2
    # optix-jni#61 (F63): object-local xyz -> rgb, every colour once on a centred sponge
    run_test "procedural xyz_rgb_local sponge" \
        --objects "type=sponge:level=1:pos=0,0,0:size=0.5:procedural=xyz_rgb_local" \
        --plane y:-2
    # menger#127 (F110): the local origin, black, is the min-x/y/z corner -- seen from the
    # -x -y -z octant; the default camera only sees the faces around the white corner.
    run_test "procedural xyz_rgb_local min corner" \
        --objects "type=cube:pos=0,0,0:size=0.5:procedural=xyz_rgb_local" \
        --camera-pos -1.2,-0.9,-1.8 --camera-lookat 0,0,0 --camera-up 0,1,0 --plane y:-2
    # optix-jni#61 (F67): a red glass cube's transparent shadow is red, not grey. The colour
    # needs a low alpha (#RRGGBBAA): a 6-digit tint makes glass opaque (F66). The light throws
    # the shadow forward, into view.
    run_test "glass cube coloured transparent shadow" --transparent-shadows \
        --objects "type=cube:pos=0,0,0:size=0.6:material=glass:color=#FF262614" \
        --light directional:0.3,-1,0.6:1.5 --plane y:-2
    run_test "procedural heatmap sphere" \
        --objects "type=sphere:pos=0,0,0:size=0.5:color=#FFFFFF:procedural=heatmap:proc-scale=2.0" \
        --plane y:-2
    run_test "procedural triplanar sphere" \
        --objects "type=sphere:pos=0,0,0:size=0.5:color=#FFFFFF:procedural=triplanar:proc-scale=2.0" \
        --plane y:-2
    run_test "sphere image texture" \
        --objects "type=sphere:pos=0,0,0:size=0.8:color=#FFFFFF:texture=scripts/test-assets/test_checker.png" \
        --plane y:-2
}

test_caustics() {
    echo "Caustics:"
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "caustics minimal" \
        --objects type=sphere:ior=1.5 --caustics \
        --caustics-photons 1000 --caustics-iterations 1 --plane y:-2
}

test_multiobject_caustics() {
    echo "Multi-object caustics (two separated glass spheres, per-instance photon emission):"
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "multi-object caustics" \
        --objects type=sphere:material=glass:pos=-1.5,0,0 \
        --objects type=sphere:material=glass:pos=1.5,0,0 \
        --caustics --caustics-photons 1000 --caustics-iterations 1 \
        --plane y:-2 --light point:0,10,0:500
}

test_area_light_caustics() {
    echo "Area-light soft caustics (disk emitter):"
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "area light caustics" \
        --objects type=sphere:material=glass --caustics \
        --caustics-photons 1000 --caustics-iterations 1 \
        --plane y:-2 --light area:0,5,0:0,-1,0:1.0:4
}

test_colored_glass_caustics() {
    echo "Colored-glass caustics (red glass casts a tinted caustic):"
    # Smaller sphere, camera looking down past it: the floor caustic is in view. It was hidden
    # behind the sphere, unnoticed while `color=` made the glass opaque (2026-10-14).
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "colored glass caustics" \
        --objects type=sphere:size=0.7:pos=0,0,0:material=glass:color=#FF3333 --caustics \
        --caustics-photons 1000 --caustics-iterations 1 \
        --camera-pos 0,3.5,5 --camera-lookat 0,-1.6,0 \
        --plane y:-2 --light point:0,10,0:500
}

test_dispersive_caustics() {
    echo "Dispersive PPM caustics (spectral floor caustic):"
    # Each photon and each primary ray carries one wavelength. Seen from above on a grey floor,
    # with 32 accumulated frames: a single frame shows the per-pixel wavelengths as a striped
    # rainbow across the sphere.
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "dispersive caustics" \
        --objects type=sphere:material=glass-dispersive:ior=1.5:size=0.6 \
        --plane y:-2 --plane-color 999999 --light point:3,8,0:150 \
        --camera-pos 0,4.5,4.5 --camera-lookat 0,-1.5,0 \
        --caustics --caustics-photons 50000 --caustics-iterations 2 --accumulation-frames 32
}

test_mesh_receiver_caustics() {
    echo "Mesh-receiver caustics (glass sphere caustic on a diffuse sphere receiver, no floor plane):"
    # A grey receiver seen from above: a white one saturated under the point light, so the
    # caustic only showed while the glass was wrongly opaque and shadowed it (2026-10-14).
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "mesh receiver caustics" \
        --objects type=sphere:material=glass:color=#DDEEFF:size=1:pos=0,0,0 \
        --objects type=sphere:size=3:pos=0,-5,0:color=#404040 \
        --camera-pos 0,3,5 --camera-lookat 0,-1.8,0 \
        --caustics --caustics-photons 1000 --caustics-iterations 1 \
        --light point:0,10,0:500
}

test_frosted_glass_caustics() {
    echo "Frosted-glass caustics (rough dielectric — spread vs sharp Caustics scene):"
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "frosted glass caustics" \
        --objects type=sphere:material=glass:roughness=0.4:size=1:pos=0,0,0 \
        --caustics --caustics-photons 1000 --caustics-iterations 1 \
        --plane y:-2 --light point:0,10,0:500
}

test_caustics_intensity() {
    echo "Caustics intensity (caustic radiance multiplied by 2):"
    # The caustic must be in view and below white: on the default checker floor under a 500 light
    # it showed only through the sphere, on squares already clamped, and intensity 5 rendered
    # identical to 1. Grey floor, dimmer light, camera looking down past a smaller sphere. At
    # intensity 1 this caustic matches an analytic trace of the ball (peak 2.5x the unshadowed
    # floor); 500k photons x 10 iterations keep it smooth instead of a field of photon disks, and
    # intensity 2 changes ~17,000 of 30,000 pixels against 1 (2026-12-08).
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "caustics intensity" \
        --objects type=sphere:material=glass:size=0.7 --caustics \
        --caustics-photons 500000 --caustics-iterations 10 --caustics-intensity 2 \
        --camera-pos 0,3.5,5 --camera-lookat 0,-1.6,0 \
        --plane y:-2 --plane-color 666666 --light point:0,10,0:150
}

test_torus_caustics() {
    echo "Torus caustics (mesh geometry):"
    # Renders the scene as-is (its baked HighQuality caustics). A CLI photon override is not
    # possible here: --caustics-photons requires the --caustics flag, which --scene mode does
    # not set (caustics come from the scene). Deterministic, so it matches its reference.
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "torus caustics" \
        --scene examples.dsl.ParametricTorusCaustics
}

test_icosahedron_caustics() {
    echo "Icosahedron caustics (faceted mesh geometry):"
    # Seen from above on a light floor, with the point light at 150 (at 500 the floor saturates):
    # the facets throw a pattern of bright patches into the shadow.
    TIMEOUT=$CAUSTICS_TIMEOUT run_test "icosahedron caustics" \
        --objects type=icosahedron:size=0.8:material=glass \
        --plane y:-2 --plane-color CCCCCC --light point:0,10,0:150 \
        --camera-pos 0,4.5,4.5 --camera-lookat 0,-1.5,0 \
        --caustics --caustics-photons 20000 --caustics-iterations 2
}

test_caustics_ladder() {
    echo "Caustics ladder (C8 pbrt-reference gate, canonical + two-spheres @ 400x300):"
    # The C8 rung: render the canonical + two-spheres scenes as linear PFM at 400x300 and gate
    # against the committed pbrt-v4 references via caustics-validation/compare-caustics.sh
    # (loose whole-image MSE/FLIP bound). pbrt is NEVER invoked here — only the committed
    # references in scripts/reference-images/caustics/ are read. The tight delta-correlation
    # gate (compare-caustic-delta.sh) and the 800x600 full ladder stay in --full / manual.
    # Scenes are physical twins of caustics-validation/scenes/{canonical-caustics,two-spheres}.pbrt:
    # glass sphere(s) IOR 1.5, floor Y=-2 (grey 0.8), point light (0,10,0) @ 500, camera (0,1.5,6)->origin.
    local ladder_dir="$SCRIPT_DIR/caustics-validation"
    local ref_dir="$REFERENCE_DIR/caustics"
    local out_dir; out_dir="$(mktemp -d)"

    run_ladder_scene() {
        local name="$1" scene_ref="$2"
        shift 2
        SCENARIO_N=$((SCENARIO_N + 1))
        echo "[$SCENARIO_N/$SCENARIO_TOTAL] $name"
        should_skip_test "$name" && return 0
        local tag="${name// /_}"
        local out="$out_dir/${tag}.pfm"
        local cmp_log="$out_dir/${tag}.cmp"
        local failure_log; failure_log=$(failure_log_file "$name")
        rm -f "$failure_log"
        if run_menger_to_log "$failure_log" --headless --save-name "$out" \
                --width 400 --height 300 "$@" && [ -f "$out" ]; then
            rm -f "$failure_log"
            if "$ladder_dir/compare-caustics.sh" "$out" "$ref_dir/${scene_ref}_400x300.pfm" >"$cmp_log" 2>&1; then
                echo -e "  ${name} - pbrt-ref gate ${GREEN}✓${RESET}"
                sed 's/^/    /' "$cmp_log"
                ((PASSED++))
            else
                echo -e "  ${name} - pbrt-ref gate ${RED}✗${RESET}"
                sed 's/^/    /' "$cmp_log"
                ((FAILED++))
                FAILED_TESTS="$FAILED_TESTS\n  - $name (caustics-ladder pbrt-ref gate)"
                IMAGE_COMPARISON_FAILURES=$((IMAGE_COMPARISON_FAILURES + 1))
            fi
        else
            echo -e "  ${name} - ${RED}render failed${RESET}"
            print_failure_log "$name" "$failure_log"
            ((FAILED++))
            FAILED_TESTS="$FAILED_TESTS\n  - $name (caustics-ladder render failed)"
        fi
    }

    run_ladder_scene "caustics ladder canonical" "canonical-caustics" \
        --objects type=sphere:ior=1.5:size=1 \
        --plane y:-2 --plane-color '#CCCCCC' \
        --light point:0,10,0:500 \
        --camera-pos 0,1.5,6 --camera-lookat 0,0,0 \
        --caustics --caustics-photons "$CAUSTICS_LADDER_PHOTONS" --caustics-iterations "$CAUSTICS_LADDER_ITERS"

    run_ladder_scene "caustics ladder two-spheres" "two-spheres" \
        --objects type=sphere:ior=1.5:size=0.8:pos=-1.3,0,0 \
        --objects type=sphere:ior=1.5:size=0.8:pos=1.3,0,0 \
        --plane y:-2 --plane-color '#CCCCCC' \
        --light point:0,10,0:500 \
        --camera-pos 0,1.5,6 --camera-lookat 0,0,0 \
        --caustics --caustics-photons "$CAUSTICS_LADDER_PHOTONS" --caustics-iterations "$CAUSTICS_LADDER_ITERS"

    # The directional-light rung (menger#150): a level-2 glass sponge under a directional light.
    # Gates the fractions of blocked light the glass gives back against pbrt's (committed in
    # sponge-directional-reference.txt; no pbrt, no reference image), and that caustics plus
    # direct light never exceed the bare floor.
    run_ladder_sponge_gate() {
        local name="$1"
        SCENARIO_N=$((SCENARIO_N + 1))
        echo "[$SCENARIO_N/$SCENARIO_TOTAL] $name"
        should_skip_test "$name" && return 0
        local cmp_log="$out_dir/sponge-gate.log"
        if MENGER_BIN="$MENGER_BIN" OUT_DIR="$out_dir/sponge" PHOTONS=200000 ITERATIONS=10 \
                RUN_PREFIX="env __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a" \
                "$ladder_dir/compare-sponge-caustics.sh" gate >"$cmp_log" 2>&1; then
            echo -e "  ${name} - pbrt fraction gate ${GREEN}✓${RESET}"
            sed 's/^/    /' "$cmp_log"
            ((PASSED++))
        else
            echo -e "  ${name} - pbrt fraction gate ${RED}✗${RESET}"
            sed 's/^/    /' "$cmp_log"
            ((FAILED++))
            FAILED_TESTS="$FAILED_TESTS\n  - $name (caustics-ladder pbrt fraction gate)"
        fi
    }

    run_ladder_sponge_gate "caustics ladder directional sponge"

    rm -rf "$out_dir"
}

test_tesseract() {
    echo "Tesseract (4D Hypercube):"
    run_test "tesseract default rotation" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8
    run_test "tesseract custom XW rotation" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:rot-xw=45
    run_test "tesseract custom YW rotation" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:rot-yw=30
    run_test "tesseract custom ZW rotation" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:rot-zw=60
    run_test "tesseract all rotations" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:rot-xw=30:rot-yw=20:rot-zw=10
    run_test "tesseract custom projection" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:eye-w=5.0:screen-w=2.0
    # menger#65, #164: w scaled before rotation; 0.3 is a tesseract part-way grown out of a
    # cube. The test keeps its old name, which keys its reference image: the render is unchanged.
    run_test "tesseract w-scale" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:scale=1,1,1,0.3
    run_test "tesseract with color" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:color=#4488FF
    run_test_hd "tesseract with material" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:material=glass
    run_test "tesseract transparent" --plane y:-2 \
        --objects type=tesseract:pos=0,0,0:size=0.8:ior=1.5
    run_test "multiple tesseracts" --plane y:-2 \
        --objects type=tesseract:pos=-1,0,0:size=0.5 \
        --objects type=tesseract:pos=1,0,0:size=0.5
}

test_4d_sponges() {
    echo "4D Menger Sponges:"
    run_test "tesseract-sponge level 0" --plane y:-2 \
        --objects type=tesseract-sponge:level=0:pos=0,0,0:size=0.8
    run_test "tesseract-sponge level 1" --plane y:-2 \
        --objects type=tesseract-sponge:level=1:pos=0,0,0:size=0.8
    # Sprint 36 #8: level 2+ is deep enough recursion (faces shrink 3x per
    # level) to exercise the GPU4D projection kernel's degenerate-face
    # normal fallback -- level 0/1 faces are too large to ever trip it, so
    # this level was the actual regression coverage gap that let the
    # constant-wrong-normal bug ship undetected.
    run_test "tesseract-sponge level 2" --plane y:-2 \
        --objects type=tesseract-sponge:level=2:pos=0,0,0:size=0.8
    run_test "tesseract-sponge with rotation" --plane y:-2 \
        --objects type=tesseract-sponge:level=1:rot-xw=45:rot-yw=30:size=0.8
    run_test_hd "tesseract-sponge with material" --plane y:-2 \
        --objects type=tesseract-sponge:level=1:material=glass:size=1.6
    run_test "tesseract-sponge with edges" --plane y:-2 \
        --objects type=tesseract-sponge:level=1:edge-material=chrome:edge-radius=0.015:size=0.8
    run_test "mixed 4D sponge + tesseract" --plane y:-2 \
        --objects type=tesseract-sponge:level=1:pos=-1.5,0,0:size=0.5 \
        --objects type=tesseract:pos=1.5,0,0:size=0.5
    run_test "mixed 4D sponge + 3D sphere" --plane y:-2 \
        --objects type=tesseract-sponge:level=1:pos=-0.9,0,0:size=1.2 \
        --objects type=sphere:pos=1.5,0,0:size=0.5

    # Fractional level tests (hole caps fading in, F35). The tesseract-sponge scenes are
    # large enough to show the fading hole caps in detail (reviewed 2026-09-29).
    run_test "fractional level 0.5 (tesseract-sponge)" --plane y:-2 \
        --objects type=tesseract-sponge:level=0.5:size=1.6
    run_test "fractional level 1.25 (tesseract-sponge)" --plane y:-2 \
        --objects type=tesseract-sponge:level=1.25:size=1.6
    run_test "fractional level 1.5 (tesseract-sponge)" --plane y:-2 \
        --objects type=tesseract-sponge:level=1.5:size=1.6
    run_test_hd "fractional level with material" --plane y:-2 \
        --objects type=tesseract-sponge:level=1.5:material=glass:size=1.6
    run_test "fractional level with rotation" --plane y:-2 \
        --objects type=tesseract-sponge:level=1.3:rot-xw=30:rot-yw=20:size=1.2
    run_test "mixed fractional + integer levels" --plane y:-2 \
        --objects type=tesseract-sponge:level=1.5:pos=-1.2,0,0:size=0.5 \
        --objects type=tesseract-sponge:level=1:pos=1.2,0,0:size=0.5
}

test_menger4d() {
    echo "4D Menger Sponge (IFS intersection shader):"
    run_test "menger4d level 1" --plane y:-2 \
        --objects type=menger4d:level=1:pos=0,0,0:size=0.8
    run_test "menger4d level 2" --plane y:-2 \
        --objects type=menger4d:level=2:pos=0,0,0:size=0.8
    run_test "menger4d with rotation" --plane y:-2 \
        --objects type=menger4d:level=2:rot-xw=45:rot-yw=30:size=0.8
    run_test "menger4d dist-threshold 3" --plane y:-2 \
        --objects type=menger4d:level=2:dist-threshold=3:size=0.8
    run_test "menger4d with color" --plane y:-2 \
        --objects type=menger4d:level=1:color=#4488FF:size=0.8
    # Gold and a closer camera: a chrome sponge at the default distance only mirrored the floor.
    run_test "menger4d with material" --plane y:-2 \
        --objects type=menger4d:level=1:material=gold:size=0.8 \
        --camera-pos 1.5,1,2.5 --camera-lookat 0,0,0
    run_test "menger4d fractional level 1.5" --plane y:-2 \
        --objects type=menger4d:level=1.5:pos=0,0,0:size=0.8
    run_test "menger4d fractional level 2.5" --plane y:-2 \
        --objects type=menger4d:level=2.5:pos=0,0,0:size=0.8
    run_test "menger4d fractional level 1.5 with color" --plane y:-2 \
        --objects type=menger4d:level=1.5:color=#4488FF:size=0.8
    run_test "menger4d two instances" --plane y:-2 \
        --objects type=menger4d:level=2:pos=-1.2,0,0:size=0.8 \
        --objects type=menger4d:level=2:pos=1.2,0,0:size=0.8
    # menger#134: the three IFS fractals and a sphere in one scene ("No builder found" before).
    run_test "4D IFS fractals mixed with a sphere" --plane y:-1 \
        --camera-pos 0,1.5,6 --camera-lookat 0,-0.2,0 --camera-up 0,1,0 \
        --objects type=menger4d:level=2:pos=-1.6,0,0:size=0.8 \
        --objects type=sierpinski4d:level=3:pos=0,0,0:size=0.8:color=#e04040 \
        --objects type=hexadecachoron4d:level=3:pos=1.6,0,0:size=0.8:color=#40a0e0 \
        --objects type=sphere:pos=0,-0.7,1.2:size=0.3:material=chrome
}

test_sierpinski4d() {
    echo "4D Sierpinski (IFS shader):"
    run_test "sierpinski4d level 1" --plane y:-2 \
        --objects type=sierpinski4d:level=1:pos=0,0,0:size=0.8
    run_test "sierpinski4d level 2" --plane y:-2 \
        --objects type=sierpinski4d:level=2:pos=0,0,0:size=0.8
    run_test "sierpinski4d with rotation" --plane y:-2 \
        --objects type=sierpinski4d:level=2:rot-xw=45:rot-yw=30:size=0.8
    run_test "sierpinski4d with color" --plane y:-2 \
        --objects type=sierpinski4d:level=1:color=#4488FF:size=0.8
    run_test "sierpinski4d with material" --plane y:-2 \
        --objects type=sierpinski4d:level=1:material=chrome:size=0.8
    run_test "sierpinski4d two instances" --plane y:-2 \
        --objects type=sierpinski4d:level=2:pos=-1.2,0,0:size=0.8 \
        --objects type=sierpinski4d:level=2:pos=1.2,0,0:size=0.8
}

test_hexadecachoron4d() {
    echo "4D Hexadecachoron (IFS shader):"
    run_test "hexadecachoron4d level 1" --plane y:-2 \
        --objects type=hexadecachoron4d:level=1:pos=0,0,0:size=0.8
    run_test "hexadecachoron4d level 2" --plane y:-2 \
        --objects type=hexadecachoron4d:level=2:pos=0,0,0:size=0.8
    run_test "hexadecachoron4d with rotation" --plane y:-2 \
        --objects type=hexadecachoron4d:level=2:rot-xw=45:rot-yw=30:size=0.8
    run_test "hexadecachoron4d with color" --plane y:-2 \
        --objects type=hexadecachoron4d:level=1:color=#4488FF:size=0.8
    run_test "hexadecachoron4d with material" --plane y:-2 \
        --objects type=hexadecachoron4d:level=1:material=chrome:size=0.8
}

test_cli_animation() {
    echo "CLI Animation (--animate flag):"
    local temp_dir
    temp_dir=$(mktemp -d)

    local rot_passed=false
    if __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --objects type=menger4d:level=2:size=0.8 --plane y:-2 \
        --animate "frames=3:rot-x-w=0-90" \
        --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --save-name "${temp_dir}/rot_%03d.png" >/dev/null 2>&1; then
        local frame_count=0
        for f in "${temp_dir}"/rot_*.png; do
            [ -f "$f" ] && ((frame_count++))
        done
        [ "$frame_count" -eq 3 ] && rot_passed=true
    fi

    if $rot_passed; then
        ((PASSED++))
        echo -e "  CLI animate menger4d rot-x-w (3 frames) ${GREEN}✓${RESET}"
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - CLI animate menger4d rot-x-w (execution or frame count failed)"
        echo -e "  CLI animate menger4d rot-x-w (3 frames) ${RED}✗${RESET}"
    fi

    local level_passed=false
    if __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --objects type=menger4d:level=2:size=0.8 --plane y:-2 \
        --animate "frames=3:level=1-3" \
        --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --save-name "${temp_dir}/level_%03d.png" >/dev/null 2>&1; then
        local frame_count=0
        for f in "${temp_dir}"/level_*.png; do
            [ -f "$f" ] && ((frame_count++))
        done
        [ "$frame_count" -eq 3 ] && level_passed=true
    fi

    if $level_passed; then
        ((PASSED++))
        echo -e "  CLI animate menger4d level sweep (3 frames) ${GREEN}✓${RESET}"
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - CLI animate menger4d level sweep (execution or frame count failed)"
        echo -e "  CLI animate menger4d level sweep (3 frames) ${RED}✗${RESET}"
    fi

    rm -rf "$temp_dir"
}

test_3d_fractional_sponges() {
    echo "3D Fractional Sponges:"
    # SpongeMesh fractional levels
    run_test "sponge fractional level 0.5" --plane y:-2 \
        --objects type=sponge:level=0.5:size=0.8
    run_test "sponge fractional level 1.25" --plane y:-2 \
        --objects type=sponge:level=1.25:size=0.8
    run_test "sponge fractional level 1.5" --plane y:-2 \
        --objects type=sponge:level=1.5:size=0.8
    run_test "sponge fractional level 1.75" --plane y:-2 \
        --objects type=sponge:level=1.75:size=0.8

    # Fractional levels with materials
    run_test "sponge fractional with glass" --plane y:-2 \
        --objects type=sponge:level=1.5:material=glass:size=0.8
    run_test "sponge fractional with color" --plane y:-2 \
        --objects type=sponge:level=1.3:color=#FF4488:size=0.8

    # Two refractive fractional objects whose light paths cross: every combination of their
    # levels is rendered (2^k) and mixed (lene/menger#69). A blue glass sponge at 0.2 partly
    # hidden by a red glass sponge at 1.3 -- a stand-in for a Sierpinski tetrahedron until
    # the Platonic fractals exist (backlog B-PLATOFRAC).
    run_test "two crossing glass sponges fractional 0.2 and 1.3" --plane y:-1.2 \
        --objects type=sponge:level=0.2:size=1.6:material=glass:color=#7799FF \
        --objects type=sponge:level=1.3:pos=0.35,0.15,1.3:size=1.0:material=glass:color=#FF7777 \
        --camera-pos 0.5,0.8,4.4 --camera-lookat 0,0,0

    # A material inside the band of the refractive switch (IOR 1.025 to 1.10) is drawn on both
    # sides of it, plain and refractive, and the two renders are mixed (lene/optix-jni#137).
    # The glass (IOR 1.5) and chrome rows are the same scene outside the band: the review
    # reference of the band scene is judged against them.
    run_test_hd "sponge fractional in the refractive band" --plane y:-2 \
        --objects type=sponge:level=1.5:material=glass:ior=1.07:size=0.8
    run_test_hd "sponge fractional in the refractive band, as glass" --plane y:-2 \
        --objects type=sponge:level=1.5:material=glass:size=0.8
    run_test_hd "sponge fractional in the refractive band, as chrome" --plane y:-2 \
        --objects type=sponge:level=1.5:material=chrome:size=0.8
    run_test_hd "sponge whole level in the refractive band" --plane y:-2 \
        --objects type=sponge:level=2:material=glass:ior=1.07:size=0.8

    # Mixed fractional and integer levels
    run_test "mixed sponge fractional + integer" --plane y:-2 \
        --objects type=sponge:level=1.5:pos=-1.2,0,0:size=0.5 \
        --objects type=sponge:level=1:pos=1.2,0,0:size=0.5

    # Edge cases
    run_test "sponge very small fractional part" --plane y:-2 \
        --objects type=sponge:level=1.01:size=0.8
}

test_file_output() {
    echo "File Output:"
    run_test_with_output "save PNG" "test_output.png" \
        --objects type=sphere --headless --save-name test_output.png --plane y:-2
    run_test_with_output "save with AA" "test_aa.png" \
        --objects type=sphere --antialiasing --headless --save-name test_aa.png --plane y:-2
}

test_headless() {
    echo "Headless Mode:"
    run_test_with_output "headless sphere" "test_headless_sphere.png" \
        --objects type=sphere --headless --save-name test_headless_sphere.png --plane y:-2
    run_test_with_output "headless cube" "test_headless_cube.png" \
        --objects type=cube --headless --save-name test_headless_cube.png --plane y:-2
    run_test_with_output "headless tesseract" "test_headless_tesseract.png" \
        --objects type=tesseract --headless --save-name test_headless_tesseract.png --plane y:-2
    run_test_with_output "headless multi-object" "test_headless_multi.png" \
        --objects type=sphere:pos=-1,0,0 --objects type=cube:pos=1,0,0 \
        --headless --save-name test_headless_multi.png --plane y:-2
    # Sprint 18.1 / TD-5: distinct triangle-mesh types coexist in one scene
    run_test_with_output "headless cube + tesseract" "test_headless_cube_tesseract.png" \
        --objects type=cube:pos=-1.2,0,0 --objects type=tesseract:pos=1.2,0,0 \
        --headless --save-name test_headless_cube_tesseract.png --plane y:-2
    run_test_with_output "headless sphere + cube + sponge" "test_headless_three_types.png" \
        --objects type=sphere:pos=-1.8,0,0 \
        --objects type=cube:pos=0,0,0 \
        --objects type=sponge:level=1:pos=1.8,0,0 \
        --headless --save-name test_headless_three_types.png --plane y:-2
    run_test_should_fail "headless without save-name" --objects type=sphere --headless --plane y:-2
}

test_dsl_scenes() {
    echo "DSL Scenes:"
    run_test "DSL SimpleScene" --scene examples.dsl.SimpleScene
    run_test "DSL ThreeMaterials" --scene examples.dsl.ThreeMaterials
    run_test "DSL GlassSphere" --scene examples.dsl.GlassSphere
    # TesseractDemo is a wireframe scene: thin edges leave a near-uniform background
    # that legitimately trips the all-red-render detector. Allow uniform output.
    run_test_hd "DSL TesseractDemo" --allow-uniform-render --scene examples.dsl.TesseractDemo
    run_test_hd "DSL PolytopeGallery" --allow-uniform-render --scene examples.dsl.PolytopeGallery
    run_test "DSL FilmSphere" --scene examples.dsl.FilmSphere
    run_test "DSL SpongeShowcase" --scene examples.dsl.SpongeShowcase
    run_test "DSL MengerShowcase" --scene examples.dsl.MengerShowcase
    run_test "DSL CausticsDemo" --scene examples.dsl.CausticsDemo
    run_test "DSL CustomMaterials" --scene examples.dsl.CustomMaterials
    run_test "DSL ComplexLighting" --scene examples.dsl.ComplexLighting
    run_test "DSL ReusableComponents" --scene examples.dsl.ReusableComponents
    run_test "DSL MixedMetallicShowcase" --scene examples.dsl.MixedMetallicShowcase
    run_test "DSL VideoTextureCube" \
        --scene examples.dsl.VideoTextureCube \
        --texture-dir menger-geometry/src/test/resources/
    run_test "DSL EnvMapVideoSponge" \
        --scene examples.dsl.EnvMapVideoSponge \
        --texture-dir menger-geometry/src/test/resources/ \
        --t 0.5
    # t = 0.25 shows the video's red frame: the chrome sponge's reflection follows the video.
    run_test "DSL EnvMapVideoSponge red frame" \
        --scene examples.dsl.EnvMapVideoSponge \
        --texture-dir menger-geometry/src/test/resources/ \
        --t 0.25
    run_test "DSL EnvMapDemo (IBL importance-sampled env lighting + accumulation)" \
        --scene examples.dsl.EnvMapDemo \
        --texture-dir menger-app/src/test/resources/
    # The sun of an env map as the key light (Sun.fromEnvMap): IBL leaves the map's sun out, so
    # it counts once, as the Sun; physical IBL, ACES. The map is the committed test sunset.
    run_test "DSL SunFromEnvMap (the env map's sun as a Sun key light, left out of the IBL)" \
        --scene examples.dsl.envmap.SunFromEnvMap \
        --texture-dir menger-app/src/test/resources/
    run_test "DSL TrefoilKnot" --scene examples.dsl.TrefoilKnot
    # Sprint 35 §4.7 F14: close manual/integration gap — scenes were manual-only.
    # Reference images generated via UPDATE_BASELINE on GPU runner.
    run_test "DSL CausticsReferenceDefault" --scene examples.dsl.CausticsReferenceDefault
    run_test "DSL DiamondFire" --scene examples.dsl.DiamondFire --allow-uniform-render
    # Camera.fov (menger#201): three spheres at 35 degrees horizontal, from far back; the default
    # 45 is every other scene here, whose references did not change.
    run_test "DSL NarrowFieldOfView" --scene examples.dsl.NarrowFieldOfView
    run_test "DSL ParametricKleinBottle" --scene examples.dsl.ParametricKleinBottle
    run_test "DSL ParametricKleinBottleFilm" --scene examples.dsl.ParametricKleinBottleFilm
    run_test "DSL ParametricMoebius" --scene examples.dsl.ParametricMoebius
    run_test "DSL ParametricTorus" --scene examples.dsl.ParametricTorus
    run_test "DSL ParametricWavySheet" --scene examples.dsl.ParametricWavySheet
    run_test "DSL PrismDispersion" --scene examples.dsl.PrismDispersion --allow-uniform-render
    run_test "DSL RenderSettingsDemo" --scene examples.dsl.RenderSettingsDemo
}

test_t_animation() {
    echo "t-Parameter Animation:"
    # Freeze-frame: animated scene evaluated at a fixed t value
    run_test "t-animation freeze-frame OrbitingSphere" \
        --scene examples.dsl.OrbitingSphere --t 0.5
    run_test "t-animation freeze-frame PulsingSponge" \
        --scene examples.dsl.PulsingSponge --t 1.0
    run_test "t-animation freeze-frame SpongeLevelAnimation" \
        --scene examples.dsl.SpongeLevelAnimation --t 0.5
    # The cube-to-tesseract hand-over at t = 1 (menger#132): the cube at w scale 0, the Film
    # tesseract just after it (scale 0.06), and halfway through the extrusion.
    run_test "t-animation freeze-frame CubeToTesseract cube" \
        --scene examples.dsl.CubeToTesseract --t 0.9
    run_test "t-animation freeze-frame CubeToTesseract hand-over" \
        --scene examples.dsl.CubeToTesseract --t 1.25
    run_test "t-animation freeze-frame CubeToTesseract extrusion" \
        --scene examples.dsl.CubeToTesseract --t 3
    # The tesseract lifted into 5D (menger#162): unturned, turned in xv (end of the first third
    # of the 8 s), then in xv, yv and zv -- CPU path through the perspective chain, no 4D fast
    # path.
    run_test "t-animation freeze-frame TesseractToPenteract unturned" \
        --scene examples.dsl.TesseractToPenteract --t 0
    run_test "t-animation freeze-frame TesseractToPenteract xv" \
        --scene examples.dsl.TesseractToPenteract --t 2.6666667
    run_test "t-animation freeze-frame TesseractToPenteract xv yv zv" \
        --scene examples.dsl.TesseractToPenteract --t 8
    # The hexeract (6-cube) turning in the xu plane (menger#163): CPU faces and 192 edge tubes
    # through the three-stage chain, unturned, then turned 45 and 90 degrees (16 s loop).
    run_test "t-animation freeze-frame HexeractTurning unturned" \
        --scene examples.dsl.HexeractTurning --t 0
    run_test "t-animation freeze-frame HexeractTurning xu 45" \
        --scene examples.dsl.HexeractTurning --t 2
    run_test "t-animation freeze-frame HexeractTurning xu 90" \
        --scene examples.dsl.HexeractTurning --t 4
    # The penteract folding out of the tesseract along v (menger#164): the scale of the newest
    # axis at 0.5 (t = 3 of the 12 s loop) and at 1 (t = 6), turned in xv and xz.
    run_test "t-animation freeze-frame PenteractFold scale 0.5" \
        --scene examples.dsl.PenteractFold --t 3
    run_test "t-animation freeze-frame PenteractFold scale 1" \
        --scene examples.dsl.PenteractFold --t 6
    # The 5D sponge breathing between level 0 and 2 (menger#166), opaque throughout:
    # level 0.5 (chrome turning grey, hole caps fading in), level 1 and level 2 (grey plastic),
    # at t = 2.6108146, 4 and 8 of the 16 s loop. The level is 2 * smoothstep(t / 8) up to
    # t = 8, so level 1 is at t = 4 and level 0.5 where 3x^2 - 2x^3 = 0.25, x = t / 8.
    run_test "t-animation freeze-frame PenteractSpongeBreath level 0.5" \
        --scene examples.dsl.PenteractSpongeBreath --t 2.6108146
    run_test "t-animation freeze-frame PenteractSpongeBreath level 1" \
        --scene examples.dsl.PenteractSpongeBreath --t 4
    run_test "t-animation freeze-frame PenteractSpongeBreath level 2" \
        --scene examples.dsl.PenteractSpongeBreath --t 8
    # A per-vertex colouring of a projected nD object (menger#192): a tesseract coloured by w
    # (the CPU projection, since the colour has no GPU path) and a 5D sponge coloured by its eye
    # distance at the two down-projections, d(0) and d(1).
    run_test "DSL ColouredTesseract (view and object coordinates colourings)" \
        --scene examples.dsl.ColouredTesseract
    run_test "DSL ColouredPenteractSponge (eye distance colouring, two stages)" \
        --scene examples.dsl.ColouredPenteractSponge
    # The 5- and 6-cube and their sponges on their own, turned in xw, yv (and zu): the cubes as
    # a film with gold edges, the sponges in blue-tinted glass so the inner cells show.
    run_test "DSL PenteractStill" --scene examples.dsl.stills.PenteractStill
    run_test "DSL HexeractStill" --scene examples.dsl.stills.HexeractStill
    run_test "DSL PenteractSponge1" --scene examples.dsl.stills.PenteractSponge1
    run_test "DSL HexeractSponge1" --scene examples.dsl.stills.HexeractSponge1

    # The dimension ladder (menger#160, top dimension 6, a cycle of 180 s): t = 0 and the middle of
    # each segment worth a frame, in seconds. These t values are the one place the frames are
    # defined: DimensionLadderSuite checks that each falls in the segment its name says, and
    # manual-test.sh uses the same values. The scene needs the Kiara 8K HDRI
    # (scripts/fetch-kiara-hdri.sh 8k kiara_4_mid-morning), so each frame is
    # skipped (SKIP, not FAIL) when it is missing.
    local kiara="assets/hdri/kiara_4_mid-morning_8k.hdr" name
    name="t-animation freeze-frame DimensionLadder cube"           # the seam, t = 0
    require_asset "$kiara" "$name" && run_test "$name" --scene examples.dsl.ladder.DimensionLadder --t 0
    name="t-animation freeze-frame DimensionLadder 3D breath"      # Breath(3), middle
    require_asset "$kiara" "$name" && run_test "$name" --scene examples.dsl.ladder.DimensionLadder --t 22.73684
    name="t-animation freeze-frame DimensionLadder fold 4D"        # Fold(4), middle
    require_asset "$kiara" "$name" && run_test "$name" --scene examples.dsl.ladder.DimensionLadder --t 51.15789
    name="t-animation freeze-frame DimensionLadder breath 4D"      # Breath(4), middle
    require_asset "$kiara" "$name" && run_test "$name" --scene examples.dsl.ladder.DimensionLadder --t 72
    name="t-animation freeze-frame DimensionLadder fold 5D"        # Fold(5), middle
    require_asset "$kiara" "$name" && run_test "$name" --scene examples.dsl.ladder.DimensionLadder --t 92.84211
    name="t-animation freeze-frame DimensionLadder breath 6D"      # Breath(6), the top, middle
    require_asset "$kiara" "$name" && run_test "$name" --scene examples.dsl.ladder.DimensionLadder --t 140.21054
    name="t-animation freeze-frame DimensionLadder descent"        # the descent, middle (Collapse 5)
    require_asset "$kiara" "$name" && run_test "$name" --scene examples.dsl.ladder.DimensionLadder --t 162

    # Multi-frame animation: 3 frames for speed
    local temp_dir
    temp_dir=$(mktemp -d)
    local test_passed=false

    if __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --scene examples.dsl.OrbitingSphere \
        --frames 3 --start-t 0 --end-t 1 \
        --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --save-name "${temp_dir}/orbit_%04d.png" >/dev/null 2>&1; then
        # Verify all 3 frames were created
        local frame_count=0
        for f in "${temp_dir}"/orbit_*.png; do
            [ -f "$f" ] && ((frame_count++))
        done
        if [ "$frame_count" -eq 3 ]; then
            test_passed=true
        fi
    fi

    if $test_passed; then
        ((PASSED++))
        echo -e "  t-animation multi-frame (3 frames) ${GREEN}✓${RESET}"
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - t-animation multi-frame (execution or frame count failed)"
        echo -e "  t-animation multi-frame (3 frames) ${RED}✗${RESET}"
    fi

    rm -rf "$temp_dir"
}

# The colored-shadow scenes (lene/menger#195). The default camera looks level and the default
# light sends a sphere's shadow to the floor in front of the camera, out of frame: the shadow
# must be in view, clear of the sphere, for its colour to show. The glass sphere is 1.0 across,
# half a unit above the origin, so its shadow is large.
COLORED_SHADOW_VIEW=(--plane y:-2 --camera-pos 0,3,5 --camera-lookat 0,-1,0
                     --light directional:0.3,-1,0.1:2.0)
COLORED_SHADOW_SPHERE="type=sphere:pos=0,-0.5,0:size=1.0:ior=1.5"
# The same scene without the object (the lit floor): a sphere too small and too far to be seen.
NO_OBJECT_SPEC="type=sphere:pos=0,50,0:size=0.01"
SHADOW_TINT_CHECK="$SCRIPT_DIR/check_shadow_tint.py"

# Fail unless the colored shadow of a scene lies on the floor, tinted the given channel.
# Renders the scene with colored shadows, with scalar shadows (to find the sphere) and without
# the object (the lit floor), and hands the three to check_shadow_tint.py.
# Usage: check_shadow_tint <name> <R|G|B> <object spec> <menger args except objects and shadows>
check_shadow_tint() {
    local name="$1" channel="$2" object="$3"
    shift 3
    should_skip_test "$name" && return 0
    [ "$UPDATE_REFERENCES" = true ] && return 0

    local base="test_tint_$$_${RANDOM}"
    local scene="${base}_scene.png" scalar="${base}_scalar.png" floor="${base}_floor.png"
    local size=(--headless --width "$TEST_WIDTH" --height "$TEST_HEIGHT")
    local rendered=true
    run_menger_to_log /dev/null "${size[@]}" --save-name "$scene" "$@" --objects "$object" \
        --transparent-shadows || rendered=false
    run_menger_to_log /dev/null "${size[@]}" --save-name "$scalar" "$@" --objects "$object" || rendered=false
    run_menger_to_log /dev/null "${size[@]}" --save-name "$floor" "$@" \
        --objects "$NO_OBJECT_SPEC" || rendered=false

    local message
    if $rendered && message=$(python3 "$SHADOW_TINT_CHECK" "$scene" "$scalar" "$floor" "$channel"); then
        ((PASSED++))
        echo -e "  ${name} (${message}) ${GREEN}✓${RESET}"
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - ${name} (${message:-render failed})"
        echo -e "  ${name} - ${message:-render failed} ${RED}✗${RESET}"
    fi
    rm -f "$scene" "$scalar" "$floor"
}

test_colored_shadows() {
    echo "Colored Shadows:"

    # Colored shadow tests: the shadow is in view, and check_shadow_tint fails when it is missing
    # or untinted (the earlier scenes had no shadow in frame and passed regardless).
    run_test "colored shadow red sphere" --transparent-shadows "${COLORED_SHADOW_VIEW[@]}" \
        --objects "${COLORED_SHADOW_SPHERE}:color=#FF000080"
    check_shadow_tint "colored shadow red tint" R "${COLORED_SHADOW_SPHERE}:color=#FF000080" \
        "${COLORED_SHADOW_VIEW[@]}"

    run_test "colored shadow green sphere" --transparent-shadows "${COLORED_SHADOW_VIEW[@]}" \
        --objects "${COLORED_SHADOW_SPHERE}:color=#00FF0080"
    check_shadow_tint "colored shadow green tint" G "${COLORED_SHADOW_SPHERE}:color=#00FF0080" \
        "${COLORED_SHADOW_VIEW[@]}"

    run_test "colored shadow blue sphere" --transparent-shadows "${COLORED_SHADOW_VIEW[@]}" \
        --objects "${COLORED_SHADOW_SPHERE}:color=#0000FF80"
    check_shadow_tint "colored shadow blue tint" B "${COLORED_SHADOW_SPHERE}:color=#0000FF80" \
        "${COLORED_SHADOW_VIEW[@]}"

    # Verify transparent-shadows produces different output than scalar shadows
    # Render same scene WITH and WITHOUT --transparent-shadows, then compare. The scene is the
    # red one above, shadow in view: they differ in the shadow, not only in the sphere.
    local temp_with="test_cshadow_with_$$_${RANDOM}.png"
    local temp_without="test_cshadow_without_$$_${RANDOM}.png"
    rm -f "$temp_with" "$temp_without"

    local rendered_both=true
    local red_object="${COLORED_SHADOW_SPHERE}:color=#FF000080"

    if ! __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --save-name "$temp_with" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --transparent-shadows "${COLORED_SHADOW_VIEW[@]}" --objects "$red_object" \
        >/dev/null 2>&1 || [ ! -f "$temp_with" ]; then
        rendered_both=false
    fi

    if ! __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --save-name "$temp_without" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        "${COLORED_SHADOW_VIEW[@]}" --objects "$red_object" \
        >/dev/null 2>&1 || [ ! -f "$temp_without" ]; then
        rendered_both=false
    fi

    if $rendered_both && [ -f "$temp_with" ] && [ -f "$temp_without" ]; then
        # Compare the two images — they should DIFFER
        local diff_pixels
        diff_pixels=$(compare -metric AE "$temp_with" "$temp_without" /dev/null 2>&1) || true

        if [ "$diff_pixels" -gt 0 ] 2>/dev/null; then
            ((PASSED++))
            echo -e "  colored vs scalar shadows differ (${diff_pixels}px) ${GREEN}✓${RESET}"
        else
            ((FAILED++))
            FAILED_TESTS="$FAILED_TESTS\n  - colored vs scalar shadows differ (images identical)"
            echo -e "  colored vs scalar shadows differ - images identical ${RED}✗${RESET}"
        fi
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - colored vs scalar shadows differ (render failed)"
        echo -e "  colored vs scalar shadows differ - render failed ${RED}✗${RESET}"
    fi

    rm -f "$temp_with" "$temp_without"
}

test_parametric_caustics_comparison() {
    echo "Parametric caustics comparison:"

    local prim_out="test_prim_caustics_$$.png"
    local para_out="test_para_caustics_$$.png"

    # Analytic sphere vs tessellated sphere with an IDENTICAL scene (CausticsCanonical and
    # ParametricSphereCaustics share the same camera/light/floor/caustics) so the only
    # difference is the geometry — this is what makes the pixel diff a meaningful check that
    # mesh-geometry caustics track the analytic primitive.
    TIMEOUT=$CAUSTICS_TIMEOUT xvfb-run -a $MENGER_BIN --headless \
        --save-name "$prim_out" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --scene examples.dsl.CausticsCanonical > /dev/null 2>&1 || true

    TIMEOUT=$CAUSTICS_TIMEOUT xvfb-run -a $MENGER_BIN --headless \
        --save-name "$para_out" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --scene examples.dsl.ParametricSphereCaustics > /dev/null 2>&1 || true

    if [ ! -f "$prim_out" ] || [ ! -f "$para_out" ]; then
        echo -e "  ${YELLOW}SKIP${RESET}: could not render one or both caustic images"
        rm -f "$prim_out" "$para_out"
        return
    fi

    # Measured ~10% (analytic vs 32x16-tessellated glass sphere at fuzz 5%); headroom for
    # photon noise. NOTE fuzz 5% below: whole-image fuzz-0 diff is ~31%, but that is almost all
    # trivial sub-threshold per-pixel shading deltas from the coarse tessellation — a meaningless
    # gate. -fuzz 5% counts only structural differences (silhouette + caustic shape), which is
    # what "does the mesh caustic track the analytic one" actually means.
    local pass_threshold=18
    local diff_pixels total_pixels diff_pct ok
    # `compare -metric AE` exits non-zero whenever the images differ at all (AE > 0) — the
    # normal case here — so do NOT swallow a non-zero exit as an error (a prior `|| diff_pixels=0`
    # did exactly that, making this test pass unconditionally). Capture the count; treat only a
    # non-numeric result (a genuine compare failure, e.g. size mismatch) as a hard failure.
    diff_pixels=$(compare -metric AE -fuzz 5% "$prim_out" "$para_out" null: 2>&1 | awk '{print $1}')
    if ! [[ "$diff_pixels" =~ ^[0-9]+$ ]]; then
        echo -e "  ${RED}FAIL${RESET}: image compare failed (${diff_pixels})"
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - parametric caustics comparison: image compare failed"
        rm -f "$prim_out" "$para_out"
        return
    fi
    total_pixels=$(identify -format "%[fx:w*h]" "$prim_out" 2>/dev/null) || total_pixels=1
    diff_pct=$(echo "scale=2; $diff_pixels * 100 / $total_pixels" | bc 2>/dev/null) || diff_pct=0
    ok=$(echo "$diff_pct <= $pass_threshold" | bc 2>/dev/null) || ok=0
    if [ "$ok" -eq 1 ]; then
        echo -e "  ${GREEN}PASS${RESET}: tessellated sphere caustics match the analytic sphere (diff: ${diff_pct}%)"
    else
        echo -e "  ${RED}FAIL${RESET}: caustic mismatch between analytic and tessellated sphere (diff: ${diff_pct}%)"
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - parametric sphere caustics: mismatch vs analytic sphere (diff: ${diff_pct}%)"
    fi
    rm -f "$prim_out" "$para_out"
}

test_area_lights() {
    echo "Area Lights (Soft Shadows):"
    # Basic area light renders successfully
    run_test "area light basic" \
        --objects type=sphere \
        --light "area:0,2,2:0,-1,0:1.5:4:10" \
        --plane y:-2 --camera-pos 0,3,5 --camera-lookat 0,-1,0

    # Larger radius → broader penumbra
    run_test "area light large radius" \
        --objects type=sphere \
        --light "area:0,2,2:0,-1,0:3.0:8:10" \
        --plane y:-2 --camera-pos 0,3,5 --camera-lookat 0,-1,0

    # Colored area light
    run_test "area light colored orange" \
        --objects type=sphere \
        --light "area:0,2,2:0,-1,0:1.5:4:10:ff8800" \
        --plane y:-2 --camera-pos 0,3,5 --camera-lookat 0,-1,0

    # Area light with transparent sphere — colored soft shadow
    # The light is high and to one side, a small disc: a shadow clear of the sphere that is not all
    # penumbra (lene/menger#195); check_shadow_tint fails when it is missing or untinted.
    local area_args=(--light "area:1,4,1:0,-1,0:0.4:16:30"
                     --plane y:-2 --camera-pos 0,3,5 --camera-lookat 0,-1,0)
    run_test "area light colored shadow" \
        --objects "type=sphere:color=#FF000066:ior=1.5" --transparent-shadows \
        "${area_args[@]}"
    check_shadow_tint "area light colored shadow tint" R "type=sphere:color=#FF000066:ior=1.5" \
        "${area_args[@]}"

    # Verify soft shadow is visually distinct from hard point shadow
    local soft_png="test_area_soft_$$.png"
    local hard_png="test_area_hard_$$.png"
    local base_args="--objects type=sphere --plane y:-2 --camera-pos 0,3,5 --camera-lookat 0,-1,0"

    if $MENGER_BIN $base_args --light "area:0,2,2:0,-1,0:2.0:8:10" \
            --headless --save-name "$soft_png" 2>/dev/null ; then
        if $MENGER_BIN $base_args --light "point:0,2,2:10" \
                --headless --save-name "$hard_png" 2>/dev/null ; then
            local diff_pixels
            diff_pixels=$(compare -metric AE "$soft_png" "$hard_png" /dev/null 2>&1) || true
            if [ "${diff_pixels:-0}" -gt 100 ] 2>/dev/null; then
                ((PASSED++))
                echo -e "  soft vs hard shadow differ (${diff_pixels}px) ${GREEN}✓${RESET}"
            else
                ((FAILED++))
                FAILED_TESTS="$FAILED_TESTS\n  - soft vs hard shadow differ (images identical or compare failed)"
                echo -e "  soft vs hard shadow — images identical or compare failed ${RED}✗${RESET}"
            fi
        fi
    fi
    rm -f "$soft_png" "$hard_png"
}

test_platonic_solids() {
    echo "Platonic Solids:"
    # TODO: add reference image comparison after first run
    run_test "tetrahedron" --objects type=tetrahedron:size=0.8 --plane y:-2
    run_test "octahedron" --objects type=octahedron:size=0.8 --plane y:-2
    run_test "icosahedron" --objects type=icosahedron:size=0.8 --plane y:-2
    run_test "dodecahedron" --objects type=dodecahedron:size=0.8 --plane y:-2
    run_test "tetrahedron with material" --objects type=tetrahedron:size=0.8:material=glass --plane y:-2
    run_test "octahedron with color" --objects type=octahedron:size=0.8:color=#FF8844 --plane y:-2
    run_test "parametric-sphere-dsl" --scene examples.dsl.ParametricSphere --plane y:-2
    run_test "mixed platonic solids" --plane y:-2 \
        --objects type=tetrahedron:pos=-1.5,0,0:size=0.5 \
        --objects type=icosahedron:pos=1.5,0,0:size=0.5
}

test_plane() {
    echo "Planes (IS-based first-class geometry):"
    run_test "plane chrome floor" --objects type=plane:pos=0,-2,0:material=chrome
    run_test "plane metal floor" --objects type=plane:pos=0,-2,0:material=metal --allow-uniform-render
    run_test "plane glass wall" --objects type=plane:normal=0,0,1:distance=-3:material=glass --allow-uniform-render
    run_test "plane + sphere" --objects type=plane:pos=0,-2,0:material=chrome --objects type=sphere:pos=0,0,0:material=glass
    run_test "plane IS ceiling double-sided" --objects type=plane:normal=0,-1,0:distance=-3:material=matte --allow-uniform-render
    run_test "plane IS checker" --objects "type=plane:pos=0,-2,0:color=#FFFFFF:color2=#333333:checker-size=0.5:material=matte"
}

test_cone_plane_textures() {
    echo "Cone and Plane Image Textures (Task 21.6):"
    run_test "cone with image texture" \
        --texture-dir "$TEST_ASSETS_DIR" \
        --objects "type=cone:apex=0,1,0:base=0,-1,0:radius=0.5:texture=test_checker.png" \
        --plane y:-2
    run_test "plane IS with image texture" \
        --objects "type=plane:pos=0,-2,0:texture=scripts/test-assets/test_checker.png:material=matte"
}

test_cross() {
    echo "Coordinate Cross:"
    run_test "cross default" --objects type=sphere --cross --plane y:-2
    run_test "cross custom length" --objects type=sphere --cross --cross-length 3.0 --plane y:-2
    run_test "cross material" --objects type=sphere --cross --cross-material chrome --plane y:-2
}

test_global_rotation() {
    echo "Global rotation flags (Sprint 36 H5.1):"
    run_test "global rot-x on a 3D object" --objects type=cube:material=gold --rot-x 45 --plane y:-2
    run_test "global rot-x-w on a 4D object" \
        --objects type=menger4d:level=1:material=gold --rot-x-w 45 --plane y:-2
}

test_material_color_tint() {
    echo "Material + color tint (Sprint 36 H5.3):"
    run_test "gold material tinted red via color=" \
        --objects "type=sphere:material=gold:color=#ff0000" --plane y:-2
}

test_4d_polytopes() {
    echo "4D Polytopes:"
    run_test "pentachoron" --objects type=pentachoron:size=0.8 --allow-uniform-render --plane y:-2
    run_test "16-cell" --objects type=16-cell:size=0.8 --allow-uniform-render --plane y:-2
    run_test "24-cell" --objects type=24-cell:size=0.8 --allow-uniform-render --plane y:-2
    run_test_hires "600-cell" --objects type=600-cell:size=0.8 --allow-uniform-render --plane y:-2
    run_test_hires "120-cell" --objects type=120-cell:size=0.8 --allow-uniform-render --plane y:-2
    run_test_hires "600-cell with edges" --plane y:-2 \
        --objects type=600-cell:size=0.8:material=film:edge-material=gold:edge-radius=0.01
    run_test_hires "120-cell with edges" --plane y:-2 \
        --objects type=120-cell:size=0.8:material=film:edge-material=chrome:edge-radius=0.015
}

test_cone() {
    echo "Analytical Primitives (Cone):"
    run_test "cone default" --objects type=cone --plane y:-2
    run_test "cone with radius" --objects type=cone:radius=0.3 --plane y:-2
    run_test "cone with apex/base" --objects type=cone:apex=0,0.5,0:base=0,-0.5,0:radius=0.4 --plane y:-2
    run_test "cone glass" --objects type=cone:material=glass --plane y:-2
}

# menger#156: the capped cylinder (opaque only; optix-jni shades it diffuse or metallic).
test_cylinder() {
    echo "Analytical Primitives (Cylinder):"
    run_test "cylinder default" --objects type=cylinder --plane y:-2
    run_test "cylinder with endpoints" --plane y:-2 \
        --objects type=cylinder:p0=-0.7,-0.3,0:p1=0.7,0.3,0:radius=0.35:material=chrome
    # Mixed analytic + mesh path: a sponge standing on a plinth. Its shadow on the plinth needs
    # the optix-jni shader fix; this reference follows the pinned optix-jni release. The light
    # comes from the +x/+y/+z side the camera looks at, so the three sponge faces it sees get
    # N.L 0.75 / 0.55 / 0.35 (the default light leaves two of them at ambient, hiding the
    # holes), and it throws the shadow sideways across the cap, not behind the sponge.
    run_test "cylinder plinth with sponge" --plane y:-2 \
        --camera-pos 1.5,2,4 --camera-lookat 0,-0.3,0 \
        --light directional:-0.75,-0.55,-0.35:1.0 \
        --objects type=cylinder:p0=0,-0.75,0:p1=0,-0.55,0:radius=1.3:material=matte \
        --objects type=sponge:level=1:pos=0,-0.15,0:size=0.8:material=plastic
    # Shadow and caustic of a glass sphere on the plinth's top cap (the shadow, again, with the
    # shader fix only).
    run_test "DSL Plinth" --scene examples.dsl.Plinth
    # A Sun key light (menger#158): an area light on the sun's direction, first so it emits the
    # caustic photons, over a glass cube on the plinth.
    run_test "DSL SunKeyLight" --scene examples.dsl.SunKeyLight
}

test_curve() {
    echo "Analytical Primitives (Curve):"
    # Sprint 36 F1: control points recentered on the origin (were offset 0..1, off-center
    # and small at the default camera distance) — measured framing 3.8%/2.3% of frame,
    # worst offenders in the Sprint 36 F1 framing survey. The tube's radius, not the
    # control-point spread, dominates on-screen size for this curve's OptiX B-spline
    # geometry (the rendered curve stays well inside the control-point bounding box),
    # so radius was increased substantially rather than the point extent.
    run_test "curve open 4-point" \
        --objects type=curve:control-points=-0.6,-0.6,0,0.6,-0.6,0,0.6,0.6,0,-0.6,0.6,0:radius=0.75
    run_test "curve with color" \
        --objects type=curve:control-points=-0.6,-0.6,0,-0.6,0.6,0,0.6,0.6,0,0.6,-0.6,0:radius=0.75:color=#ff6600
    run_test "curve glass" \
        --objects type=curve:control-points=0,0,0,0,0.5,0,0.5,1,0,1,1,0:radius=0.08:material=glass \
        --plane y:-2
}

test_error_handling() {
    echo "Error Handling:"
    run_test_should_fail "invalid object type" --objects type=invalid-type --plane y:-2
    run_test_should_fail "invalid multi-object type" \
        --objects type=invalid:pos=0,0,0:size=1 --plane y:-2
    run_test_should_fail "invalid material preset" \
        --objects type=sphere:pos=0,0,0:size=0.5:material=unobtanium --plane y:-2
    run_test_should_fail "tesseract invalid eye-w <= screen-w" \
        --objects type=tesseract:eye-w=1.0:screen-w=2.0 --plane y:-2
    run_test_should_fail "tesseract-sponge missing level" \
        --objects type=tesseract-sponge:pos=0,0,0 --plane y:-2
    # The removed surface-subdivision sponges (lene/menger#202, AD-38) are refused with a hint
    run_test_should_fail "removed type sponge-surface" \
        --objects type=sponge-surface:level=1 --plane y:-2
    run_test_should_fail "removed type tesseract-sponge-2" \
        --objects type=tesseract-sponge-2:level=1 --plane y:-2
    # The instanced cube sponge is refused too (lene/menger#210, AD-39)
    run_test_should_fail "removed type cube-sponge" \
        --objects type=cube-sponge:level=1 --plane y:-2
    # The -volume names are renamed, not aliased (lene/menger#202, AD-38)
    run_test_should_fail "renamed type sponge-volume" \
        --objects type=sponge-volume:level=1 --plane y:-2
    run_test_should_fail "renamed type tesseract-sponge-volume" \
        --objects type=tesseract-sponge-volume:level=1 --plane y:-2
    run_test_should_fail "tesseract-sponge negative level" \
        --objects type=tesseract-sponge:level=-1 --plane y:-2
    run_test_should_fail "headless with timeout" \
        --objects type=sphere --headless --save-name test.png --timeout 5 --plane y:-2
}


test_video_output() {
    echo "Video Output (ffmpeg):"

    # Skip entire category if ffmpeg is not available
    if ! command -v ffmpeg >/dev/null 2>&1; then
        echo -e "  ${YELLOW}SKIP${RESET}: ffmpeg not found on PATH — skipping video output tests"
        return
    fi

    local temp_dir
    temp_dir=$(mktemp -d)

    # Test 1: MP4 output with frame cleanup (default --keep-frames=false)
    # Use 1 frame to minimise GPU load during the hook run
    local mp4_out="${temp_dir}/test_orbit.mp4"
    local mp4_passed=false

    if __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --scene examples.dsl.OrbitingSphere \
        --frames 1 --start-t 0 --end-t 1 \
        --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --save-name "${temp_dir}/orbit_mp4_%04d.png" \
        --video "$mp4_out" >/dev/null 2>&1; then
        if [ -f "$mp4_out" ] && [ -s "$mp4_out" ]; then
            # Frames should have been cleaned up
            local remaining_frames=0
            for f in "${temp_dir}"/orbit_mp4_*.png; do
                [ -f "$f" ] && ((remaining_frames++))
            done
            if [ "$remaining_frames" -eq 0 ]; then
                mp4_passed=true
            fi
        fi
    fi

    if $mp4_passed; then
        ((PASSED++))
        echo -e "  video output MP4 (1 frame, frames cleaned up) ${GREEN}✓${RESET}"
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - video output MP4 (failed or frames not cleaned up)"
        echo -e "  video output MP4 (1 frame, frames cleaned up) ${RED}✗${RESET}"
    fi

    # Test 2: MKV output with --keep-frames
    local mkv_out="${temp_dir}/test_orbit.mkv"
    local mkv_passed=false

    if __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --scene examples.dsl.OrbitingSphere \
        --frames 1 --start-t 0 --end-t 1 \
        --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
        --save-name "${temp_dir}/orbit_mkv_%04d.png" \
        --video "$mkv_out" --keep-frames >/dev/null 2>&1; then
        if [ -f "$mkv_out" ] && [ -s "$mkv_out" ]; then
            # Frames should still exist
            local kept_frames=0
            for f in "${temp_dir}"/orbit_mkv_*.png; do
                [ -f "$f" ] && ((kept_frames++))
            done
            if [ "$kept_frames" -eq 1 ]; then
                mkv_passed=true
            fi
        fi
    fi

    if $mkv_passed; then
        ((PASSED++))
        echo -e "  video output MKV/hevc_nvenc (1 frame, --keep-frames) ${GREEN}✓${RESET}"
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - video output MKV/hevc_nvenc (failed or frame count wrong)"
        echo -e "  video output MKV/hevc_nvenc (1 frame, --keep-frames) ${RED}✗${RESET}"
    fi

    rm -rf "$temp_dir"
}

test_ibl() {
    echo "Image-Based Lighting (IBL):"

    # Reference image: matte sphere lit only by env map via IBL (no explicit lights)
    run_test "IBL sphere (env-lit no explicit lights)" \
        --scene examples.dsl.IblSphereDemo \
        --texture-dir menger-app/src/test/resources/

    # Verify IBL produces visibly different output from background-only mode.
    # IBL-on:  sphere receives diffuse illumination from the env map → bright
    # IBL-off: env map is background only, no lights → sphere is near-black
    local ibl_img="test_ibl_on_$$.png"
    local no_ibl_img="test_ibl_off_$$.png"

    local renders_ok=true

    if ! __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
            --scene examples.dsl.IblSphereDemo \
            --texture-dir menger-app/src/test/resources/ \
            --save-name "$ibl_img" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
            >/dev/null 2>&1 || [ ! -f "$ibl_img" ]; then
        renders_ok=false
    fi

    if ! __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
            --objects type=sphere:material=matte \
            --env-map "$TEST_ASSETS_DIR/test_hdr.hdr" \
            --save-name "$no_ibl_img" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
            >/dev/null 2>&1 || [ ! -f "$no_ibl_img" ]; then
        renders_ok=false
    fi

    if $renders_ok; then
        local diff_pixels
        diff_pixels=$(compare -metric AE "$ibl_img" "$no_ibl_img" /dev/null 2>&1) || true
        # Expect a large number of differing pixels: sphere lit vs near-black
        if [ "${diff_pixels:-0}" -gt 500 ] 2>/dev/null; then
            ((PASSED++))
            echo -e "  IBL vs background-only differ (${diff_pixels}px) ${GREEN}✓${RESET}"
        else
            ((FAILED++))
            FAILED_TESTS="$FAILED_TESTS\n  - IBL vs background-only: images too similar (diff=${diff_pixels}px)"
            echo -e "  IBL vs background-only: images too similar (diff=${diff_pixels}px) ${RED}✗${RESET}"
        fi
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - IBL vs background-only: render failed"
        echo -e "  IBL vs background-only: render failed ${RED}✗${RESET}"
    fi

    rm -f "$ibl_img" "$no_ibl_img"
}

test_denoising() {
    echo "OptiX Denoising:"

    local baseline_img="test_denoise_off_$$.png"
    local denoised_img="test_denoise_on_$$.png"
    local baseline_log
    local denoised_log
    baseline_log=$(failure_log_file "denoise baseline")
    denoised_log=$(failure_log_file "denoise final")
    rm -f "$baseline_img" "$denoised_img" "$baseline_log" "$denoised_log"

    local renders_ok=true
    if ! run_menger_to_log "$baseline_log" --headless \
            --scene examples.dsl.DenoiseIblDemo \
            --texture-dir menger-app/src/test/resources/ \
            --save-name "$baseline_img" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
            || [ ! -f "$baseline_img" ]; then
        renders_ok=false
    fi

    if ! run_menger_to_log "$denoised_log" --headless \
            --scene examples.dsl.DenoiseIblDemo \
            --texture-dir menger-app/src/test/resources/ \
            --denoise \
            --save-name "$denoised_img" --width "$TEST_WIDTH" --height "$TEST_HEIGHT" \
            || [ ! -f "$denoised_img" ]; then
        renders_ok=false
    fi

    if $renders_ok; then
        local diff_pixels
        diff_pixels=$(compare -metric AE "$baseline_img" "$denoised_img" /dev/null 2>&1) || true

        local baseline_noise
        local denoised_noise
        baseline_noise=$(convert "$baseline_img" -colorspace Gray \
            \( +clone -blur 0x1.5 \) -compose difference -composite \
            -format "%[fx:standard_deviation]" info:)
        denoised_noise=$(convert "$denoised_img" -colorspace Gray \
            \( +clone -blur 0x1.5 \) -compose difference -composite \
            -format "%[fx:standard_deviation]" info:)

        local noise_improved
        noise_improved=$(echo "$denoised_noise < ($baseline_noise * 0.98)" | bc -l 2>/dev/null) || noise_improved=0
        if [ "${diff_pixels:-0}" -gt 0 ] 2>/dev/null && [ "$noise_improved" -eq 1 ]; then
            ((PASSED++))
            echo -e "  denoise lowers high-pass noise (${baseline_noise} -> ${denoised_noise}) ${GREEN}✓${RESET}"
        elif grep -qi "Color-only denoiser unavailable" "$denoised_log"; then
            echo -e "  ${YELLOW}SKIP${RESET}: OptiX denoiser unavailable on this runner"
        else
            ((FAILED++))
            FAILED_TESTS="$FAILED_TESTS\n  - denoise final image did not lower noise"
            echo -e "  denoise noise check failed (diff=${diff_pixels}px, ${baseline_noise} -> ${denoised_noise}) ${RED}✗${RESET}"
            print_failure_log "denoise baseline" "$baseline_log"
            print_failure_log "denoise final" "$denoised_log"
        fi
    else
        ((FAILED++))
        FAILED_TESTS="$FAILED_TESTS\n  - denoise render failed"
        echo -e "  denoise render failed ${RED}✗${RESET}"
        print_failure_log "denoise baseline" "$baseline_log"
        print_failure_log "denoise final" "$denoised_log"
    fi

    rm -f "$baseline_img" "$denoised_img" "$baseline_log" "$denoised_log"
}

test_ambient() {
    echo "Ambient model:"
    # The constant fill: no occlusion, so the holes of the sponge are as bright as its faces.
    run_test "ambient constant" --objects type=sponge:level=2 --plane y:-2 \
        --light directional:1,-1,-1:1.5 --ambient constant
}

test_fog() {
    echo "Fog / Depth Cue:"

    run_test "fog sphere" \
        --objects type=sphere --fog density=0.15:color=0.8,0.8,0.9

    # Verify fog render differs from no-fog baseline
    local no_fog_img="/tmp/nofog_sphere_$$.png"
    __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --objects type=sphere --save-name "$no_fog_img" >/dev/null 2>&1

    local fog_img="/tmp/fog_sphere_$$.png"
    __GL_THREADED_OPTIMIZATIONS=0 xvfb-run -a $MENGER_BIN --headless \
        --objects type=sphere --fog density=0.15:color=0.8,0.8,0.9 \
        --save-name "$fog_img" >/dev/null 2>&1

    if [ -f "$no_fog_img" ] && [ -f "$fog_img" ]; then
        local diff_pixels
        diff_pixels=$(compare -metric AE "$fog_img" "$no_fog_img" /dev/null 2>&1) || true
        if [ "${diff_pixels:-0}" -gt 0 ] 2>/dev/null; then
            echo -e "  fog vs no-fog: images differ (fog applied) ${GREEN}✓${RESET}"
            ((PASSED++))
        else
            echo -e "  fog vs no-fog: images unexpectedly identical ${RED}✗${RESET}"
            ((FAILED++))
            FAILED_TESTS="$FAILED_TESTS\n  - fog vs no-fog: images unexpectedly identical"
        fi
    fi
    rm -f "$no_fog_img" "$fog_img" "/tmp/fog_diff_$$.png"
}

test_lsystem() {
    echo "L-Systems:"
    run_test "lsystem tree level 4" --plane y:-2 \
        --objects type=lsystem:preset=tree:level=4:size=0.8
    run_test "lsystem bush level 3" --plane y:-2 \
        --objects type=lsystem:preset=bush:level=3:size=0.8
    run_test "lsystem fern3d level 3" --plane y:-2 \
        --objects type=lsystem:preset=fern3d:level=3:size=0.8
    run_test "lsystem hilbert3d level 4" --plane y:-2 \
        --objects type=lsystem:preset=hilbert3d:level=4:size=1.2
    run_test "lsystem kochisland level 2" --plane y:-2 \
        --objects type=lsystem:preset=kochisland:level=2:size=1.5
}

test_lsystem4d() {
    echo "L-Systems 4D:"
    run_test "lsystem4d tree level 3" --plane y:-2 \
        --objects type=lsystem:preset=tree:level=3:size=1.5:dim=4:rot-xw=15:rot-yw=10:eye-w=3:screen-w=1.5
    run_test "lsystem4d tree level 4" --plane y:-2 \
        --objects type=lsystem:preset=tree:level=4:size=1.5:dim=4:rot-xw=30:rot-yw=20:eye-w=3:screen-w=1.5
}

test_spectral_dispersion() {
    echo "Spectral Dispersion:"
    # Glass-dispersive sphere
    run_test "prism-dispersion" --allow-uniform-render --plane y:-2 \
        --objects type=sphere:pos=0,0.5,0:size=0.3:material=glass-dispersive:ior=1.5 \
        --accumulation-frames 16 --light directional:1,0,0.2:3
    # Diamond-dispersive sphere
    run_test "diamond-fire" --allow-uniform-render --plane y:-2 \
        --objects type=sphere:pos=0,0.5,0:size=0.3:material=diamond-dispersive:ior=2.42 \
        --accumulation-frames 16 --light directional:1,0,0.2:3
    # Dispersion=0 reference
    run_test "diamond-no-dispersion" --allow-uniform-render --plane y:-2 \
        --objects type=sphere:pos=0,0.5,0:size=0.3:material=diamond:ior=2.42 \
        --accumulation-frames 16 --light directional:1,0,0.2:3
}


# ============================================
# Main
# ============================================

main() {
    echo "=== Menger Integration Tests ==="
    # Clear OptiX disk cache before any renders to avoid corrupted-state failures
    # from previous runs. OptiX will rebuild the cache during the first render.
    rm -rf /var/tmp/OptixCache_* 2>/dev/null || true
    echo "Binary: $MENGER_BIN"
    if [ "$UPDATE_REFERENCES" = true ]; then
        echo -e "Mode: ${YELLOW}UPDATE REFERENCES${RESET}"
    else
        echo "Mode: Test with image comparison"
    fi

    echo ""

    test_basic_objects
    test_multi_object
    test_antialiasing
    test_lighting
    test_scene_options
    test_materials
    test_film_materials
    test_pbr_texture_sets
    test_textures
    test_caustics
    test_multiobject_caustics
    test_area_light_caustics
    test_colored_glass_caustics
    test_dispersive_caustics
    test_mesh_receiver_caustics
    test_frosted_glass_caustics
    test_caustics_intensity
    test_torus_caustics
    test_icosahedron_caustics
    test_caustics_ladder
    test_tesseract
    test_4d_sponges
    test_menger4d
    test_sierpinski4d
    test_hexadecachoron4d
    test_cli_animation
    test_3d_fractional_sponges
    test_platonic_solids
    test_cone
    test_cylinder
    test_curve
    test_plane
    test_cone_plane_textures
    test_cross
    test_global_rotation
    test_material_color_tint
    test_4d_polytopes
    test_spectral_dispersion
    test_dsl_scenes
    test_t_animation
    test_file_output
    test_headless
    test_colored_shadows
    test_parametric_caustics_comparison
    test_area_lights
    test_error_handling
    test_video_output
    test_ibl
    test_denoising
    test_ambient
    test_fog
    test_lsystem
    test_lsystem4d

    print_summary

    [ $FAILED -eq 0 ]
}

main
