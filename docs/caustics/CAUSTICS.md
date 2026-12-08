# Caustics Implementation (Progressive Photon Mapping)

## Overview

This document describes the Progressive Photon Mapping (PPM) implementation for rendering caustics - the bright patterns formed when light refracts through transparent objects like glass spheres.

## Algorithm

PPM is a multi-pass rendering algorithm:

### Phase 1: Hit Point Collection (`__raygen__hitpoints`)
- Trace camera rays to find visible diffuse surfaces (floor plane)
- Store hit points with position, normal, pixel coordinates
- Each hit point has a gather radius for collecting photons

### Phase 2: Photon Tracing (`__raygen__photons`)
- Emit photons from light sources toward the scene
- Trace photons through refractive objects (sphere)
- When photons hit diffuse surfaces, deposit energy on nearby hit points

### Phase 3: Radiance Computation (`__raygen__caustics_radiance`)
- For each hit point with accumulated flux, compute radiance estimate
- Formula: L = Φ / (π × R² × N_total)
- Add caustic contribution to rendered image

## Key Files

The live caustics shader is `caustics_ppm.cu`, `#include`d into the single monolithic
`optix_shaders.ptx` that optix-jni loads for every scene (verified in the Sprint 33
course-correction). menger-geometry's `caustics_ppm.cu` is a non-loaded duplicate.

- `optix-jni/src/main/native/shaders/caustics_ppm.cu` - PPM caustics shaders (the live path)
- `optix-jni/src/main/native/OptiXWrapper.cpp` - Host-side rendering loop
- `optix-jni/src/main/native/include/OptiXData.h` - Data structures (HitPoint, CausticsParams)

## Data Structures

### HitPoint
```cpp
struct HitPoint {
    float position[3];    // World position on diffuse surface
    float normal[3];      // Surface normal
    float flux[3];        // Accumulated photon flux (RGB)
    float radius;         // Current search radius
    unsigned int n;       // Number of photons accumulated
    unsigned int pixel_x, pixel_y;  // Pixel coordinates for final write
    float weight[3];      // BRDF weight
    unsigned int new_photons;  // Photons this iteration
};
```

### CausticsParams
```cpp
struct CausticsParams {
    bool enabled;
    int photons_per_iteration;
    int iterations;
    float initial_radius;
    float alpha;  // Radius reduction factor
    int current_iteration;
    HitPoint* hit_points;
    unsigned int* num_hit_points;
    // Grid structures (for spatial acceleration - TODO)
};
```

## CLI Options

```
--caustics                 Enable caustics rendering
--caustics-photons N       Photons per iteration (default: 100000, max: 10M)
--caustics-iterations N    PPM iterations (default: 10, max: 1000)
--caustics-radius F        Initial gather radius (default: 0.1, max: 10.0)
--caustics-alpha F         Radius reduction factor (default: 0.7, range: 0-1)
--caustics-intensity F     Caustic radiance factor before tone mapping (default: 1.0, range: above 0 up to 100)
```

### A note on visibility vs. photon budget

`Caustics.Default` (100,000 photons × 10 iterations = 1M total) and the CLI defaults it
mirrors are tuned for fast iteration, not visibility. Confirmed empirically (Sprint 33):
at that budget the caustic ring is present in the underlying data but visually
imperceptible — a side-by-side crop against `Caustics.HighQuality` (500,000 × 20 = 10M)
shows only a faint partial trace vs. a clear, complete ring. All demo/manual-test scenes
meant to actually show a caustic to a human (`CausticsDemo`, `CausticsReference`,
`CausticsReferenceDefault`, `ParametricSphereCaustics`, `ParametricTorusCaustics`,
`GlassSphere`) use `Caustics.HighQuality`. Reach for `Caustics.Default`/the CLI defaults
only for fast execution-only checks (e.g. CI smoke tests) where nothing needs to be
visually judged.

## Sprint 33: physics rebuild + validation

The long parameter-tuning investigation never converged because the implementation has
structural physics defects — no parameter choice can compensate for them. Sprint 33 fixes
them and validates the result against pbrt-v4. The nine defects (P1–P9) and the fix order
are in the workspace repo's archived
[SPRINT33.md](https://github.com/lene/menger-toplevel/blob/main/docs/archive/sprints/SPRINT33.md); the closed tuning log was removed
in Task 33.11 as resolved working material.

### Validation harness

`scripts/caustics-validation/` compares a menger render (linear PFM via `--save-name
out.pfm`; CLI `--objects` scenes are already linear — tone mapping defaults to None) against a
committed pbrt-v4 reference. The primary C8 criterion is the caustic-DELTA Pearson
correlation (`compare-caustic-delta.sh`, ≥ 0.80, pure node — no external tool); the
whole-image MSE/FLIP bound (`compare-caustics.sh`, `thresholds.txt`) is a loose gross-breakage
check that runs in CI via `test_caustics_ladder`. Where pbrt's `imgtool` is installed it
supplies MSE + FLIP; otherwise `compare-caustics.sh` falls back to a node MSE computation.
See `scripts/caustics-validation/README.md`.

### Validation baseline (before the physics rebuild)

Canonical scene (`examples.dsl.CausticsCanonical` vs
`canonical-caustics.pbrt`), 400×300, `Caustics.HighQuality`, tone map None:

| State | avg brightness (menger / pbrt) | MSE | FLIP | Gate |
|-------|-------------------------------|-----|------|------|
| Before (broken, 2026-07-02) | 0.618 / 0.368 (+68%) | 0.208 | 0.655 | FAIL |

Each physics task (33.3–33.7) must move these numbers toward the reference and cite the new
values in its commit message. Thresholds are locked in Task 33.8.

## Debugging Tips

1. **Verify hit point collection**: Check `[Caustics] Hit points collected: N` log message

2. **Debug photon deposition**: Temporarily modify `__raygen__caustics_radiance` to color pixels green where flux > 0

3. **Check coordinate systems**: Ensure Y-flip in `__raygen__hitpoints` matches `__raygen__rg`

## References

- Henrik Wann Jensen, "Realistic Image Synthesis Using Photon Mapping"
- Hachisuka et al., "Progressive Photon Mapping" (SIGGRAPH Asia 2008)
- OptiX Programming Guide - Custom ray generation programs
