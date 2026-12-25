# Changelog

## [Unreleased]

### Breaking

- The validator result's scene snapshots carry `caustics` and `render` as objects with one named
  key per DSL field (`Caustics`: `enabled`, `photonsPerIteration`, `iterations`, `initialRadius`,
  `radiusReduction`, `intensity`; `RenderSettings`: `transparentShadows`, `antialiasing`,
  `aaMaxDepth`, `aaThreshold`, `maxRayDepth`, `accumulation`, `denoise`, `ambient`, the last
  `{kind, samples, radius}`), not as the case classes' `toString` text (lene/menger#66). The text
  had changed with `Caustics.intensity` without any version noticing. The validator result is
  3.0.0; the manifest is unchanged. menger-scene-agent takes over the new schema.

- The extrusion along the newest axis is part of the geometry now (Sprint 38 grid cell G8,
  lene/menger#164): `Projection4DSpec.wScale` is replaced by `scale` (`Scale[4](1,1,1,s)`) on the
  object, and the CLI `w-scale=s` by `scale=1,1,1,s`; `wScale` no longer compiles and `w-scale`
  is rejected as an unknown key naming `scale=`. A scene that did not use it renders as before,
  and `CubeToTesseract` (migrated) renders the same. The manifest is 3.0.0 and the validator
  result 2.0.0: the snapshot's `projection` loses `wScale` and its objects carry `scale`.
  menger-scene-agent must regenerate its manifest and corpus and take over the new schemas.

- The surface-subdivision sponges are removed (lene/menger#202, AD-38; they lacked part of the
  sponge's surface), and with them `TesseractSpongeType` and the `spongeType` argument of the DSL
  `TesseractSponge` and `HypercubeSponge`. A scene or command line that uses one fails, naming the
  type to use: see the Removed section.

- With only one kind of sponge left, the names lose "volume" (lene/menger#202, AD-38; decided by
  user 2026-11-27: "sponge / tesseract-sponge / n-sponge, drop -volume" and `SpongeType.Mesh`):
  - object types `sponge-volume`, `tesseract-sponge-volume` and `n-sponge-volume` are `sponge`,
    `tesseract-sponge` and `n-sponge`. The old names are not aliases: they fail with a message
    naming the new name ("sponge-volume was renamed to sponge in 0.9.2 (AD-38)"). `sponge` and
    `tesseract-sponge` were deprecated aliases of the `-volume` names; they are the canonical
    names now, and `ObjectType.isDeprecated` is gone;
  - `SpongeType.VolumeFilling` is `SpongeType.Mesh` (a scene file that still says
    `VolumeFilling` fails to compile, the message naming `SpongeType.Mesh`);
  - the stills `PenteractSpongeVolume1` and `HexeractSpongeVolume1` are `PenteractSponge1` and
    `HexeractSponge1`;
  - the manifest is 4.0.0: the `limitsBy` value `VolumeFilling` of `Sponge.level` is `Mesh`, and
    the removed types and values of the Removed section are gone from it. menger-scene-agent must
    regenerate its manifest and corpus.
  - internal: `SpongeByVolume` is `SpongeMesh`, `NdSponge.volume` is `NdSponge.mesh`,
    `ResourceLimits.volumeSpongeLevel` and `tesseractSpongeVolumeLevel` are `spongeLevel` and
    `tesseractSpongeLevel`.
  The meshes are unchanged: no rendered pixel differs; the integration references of the renamed
  runs were renamed with them (`git mv`, same pixels).

### Added

- The manifest's `materials` carry each preset's `color` as `[r, g, b, a]`, read off the preset
  (lene/menger-scene-agent#66). Every metal preset shares Gold's other values, so the agent named
  `Material.metal(Color(0.75f, 0.76f, 0.78f))` "Gold"; a metal is told apart by its colour alone.
  The manifest is 4.2.0 (additive). menger-scene-agent regenerates its manifest and names a metal
  preset only when the colour matches too.
- The window's events say what the scene agent had to guess (lene/menger-scene-agent#64): a new
  event `first_frame`, once per window, when the first frame is on screen (a cold OptiX start can
  take a minute, and `up` comes before it: the watcher starts at once), and `up` carries
  `firstFrameFollows: true` so a reader can tell a window that will say it from an older one.
  `reloaded`, `reload_failed` and `kind_changed` carry `sceneSha256`, the SHA-256 of the scene
  source that reload compiled (nothing is reported for a file that changed while it was being
  loaded; its own reload follows), so a reader knows which of its writes an event answers.
  Additive to the window-event contract (version 1), in `contracts/process-result.json`.

- The sandbox's resource bounds are tested with hostile scenes (lene/menger#78):
  `test-containment.sh live`, and so the nightly "Scene Validator Sandbox" job, runs a scene that
  spins and one that sleeps (the validator answers `phase-timeout:load`, exit 1), the wrapper's
  limit (exit 124, no container left), a container whose wrapper was killed with SIGKILL (it ends
  by its own deadline), a thread and a process bomb (stopped below `--pids-limit`, nothing left on
  the host), a heap hog (`OutOfMemoryError` below `--memory`), a native memory hog (OOM-killed,
  reported as `refused` with exit status 137) and a disk fill (stopped at the tmpfs size). The
  render window gets the bombs, the memory and the disk; it has no time limit by design.

- The sandboxed render window can no longer write to the scene's directory or fill the host's disk
  through it (lene/menger#78; decided by user 2026-12-11: "Fix in this wave", then "Hard: sized
  tmpfs, copy on close"). The scene's directory is mounted read-only. `export/` beside it is a
  tmpfs inside the container of `MENGER_RENDER_OUTPUT_LIMIT_MIB` (default 1024) MiB: a hard limit,
  whatever the scene does (a directory with mode 000 and a file unlinked while open included; a
  host-side size check saw neither). Its pages count against the container's memory
  (`MENGER_RENDER_MEMORY`): the 8 GiB heap, the 2 GiB `/tmp`, 1 GiB of native memory and the limit
  have to fit into it, or the launcher refuses and says so. What is in it is copied to the host's
  `export/` when the window has been closed, not before, and also when the launcher is ended with
  TERM, INT or HUP (before the container is stopped): regular files and directories only, no links
  or devices, at most the limit, nothing outside `export/` (`collect-export.py`; each entry that is
  not copied, and a copy that fails, is named on stderr with the reason). A launcher killed with
  SIGKILL takes its X server, and so the window, with it, and its copy still happens; if
  everything it started is killed, the exports are lost and the container ends by itself a minute
  after its window was closed. `--save-name` and `--video` outside `export/` fail. The scene's
  directory may not have a `:` in its path. The window state file is written to the container's
  `/tmp` (`MENGER_WINDOW_STATE_FILE`, a new environment variable of the app) and written next to
  the scene by the launcher every second.

- Render caps and a bounded sandbox (lene/menger#140; caps decided by user 2026-12-10: "8K, 36k
  frames"). `--width` and `--height` are 1 to 7680 and together at most 7680 x 4320 pixels, and
  `--frames` (and the `frames=N` parts of `--animate`, together) at most 36,000; the CLI and
  `run-render-window.sh` refuse more, naming the cap, before an X server is sized from it. The
  wrapper's digit check tested width and height concatenated; each is checked now. ffmpeg reads
  `file,pipe` only (`-protocol_whitelist`); `-y` stays, as a render written again replaces its
  video as it replaces its frames. The manifest does not change (the caps are CLI limits, not DSL
  fields).
  Both sandbox wrappers: no Docker log driver (`--log-driver none`: a scene that prints in a loop
  filled the daemon's data root), what they pass back of the container's stdout and stderr is cut
  at 16 MiB with a marker, `--memory-swap` equals `--memory`, `--init`, `--stop-timeout`, an
  open-files limit. The validator also gets `--ipc none`, a process limit, and a deadline inside
  the container (a wrapper killed with SIGKILL no longer leaves a container running its whole
  budget), and its image no longer says `NVIDIA_VISIBLE_DEVICES=all`.
  The render window's lock is a `flock` on the host, no longer a directory mounted read-write
  into the container, and now contends between windows. It is the app's own default lock file,
  which is now `$XDG_RUNTIME_DIR/menger-render-<user>.lock` when `XDG_RUNTIME_DIR` is set (else
  the temp directory, as before), and the launcher takes it exactly when the app does. Its OptiX
  cache is no longer a directory in the session that code in the container can plant entries in:
  the image's own app fills a host cache directory once per image id (a trusted run with a
  built-in scene, never the user's), the window mounts it read-only and works on a copy of it in
  its tmpfs. The first start of a new image seeds it (minutes); later windows skip the compile.
  The build context has a `.dockerignore`.

- `--preview --loop` (lene/menger#71, usability finding F95; name decided by user 2026-12-09:
  "--preview --loop"): the frame-by-frame preview starts playing and, after the last frame,
  restarts at `--start-t` instead of stopping, rendering every frame (a slow frame slows the loop,
  it skips no scene time). The playhead derives from the frame index, which the loop wraps. The
  window locks the GPU like the other playing windows. `--loop` without `--preview` or `--playback
  every-frame` fails naming both; with `--playback every-frame`, which already looped (the scene
  agent's window), it changes nothing; it also needs at least 2 frames, `--end-t` after
  `--start-t`, and no `--headless`. A round ends on `--end-t`, so for a periodic scene set `--end-t`
  one frame step short for a seamless loop. The real-time mode already says in the title when it
  skipped scene time ("behind real time: N s skipped", "slow: last frame N s"). A preview now
  honours `--idle-pause-seconds`, which it ignored.
- `Caustics.intensity` and `--caustics-intensity` (lene/menger#66; usability finding F69: "make
  the caustics 5 times more intense" was answered with the photon count). The factor, default
  1.0 (today's look) and in (0, 100], multiplies the caustic radiance before tone mapping (the
  display clamps afterwards, so the shown brightness does not scale with it), through
  optix-jni 0.5.10's `setCausticsIntensity`; a value outside the range fails the scene (or the
  command line) naming it. It is set again, with the caustics configuration, wherever a
  reinitialized renderer gets it back (`CausticsSetup`). The manifest lists the field and the
  DSL notes tell the agent that more photons are not more intensity. The CLI option, like the
  other `--caustics-*` ones, needs `--caustics`.
- A user-defined colour per vertex of a projected nD object (Sprint 38 grid cell, lene/menger#192;
  scope decided by user 2026-12-06: "R = R(x, y, z, w...), G = G(x, y, z, ...), ..., A = A(x, y, z,
  w, ...) before projection. Add in eye distance for each downprojection as a separate way to
  define a coloration"; the coordinate frames decided 2026-12-08). `colouring =
  Some(Colouring.objectCoordinates(p => Color(...)))` gives the function the vertex in the
  object's own frame (`p(0)` x ... `p(3)` w, `p(4)` v, ..., after the object's `scale`, before the
  view's rotations, in units of `size`, the object's own dimension many entries: the colours turn
  with the object); `Colouring.viewCoordinates` gives it the coordinates as the first projection
  stage receives them (after the view's rotations, one per dimension of the view: the colours stay
  fixed in space); `Colouring.eyeDistances(d => Color(...))` gives it the eye distance at each
  down-projection (`d(0)` at the first one applied, from the highest dimension; a stage's eye
  minus the coordinate it drops, `eye - w` for 4D to 3D, in units of `size`). The colour
  multiplies the material's colour and alpha, per vertex and interpolated across a face (alpha 0
  transparent, 1 opaque). `Tesseract`, the five other 4D polytopes, `TesseractSponge`,
  `Hypercube` and `HypercubeSponge` take it; the IFS fractals and the 3D objects have no
  `colouring` parameter. The function must be pure and runs once per face corner (once per vertex
  on `HypercubeSponge`); a component outside [0, 1], NaN or an index past the end of `p` fails the
  mesh build with the object, the constructor and the argument in the message, and the scene
  validator reports it as a `colouring` finding. It forces the CPU projection (the GPU projection
  has no per-vertex colour): the object is rebuilt, never moved in place, whenever its view
  changes, so an animation recolours it every frame, and **one coloured object takes every 4D
  object of the scene off the GPU fast path** (a rotation rebuilds the scene). A frame whose
  object did not change (a camera flight) is not rebuilt if the colouring is the same instance
  every frame: define it once outside the scene function, a lambda created inside it counts as a
  change. With `edgeRadius` only the faces are coloured. Its mesh has 12 floats per vertex
  (`menger-common` 0.4.2, `optix-jni` 0.5.10). Scene snapshots record `colouring` as
  `"objectCoordinates"`, `"viewCoordinates"` or `"eyeDistances"` (validator result schema 2.1.0);
  the manifest is 4.1.0 (additive: the field and the `Colouring` constructors in the conventions).
  menger-scene-agent regenerates its manifest and corpus. New examples `ColouredTesseract` and
  `ColouredPenteractSponge`, with their integration and manual tests.

- `Material.Steel` and `Material.Ruby` presets (lene/menger#67; the scene agent used `Chrome` and a
  red-tinted `Glass` instead). `Steel` is the satin grey metal of the dimension ladder
  (`Material.metal(Color(0.62f, 0.64f, 0.67f))` with roughness 0.25), which now takes it from the
  DSL, its renders unchanged. `Ruby` is a deep red, strongly absorbing gem: IOR 1.77, colour
  `Color(0.85f, 0.04f, 0.10f, 0.10f)` (the alpha of a refractive material is its absorption),
  Abbe number 43 (scaled with the diamond preset's 33 for a visible fire, not corundum's physical
  value). Both are in the manifest. The command line has no `steel` or `ruby` material name: its presets are
  `menger-common`'s.

- `Camera.fov` sets the horizontal field of view of a scene (lene/menger#201). It declared a
  `Degrees` and threw `NotImplementedError` on any value; now `Camera(fov = Some(Degrees(35f)))`
  renders with 35 degrees horizontally, the same whatever the image's aspect ratio. Left out
  (`None`) it is the renderer's 45 degrees, `Const.Renderer.horizontalFov`, and every scene that
  sets none renders as before. The angle goes through `SceneConverter` and
  `CameraConfig.horizontalFov` to `SceneConfigurator` and `CameraState`, a frame of an animated
  scene or a live reload included. `scene-validator` and the manifest bound it to 1-179 degrees
  (`Camera.fov`), and `DslSemantics` describes it instead of saying the field of view is fixed.
  New example `NarrowFieldOfView` (35 degrees), with its integration and manual test.

- `scripts/render-cycle-spot.sh` (menger#189): one render cycle on N spot instances at once (default
  4), each rendering a contiguous part of the frames from the locally staged build, the frames
  brought home while they are made, a part whose instance is lost rendered again for its missing
  frames, every instance terminated on every way out, the video made locally. `render-cycle.sh`
  gets `--frames FROM:TO` and `--assemble`; `nvidia-spot.sh` gets `--launch-only`, `--no-build`
  (terraform variable `build_menger`) and `NVIDIA_SPOT_TERRAFORM_DIR` (one terraform state per
  instance), `--run-id`, `--max-minutes` (a dead-man timer armed in user-data),
  `--spot-valid-minutes` and `--no-subnet-creation`. Tested offline
  (`scripts/test-render-cycle-spot.sh`, fake launcher, aws, rsync and app).

- `Sun.fromEnvMap(path)` (menger-toplevel#115; the names `Sun.fromEnvMap` and
  `Sun.measuredFromEnvMap` decided by user 2026-11-15: "The names are approved."): the sun of an environment map as a `Sun`
  key light.
  Its direction, colour and intensity are measured from the `.hdr` (optix-jni's
  `EnvMapSun.measure`: no GPU, under a second and about 600 MB resident for a 4K map, cached per
  file), the diameter is the physical 0.53 degrees, and when the scene's `envMap` is that file and
  `ibl` is on the renderer leaves the map's sun out of the image-based lighting
  (`setIBLSunExclusion`, in the animation and the single-frame render paths), so the sun counts
  once. A map that is not under `--texture-dir` stops a render; the scene validator, which mounts
  no texture directory, gets a white stand-in sun. `Sun` gains `measuredFromEnvMap` (manifest
  3.1.0), and `examples.dsl.envmap.SunFromEnvMap` is the example. `AssetPaths` moved to
  `menger.assets`. `scripts/fetch-kiara-hdri.sh 4k kiara_4_mid-morning` fetches the Kiara 4
  Mid-Morning HDRI.
- The ambient model in the DSL and the CLI (lene/menger#175): `RenderSettings(ambient =
  Some(Ambient.Constant))` or `Some(Ambient.Occlusion(samples, radius))`, and `--ambient constant`
  or `--ambient occlusion[:samples[:radius]]` (`inf` = unlimited radius), which overrides the
  scene's choice. Samples 1 to 64 and radius at least 0.01 are checked where the value is made,
  with a message naming the value and the range. A scene without the field keeps optix-jni's
  default (occlusion, 16 samples, unlimited radius). The manifest is 3.2.0 (additive: the field,
  the `Ambient` enum, the `Occlusion` type and an agent convention). The animated engines take the
  override too. An integration scenario and a manual one use the constant model.
- `scripts/render-cycle.sh` (menger#185) and `scripts/experiment-sheet.sh` (menger#186): the
  canonical resumable render of a looping animation with an optional video, and a contact sheet
  of scenes by moments with the render times.
- The dimension ladder, part 2 (Sprint 38 grid cell G5, lene/menger#160): `DimensionLadder`
  breathes a real Menger sponge in every dimension: `HypercubeSponge` above 3D, at the depths
  3D 5, 4D 3, 5D 2, 6D 1 (capped by `ResourceLimits.ndSpongeLevel`; 4D 3 and 5D 2 are the
  deepest levels that fit the triangle budget, 6D goes only to 1 by the user's decision of
  2026-11-27, lene/menger#202; 7D and 8D breathe at 1). The render settings are accumulation 16
  without adaptive antialiasing (adaptive
  antialiasing costs about 140 times on glass, optix-jni#115; accumulation does not smooth edges
  until optix-jni#116), also in the frame-budget scenes `Moment3D` and `Moment4D`. Freeze frames
  in the integration and manual suites (the integration ones skip without the Kiara HDRI), and a
  user-guide section on rendering the full cycle (1920x1080 at 30 fps; the cycle's numbers and
  the example's parameters are documented there). The object rests on the plinth at a height that
  follows the object shown (its rotation-safe bounding radius, continuous across hand-overs),
  and the camera fits itself: 4 degrees above the horizon, aimed between the object and the
  plinth, as far back as the object's top, the plinth's front edge and its width need, framed for
  16:9 at the renderer's fixed 45 degree horizontal field of view. `breathDepth` takes a
  dimension from 3 to 8.

- `HypercubeSponge` (Sprint 38 grid cell G9, lene/menger#166): the Menger sponge of 4 to 8
  dimensions in the DSL (rule A generalised by `maxCentreCoordinates` = k; a surface variant,
  rule S, was part of this and is removed again, see Removed), with the fields
  of `Hypercube` less the edge ones, a `ProjectionSpec` view and a `Scale[N]`. Level 0 is the
  n-cube; fractional levels fade the holes in (opaque) or mix two whole levels (refractive), as
  the 4D sponges do. The level limit per dimension comes from the scene's triangle budget
  (an upper limit; the scene's cost is checked when it loads, counting the faces exactly where
  the cheap face bound is not enough). CPU only; the unprojected mesh is memoised, so an animation re-projects it per
  frame. Object type `n-sponge` (DSL only, refused on the command
  line), `ObjectSpec.maxCentreCoordinates`, `ResourceLimits.ndSpongeLevel`. Example:
  `PenteractSpongeBreath`. Manifest and corpus gain the object and the scene; no schema bump.

- A per-axis `scale` (menger-common 0.4.0 `Vector.Scale[N]`: one factor >= 0 per axis, applied
  after `size`) on `Hypercube` (`Scale[N]`, the length checked against the dimension) and on the
  seven 4D objects that had `wScale`: `Tesseract`, `TesseractSponge` and the regular polytopes
  (`Scale[4]`), not the GPU IFS types. A zero factor collapses an axis, the last factor extrudes
  along the newest one. The hand-over rule is in the manifest and the DSL reference: a
  `Hypercube(n)` whose last factor is 0 is the `Hypercube(n - 1)`. A collapsed `Hypercube` draws
  no edge tubes of zero length. Example: `PenteractFold`, a penteract unfolding out of a
  tesseract and back. menger-common is pinned at 0.4.0.

- A capped `Cylinder` for scenes, the round plinth of the Sprint 38 scene: DSL `Cylinder` with
  optional `p0`, `p1` (centres of its end caps, world coordinates; both or neither) and
  `radius`, centred on `pos`, `size` high along y with a radius of `size / 2` without them; CLI
  `type=cylinder` with the keys `p0`, `p1`, `radius`. It mixes with meshes like the other
  analytic primitives. A size of 0 or less, a radius that is not positive and finite, only one
  end point, non-finite end points and `p0 == p1` are rejected. It is shaded opaque: the
  validator reports a transparent material on one, and one with an IOR above 1.05, which gets no
  caustic (`opaque-only` finding, naming the object's index and place); the manifest says so. It
  has no UV coordinates, so image textures and texture maps have no effect on it. Example:
  `Plinth`, a glass sphere whose shadow and caustic fall on the plinth's top cap
  (lene/menger#156).
- A `Sun` light for the DSL, matched to the Sprint 38 scene's Kiara 2 Sunrise HDRI (grid cell G3,
  lene/menger#158): `Sun(direction, diameterDegrees = 0.53, distance = 1000, color, intensity)` is
  an area light on the sun's direction, `radius = distance * tan(diameter / 2)`, with its
  intensity scaled by `1 + distance^2` so that it lights the origin like a `Directional` of the
  same intensity at the origin; the distance sets how uniform the light is (a point `s` units toward
  the light is about `1 + 2s / distance` brighter, under 1 % over +-4 units at the default), not
  the penumbra. With `ibl` on the sun is counted twice, and until lene/optix-jni#112 is fixed IBL
  lights from the opposite azimuth of the visible sky, which the `Sun` does not. `direction` is the direction
  the light travels, as for `Directional`. A zero direction, a diameter of 0 or less or above 10
  degrees, a distance of 0 or less and a negative intensity are rejected at scene load, naming the
  field. Only the first light emits caustic photons, so a scene with caustics needs the `Sun`
  first. Example: `SunKeyLight`, a `Sun` over a glass cube on a plinth.
- `menger.tools.HdriSun <file.hdr>` finds the sun in an equirectangular Radiance HDRI (the pixels
  at 10 % of the peak luminance or more that are connected to the peak) and prints its direction
  in the background's mapping, elevation, angular diameter, colour, share of the sky's light and a
  ready `Sun(...)` line; Kiara 2 Sunrise 4K gives direction (0.742, 0.072, 0.666), elevation
  4.1 degrees, diameter 0.53 degrees, colour (1, 0.86, 0.40). Malformed, truncated, unsupported
  (`-Y h +X w` only) or sunless input exits non-zero with a message naming the file. The method
  is in the user guide (lene/menger#158).
- `scripts/fetch-kiara-hdri.sh [1k|4k|8k]` fetches the Sprint 38 scene's environment map, Poly
  Haven's Kiara 2 Sunrise HDRI (CC0, Greg Zaal), into the gitignored `assets/hdri/`, verified
  against a pinned SHA-256 (a mismatch or failed download exits non-zero and leaves no file).
  `PROVENANCE.yaml` records source, licence, author and hashes; its offline test runs in the
  unit suite (lene/menger#157).
- On the command line `radius` sets a cone's or a cylinder's radius only on that type.
- The hypercube of 4 to 8 dimensions (Sprint 38 grid cell G7, lene/menger#163): DSL
  `Hypercube(dimension = N)` with the fields of `Tesseract` and `projection: Option[ProjectionSpec]`
  (the penteract has 32 vertices, 80 edges and 80 square faces; the 8-cube 256, 1024 and 1792).
  The projection's dimension must be at least N (default `ProjectionSpec(N)`): a smaller one
  and a dimension outside 4 to 8 are rejected with a message naming them. A cube lower than its
  view is lifted with zero coordinates, so planes using the extra axes turn it. Faces and edge
  tubes (one per edge, the instance limit raised for them) are drawn through the perspective
  chain on the CPU; a face or tube with a vertex at or behind a stage's eye is left out. No
  GPU path and no 4D fast path (an animation rebuilds every frame); the command line stays 4D
  (`type=n-cube` is refused with a pointer to the DSL). The validator's snapshot carries the
  cube's `dimension` (validator result schema 1.5.0). Example: `HexeractTurning`, a 6-cube
  turning in the plane `xu`. With `Sun` (above) the manifest is 2.2.0 (additive: `Hypercube`,
  `Sun`); menger-scene-agent regenerates its manifest and corpus (38 scenes).
- A 4D object can be lifted into 5D to 8D and turned there (Sprint 38 grid cell G6, part 2 of
  lene/menger#162): the DSL `projection` of `Tesseract`, `TesseractSponge` and the regular
  polytopes takes a `ProjectionSpec(dimension, planes, eye, screen, stages)` next to the 4D
  shorthand `Projection4DSpec`. `planes` are `PlaneRotation("xv", degrees)` over the axes
  `x y z w v u t s`, applied in the order written; the projection to 3D has one stage per
  dimension above 3, each with its own eye and screen when `stages` is given. It renders on the
  CPU through the perspective chain: no 4D fast path (an animation rebuilds every frame), no
  fractional-level sponge, no IFS type (`Menger4D` and the gaskets reject it), and the window's
  Shift+drag and Shift+scroll leave it alone. It has no `wScale`, so the cube-to-tesseract
  extrusion cannot be combined with a 5D lift yet. Scenes without it render bit for bit as
  before. The command line stays 4D. The manifest is 2.1.0 (additive: `ProjectionSpec`,
  `PlaneRotation`, `ProjectionStage`, the nD convention), snapshots carry `ndProjection`
  (validator result schema 1.4.0). menger-scene-agent must regenerate its manifest and corpus
  and take over the new result schema. Example: `TesseractToPenteract`.

### Removed

- The surface-subdivision sponges (lene/menger#202; AD-38 in the workspace architecture docs):
  they drew only true boundary faces, but lacked most of them (3D 18 / 43 / 63 % at levels 2 / 3
  / 4, the nD rule 33 % at 4D level 1, 73 % at 4D level 2 and 91 % at 5D level 2, measured
  against the bend squares, the correct surface), and their lower face count was exactly the
  missing faces. Breaking, in menger and in the DSL:
  - object types `sponge-surface` (alias `sponge-2`), `tesseract-sponge-surface` (alias
    `tesseract-sponge-2`) and `n-sponge-surface`: use `sponge`, `tesseract-sponge`
    and `n-sponge`; each fails with a message that names the type to use;
  - `SpongeType.SurfaceUnfolding` (use `SpongeType.Mesh`), `TesseractSpongeType` with
    `VolumeRemoving` and `SurfaceSubdividing`, and the `spongeType` argument of `TesseractSponge`
    and `HypercubeSponge` (leave it out: `TesseractSponge(level = 2f)`, `HypercubeSponge(5, 2f)`);
    a scene file that still uses them fails to compile, the message naming what to write;
  - the classes `SpongeBySurface`, `TesseractSponge2`, `TesseractSponge2Mesh`,
    `NdSpongeVariant` (and its parameter of `NdSponge`, `ResourceLimits.ndSpongeLevel`,
    `SceneCost`), `Face.subdivide`, `Direction.rotate90` / `fold1` / `fold2` and
    `Geometry.logTime`; the `ProfilingConfig` parameter of `MeshFactory.create` and
    `createUpload`;
  - the manifest's `TesseractSpongeType` enum, the `SurfaceUnfolding` value of `SpongeType`, and
    the `limitsBy` of `TesseractSponge` and `HypercubeSponge`; menger-scene-agent must regenerate
    its manifest (the schema version is 4.0.0, see Breaking).
  - menger-common's `Const.Engine.trianglesPerCube`, `tesseractSponge2WarnLevel` and
    `tesseractSponge2MaxLevel` are not used any more and go at its next release.
  The 4D and nD sponges are unchanged by this (their squares changed in an earlier entry
  of this section). The dimension ladder breathes at depths 5, 3, 2, 1 for now (it was 5, 4, 3,
  2: the sponge allows 3, 2 above 3D; 6D goes only to level 1, decided by user 2026-11-27, as
  level 2 costs 7 to 13 s of CPU per frame), its cycle is 180 s, and the stills
  `PenteractSpongeSurface1/2` and `HexeractSpongeSurface1/2` are gone. Reference images: the
  removed runs' are deleted; the 4D / nD sponge, `SpongeShowcase`, `FractalWithHDR`,
  `EnvMapVideoSponge`, ladder and breath images change and are reviewed by the user.
- `cube-sponge` and `SpongeType.CubeSponge` (lene/menger#210, decided by user 2026-12-06: "Retire
  cube-sponge, keep IAS"; deprecated since lene/menger#76): the sponge as one GPU instance per
  whole cube drew the walls where two cubes touch (62 % of its faces at level 3) and reached only
  level 3. Use `sponge` (the mesh, up to level 5) or `sponge-recursive-ias` (levels 1 to 13). The
  object type fails with a message naming `sponge` ("cube-sponge was removed in 0.9.2 (...)"),
  and a scene file that still writes `CubeSponge` fails to compile, the message naming
  `SpongeType.Mesh` and `SpongeType.RecursiveIAS`. Gone with it: `CubeSpongeSceneBuilder`,
  `CubeSpongeGenerator`, `ResourceLimits.cubeSpongeInstancedLevel`; the manifest did not list it.
  `SpongeShowcase` draws its right sponge as `RecursiveIAS`, `RotatingSilverSponge` as `Mesh`.
  Reference images: the removed `cube-sponge instance` run's is deleted.
- `--shadows` and `RenderSettings(shadows = ...)`: shadows are always on (decided by user 2026-11-20:
  "shadows are always on - not just by default but always, period", lene/menger#196). The switch reached
  the renderer through optix-jni's `setRenderConfig`, but it was on by default and no scene turned it
  off, so no reference image changes. `--shadows` is now rejected as an unknown option and
  `RenderSettings(shadows = ...)` no longer compiles; drop the argument. `--transparent-shadows` and
  `RenderSettings.transparentShadows` stay (tinted shadows). The DSL manifest lists no `shadows` field
  on `RenderSettings` any more; menger-scene-agent must regenerate its manifest. menger pins
  menger-common 0.4.1, which drops `RenderConfig.shadows`, and optix-jni 0.5.8, which no longer reads
  it (optix-jni 0.5.7 with menger-common 0.4.1 fails every render with `NoSuchMethodError`).

### Changed

- The sandboxed render window (`run-render-window.sh`) compiles its scene with the scene vocabulary
  check the validator has (lene/menger#135), so a hand edit or an old scene the validator never saw
  is held to it too, and its `--attest` line says so (`scene_vocabulary`). A window started with
  `menger-app` on the host compiles the user's own scene without it, as before.
- `scripts/perf-baseline.json` keeps one entry per GPU model (lene/menger#218): the scene /
  calibration ratio depends on the GPU (menger4d-L2 read 3.34x on the RTX A1000 laptop and 1.90x
  on the RTX 4060 for the same build), so a single baseline judged one runner wrongly. `benchmark.sh`
  reads and, with `--update-baseline` and `--ratchet`, writes only the entry of the GPU it runs on
  (`nvidia-smi`'s name); a GPU without an entry is a visible unjudged SKIP (exit 2) that prints the
  measured ratios and the command to record them. The old values are kept under `"legacy"`, which
  no GPU is judged against. The RTX 4060 has its baseline; the RTX A1000 is not judged until its own
  is recorded.
- `scripts/benchmark.sh` measures the scenes that are unclear after 9 rounds for 9 more, once, and
  judges them on all 18 (lene/menger#218). On a runner in use, two or three of the 14 scenes were
  unclear in every CI run, so the check never passed although no scene was slower.
- The 4D intersection programs of `menger4d`, `sierpinski4d` and `hexadecachoron4d` stop their
  cell walk at the first hit of a ray that carries `OPTIX_RAY_FLAG_TERMINATE_ON_FIRST_HIT`
  (lene/menger#217, with lene/optix-jni#145, which sets the flag on ambient-occlusion rays when
  every visible instance is opaque). Ambient occlusion no longer walks the whole fractal per
  ray. Rays without the flag (primary rays, shadow rays, scenes with a transparent occluder) still
  get the nearest hit, and the images are unchanged. Without optix-jni#145 (optix-jni 0.5.11 and
  before) no ray carries the flag and the change does nothing. With it, `menger4d` level 2 at
  `occlusion:16` renders in 191 ms instead of 319 ms (median of 9, RTX A1000 Laptop), `sierpinski4d`
  level 2 in 117 ms instead of 122 ms; the images are byte-identical.

- The dimension ladder's camera sweeps over the cycle (lene/menger#209, decided by user
  2026-12-11: "a simple, slow steady sweep by 30 degrees over the entire duration of the
  animation, staying centered on the object on the plinth" and, at the seam, "Eased sweep there and
  back"), to show more of the background. It swings round the vertical axis through the object by
  15 degrees either way, a sine of one period per cycle: 0 at t = 0 and at the cycle's end, moving
  the same way there, so the loop stays seamless, and at most 15 degrees at a quarter and at three
  quarters of the cycle. The camera now aims at the object's centre (decided by user 2026-12-11:
  "Approve, aim at object centre"), not midway between the object and the plinth, and keeps the
  distances it had, the dolly from about 7.1 to 9.8 ("Keep the dolly"). The object stays framed
  within the 0.95 margin and the plinth within it sideways, but the plinth's lower edge is cut
  off at the bottom of the frame in most frames (by up to 0.38 of the frame's half height in the
  default 6D ladder, at t = 26.55 s), which the user accepted with the decision
  (`Stage.cameraAt` takes the azimuth; `Stage.sweepDegrees`). Every frame, t = 0 included, is
  different, and the freeze-frame references are to be reviewed.

- Stricter checks of the values a scene or command line gives (lene/menger#142): a NaN is refused
  where it used to pass a `<`/`>` comparison (a sponge `size=NaN`, a material's `ior`, a
  `rotation`, an `angle`), a `level` above its type's maximum fails in the parser, an asset path
  with a NUL byte is refused, and the sandbox wrappers refuse a scene file that is a symlink.
  The validator's wrapper also mounts a copy of the scene, made after its checks, so that nothing
  swapped in before the mount changes what is validated; the render window's wrapper mounts the
  scene's directory read-write by design, so it resolves the directory's path and mounts that,
  which narrows the window for swapping a link in before the mount but does not close it. The
  command line's `angle` must be positive, as the DSL's `angleDegrees`
  already was, and the cone, cylinder and curve `radius` come from one shared bound with the DSL.
  A scene's L-system symbols and curve control points count toward the scene budget (a
  `scene-budget` finding), and a validation that stays too long in one phase (each sampled time
  and each camera sample gets the phase's limit again) ends with a `phase-timeout:<phase>`
  finding, and one that takes too long in all with `phase-timeout:total`, instead of the
  wrapper's exit 124 or a bare refusal.
- An invalid curve `radius=` is an error now (lene/menger#142). It used to fall back silently to
  0.01.

- menger-common 0.4.2 and optix-jni 0.5.10 (published 2026-12-07): no rendered change in any
  existing scene. They bring a caustics intensity setting (lene/menger#66), sub-IAS nesting
  (lene/menger#210) and per-vertex colours (lene/menger#192), which menger does not use yet, and
  fix caustics with the denoiser on (lene/optix-jni#140).
- **Visible change of existing 4D scenes:** the size of a 4D object is normalised (lene/menger#66,
  F72b; decided by the user 2026-12-06):
  - `size` is the circumradius of every regular 4D polytope. `Hexacosichoron`, `Hecatonicosachoron`
    and `Tesseract` are unchanged; `Pentachoron` is 1.118 x as large at the same `size`
    (sqrt(5)/2), `Hexadecachoron` 1.414 x and `Icositetrachoron` 2 x. The doc comments now state the
    circumradius and the true edge lengths (the pentachoron's edge is not 1, the 120-cell's is
    0.270 x size, not 0.382 x).
  - On-screen size is proportional to `size` for every 4D object (the polytopes, `Tesseract`,
    `TesseractSponge`, the GPU fractals `Menger4D`, `PentachoronGasket`, `HexadecachoronGasket`,
    and their edge tubes): `eyeW` and `screenW` of a `Projection4DSpec` are in units of `size`,
    so an object of any size seen with `eyeW = 3`, `screenW = 1.5` looks the same, scaled.
    Before, `size` was applied before the perspective, so a larger object was projected more
    strongly and its on-screen size grew faster than `size`. A 4D `LSystem` is normalised to
    unit extent whatever its `size`, as before; `size` no longer changes its perspective
    strength.
  - A scene whose 4D object has a `size` other than 1 renders differently. A flat object
    (every w = 0) does not change: it is shown at (eyeW - screenW) / eyeW of its size either
    way. A scene that enlarged an object by scaling `size`, `eyeW` and `screenW` together (the
    F72 recipe) now only needs `size`.
  - One rule for every view (decided by the user 2026-12-06, "Unify: units of size"): the eye
    and screen of every stage of a `ProjectionSpec` (the 5D to 8D view) are in units of the
    object's `size` too, for `Tesseract`, the polytopes, `TesseractSponge`, `Hypercube` and the
    n-sponges. They were absolute: a scene with a `ProjectionSpec` and an object `size` other
    than 1 (TesseractToPenteract, HexeractTurning, PenteractFold, the penteract and hexeract
    stills, ...) renders differently; give such a scene its old eye and screen divided by the
    `size`. `ProjectionSpec(4, ...)` now equals the 4D shorthand view at the same numbers. The
    dimension ladder was adjusted to render as before.
  - The manifest text of the `size` convention is rewritten (F72, F101) and the manifest
    regenerated; menger-scene-agent must take over the new text.
- optix-jni 0.5.9: a dispersive material (`glass-dispersive`, the diamond and prism scenes) no longer settles to a
  flat orange-brown; its wavelength colours average to white and apply once per path (lene/optix-jni#126). The four
  dispersive integration references change with it, reviewed by the user. In front of a bright background the glass
  is still darker than plain glass (8-bit clamp, lene/optix-jni#138).
- The 4D and nD sponges (`tesseract-sponge`, `n-sponge`, `HypercubeSponge`) draw exactly the squares where the
  boundary of the solid bends (lene/menger#202): a square is drawn when the pattern of kept cells
  around it depends on every axis it does not span. Squares inside the solid or on a flat 3D piece
  of its boundary, which showed as internal walls when the 4D sponge was projected to 3D, are no
  longer drawn: the 4D sponge has 576 / 19,968 / 835,584 squares at levels 1 / 2 / 3 (were 768 /
  29,184 / 1,247,232), the 5D one 4,160 / 320,000 at levels 1 / 2 (were 5,120 / 450,560). The 3D
  sponge is unchanged. Rendered images of these sponges change.
- The agent conventions no longer say that glass on a `TesseractSponge` from level 2 up renders as
  chaotic refraction (usability review F55): the claim was about the internal walls the 4D sponge
  no longer draws. The manifest's `contentRevision` changes; menger-scene-agent regenerates its
  manifest.
- A glass (IOR above 1.05) object's shadow without caustics is darker, about as dark as pbrt-v4's
  (lene/optix-jni#132; needs the optix-jni release carrying it). A shadow ray is a straight line, so
  the light glass bends away used to land in the shadow anyway: 0.97 of the light an opaque sponge
  blocks came back through a glass sponge's shadow with `--shadows`, 0.65 with `--transparent-shadows`,
  pbrt returns 0.39. The shadow now charges the Fresnel and absorption losses along the ray and 40%
  of what is left for the light bent out of it: 0.395 on the sponge, with both options, now one model
  for glass. `scripts/caustics-validation/compare-sponge-caustics.sh` (and its ladder rung) checks it
  against pbrt (`fp_tolerance_no_caustics`, 0.15; tolerance and the fixed 40% accepted by the user 2026-11-19); its README and `sponge-directional-reference.txt` list
  where it does not fit (a glass sphere, a lens: -27% to +690% by its distance from the floor).
  With `--caustics` nothing changes. Every scene with glass and shadows but no caustics gets darker
  glass shadows on what is not glass (floors, opaque objects); glass lit through other glass, such as
  a glass sponge's own walls, is shaded as before (optix-jni 0.5.7).

- The `sponge` mesh at level 5 (13.1M triangles) builds in under a second instead of
  4 s, and a headless render of it peaks at 2.6 GB resident instead of 4.7 GB (menger#68, F86): it writes the faces
  straight into the two mesh arrays, the subtrees of the top levels in parallel, instead of
  collecting a `Face` object per face first on one thread. The mesh is identical, byte for byte.
- The scene's triangle budget follows the free GPU memory (menger#179): an engine with a renderer
  judges the scene's mesh triangles against what `cudaMemGetInfo` says the card takes (160 B per
  triangle from the measured 141 B at the peak, a 256 MiB headroom, and 2.25 GiB reserved for the
  buffers the first render allocates), not the fixed 16M, so a bigger GPU accepts bigger scenes
  and a scene that does not fit is refused before the upload with the budget and the free memory
  in the message. The scene being replaced counts as free (it is cleared before the rebuild; the
  credit is recorded when a build succeeds and dropped when the scene is cleared or a build
  fails). The budget is also bounded by the JVM heap, 512 B per triangle beyond a 256 MiB reserve
  (measured on the sponges at the peak of building their meshes: 77 B for the 3D sponge,
  233 B for its level 4.5, 131 B for 6D level 2, 161 B for the 4D level 3 n-sponge, 452 B for the
  `tesseract-sponge` level 3 through `MeshFactory.create`; it was 512 B, measured on the removed
  surface sponge, lene/menger#202): the packaged launcher's 8 GiB takes 16.3M triangles, one
  level-5 sponge (13.1M) fits, and a refusal for the heap says to raise `-Xmx`.
  Where the memory cannot be read (the scene validator, the manifest, an engine before its
  renderer exists) the 16M of `ResourceLimits.sceneMaxTriangles` stays. The level limits of the
  constructors (`ResourceLimits.ndSpongeLevel` and the per-type ceilings) are unchanged.
- `run-sandboxed.sh --attest [--image <tag>]` and `run-render-window.sh --attest` print one JSON
  line (`sandbox`, `network`, `rootfs`, `image`, `image_digest`) built from the very argument list
  the launcher passes to `docker run`, and start nothing (menger#137, menger-scene-agent#58). The
  containment flags are spelled once, in `docker/scene-validator/attestation.sh`. The scene agent
  asserts the line instead of trusting a launcher by its file name. The line is specified in
  `contracts/process-result.json` (`launcherAttestation`), with its threat model: it guards
  against a wrong or stale configuration, not against someone who controls the user's shell.
- The validator's `ok` can no longer be forged by the scene it validates (lene/menger#137; the
  two-JVM design with a nonce decided by user 2026-11-15: "accept all recommendations"):
  `SceneValidator` starts a worker JVM (`SceneValidatorWorker`) that runs the scene's code, and
  prints the result itself. The worker's result is the one line of its output that starts with a
  random 128-bit nonce, which the scene never sees; every other line is scene output, read with
  a cap and never parsed. A scene that prints a result of its own, ends its JVM (`halt`, `exit`)
  or leaves a thread running no longer changes the verdict: no result line is `refused` (exit 2,
  "the scene ended the validation before a result", with the first 20 lines of the scene's output
  quoted and marked as the scene's), a result followed by a hang is used, and the validator's own
  100 s limit gives `refused` instead of the wrapper's silent exit 124. The result line is signed
  with an HMAC keyed by the nonce, so bytes a scene thread writes into it make it `refused`; the
  java executable in the image is execute-only, so that a scene cannot open the validator's
  stdout through `/proc/<pid>/fd/1`; `run-sandboxed.sh` prints the validator's output only if it
  is exactly one result document whose tag agrees with the exit status (else `refused`).
  Known limitation, accepted for now: the scene's code runs in the worker's own process, so a
  scene that reads its own process's memory (a heap dump through the management interface,
  a few tens of lines) finds the nonce and can forge a verdict;
  the container remains the boundary (`contracts/process-result.json`, `meaningOfOk`). A stronger
  design (the worker in a second container) is pending the user's decision after
  menger-scene-agent#58; menger#137 stays open until then. The
  image's heap is split: 64 MB for the validator, 60 % of the container's memory for the worker
  (was 75 % for one JVM).
- The dimension ladder keeps its old pace (menger#160; decided by user 2026-11-15: "Keep the old pace."):
  the ascent runs at 36/19 s per weight unit and the descent takes 36 s, whatever the breath depths,
  so the cycle is derived from them (202.74 s for top 6 at the Deep depths, not a fixed 180 s that
  squeezed every ascent segment by 14 %). The 3D breath is t = 3.789 to 41.684 s again; the
  freeze frames of the integration and manual suites moved with it (same position in each segment).
- The dimension ladder looks different (menger-toplevel#115, menger#160): the Kiara 4 Mid-Morning
  sky, its sun as `Sun.fromEnvMap`, ACES tone mapping at exposure 1.0 and a plinth of albedo
  0.28, under the physical image-based lighting of optix-jni 0.5.3. With `ibl` on, a matte
  surface returns albedo * E / pi, there is no ambient fill (the ambient setting has no effect)
  and no 0.7 blend factor, so IBL scenes change; a scene's tone mapping covers lit surfaces, not
  only the background. References of the ladder and of the IBL scenes follow after review.
- The dimension ladder's combined turn schedule, `examples.dsl.ladder.LadderTurns.combined`
  (menger#193, menger#200; the default look takes it over in the next entry): yz swings once each
  way to +-20 degrees in 3D (the axis precesses; it starts and ends upright, at rest), turns one
  full turn in 4D and rests, upright again; the planes between the new axis and x, y, z turn one
  more eased full turn, in the 5D breath and, for 6D, from the fold into 6D to the end of its
  breath (35.6 degrees/s at most, decided by user 2026-11-28 on menger#200: "Spread over fold +
  breath"); xz turns as the turntable throughout, the descent included. Every angle and every
  angular velocity is continuous at the folds, the descent start and the loop's seam.
- The dimension ladder's default look turns by that schedule (menger#193, menger#200): the object
  stays upright except for the swing in 3D and the yz turn in 4D, and turns one more full turn of
  the 5D and 6D axes' planes. The stage rests the object higher for it, the stored depths for tops
  4 to 8 being recomputed (top 6: 1.33819 to 1.35214, 0.0140 higher). The ladder's references of
  the integration and manual suites change and are reviewed by the user.
- The dimension ladder's environment map is the 8K Kiara 4 Mid-Morning
  (`assets/hdri/kiara_4_mid-morning_8k.hdr`, SHA-256 pinned in `PROVENANCE.yaml`), its key light
  still the sun measured from that map (menger#173, decided by user 2026-11-21: "8k/1080p").
  Fetch it with `scripts/fetch-kiara-hdri.sh 8k kiara_4_mid-morning`; the ladder's frames of
  `scripts/integration-tests.sh` and `scripts/manual-test.sh` look for it there (they skip when
  it is missing, as before for the 4K map).
- The dimension ladder's default look is session 2's (menger#169, menger#171, menger#172): the
  metal is steel (colour 0.62, 0.64, 0.67, roughness 0.25), the glass the dispersive one
  (`Material.GlassDispersive`), the cross-fade of metal and film keeps the film's alpha until the
  last tenth (`Look.opaqueLate`), a warm bounce light (8% of the sun's irradiance at the object,
  `Stage.bounceLight`) and a sky of strength 1.5 fill the shadows, and the breath still mixes
  metal and glass linearly. The steel warms towards gold (1.00, 0.86, 0.57) by the `Tint`
  schedule `Tint.deepens` at strength 0.5 (decided by user 2026-11-29: "1. deepens 2. 0.5"):
  one eased step per dimension reached on the ascent, held through the descent and the opening
  cube, fading during the 3D breath's inhale, so the loop is seamless; the top dimension's
  breath is gold glass. `Look` carries the tint (`tint`, the cold `metal` stays what it was) and
  the top breath's glass (`summitGlass`); `Look.at` gives the materials at a moment.
  `DimensionLadder.tint` is gone. The ladder's references of the integration and manual suites
  change and are reviewed by the user.
- n-sponge level limits come from a tighter bound of the faces (3, 2, 2, 1, 1 for 4D to 8D); the
  cost check no longer builds meshes (menger#183).
- `ConeSceneBuilder` and the new `CylinderSceneBuilder` share `AxialPrimitiveSceneBuilder`: the
  placement by two axis end points and a radius, derived from `pos`, `size` and `rotation` when
  absent. Cones render as before.
- Internal, no render change: `menger.objects` rotates, projects and meshes in N = 3..8
  dimensions (`Rotation[N]` in any plane, `PerspectiveChain[N]`, `Mesh[N]` / `Polygon[N, V]`;
  `Mesh4D` and `Face4D[V]` remain as aliases for N = 4). The unused `Rotation` factory taking
  `RotationProjectionParameters` (its z rotation scaled x instead of rotating) and
  `RotationProjectionParameters.rotation` are removed (lene/menger#162).
- The corpus example `CausticsMeshValidation` stands alone (lene/menger#149): it carried the
  canonical caustics scene by reference to `CausticsCanonical` in another file, so a scene written
  after it did not compile ("Not found: CausticsCanonical"). The scene is written out in the file,
  and `CorpusExporterSuite` compiles every corpus example through `SceneCompiler` on its own.
  No render change.
- The dimension ladder is `examples.dsl.ladder.DimensionLadder` and no longer part of the agent
  corpus (40 scenes); `sceneAt` takes a `Look` (menger#184). Load it by name, not by file path.
  It renders as before.

### Fixed

- The contained render window's life-cycle events reach the scene agent again (lene/menger#78,
  lene/menger-scene-agent#64). With the scene directory read-only, the window could no longer write
  `<scene file>.events.jsonl`, and `up`, `first_frame`, `reloaded` and the rest were lost silently.
  A window started with `MENGER_WINDOW_EVENTS_STDOUT=1` (new environment variable of the app; the
  launcher sets it) prints each event as `menger-window-event <JSON>` on stdout, and
  `run-render-window.sh` writes those lines, without the marker, to the host's events file as they
  arrive and passes every other line on. The file is bounded by the stdout cap
  (`MENGER_OUTPUT_LIMIT_BYTES`, 16 MiB). Without the variable, the window writes the file as before.
  `contracts/process-result.json` describes the transport (additive).

- A DSL `LSystem` builds and is priced by its own axiom and rules (lene/menger#214). Its
  `toObjectSpec` kept only the iteration count, so the build and the scene budget used the tree
  preset whatever the scene said, so a DSL `LSystem` of another preset (`LSystem.preset("bush")`)
  was built and priced as a tree. It now renders as itself. Its angle and seed are carried too.
  No shipped scene, example or integration test uses a DSL `LSystem`; the command line's
  `type=lsystem` takes the same path as before.

- A window no longer freezes on a cold start (lene/menger#146). The OptiX shaders (34-40 s on an
  empty cache) were compiled by the first frame, on the window's GL thread, so the desktop showed
  "not responding" and its dialog took the keyboard and mouse. They now compile before the window
  opens, including the 4D types' module and the denoiser, and the terminal says so when that takes
  more than a few seconds ("compiling the OptiX shaders (about 35 s on a cold cache)..."). A warm
  cache prints nothing. Headless runs are unchanged. With OptiX's cache disabled or unwritable the
  compile is paid twice, before the window and in it.

- `sponge-recursive-ias` no longer draws the walls where two cubes touch (lene/menger#210, AD-39).
  It drew every face of its 20^level cubes, so face-adjacent cubes gave coincident faces (48 /
  1,344 / 29,952 at levels 1 / 2 / 3) that showed as pale line grids in glass. It now draws
  exactly the faces of the mesh sponge (72 / 1,056 / 18,048 at levels 1 / 2 / 3, none touching),
  still instanced: each level is built as variants keyed by the set of hidden sides of a cube
  (1 variant at the root, 11 below it, 42 at every level from there), as one nested instance
  (optix-jni 0.5.10 `addNestedInstance`). The faces of a fractional level's hole caps are now
  those of the faces the coarse level shows. The change is visible in glass; references of scenes
  that draw `RecursiveIAS` change with it.

- Caustics under a glass sponge match pbrt-v4 (lene/menger#150; needs the optix-jni release that
  carries the fix, the pin follows it). A level-2 glass sponge under `--light directional:0.3,-1,0.6`
  returned 0.81 (inside its shadow) and 0.86 (over the whole floor) of the light it blocks, against
  pbrt's 0.39 and 0.57, because the direct light passed through the glass and the photons carried
  it again, while the photons themselves were a third of what they stand for. Now 0.38 and 0.53.
  Every scene with `--caustics` changes: the caustic is about 2.2 times brighter and the shadow
  under refractive glass is opaque (11 of the 27 caustics integration scenarios move pixels, the
  references follow after review). `scripts/caustics-validation/compare-sponge-caustics.sh`
  reproduces the comparison, and the caustics ladder gains a directional-light rung.

- A `tesseract-sponge` and the other projected meshes build their triangles in one pass, and a
  fractional `sponge` joins its two levels in one pass, instead of through `TriangleMeshData.merge`
  (lene/menger#203, which copied the index array once per face and boxed every vertex float): a
  level-3 `tesseract-sponge` through `MeshFactory.create` builds in 4 s instead of 14.5 minutes
  and in 720 MiB of heap instead of 1,584 MiB, and the `sponge` at level 4.5 builds in 3,056 MiB
  where it ran out of memory at 8 GiB. The meshes are bit for bit the same. menger-common's
  `merge` gets the same fix at its next release.

- A `menger4d` at level 11 to 14, which the DSL accepts (`ResourceLimits.ifs4dMaxLevel`), no
  longer loses subtrees (lene/menger#206). Its shader walks the sponge depth-first with a fixed
  stack of 512 entries, and the 48 generators need `level * 47 + 1` of them: 518 at level 11, 659 at
  level 14. When a node's children did not fit, the push was skipped without a trace and its whole
  subtree vanished. The three 4D shaders now size their stack from the level ceiling and the
  generator count (`IFS4D_STACK_CAPACITY`, checked by a `static_assert`; the ceiling is
  `Ifs4dLevels.Max`, equal to `IFS4D_MAX_LEVEL` in `MengerGeometryData.h`, which a test keeps in
  step), no push is skipped any more, and `MengerRenderer` refuses a level above the ceiling
  instead of rendering it truncated. The `sierpinski4d` and `hexadecachoron4d` stacks held their
  worst case (57 and 99 entries, of 128 and 200) and shrink to it.
- A material whose IOR crosses the refractive switch (1.05) no longer pops (lene/optix-jni#137;
  menger only, no optix-jni release needed). A breath from metal into glass jumped there: the
  shader takes the refraction path and the sponge goes from fading its hole caps in one render to
  two whole levels mixed by the renderer. Within a band of IOR round the switch (1.025 to 1.10)
  an object is now drawn on both sides, its plain side and its refractive side, and the renderer
  mixes the two renders by a smoothstep of the IOR (`LevelMixing.BlendFromIor`/`BlendToIor`).
  `LevelMix` takes any number of alternatives per object (`alternativeWorlds`), leaves out one
  that weighs less than a thousandth, and no longer refuses a mix with an empty level.
  **Cost, and a budget cliff at the band's edge:** a fractional `sponge`, `tesseract-sponge` or
  `n-sponge` in the band is three renders per accumulation frame (plain, lower, upper), where
  just outside it it is one below the switch and two above; the renders of several objects
  multiply, and its triangles are held twice. A scene that fits the render budget (128) outside
  the band can be refused inside it: two such objects at accumulation 16 are 9 x 16 = 144 renders
  against 64 outside. The decided ladder stays within the budgets in every frame
  (`LadderBlendSuite`). A static whole-level sponge with an IOR between 1.05 and 1.10 now renders
  as a mix of its plain and its refractive side too. Every other IOR, and every other object
  type (`sponge-recursive-ias`, the instanced 4D fractals, non-sponges), renders as before and keeps
  the sharp switch.

### Known issues

- With the pinned optix-jni 0.5.0 a cylinder does not receive shadows (it casts them). The fix is
  in optix-jni (lene/menger#156) and arrives with the next optix-jni pin.

## [0.9.1] - 2026-10-31

The 0.9.0 release was premature: use 0.9.1. It carries the Sprint 37 work, including several
breaking changes to the scene vocabulary and the packages (below), which 0.9.0 did not have.

### Added

- The validator result (schema 1.3.0, `contracts/process-result.json`) carries `loadError`: why
  the scene did not load, as a `kind` (`compile_failed`, `construction_failed`, ...) and, for a
  compile failure, each compiler error with its line. `messages` is unchanged; nothing reading
  it needs to change (menger#113).
- Every command-line object type has a DSL class: `Tetrahedron`, `Octahedron`, `Dodecahedron`
  and `Icosahedron` (with edge tubes, like `Cube`), `Cone` (`apex`, `base`, `radius`), and the
  GPU-traced 4D fractals `Menger4D` and `HexadecachoronGasket` (CLI `menger4d`,
  `hexadecachoron4d`). A unit test fails when a new CLI type has no DSL class.
- Extruding a cube into a tesseract without a cut: the manifest's `wScale` convention says how
  (4D rotations 0 while `wScale` grows, the tesseract's size scaled by eyeW / (eyeW - screenW),
  the same material and edge tubes on both), and the example `CubeToTesseract` does it, with
  freeze frames at the hand-over in the integration suite (usability review 2026-10, session 5,
  F124; lene/menger#132).
- The animation window reports a frame that takes over a second as a `frame_slow` window event
  (at most one per 5 s: frame, build and render time, heap), and its log names the JVM heap on
  every scene load, so a slow scene and a killed window leave a trace (usability review 2026-10,
  session 5, F125/F113; lene/menger#133, #130).
- Edge tubes on 3D meshes: `Cube` and the VolumeFilling/SurfaceUnfolding `Sponge` take
  `edgeRadius` and `edgeMaterial` (CLI `edge-radius`, `edge-material`, ...), as the 4D types do;
  on the command line the platonic solids (tetrahedron, octahedron, dodecahedron, icosahedron)
  take them too.
  An edge is where the mesh's faces meet at an angle, so the grid between coplanar sub-faces is
  not drawn: 12 tubes for a cube, 96 / 1296 / 22512 for a sponge at levels 1 / 2 / 3. A
  recursive-IAS sponge refuses them. Meshes with edges build before the analytical primitives,
  since their builder may grow the renderer (usability review 2026-10, session 5, F124;
  lene/menger#132).
- Fractional levels in a refractive material (glass, water, diamond, film) grow gradually: the
  renderer draws both whole levels and mixes the images, linearly, each render showing one level
  per object, so no light path meets both. Fading level n's hole caps over level n+1 in one render
  (still used for opaque materials, where it is the same mix) could not work for glass: a glass
  cap shows the new tunnels behind it at any strength, so the level jumped at the integer
  (usability review 2026-10, session 4, F85; #69; decided by user 2026-10-14: linear mix,
  rendering twice). With k such objects every combination of their levels is rendered (2^k,
  product weights; beyond 4 objects the first-order sum, k + 1 renders). Covers the 3D sponges,
  the 4D sponges (also animated in place), the recursive-IAS sponge and the 4D IFS fractals.
  Needs optix-jni 0.4.7 (`setInstanceVisible`). DSL manifest 1.9.0 notes the render cost.
- An animated scene can declare `val durationSeconds = <seconds>f`: `t` is then time in
  seconds, and `--scene` without `--frames`/`--t`/`--save-name`/`--headless` opens a window
  that plays it in real time, looping (it takes the render lock like the interactive window).
  Scenes without it behave as before. `SceneValidator` also checks such a scene at its end
  time, not only at `t = 0`. The first name, `val duration`, did not say it is seconds; it is
  still read, with a deprecation warning (usability review 2026-10, session 3, F84; #65).
- Procedural preset 11 `xyz_rgb_local` (CLI `procedural=xyz_rgb_local`): x, y, z inside the
  object's own box, each 0..1, as R, G, B -- every colour once over the object at scale 1,
  following its position, size and rotation, instead of world colours mirrored at 0 (usability
  review 2026-10, session 3, F63). Every instance now gets its object frame (optix-jni 0.4.6
  `setObjectFrame`).
- Transparent shadows (`RenderSettings(transparentShadows = ...)`, CLI
  `--transparent-shadows`): a transparent object's shadow takes the colour seen through it,
  its procedural colour included: a red glass casts a red shadow, an `xyz_rgb_local` glass a
  rainbow one (F67, optix-jni 0.4.6). On by default where they show (`Auto`, see Changed).
- `Projection4DSpec(wScale = s)` (CLI `w-scale=S`) scales a 4D object's w coordinate before
  the 4D rotation: 0 flattens a tesseract to a cube, animating 0 → 1 grows it out of the cube
  along w, the nearest the DSL has to extruding a 3D object into 4D (#65, the extrusion half
  of #59). Applied to faces and edges, on the CPU and the GPU projection path; a w-scale
  change rebuilds the 4D mesh, a view change still re-projects it in place.
- `--scene <file.scala>` in an interactive window now watches the file and reloads it in
  place on every save (usability review 2026-09, F5): geometry, lights, planes, background,
  fog, IBL and render/denoise/accumulation settings all update; the camera and any
  in-progress 4D rotation are left untouched. A save that fails to load (a compile error, or
  a scene the loader rejects) is logged and the window keeps running its current scene. Only
  a static scene reloads live; a save that turns the file animated is reported and requires
  restarting the window. New `menger.dsl.SceneFileWatcher`.
- The regular 4D polytopes besides the tesseract are DSL objects: `Pentachoron`,
  `Hexadecachoron`, `Icositetrachoron`, `Hecatonicosachoron`, `Hexacosichoron` (usability
  review 2026-09, F17), with the same fields as `Tesseract`; new example `PolytopeGallery`
  (`--scene polytope-gallery`).

### Changed

- **A window's failures say whose fault they are (menger#103).** One classification
  (`SceneFailure`) of the exception behind a frame that failed to build, a failed reload or a
  failed first scene: the scene's content was refused (`scene`), the GPU, native layer or disk
  failed (`environment`), or it is a bug (`internal`). The log marker reads
  `FRAME-BUILD-FAILED [kind] frame 3: message`, and the `frame_failed`, `reload_failed` and
  `startup_failed` events carry the same `[kind]` label in their detail (a load error keeps its
  own text, which already says what failed). The event fields and kinds are unchanged.
- **Performance gates that gate (menger#87, #58).** `perf-check` (the benchmark trend check)
  runs on `main` too and the release tag needs it; a perf suite that could not judge (an
  inconclusive gate, a busy GPU) is counted, and the third such run in a row fails instead of
  skipping (`QA_MAX_UNJUDGED`, default 3; a PASS resets it). The volume sponge generation gate
  runs at level 3 (the level 2 limit could not fail even a 10x slowdown), volume scaling is
  gated 2 -> 3, and the noisy volume level 1 -> 2 gate is gone.
- **Breaking, scene vocabulary (menger#84, #95, #110; DSL manifest 2.0.0).**
  - Packages: the root package `menger` and the default package are empty. `ObjectSpec`,
    `Projection4DSpec`, `ObjectRotation`, `ProceduralSpec`, `TextureMaps`, `CurveData`,
    `ConeGeometry`, `PlaneGeometry` and `ObjectType` are in `menger.spec` (a scene that
    imported `menger.Projection4DSpec` imports `menger.spec.Projection4DSpec`); the parser is
    `menger.cli.ObjectSpecParser`, the options `menger.cli.MengerCLIOptions`, the entry point
    `menger.app.Main` (`mainClass` and the `--display` re-exec follow); `ObjectType` left
    `menger.common`, which belongs to the menger-common artifact.
  - `Caustics.alpha` is `radiusReduction` (it is the factor the photon-gather radius shrinks by
    between iterations, not a colour alpha); no alias.
  - `Degrees` and `Radians` (`menger.spec`) type the angle fields: `Projection4DSpec.rotXW/rotYW/
    rotZW`, `LSystem.angleDegrees` and `Camera.fov` are degrees, `ObjectRotation` radians. A
    plain `Float` still converts, so `rotXW = 30f` compiles unchanged; `90f.deg` and `1.5f.rad`
    are explicit.
  - `Color.tint(r, g, b, absorption)` builds the tint of a refractive material, whose colour
    alpha is the absorption, not the opacity.
  - The manifest's `schemaVersion` is `2.0.0`: `compileSurface.types` is gone (packages only,
    now with `menger.spec`), a field may carry a `unit` (`degrees` or `radians`) read off its
    Scala type, `Projection4DSpec` is a scene-composition type, and `Caustics` lists
    `radiusReduction`. The agent must read manifests of major version 2.
  - Internal: `RotationProjectionParameters.eyeW` is an `Option` (a rotation-only event has no
    eye-w) instead of the default value standing for "unchanged".
- optix-jni 0.5.0 (optix-jni#72, #73, #76; menger#110, #103). Instance ids, mesh slots and
  texture indices are optix-jni's typed `InstanceId`/`MeshSlot`/`TextureIndex` throughout the
  scene builders, the 4D trackers and the animation state; menger's own `InstanceId` wrapper
  and its `-1` checks are gone, since a failed add now throws. The seven ignored `-1` returns of
  `setInstanceTransform/Coverage` and the mesh adds now throw too. A lost CUDA context is
  caught as `OptiXContextLostException` instead of by matching error codes in the message.
- menger's classes left optix-jni's package `io.github.lene.optix` (menger#89):
  `CameraState`, `OptiXRendererWrapper` and `SceneConfigurator` are in `menger.optix`,
  `MengerRenderer` and `LevelMix` in `menger.geometry`. They no longer reach optix-jni's
  `private[optix]` members; a test hook comes from `OptiXTestHooks`.
- A transparent object's shadow takes the colour seen through it by default when the object is
  tinted or procedurally coloured: `RenderSettings(transparentShadows = ...)` is now `Auto`
  unless set to `true` or `false` (usability review 2026-10, session 5, F111; lene/menger#128).
  A DSL scene without render settings behaves as `Auto` too. Caustics turn transparent shadows
  on in any case, from the command line (`--caustics`) and in a DSL scene.
- Pins optix-jni 0.4.11 (0.3.3 in 0.9.0; the entries below name the release a change needs).
  Since 0.4.8: instance transform, visibility and material changes refit the IAS in place
  instead of rebuilding it (optix-jni#66); a sticky CUDA error is thrown as
  `OptiXContextLostException` on every later render (optix-jni#73); the native library is
  built optimized (optix-jni#67); `renderMix` mixes visibility passes in one native call
  (lene/menger#85). A transparent shadow is charged for the glass the shadow ray crosses: for
  a mesh the path length through it, with exact Fresnel at the ray's angle to each face, so a
  level-3 sponge's shadow keeps its tint instead of going grey; measured against pbrt-v4, the
  shadow under preset glass transmits 0.65 (pbrt 0.50, before 0.63) with the right colour
  balance. An opaque object casts a full shadow with transparent shadows on (an opaque cyan
  sphere cast a cyan shadow, an opaque grey floor let 31% of the light through)
  (lene/menger#128). Glass reflects with the exact Fresnel equations, total internal
  reflection included, and the light it reflects inside coloured glass is absorbed. Edge tubes
  move in 0.49 s per frame instead of 0.74 s in session 5's Task 4.7 scene
  (lene/menger#129).
- The manifest says which corner of an object `xyz_rgb_local` colours black: the min-x/y/z
  corner, which a camera in the +x +y +z octant never sees (lene/menger#127). Its caustics
  convention names every transparent material with an IOR above 1 as refractive, Film
  included (lene/menger-scene-agent#54).
- The window title shows the 4D view state (rotation in the xw, yw and zw planes, eye-w) and
  the 4D controls while a 4D object is shown, and says when Shift+drag finds no 4D object
  (lene/menger#131). An animated window's title also shows the time of a slow last frame, so a
  window that renders slowly says so (lene/menger#133).
- A 4D rotation animation of edge-rendered 4D objects moves their edge tubes in place in the
  animated window and in frame/video export, as the interactive window already did, instead of
  rebuilding every cylinder each frame: session 5's Task 4.7 scene (27,648 cylinders) went from
  3.0 s to 0.74 s per frame, the frames unchanged. Most of the rest is optix-jni refitting the
  cylinders one by one (lene/menger#129).
- Fractional-level glass renders its level mix in one optix-jni `renderMix` call instead of one
  render per level combination mixed on the JVM; the image is the same (lene/menger#85).
- The DSL's `Sierpinski4D` is now `PentachoronGasket`, the name of what it is (the Sierpinski
  gasket of the 5-cell); the old name still compiles, deprecated. The CLI type stays
  `sierpinski4d`.
- **Breaking (rendering):** DSL planes face the origin: `Y at -2` is a floor lit from above
  (it faced down before, so floors were lit only by lights from below and never showed a
  shadow), matching the CLI's `--plane +y:-2`. Together with optix-jni's fix of the directional
  light convention (`direction` is the travel direction), the example scenes' lights, which were
  already written that way, now light them from above.
- The DSL capability manifest (schema 1.1.0) carries the DSL's conventions and per-field
  semantics: units, light direction, plane orientation, colour alpha versus material, emission,
  animation duration (`menger.tools.DslSemantics`).
- Timing tests are now noise-aware performance gates (tag `Perf`) in their own push-tier `perf`
  suite and CI job, excluded from the regular test run. Each gate times a subject against a
  reference in interleaved rounds (shared helper `io.github.lene.qa.RelativeBenchmark`) and
  judges the median ratio by its confidence interval: a conclusive regression fails, an
  unjudgeable measurement is skipped visibly. Replaces absolute millisecond/fps thresholds
  (`SpongePerformanceSuite`) and single-shot A/B timings (`Project4DGpuSuite`).
- The benchmark trend check is now the release-tier `perf-trend` suite: `benchmark.sh` brackets
  every scene with calibration renders, stores machine-independent ratios in
  `perf-baseline.json`, and exits 2 (skip) when a scene can't be judged reliably.
- **Breaking:** each 3D sponge type has its own level limit (usability review 2026-10,
  session 4, F86; #68). `sponge-volume` and `sponge-surface` stay at 5 (with the faster
  `sponge-volume` build below, level 5 opens in the window). `cube-sponge` stops at 3: above
  that its instances do not fit the 65536-entry instance table. It had no DSL limit before,
  and the manifest claimed 5.
- `SceneValidator` checks an animated scene at 25 evenly spaced times over its duration, not
  only at both ends: an edge-rendered tesseract sponge rising to level 3 mid-animation passed
  before and could not be built (usability review 2026-10, session 4, F94).
- DSL manifest 1.7.0: per-type sponge level limits, and notes on edge-tube level limits,
  when caustics are visible, the on-screen size of a 4D object at w = 0, and the preview's
  playback keys (F94, F98, F101, F92; #64, #66).
- The scene-validator image carries `menger.dsl-manifest.sha256` (the manifest it was built
  with) and `org.opencontainers.image.revision` labels, and `run-sandboxed.sh
  --expect-manifest-sha256 <hex>` refuses (tag `refused`, exit 2) to run an image built from
  a different manifest. The version label alone could not tell a stale image from a current
  one within a release (usability review 2026-10, session 4, F99; #74).
- Fractional levels on edge-rendered 4D sponges (usability review 2026-10, session 4, F94; #70):
  the edge tubes were built from the integer part of the level, so they stepped at each
  integer. A level n.f now draws the tubes of level n fading out and those of level n+1 fading in
  (alpha and refraction scaled, as for glass hole caps), while n+1 is at most 2; from 2.x there
  are too many tubes (level 3: 130177, the limit is 65536) and the integer part stays.
- Animation window playback (usability review 2026-10, session 4, F95; #71, #75): `--playback
  every-frame` renders every frame of a scene with `val durationSeconds` (25 steps per second at
  most, a slow frame slows the playback instead of skipping scene time) and loops, which the
  scene agent's window now uses; the default `--playback realtime` still follows the clock, but
  its window title says "behind real time: N s skipped" when frames were dropped. A playing
  window with no input or reload for 10 minutes (`--idle-pause-seconds`, 0 disables) pauses
  itself like Space, with a note in the title, so a window left open does not hold the GPU.
  DSL manifest 1.8.0.
- Render window 4D state (usability review 2026-10, session 4, F96; #72): Shift+drag rotates in
  the animated window too, and the rotation is kept as an offset on top of the file's
  projections, so a live reload no longer resets it unless the file changed its own projections
  (as the camera already behaved). Both windows write what they show -- camera, the added 4D
  rotation, and for an animated scene the time and play state -- to
  `<scene file>.window-state.json` (at most 4 writes a second), which the scene agent reads for
  `/ask` and for "keep them like that".
- Edge-rendered 4D objects get their procedural colour (`xyz_rgb_local` etc.) on every path:
  `TesseractEdgeSceneBuilder` now runs the shared texture/procedural step, which it skipped, so
  headless renders and the static window showed plain faces. An edge-rendered scene in the
  animated window takes the full build instead of the in-place mesh path, which has no edge
  tubes (usability review 2026-10, session 4, F97; #73).
- `SceneValidator` results carry the evaluated scene (schema 1.1.0, additive): `snapshots`
  (objects, camera, lights, background, caustics and render settings at each checked time,
  from the resolved `ObjectSpec`s) and, for an animated scene, `cameraPath` (the camera every
  0.05 s). The scene agent reads values from here instead of parsing scene text, which could
  not resolve local vals, constants or piecewise camera paths (usability review 2026-10,
  session 4, F90, F89, F102).
- The `sponge-volume` mesh is built about 15x faster at level 4 (3.1 s -> 0.2 s) and without
  the per-level copies: it collects the visible faces of all leaf cubes and writes them, in
  parallel, into one preallocated array, instead of merging a mesh per sub-cube at every level
  (`TriangleMeshData.merge` boxes every float). The mesh is identical, byte for byte; level 5
  (13.1M triangles) now builds in about 4 s (F86, #68).

### Deprecated

- `cube-sponge` / `SpongeType.CubeSponge`: the same sponge as `sponge-volume`, as one GPU
  instance per cube, so it stops at level 3; `sponge-recursive-ias` covers high levels. It
  logs a deprecation warning, the DSL manifest no longer lists it, and it will be removed
  (#76).

### Fixed

- A 4D animation with edge tubes on some objects but not on others (an edged tesseract sponge
  next to a plain 24-cell) moves both in place frame to frame; every frame used to rebuild the
  whole scene, 1.1 s each. The animated window and the frame/video export also no longer
  rebuild a frame that changed nothing (an animation's hold phase), and a frame whose planes
  changed is rebuilt, so an animated plane no longer freezes on in-place frames (menger#129).
- The contained render window (`run-render-window.sh`) keeps the OptiX shader cache in the
  scene's directory. Every window and export used to compile the shaders again on its first
  frame, about 35 s of a black window; later windows and exports of the same agent session now
  start in a few seconds (menger#133).
- The window title says "rendering frame N/M…" (or "rendering…" for a still scene) while a
  frame is built and rendered, so a long first frame or a caustics render no longer looks
  frozen (menger#133).
- A scene over the triangle budget is refused with the highest level at which its most
  expensive object fits ("the tesseract-sponge-surface fits at level 3 (…)"), not only the totals
  (lene/menger-scene-agent#48).
- Frame and video export (`--frames`, `--video`) size the instance budget for the scene as the
  window does; an edge-tube scene over 64 instances needed `--max-instances`.
- A static DSL scene's `RenderSettings(maxRayDepth = ...)` is used; merging the command line's
  render flags over the scene's reset it to the default of 5.
- Shift+scroll changes eye-w in an animated window too; it did nothing there.
- The GPU-traced 4D IFS fractals (`Menger4D`, `PentachoronGasket`, `HexadecachoronGasket`) share
  a scene with other objects and with each other; any such mix failed with "No builder found"
  (lene/menger#134).
- Edge tubes on a sponge above level 3 are refused by the scene budget from the level alone
  (validator and every engine). The window counted the edges first, which builds the mesh: a
  level-5 sponge with edges took 46 s and 9 GB to be refused; now 2 s (lene/menger#132).
- A `cube-sponge` turns about x, y and z around its own centre; only rotY was applied, about
  the world origin, so its procedural colours did not follow its rotation (lene/menger#127).
- `--objects ...:material=glass:color=#RRGGBB` made the glass opaque: on the command line the
  colour replaced the preset's whole colour, alpha 1 included, while the DSL tints only RGB
  (usability review 2026-09, F14). A 6-digit colour (`color=`, `edge-color=`) now tints the
  preset's RGB and keeps its alpha; an 8-digit one (#RRGGBBAA) still sets the alpha. Two
  integration scenes had looked fine only because of it -- their caustics were hidden behind
  or saturated on an opaque sphere -- and are reframed so the caustic is in view.
- Console log output goes to stderr, so tools that print JSON on stdout (`SceneValidator`)
  stay machine-readable.
- Scene compile failures report the real compiler diagnostics instead of a placeholder.
- A sticky CUDA error (700 illegal address, 719 launch failure, ...) exits with one error line
  instead of being retried on every frame; non-sticky failures (out of memory) still retry.
- `--preview` failed on every animated scene (`savePattern must contain %`): the preview saves
  nothing and passed an empty pattern, which is now allowed.
- An animated scene whose `scene(0)` threw (e.g. a failed `require`) was reported as having
  no scene method at all; the scene's own error is now reported.
- `--preview` ignored `--timeout`.
- A 4D object with edges next to one without made the scene build fail and the window vanish;
  such scenes are now split into separately built groups.
- An analytical object (e.g. a sphere) next to an edge-rendered 4D object disappeared: the
  edge builder reinitializes the renderer, which dropped everything built before it. Edge
  groups are now built first.
- Rotating edge-rendered 4D objects interactively darkened the scene: every rebuild
  reinitialized the renderer and lost the lights and render settings, which are now restored
  after each rebuild (interactive window and preview).
- A failure to create the scene exited with status 0 after a briefly flashing window; it is now
  reported on stderr with exit status 1.
- `SceneValidator` accepted scenes the renderer cannot build: it now runs the renderer's own
  object grouping and each scene builder's preconditions (no GPU needed).
- The interactive window could crash with CUDA 700/719 (illegal memory access) while rotating
  scenes with many see-through faces, such as fractional-level sponges: rays passing through
  transparent or coverage-blended faces nested past the ray tracer's recursion limit
  (usability review 2026-09, F11). Fixed in optix-jni 0.4.0, which menger now uses; its three
  4D shaders read the trace-depth payload through `TraceDepth::bounce`, and a face that would
  exceed the limit renders opaque.
- Interactively rotating an edge-rendered 4D object (polytopes with `edge-radius`/
  `edge-material`) rebuilt the whole scene on every step, reinitializing the renderer each
  time: ~95-195 ms per step, 5-10 fps while dragging (usability review 2026-09, F22). The edge
  cylinders and faces are now moved in place (optix-jni 0.4.0's `updateCylinderInstances`,
  faces on the GPU projection path): ~7-24 ms per step. A rotation that changes which edges the
  eye_w plane clips, or fractional-level sponges (CPU-projected faces), still rebuild. The edge
  builder also no longer reinitializes the renderer when it already has enough capacity.
- An object's explicit `color` overrode its material's alpha too, so an opaque `color` on
  `Glass`/`Film` silently made it opaque; `color` now tints RGB only and the material's own
  transparency is preserved.
- `TesseractSponge` ignored `size`, and several edge-rendered 4D objects in one scene all got
  the first object's mesh (usability review 2026-09, F27).
- `examples.dsl.CausticsReferenceDefault`'s point light blew the floor out to solid white in
  8-bit output, hiding the caustic ring; its intensity is lowered (the pbrt-compared
  `CausticsCanonical` is unaffected). `CausticsReferenceDefault`, `ParametricSphereCaustics`
  and `ParametricTorusCaustics` were also missing from `SceneIndex`, so their short names
  (`caustics-reference-default`, ...) never resolved via `--scene <short-name>`.
- `ExampleScenesSuite`'s registry test intermittently saw an empty `SceneRegistry`: a test
  helper (`SceneLoaderSuite`) cleared the process-global registry, racing other suites that
  run concurrently in the same JVM. The clearing was unnecessary (its keys never collide with
  a real scene name) and is removed, along with the now-unused `SceneRegistry.clear()`.

### Security

- The contained render window no longer gets the user's X display. Its cookie for that display
  allowed XTEST, so generated scene code could have typed into any window on the desktop, a
  terminal included. `run-render-window.sh` now starts an X server of its own for every run, a
  nested Xephyr for a window and an invisible Xvfb for a headless export, both without XTEST,
  and mounts only that server's socket. GLX still renders on the GPU. The window's title is
  copied to the Xephyr window. The host needs Xephyr and Xvfb (`xserver-xephyr`, `xvfb`).
  `test-containment.sh` checks the mounts and runs a new `x-xtest` probe, which speaks the X
  protocol over the mounted socket.
- optix-jni's native entries validate their input (64-bit sizes, null and length checks,
  index and range checks), and dispose waits for renders in flight (optix-jni 0.4.8,
  optix-jni#68-#71).

## [0.9.0] - 2026-09-10

**Note:** 0.9.0 was released prematurely — use 0.9.1.

`0.8.14` was prepared but never tagged/released — its changes and this cycle's code-review
fixes ship together as one release.

### Added

- AI Scene Agent renderer-side support: `menger.tools.ManifestGenerator` (DSL capability
  manifest, CAP-7), `menger.tools.CorpusExporter` (example-scene corpus export), and
  `menger.tools.SceneValidator` (restricted-classpath compile + geometric-invariant checks,
  with an OS-level Docker sandbox in `docker/scene-validator/`).
- `--display` CLI option: re-execs as a child process with `DISPLAY` set explicitly, so the
  interactive window's display target is an explicit, injected parameter rather than ambient
  environment inheritance.
- `--render-lock-path` CLI option and an exclusive render-session lock: a second concurrent
  interactive-window launch is refused immediately instead of blocking or queuing.

### Changed

- **Breaking (scene files):** scene compilation now runs against a restricted classpath
  (`menger.dsl.RestrictedClasspath`) instead of the full JVM classpath. A `.scala` scene may
  reference the DSL surface and its transitive needs only — the Scala library, `menger-common`
  and `scala-logging`, plus `menger.dsl`, `menger.objects` and `menger.video`. Scenes that
  imported LibGDX, `io.github.lene.optix`, `upickle`, or menger's own `engines`/`tools`/`cli`/
  `input` packages no longer compile. This is deliberate (AD-4 rule 2): a generated scene is
  untrusted input, and the compile step is the boundary.

### Fixed

- `mengerApp`'s default `run`/`bgRun` main class is now pinned explicitly (`Main`) — sbt could
  no longer auto-detect a single main class once the tools above each added their own.
- `SceneValidator` reported every valid tesseract sponge at level ≥ 1 as `lint-findings`: the
  geometric invariants are properties of a *regular* 4D polytope, and 4D fractals were being
  run through them. Fractals now get the shape-independent subset only.
- `SceneValidator`'s geometric epsilons were absolute, so a legitimately small object
  (`Tesseract(size = 0.02f)`) was reported as entirely degenerate. They are now relative to
  the mesh's own scale.
- Logging went to stdout, interleaving timestamped log lines with the JSON payload
  `SceneValidator`, `ManifestGenerator` and `CorpusExporter` write there. Logback now targets
  stderr.
- `SceneValidator` emitted no JSON at all on a usage error, and crashed rather than reporting
  a tagged result on `StackOverflowError`/`OutOfMemoryError`/`LinkageError`. Both now produce
  AD-5 tagged output, and exit codes distinguish `refused` (2) from a scene defect (1).
- The `--display` re-exec dropped every JVM option the parent runs with, including
  `-Djava.library.path` — the child could not load the native library the window needs. The
  parent's options are now forwarded. `--display` combined with `--headless` no longer
  re-execs at all.
- `RenderLock` leaked a file descriptor when `tryLock()` failed with anything other than
  `OverlappingFileLockException`, and its default lock path was shared across all users of a
  machine (a second user got a misleading "failed to acquire" rather than "already held").
  The default path is now per-user.
- The scene-validator sandbox's wall-clock timeout killed the `docker` client rather than the
  container, so a hung scene kept its memory, CPUs and PID budget indefinitely. The container
  is now named and torn down explicitly.

### Security

- The scene-validator sandbox no longer passes `--gpus all`, mounts a writable `--output`
  directory, or mounts a `--textures` directory: none were used by the validator's pure-JVM
  code path, and together the last two reopened the copy-to-writable-destination path that
  the single-file scene mount was introduced to close.
- The vendored `seccomp-profile.json` has been removed. It was Docker's stock `default.json`
  verbatim (428 syscalls, `socket`/`connect`/`execve`/`ptrace` all permitted), so passing it
  to `--security-opt seccomp=` was identical in effect to passing nothing while reading as a
  control that existed. Containment is `--network none`, `--cap-drop ALL`,
  `no-new-privileges`, `--read-only` and the resource bounds.
- The sandbox image now pins its base image by digest and its JRE by version, and is labelled
  non-redistributable (it embeds a licensed OptiX SDK).

## [0.8.13] - 2026-08-29

### Changed

- `optix-jni` dependency bumped to 0.3.3 — fixes a Critical GPU-readback-failure bug
  (see optix-jni's own CHANGELOG) and scales the 4D projection kernel's degenerate-face
  epsilon by edge length.

### Fixed

- `LSystemTurtle4D` had no scale normalization — 4D L-system presets rendered at
  inconsistent scale relative to their 3D counterparts.
- L-system curve corners are now sharpened via control-point tripling instead of
  rendering with rounded joins.
- Ground plane gaps in `ParametricKleinBottle`, `ParametricMoebius`, and
  `ParametricKleinBottleFilm`: `KleinBottle` had no ground plane at all; the other two
  had a solid-gray plane instead of the checkerboard convention every other fixed scene
  uses. All three now render a consistent checkered plane.
- `--color`/`--face-color`/`--line-color` CLI flags (validated but silently unused, #33)
  now emit a runtime warning naming `--objects type=...:color=#RRGGBB` as the real,
  wired mechanism, instead of failing silently.

## [0.8.12] - 2026-08-23

### Added

- Sprint 36 Phase B/C: manifest-driven `qa-runner.sh` replaces ad-hoc gate scripts —
  tiered gates (`push`/`pr`/`release`), `[i/N]` progress reporting, environment-aware
  skips (GPU busy, no CUDA) instead of false failures. `scripts/suites/smoke.sh` added
  as a fast pre-integration smoke tier.
- Sprint 36 Phase E/F: ratcheting gates against regressions — SonarCloud maintainability
  ratchet (F2), performance ratchet wrapping `benchmark.sh` (F4), sanitizer-warning-count
  ratchet in `memcheck.sh` (F3), shared `ratchet_check()` (fails closed on non-numeric
  input) in `lib.sh`.
- Sprint 36 Phase D: environment-aware CI gates — `test-full`/`coverage`/`run-smoke`
  jobs skip cleanly (not fail) when the shared GPU runner is busy, instead of reporting
  false failures.
- `docs/QA_INCIDENTS.md` — cross-repo QA incident log (Phase G3).

### Fixed

- `ConeSceneBuilder` now applies object rotation (was silently ignored) (H5.2).
- Global `--rot-x/-y/-z/-x-w/-y-w/-z-w` now applied to `--objects` CLI scenes (was a
  silent no-op) (H5.1).
- `color=` material property no longer silently dropped in certain object-spec paths
  (H5.3).
- L-system branch-drop and roll-axis bugs (H3.6).
- Video `--t` preview now time-maps correctly to a single still frame (H3.8).
- `--animate` no longer crashes without `--save-name` (H3.5).
- Klein bottle parametric surface seam from the `closedU` half-twist (H2.3).
- 4D polytopes now correctly scaled against the coordinate cross (H2.2).
- Planes now correctly occlude geometry behind them, instead of always rendering
  double-sided regardless of what's in front (H3.1).
- 4D edge endpoints are now clipped at the `eye_w` projection plane, fixing visual
  artifacts and console error spam near the projection boundary during interactive
  4D rotation.
- `LSystemSceneBuilder` now reports its real instance count instead of undercounting,
  fixing a silent instance-budget crash on complex L-systems.
- Ground plane restored across `manual-test.sh` scenes; fixed plane width regression.
- `TesseractEdgeSceneBuilder` no longer logs at `info` level on every scene rebuild
  (was spamming the console during interactive rotation) (Sprint 36 #2).
- `optix-jni` pin bumped `0.3.0` → `0.3.2`: fixes cone transparency, a depth-cutoff
  sign bug, triangle/sphere normals, and a bug where a second instance of the same
  GPU-4D-fast-path type (`menger4d`/`sierpinski4d`/`hexadecachoron4d`) was silently
  invisible — the custom-geometry SPI built one shared acceleration structure per
  geometry *type* instead of per instance, so the second instance's bounding volume
  never matched its actual position (Sprint 36 #12). New regression test
  `MengerRendererMultiInstanceSuite`; scripted two-instance coverage added to
  `integration-tests.sh`.

### Changed

- Sprint 36 Phase B3: `.git_hooks/pre-push` is now a thin wrapper over
  `qa-runner.sh --tier push`, replacing the earlier hand-maintained script.
- Sprint 36 A2/A4: retired the separate AI-review CI gate (superseded by the ratchets
  above); added `docs/ENFORCEMENT.md` mapping policy to enforcement mechanism.

## [0.8.11] - 2026-08-07

### Added

- Sprint 35 Phase 4 (Task 4.7, finding F14): `scripts/coverage-manifest.yaml` —
  single source of truth for cross-script rendering-feature coverage (13 materials,
  9 rendering flags). `ScriptParitySuite` extended to enforce bidirectional
  material/flag parity and manual⊆integration DSL-scene coverage. Nine manual-only
  DSL scenes and four materials ported to `integration-tests.sh`; `--fog` added to
  `manual-test.sh`. `ENFORCEMENT.md` rows #2/#3 (new-feature script coverage) now
  enforced (❌ → ✅).
- Sprint 35 Phase 4 (Task 4.6, finding F7): `FastPathRegressionSuite` now asserts
  the 4D fast path is actually taken when specs differ only in projection (update
  function called, proving zero `clearAllInstances`/rebuild), not just that 4D
  types are registered.

### Changed

- Sprint 35 Phase 4 (Task 4.12, finding F10): `objects/` (27 files) and the
  `engines/scene/` call sites that construct its types migrated from LibGDX's
  `Vector3` to `menger.common.Vector[3]` — the domain model no longer depends
  on the windowing toolkit's math types. 5 `Color`-only files (`MaterialConfig`,
  `cli/CliTypes`, `cli/converters/{Environment,Material}Converters`,
  `ColorConversions`) migrated from LibGDX `Color` to `menger.common.Color`;
  `MengerCLIOptions`' `--color`/`--face-color`/`--line-color` follow. Added a
  real, active ArchUnit rule forbidding LibGDX outside `menger.input`/
  `menger.engines` — AD-23 had described this rule since Sprint 20 without it
  ever existing in code. The remaining `CameraConfig`/`Vec3`/`LightSpec`
  cascade (camera position/lookAt/up, light position/normal, the camera and
  light CLI converters, `MengerCLIOptions`' `cameraPos`/`cameraLookat`/
  `cameraUp`) is migrated too, closing the exception list down to its 3
  permanent GL-primitive members (`RenderState.scala`,
  `OptiXRenderResources.scala`, `Main.scala`).
- Sprint 35 Phase 4 (Task 4.4, finding F13): render-stats concern (per-frame
  logging, JSON formatting, file output) extracted from `InteractiveEngine` into
  a `WithStats` trait. InteractiveEngine drops ~70 lines (558 → ~490); the stats
  JSON formatting now has its own test suite (`WithStatsSuite`).
- Sprint 35 Phase 4 (Task 4.5, finding F5): `benchmark.sh` now checks absolute
  P1 (5 s) / P2 (500 ms) ceilings alongside the ratio ratchet — a scene within
  1.3× baseline but over its absolute budget fails the gate.
- Sprint 35 Phase 4 (Task 4.8, finding F15): `InteractiveEngine.warnIfHighLevel`
  now hard-rejects levels above `maxLevel` via `require()` instead of logging an
  error and proceeding — prevents O(20ⁿ) OOM/hang.

### Removed

- Sprint 35 Phase 4 (Task 4.12, finding F10): the dead LibGDX
  `ModelInstance`/`ModelFactory`/`Builder` rendering-model path in `objects/`
  (`getModel`, `Builder.scala`, `ModelFactory.scala`) — AD-16 (Sprint 17) had
  already decided to remove this, but it was never actually deleted;
  confirmed zero production callers and zero test coverage before removing.
  Also removed: `Sphere.scala`, `Square.scala`, `Composite.scala`,
  `FractionalLevelObject.scala`, `RectMesh.scala` and its
  `higher_d/VertexInfo.scala`/`QuadInfo.scala` support types (existed only
  to feed the deleted path), and the CLI's `composite[...]` `--sponge-type`
  syntax (validated but never dispatched to a scene builder).

### Fixed

- Sprint 35 Phase 4 (Task 4.9, CR-10): `rebuildScene` uses `Try.flatMap` + `fold`
  for a single declarative failure flow instead of nested `match`/`return`.
- Sprint 35 Phase 4 (Task 4.9, CR-12): `rgbIntsToColor` is now total (`take(4)`/
  `padTo`) instead of throwing `MatchError` on sub-4-component arrays;
  `EnvironmentConverters.parseColor` validates channel range.

## [0.8.10] - 2026-08-05

### Changed

- Sprint 35 Phase 4 (Task 4.3, finding F9): the three near-identical IFS 4D scene
  builders (`Menger4DSceneBuilder` / `Sierpinski4DSceneBuilder` /
  `Hexadecachoron4DSceneBuilder`) collapsed into one
  `Instanced4DSceneBuilder` parameterized by `IFS4DType`. The three identical engine
  fast-path state classes and `tryXxx4DFastPath` methods in `InteractiveEngine`
  collapsed into one `Instanced4DState` / `tryInstanced4DFastPath`, and the three
  `RotationFastPath` updaters into one `instanced4DUpdater` backed by a single
  `MengerRenderer.update4DProjection`. The three builder test suites consolidated
  into one parameterized `Instanced4DSceneBuilderSuite`.

## [0.8.9] - 2026-08-05

### Changed

- Sprint 35 Phase 4 (Task 4.2, finding F8): `InteractiveEngine`'s two hand-maintained
  4-way ORs for the 4D rotation fast-path now derive from a single
  `TypeRegistry.is4DFastPathType`, which reads the (previously write-only)
  `Entry.isProjected4D` flag. Fitness test: every `ObjectType.VALID_TYPES` entry
  resolves via `TypeRegistry.forType`. Regression test pins the new predicate against
  the old 4-way OR for every valid type.

## [0.8.8] - 2026-08-05

### Changed

- Sprint 35 Phase 4 (Task 4.1, finding F6): the geometry-type vocabulary
  (`menger.common.ObjectType`) moved from menger-common into menger-app (same package,
  unchanged API) and menger-common is pinned to **0.2.0**, which no longer carries it.
  The type vocabulary versions with the app's feature cadence, not the shared kernel's.

### Fixed

- Pre-push change-detection now bases on `github/main` (post-migration the GitLab
  `origin/main` is stale, which fired the native gates on Scala-only pushes), and
  `.git/hooks/pre-push` dispatches to the pushing worktree's hook.

## [0.8.7] - 2026-08-03

### Changed

- Pinned optix-jni to the released **0.3.0** (Maven Central) — Sprint 35 Phase 3 (Release B):
  material now crosses the JNI seam as one packed `float[]` instead of positional floats (F2),
  `OptiXRenderer` is `AutoCloseable` with an atomic lifecycle handle swap (CR-6/CR-11), native
  runtime failures surface as the typed `OptiXException` with a catch-all on every `JNIEXPORT`
  (F11/CR-9, CR-4), and native logging is env-gated (F12) instead of raw `std::cerr`/`std::cout`.
  All changes are internal to optix-jni's private `@native` surface; menger's own code and public
  behavior are unaffected. Verified via the workspace's `compat.yml` (2416/2416 unit tests green
  against optix-jni@main before this pin bump).

## [0.8.6] - 2026-08-02

Sprint 35 (Native Seam Remediation), Phases 1-2:

### Changed

- Pinned optix-jni to the released **0.2.0** (Maven Central) — the strictly-generic native seam
  plus the Phase-2 Critical native-seam fixes (caustics OOB clamp, GPU leaks, JNI array guards,
  stale-buffer reuse), validated under compute-sanitizer. Replaces the local `0.2.0-dev` dev
  bridge (Release A).
- Native render failures no longer swallowed: `OptiXRendererWrapper.renderScene` returns
  `Option[Array[Byte]]` (`None` on failure) instead of an empty array; the engines skip the
  frame and keep `needsRender=true` so the interactive loop retries rather than freezing on a
  stale frame (Task 1.6).
- Pre-push sanitizer gate made real: `run_valgrind` now fails (not silently skips) when valgrind
  is absent on a CUDA-capable host, and a compute-sanitizer (memcheck) pass over the
  menger-geometry native tests was added (Task 1.5).
- `MengerRenderer` loads `libmengergeometry.so` via optix-jni's new published
  `NativeLibrary.load`/`platform` instead of its own forked copy of the loader; the duplicated
  `detectPlatform`/`copyStream`/`extractAndLoad`/`loadFromClasspath`/`loadNativeLibrary` and the
  now-obsolete `_optixJniInit` load-ordering hack were removed (Task 1.3b, −62 lines). Requires
  optix-jni ≥ 0.2.0.

### Added

- menger-geometry JNI headers are generated via JniJavah, so a Scala↔C++ `@native` signature
  mismatch is a compile error (Task 1.4).

### Removed

- menger-geometry's forked caustics/project4d native code (`shaders/caustics_ppm.cu`,
  `project4d.cu`, `CausticsRenderer.{cpp,h}`, `include/Project4D.h`) — dead since Task 1.2b moved
  the live caustics path onto optix-jni's `OptiXRenderer` JNI. `libmengergeometry.so` is now
  video-decoding only and links with no undefined optix-jni symbols, so the
  `--allow-shlib-undefined` flag and the `RTLD_GLOBAL` promotion constructor were dropped
  (Task 1.3). Caustics never ran on 4D fractal geometry, so no SPI photon-hitgroup wiring was
  needed. (The loader-dedup half landed separately as Task 1.3b — see Changed above.)

## [0.8.5] - 2026-07-15

### Added

- Frosted/rough-glass caustics: `roughness=VALUE` on a glass material now spreads and softens
  its caustic (GGX-VNDF microfacet sampling). Consumes optix-jni 0.1.19.

- Caustics C8 reference gate in CI: `test_caustics_ladder` renders the canonical + two-spheres
  scenes at 400x300 and compares the linear PFM against committed pbrt-v4 references
  (`scripts/caustics-validation/compare-caustics.sh`, with a node MSE fallback where pbrt's
  imgtool is absent). The tight delta-correlation gate stays in `--full` / manual.

### Changed

- Pre-push rendering-path gating now covers `scripts/caustics-validation/` (the live
  `caustics_ppm.cu` was already covered by the `menger-geometry/src/main/native/` pattern).

- Consolidated `docs/caustics/` from 7 files to 3 (`CAUSTICS.md`, `CAUSTICS_REFERENCES.md`,
  `CAUSTICS_TEST_LADDER.md`); removed the resolved analysis/plan/fix-plan/iteration-log docs.

## [0.8.4] - 2026-07-12

### Added

- Caustics now deposit on arbitrary receiver surfaces: any enabled plane, and diffuse
  mesh/sphere instances — not only the floor plane. Consumes optix-jni 0.1.18.
  Integration + manual test coverage (`test_mesh_receiver_caustics`, manual scene 164).

## [0.8.3] - 2026-07-11

### Added

- Regression coverage for shipped caustic behaviors: colored-glass caustic and PPM dispersive
  caustic integration + manual scenes. No behavior change.

## [0.8.2] - 2026-07-11

### Added

- Multi-object caustics: N separated refractive objects each cast their own caustic (per-instance
  photon emission, point + directional lights), via optix-jni 0.1.16. Integration + manual test
  scenes (`test_multiobject_caustics`, two glass spheres).

- Soft caustics from area lights: a disk emitter softens the caustic into a lower-peak penumbra
  (optix-jni `emitAreaPhoton`). Integration + manual test scenes (`test_area_light_caustics`).

### Changed

- optix-jni dependency bumped 0.1.14 -> 0.1.16.

## [0.8.1] - 2026-07-02



### Added



- PBR texture sets: metallic, AO, and height GPU texture slots

- TextureSetResolver: auto-detect ambientCG + Poly Haven naming conventions

- TextureSetMetadata: JSON sidecar parser (IOR, UV scale)

- DX->GL normal map conversion on upload

- `--texture-set=FOLDER` CLI parameter with sub-resolution preference

- 23 unit tests, integration + manual test entries



### Changed



- `setMapTextures` extended from 2->5 texture slots

- Convention detection anchored to underscore-delimited components



### Fixed



- hit_cone.cu applies metallic/AO maps (was missing)

- Synthetic key collision guard (filename prefix check)


## [0.8.0] - 2026-07-02

## [0.7.1] - 2026-05-28

### Added
- **Image-Based Lighting (IBL)** (Sprint 23.1–23.4) — HDR env map illuminates objects via
  importance sampling and MIS balance heuristic. Enable with `Scene(ibl = Some(IBL(...)))`;
  requires `envMap` to also be set. `IBL(strength, samples)` controls intensity (default 1.0)
  and samples per shading point (1–8, default 1).
- **Multi-frame accumulation** (Sprint 23.5) — `RenderSettings(accumulation = N)` averages N
  independent renders with different random seeds, reducing IBL noise. Only applies in
  headless/render mode; interactive preview uses a single frame (zero performance regression).

---

## [0.7.0] - 2026-05-24

### Added
- **HDR environment maps in DSL** (Sprint 22.1) — `Scene(..., envMap = Some("panorama.hdr"))`
  renders an equirectangular HDR file as the scene background. Path resolved relative to
  `--texture-dir`. Background only; IBL is Sprint 23.
- **Tone mapping** (Sprint 22.2) — `Scene.toneMapping` controls HDR-to-display mapping:
  `ToneMapping.None` (clamp, default), `ToneMapping.Reinhard(exposure)` (smooth roll-off),
  `ToneMapping.ACES(exposure)` (Narkowicz 2015 filmic S-curve). Applied in miss shader to
  env map samples; exposure is a pre-tone-map multiplier (default 1.0).
- **`Sierpinski4D` DSL type** (Sprint 22.3) — `Sierpinski4D(level, material, projection, ...)`:
  4D pentachoron IFS fractal usable in DSL scenes, supports `edgeRadius`/`edgeMaterial`.
- **`FractalWithHDR` example scene** — animated glass `TesseractSponge` with level 1→4,
  XW/YW/ZW 4D rotation schedule, cliffside HDR background, Reinhard tone mapping.
- **`SierpinskiHDRRotation` example scene** — animated film `Sierpinski4D` with copper edges,
  simultaneous 3D Y-axis rotation + 4D XW rotation, cliffside HDR, Reinhard tone mapping.
- **`SceneConverter` moved to `menger.engines`** (Task 22.6) — resolves P0.A architecture
  layer violation; `menger.dsl` no longer imports `menger.config` or `menger.optix`.

### Fixed
- JNI `ThrowNew` no longer silently no-ops when `FindClass` returns null; all 11 throw sites
  now use a safe helper that guards against null class.
- JNI `setLights` loop now deletes 4 local refs per iteration, preventing local ref table
  exhaustion (JVM abort) with ≥4 lights.
- `setTriangleMeshNative` catch block now releases pinned JVM arrays on C++ exception, preventing
  pinned memory leak on mesh upload failure.
- `SceneObject.validateSceneMaterials` replaced by exhaustive `materialsToValidate` method on
  the sealed trait; new geometry types are now compile-time checked rather than silently skipped.

---

## [0.6.2] - 2026-05-22

### Added
- **4D Menger sponge analog** (`menger4d`) — iterative IFS ray traversal via custom OptiX
  intersection shader; O(1) VRAM regardless of level (level 10+ supported). Parameters:
  `level`, `dist-threshold`, `rot-xw`/`rot-yw`/`rot-zw`, `eye-w`, `screen-w`.
- **4D Sierpinski tetrahedron analog** (`sierpinski4d`) — IFS intersection shader; 4D
  recursive tetrahedral self-similar structure projected to 3D.
- **4D hexadecachoron sponge** (`hexadecachoron4d`) — IFS intersection shader based on the
  16-cell; distinct cross-section topology from `menger4d`.
- **Fractional levels for `sponge-recursive-ias`** — fractional `level` values (e.g. `2.5`)
  produce a cross-fade between adjacent integer IAS trees; smooth visual transition matching
  the menger4d/sierpinski4d fractional-level behaviour.
- **CLI animation via `--animate`** — `--objects` scenes now support `--animate
  "frames=N:param=start-end"` for headless multi-frame rendering; parameters include
  `rot-x-w`, `rot-y-w`, `rot-z-w`, `rot-x/y/z`, `level`, `projection-eye-w`,
  `projection-screen-w`. All 4D IFS types (`menger4d`, `sierpinski4d`, `hexadecachoron4d`,
  `sponge-recursive-ias`) are valid animation targets.
- **`RecursiveIAS` DSL sponge type** — `Sponge(spongeType = RecursiveIAS, level = ...)` in
  DSL scenes.
- **`SpongeLevelAnimation` example scene** — DSL animated scene sweeping `sponge-recursive-ias`
  level 1→4; demonstrates fractional-level cross-fade via `scene(t)`.
- **Fog / depth cue** (Task 21.7) — exponential distance-based attenuation for all geometry
  types. CLI: `--fog density=0.05:color=0.8,0.8,0.9`. DSL: `fog = Some(Fog(density = 0.05f))`.
  Zero overhead when disabled (`fog_density == 0`).
- **Image textures and PBR maps for cone and plane** (Task 21.6) — cone and plane geometry
  now support `texture`, `normal-map`, and `roughness-map` parameters. Cone uses cylindrical
  UV mapping; plane uses axis-aligned planar UV repeating per world unit. Wired via new
  `image_texture_index` field in `InstanceMaterial` (separate from `texture_index`, which
  indexes geometry data arrays for these types).

### Fixed
- Default plane no longer injected when `--plane` is omitted from CLI (was leaking a `y:-2`
  floor plane into every render). Integration tests updated with explicit `--plane y:-2` where
  the floor is intentional.
- `MeshFactory` and `InteractiveEngine` now accept canonical tesseract-sponge type names
  (`tesseract-sponge-volume`, `tesseract-sponge-surface`) in addition to legacy aliases.

---

## [0.6.1] - 2026-05-17

### Added
- **Image textures** (Sprint 20.1/20.2) — PNG/JPG/HDR/EXR texture loading for spheres and mesh
  geometry; spherical UV mapping for sphere hit shader; `--texture-dir` flag for base path
- **PBR normal and roughness maps** (Sprint 20.7) — `normal-map` and `roughness-map` per-object
  parameters; applied via `setMapTextures` in OptiX hit shaders
- **Procedural textures** (Sprint 20.4/20.8/20.12/20.13) — 11 GPU-computed types: ValueNoise,
  FBM, Worley, Gradient, Wood, Marble, LayeredNoise, XYZToRGB, HeatMap, Triplanar; all available
  for sphere, cone, plane, and mesh geometry via `procedural-type` / `procedural-scale` params
- **Environment map / IBL** (Sprint 20.3) — equirectangular HDR/EXR environment maps via
  `--env-map`; contributes to scene lighting (IBL) and background skybox
- **DSL texture syntax** (Sprint 20.10) — `texture`, `normalMap`, `roughnessMap`,
  `proceduralType`, `proceduralScale` exposed on all `SceneObject` DSL types

### Changed
- **ObjectSpec value objects** — grouped flat fields into typed value objects: `ObjectRotation`,
  `ConeGeometry`, `PlaneGeometry`, `ProceduralSpec`, `TextureMaps`; backward-compatible via
  forwarding accessors
- **OptiXRenderer facade split** — 995-line god class refactored into 5 responsibility traits
  (`OptiXSphereApi`, `OptiXMeshApi`, `OptiXPlaneApi`, `OptiXTextureApi`, `OptiXRenderApi`);
  external API unchanged
- **PlaneSpec / CheckerPattern value objects** — `addPlaneCheckerColorsWithMaterial` now accepts
  `PlaneSpec(axis, positive, value)` and `CheckerPattern(color1, color2)` overloads
- **Scene4DCache** — merged `anim4DState` / `cpu4DState` `AtomicReference` pair into single
  `Scene4DCache` in `InteractiveEngine`
- **CLI validator consolidation** — extracted `isDegree` validator and `requiresCausticsFlag`
  helper in `MengerCLIOptions`

### Removed
- Legacy `miss_plane.cu` plane intersection path (Sprint 20.5)
- Legacy CPU 4D projection path (`Mesh4D`, `RotatedProjection`) (Sprint 20.6)

---

## [0.6.0] - 2026-05-14

### Added
- **Platonic solids** (Sprint 19.1) — tetrahedron, octahedron, dodecahedron, icosahedron
  available as 3D primitives via `--objects type=tetrahedron|octahedron|dodecahedron|icosahedron`
- **Regular 4-polychora** (Sprint 19.2) — pentachoron (5-cell), hexadecachoron (16-cell),
  icositetrachoron (24-cell), hecatonicosachoron (120-cell), hexacosichoron (600-cell)
  via `--objects type=pentachoron|16-cell|24-cell|120-cell|600-cell`; share the same 4D
  projection parameters (`eye-w`, `screen-w`, `rot-x-w`, `rot-y-w`, `rot-z-w`) as tesseract
- **Cone** (Sprint 19.3) — analytical cone primitive (IS program, no triangle mesh) via
  `--objects type=cone`
- **Planes as first-class geometry** (Sprint 19.4) — planes rendered as scene objects with
  full material support (`--plane`, `--plane-material`)
- **Coordinate cross** (Sprint 19.5) — XYZ axis visualization as analytical cylinders;
  `--cross`, `--cross-length`, `--cross-thickness`, `--cross-material`; toggle with 'C' key
- **Geometry registry** (Sprint 19.6) — `ObjectType` central registry; adding a new geometry
  type requires registration only, not engine modification. See AD-21.
- **Per-object 3D rotation** (Sprint 19.7) — `rot-x`, `rot-y`, `rot-z` params in `--objects`
  spec (degrees); also exposed as `rotation: Vec3` on all DSL `SceneObject` types
- **Render time statistics** (Sprint 19.8) — `--stats` now reports ms/frame and ms/Mray
  in addition to ray counts

### Research Spikes
- **Max trace depth** (Sprint 19.9) — depth 8 is the practical ceiling for glass stacks at
  levels ≤ 5; no visual benefit beyond it. No follow-up scheduled.
  Findings: `docs/dev/sprint-19-spike-max-depth.md`
- **Fractional IAS sponge levels** (Sprint 19.10) — Approach B (two IAS trees: level N opaque
  + level N−1 at transparency f) confirmed viable; no shader or compositor changes needed.
  Scheduled for Sprint 21.4. Findings: `docs/dev/sprint-19-spike-fractional-ias.md`

---

## [0.5.8] - 2026-05-02

### Added
- **Multi-GAS Instance Acceleration Structure** (Sprint 18.1) — the top-level
  traversable is now an IAS; each scene object owns a private GAS referenced
  by an `OptixInstance`. Per-object materials, per-object IS programs, and
  nested instancing all become possible. See AD-17.
- **Recursive IAS Menger sponge** (Sprint 18.4) —
  `--objects type=sponge-recursive-ias:level=N` builds the sponge as nested
  IAS layers (one Level-1 GAS of 20 sub-cubes referenced 20 times per
  recursion). VRAM scales as O(N · 20) matrices instead of O(20ᴺ) triangles,
  enabling levels 6..14 (capped by `OPTIX_MAX_TRAVERSABLE_GRAPH_DEPTH`).
  See AD-20.
- **GPU 4D projection** (Sprint 18.3) — opt-in `--gpu-project-4d` runs the
  rotate / project / face-normal step on the GPU as a plain CUDA kernel
  (`project4d_quads_kernel`). Animation drivers detect "only 4D-projection
  params changed frame-to-frame" and re-project + refit the GAS+IAS
  in-place via `updateMesh4DProjection` instead of rebuilding the scene.
  Measured on `tesseract-sponge level=2`: ~30× setup, ~270× animation
  speed-up; equivalence with the CPU path is L∞ = 0/255 on static frames.
  See AD-19.
- **`--max-ray-depth N` CLI flag** (Sprint 18.5) — exposes the per-ray
  bounce/refraction recursion ceiling (1..8, default 5). Wired all the
  way through `RenderConfig` → JNI → `params.max_ray_depth` (the runtime
  path was already in place; 18.5 added the CLI surface and a regression
  test that asserts pixel-difference > epsilon across depths 2/4/8 on a
  glass-stack scene).
- **Render-health diagnostic** (Sprint 18.6) —
  `RenderHealth.check(pixels, w, h)` detects frames that are uniformly
  one colour (≥ 99 % of pixels within ε of a single RGB). On detection
  the CLI logs the offending invocation, refuses to write the PNG, and
  exits with status 2. Bypass with `--allow-uniform-render` for
  legitimate uniform scenes.

### Fixed
- **Multi-object 4D interactive hang** — pressing any 4D rotation key on a
  multi-object CPU-projected scene (e.g. mixed fractional+integer tesseract
  sponge) no longer hangs the application. A new `updateCpuTriangleMesh` JNI
  call rebuilds only the affected GAS in-place and re-links the IAS instance,
  bypassing `clearAllInstances()` + full scene rebuild which deadlocked the
  IAS rebuild path. The new `tryRotation4DCpuFastPath` mirrors the existing
  GPU fast path for all 4D-only CPU-projected scenes.
- **Edge rendering broken for tesseract/tesseract-sponge** — the CPU 4D fast
  path in `InteractiveEngine` was routing edge-rendering scenes to
  `TriangleMeshSceneBuilder` instead of `TesseractEdgeSceneBuilder`, causing
  cylinder edges to disappear. The fast path now correctly excludes scenes
  with `hasEdgeRendering`, allowing them to fall through to the normal scene
  classifier which selects the correct builder.

### Changed
- Sprint 18 architectural decisions documented as AD-17 through AD-20 in
  `docs/arc42/09-architectural-decisions.md`.
- User guide gains "Recursion Depth" and "Render Health Checks"
  subsections under OptiX Mode.
- Render-health diagnostic methodology moved to `debugging-rendering-bugs` skill.

## [0.5.7] - 2026-04-14

### Added
- **Scene graph with transform hierarchy and per-node material inheritance** — scenes can now be
  composed as a tree of `SceneNode`s, each carrying a local `Transform` (translation, rotation,
  scale) and an optional inherited `Material`. Transforms accumulate down the tree; materials
  propagate to descendants unless overridden. The flat `List[SceneObject]` API remains fully
  supported for backward compatibility; `Scene.root: Option[SceneNode]` enables the new tree API.
  `Vec3` gains `+` and `*` operators to support transform composition.
- **Engine trait composition** — `OptiXEngine` / `AnimatedOptiXEngine` class hierarchy replaced
  with a composable trait system: `RenderEngine` (base), `WithAnimation`, `WithPreview`,
  `WithVideoExport`. Concrete classes `InteractiveEngine`, `AnimationEngine`, `PreviewEngine`,
  and `VideoEngine` are composed from these traits, eliminating the need for deep inheritance.
- **DSL render settings** — all current render-quality settings are now expressible in the Scala
  DSL via `RenderSettings` (shadows, transparent shadows, antialiasing, AA depth/threshold) and
  `Camera.fov`. CLI flags override DSL values; DSL values override built-in defaults.
- **Video output via ffmpeg** — `--video output.mp4` (H.264/libx264) or `--video output.mkv`
  (HEVC/hevc_nvenc) encodes the frame sequence produced by `--frames` into a video file. Quality
  is controlled by `--video-quality` (QP, default 12 = master quality). Frame PNG files are
  deleted after encoding by default; `--keep-frames` retains them. ffmpeg availability and encoder
  support are validated at CLI parse time.

### Fixed
- **Menger sponge tunnel intrusion at level 2+** — faces with negative normals (-X,
  -Y, -Z) produced tunnel wall sub-faces whose normals pointed into the solid instead
  of into the tunnel. At deeper recursion levels this caused sub-tunnel geometry to be
  placed inside the parent tunnel, creating visible artifacts. Fixed by negating the
  rotation axes in `Face.rotatedSubFaces` for negative-normal parent faces.
- **Fractional sponge cross-fade making entire sponge transparent** — at fractional
  levels (e.g. 1.5), both the next-level mesh and the skin mesh were given reduced
  alpha, making the whole sponge see-through. Corrected so only the skin fades out
  while the next-level mesh remains fully opaque.

### Removed
- **LibGDX 3D rendering path** — the OpenGL/LibGDX 3D scene graph (`MengerEngine`,
  `InteractiveMengerEngine`, `AnimatedMengerEngine`, `ModelFactory`, `DragTracker`) has been
  removed. OptiX is now the sole renderer. LibGDX is retained as the windowing framework.
- **`--optix` CLI flag** — no longer needed; all rendering uses OptiX by default. The flag was
  previously required to access OptiX rendering; now `--objects` or `--scene` suffice.
- `proguard-base` dependency removed from build (was only needed by the LibGDX 3D path).

## [0.5.6] - 2026-04-01

### Added
- Project website at https://lilacashes.gitlab.io/menger/ — MkDocs site with render gallery and feedback links
- CUDA 13 parallel CI jobs (`Test:Full:Cuda13`, `Test:OptiXJni:Cuda13`) run alongside CUDA 12.8 jobs as `allow_failure` to catch version compatibility issues early
- AWS spot instance workflow polish: AMI IDs persisted in `scripts/ami-registry.tsv` (version-controlled, region-aware); `--ami-id` is now optional when an AMI exists for the active region; `--list-amis` subcommand shows all built AMIs; `--menger-branch` sets the git branch cloned and built on the instance; `--retrieve GLOB` retrieves artifacts from `~/GLOB` on the instance after `--command` completes; SSH polling now exits with a clear error and recovery instructions on timeout; `menger-app` is built via `sbt stage` and installed to `~/bin` during instance initialisation
- `nvtop` installed in AMI for GPU monitoring on spot instances
- `build-ami.sh` multi-region AMI distribution: `--copy <ami-id> --to-regions REGION[,...]` copies an existing AMI to additional regions; `--copy-to-regions` copies immediately after a fresh build; copied AMIs are registered in `ami-registry.tsv` automatically
- Cloud GPU development guide (`docs/guide/cloud.md`) covering full spot instance workflow: prerequisites, first-time setup, launching, headless renders, state management, spot termination protection, cost control, AMI registry management, and troubleshooting

## [0.5.5] - 2026-03-28

### Added
- **Soft shadows with area lights** — a new `AreaLight` type (disk emitter) casts soft shadows
  with visible penumbra. Shadow samples are configurable per-light (1–16, default 4). Available
  in the Scala DSL (`AreaLight(position, normal, radius, shadowSamples = 4)`) and via the CLI
  (`--light area:px,py,pz:nx,ny,nz:radius[:samples[:intensity[:color]]]`).
- **Parametric surfaces `f(u,v) → Vec3`** — arbitrary surfaces defined by a Scala function are
  CPU-tessellated into triangle meshes and rendered through the full OptiX pipeline. Supports
  open and closed (seam-welded) surfaces, configurable resolution (`uSteps`, `vSteps`), automatic
  normal computation from partial derivatives, and all existing material types including glass and
  PBR. Built-in example scenes: sphere, torus, wavy sheet, Möbius strip, Klein bottle.
  DSL: `ParametricSurface(f = (u, v) => Vec3(...), uRange, vRange, uSteps, vSteps, closedU, closedV)`.
- **Caustics for arbitrary geometry** — photon tracing now dispatches through the SBT to
  geometry-specific closest-hit programs, generalizing beyond sphere-only refraction. Parametric
  meshes (torus, Klein bottle, etc.) and any other refractive triangle geometry now produce
  physically correct caustics.

## [0.5.4] - 2026-03-24

### Added
- **Colored transparent shadows (Phase 2)** — shadow rays now accumulate attenuation
  multiplicatively through all transparent objects using anyhit programs. Phase 1 only captured
  the first transparent object; stacked or overlapping transparent objects now contribute their
  combined tint. Backward-compatible: when `--transparent-shadows` is off, anyhit programs
  return immediately, preserving Phase 1 behavior.
  - `accumulateShadowAttenuation()` device helper (screen-blend formula) in `helpers.cu`
  - `__anyhit__shadow()` with sphere EXIT-hit deduplication (hit_kind != 0 is ignored)
  - `__anyhit__triangle_shadow()` with back-face deduplication
  - `__anyhit__cylinder_shadow()`
  - `createHitgroupProgramGroupWithAH` / `createTriangleHitgroupProgramGroupWithAH` overloads
    in `OptiXContext` for hitgroup creation with all three program slots

### Fixed
- **Non-deterministic caustics reference images** — removed pixel-comparison reference images
  for `DSL_GlassSphere` and `DSL_CausticsDemo` integration tests, which use stochastic PPM
  caustics. These tests now run as smoke tests (render-without-crash) to avoid intermittent CI
  failures from photon-mapping randomness.

## [0.5.3] - 2026-03-16

### Added
- **Plane material presets** — `--plane-material <name>` applies a full PBR material preset
  (chrome, gold, glass, etc.) to the ground plane, enabling mirror floors, metallic surfaces,
  and other material-driven plane appearances. Mutually exclusive with `--plane-color`.
- **Material physical plausibility validation** — `Material.validate()` in the Scala DSL
  returns advisory warnings for physically implausible combinations (e.g., metallic material
  with IOR > 1.1, thin-film on metal, high roughness + high metallic).
- **MixedMetallicShowcase DSL example scene** — demonstrates partial metallic values
  (0.0, 0.25, 0.5, 0.75, 1.0) side-by-side to visualise the metallic–dielectric continuum.
- **Colored transparent shadows (Phase 1)** — transparent objects cast color-tinted shadows
  when `--transparent-shadows` is enabled. Shadow color is derived from the object's material
  color and opacity. Phase 1 supports single-object shadows; multi-object accumulation
  deferred to Phase 2.

### Fixed
- **SBT offset fix for triangle mesh rendering** — single-object triangle meshes now correctly
  use their own hitgroup records (primary + shadow) instead of accidentally hitting sphere
  hitgroups. Adds `sbt_base_offset` to `Params` struct, computed as
  `geometry_type * STRIDE_RAY_TYPES`.
- **Triangle/cylinder shadow payload encoding** — `__closesthit__triangle_shadow` and
  `__closesthit__cylinder_shadow` now correctly encode alpha using `__float_as_uint(alpha)`,
  matching the sphere shadow shader. Previously, triangle shadows used raw integer `1`
  (interpreted as ~0.0 float = no shadow) and cylinder shadows were a no-op (also no shadow).
  These latent bugs were exposed by the SBT offset fix routing shadow rays to the correct
  geometry-specific hitgroups.

### Removed
- Unused anyhit shadow programs and overloads from reverted colored shadow attempt (dead code
  cleanup)

## [0.5.2] - 2026-03-05

### Added
- **t-Parameter Animation System** — animate DSL scenes using a free parameter `t`
  - Animated scenes define `def scene(t: Float): Scene` instead of `val scene: Scene`
  - `--t <value>` CLI option: evaluate an animated scene at a fixed t value (freeze-frame)
  - `--frames N --start-t F --end-t F` CLI options: render multi-frame animations by sweeping t
  - `AnimatedOptiXEngine`: per-frame scene rebuild with full OptiX re-render
  - `LoadedScene` ADT (`Static` / `Animated`) for type-safe scene loading
  - `SceneLoader` auto-detects animated scenes via reflection (`def scene(Float)` vs `val scene`)
  - `SceneConverter` utility: reusable DSL-to-config conversion for both static and animated paths
  - `TAnimationConfig` with linear t interpolation across frame sequence
  - Example animated scenes: `OrbitingSphere` (sphere orbiting origin), `PulsingSponge` (varying fractal level)
  - CLI validation: `--t` mutually exclusive with `--start-t`/`--end-t`/`--frames`; both require `--scene` and `--optix`
  - 27 new unit tests (`TAnimationConfigSuite`, `TAnimationCLIOptionsSuite`, animated scene tests)
  - Integration tests for freeze-frame and multi-frame t-animation
- **Multiple Ground Planes** — scenes now support up to 4 independent planes (previously one fixed floor)
  - DSL `planes: List[Plane]` replaces `plane: Plane`; `Plane` objects carry position, normal, and color
  - JNI API updated to pass a plane array; OptiX shaders iterate all active planes per ray
- **Vec3 Rotation for All DSL Objects** — `rotation` field on all scene objects now takes `Vec3(xDeg, yDeg, zDeg)` (was `Float` for y-axis only; breaking change for `Sponge.rotation`)
- `SceneClassifier` object — shared scene classification and builder selection logic extracted from `OptiXEngine` and `AnimatedOptiXEngine`; 15 unit tests in `SceneClassifierSuite`
- `KeyRotation` trait — shared `factor` map and `angle()` calculation for `GdxKeyHandler` and `OptiXKeyHandler`
- `LibGDXConverters.toGdxButton` — `MouseButton` → LibGDX button code conversion moved from `GdxCameraHandler` extension method

### Fixed
- `ScreenshotFactory.sanitizePath` now preserves absolute paths — was incorrectly stripping the leading `/`, causing multi-frame animation frames to be saved to a relative `tmp/...` path instead of the specified `/tmp/...` absolute path
- **Emissive transparent triangle meshes** — `getTriangleMaterial` now extracts and passes `mat.emission` through the Fresnel blend path; was silently 0.0f regardless of material settings
- **Animated 4D edge scenes** — `AnimatedOptiXEngine` now correctly routes tesseract-edge scenes to `TesseractEdgeSceneBuilder` via shared `SceneClassifier`; was silently using `TriangleMeshSceneBuilder`
- `AnimatedOptiXEngine.render()` wraps `sceneFunction(t)` in `Try`; a throwing scene function now logs and skips the frame instead of crashing the application
- `Plastic` and `Matte` DSL material presets now delegate to `OptixMaterial.Plastic`/`OptixMaterial.Matte`; previously hardcoded inline (single source of truth completed)
- Named constants `THIN_FILM_COSINE_CLAMP_MIN`, `THIN_FILM_AIRY_DENOM_GUARD`, `CIE_Y_INTEGRAL_NORM` replace magic literals in `computeThinFilmReflectance`

### Changed
- `MockModelFactory` moved from `src/main/scala` (production code) to `src/test/scala` (test-only) — test doubles must not be compiled into the production artifact
- `computeEffectiveMaxInstances` extracted from three duplicate blocks in `OptiXEngine` to a private helper; `OptiXEngine` reduced from 488 to ~430 lines
- `computeEyeW` formula extracted to `CameraHandler` trait — shared by `GdxCameraHandler` and `OptiXCameraHandler`
- `DragTracker`: backing field renamed `_origin` → `dragOrigin` (Scala naming convention)

## [0.5.1] - 2026-02-24

### Added
- **Scala libGDX Wrapper** (`menger.gdx`) — all `var` and `null` for libGDX confined to a dedicated wrapper layer; non-wrapper Scala code uses `val` and `Option` throughout
  - `GdxRuntime` — lifecycle and exit; `KeyPressTracker` — Shift/Ctrl state; `DragTracker` — mouse drag delta; `OrbitCamera` — spherical camera orbit
  - `ModelFactory` — abstraction for LibGDX model creation with `LibGDXModelFactory` (production) and `MockModelFactory` (testing without LibGDX initialization)
  - Input handlers (`GdxKeyHandler`, `GdxCameraHandler`, `OptiXKeyHandler`, `OptiXCameraHandler`) rewritten to delegate all mutable state to the wrapper
  - `Builder` uses dependency-injected `ModelFactory` instead of direct `ModelBuilder` instantiation
  - 17 model caching tests in `ModelFactorySuite` running without LibGDX/LWJGL window creation
- **4D Framework Enhancements**
  - Shift+Scroll adjusts 4D projection distance (`eyeW`) interactively in OptiX mode
  - ESC resets the 4D view (rotation and projection) to its initial state without affecting the 3D camera
  - `--rotation-4d=XW,YW,ZW` CLI shorthand — specifies all three 4D rotation angles in a single option; mutually exclusive with `--rot-x-w`/`--rot-y-w`/`--rot-z-w`
- **DSL 4D Object Support** (Task 11.9) — Tesseract and TesseractSponge now available in DSL
  - `Tesseract` case class with projection, edge rendering, material, and position support
  - `TesseractSponge` case class with `VolumeRemoving` and `SurfaceSubdividing` types
  - `TesseractDemo` example scene demonstrating 4D object DSL usage
  - Full test coverage in `SceneObjectSuite`
- **Thin-Film Interference** — physically-based iridescent materials (soap bubbles, oil slicks)
  - Airy reflectance formula with 16-sample CIE 1931 XYZ spectral integration (380–780 nm)
  - `film-thickness=NM` CLI parameter on any object; applied per-wavelength for RGB iridescence
  - `material=film` preset: IOR 1.33, 500 nm (constructive interference at green), 20% transparency
  - Coated materials: combine any material with `film-thickness=NM` for oil-slick effects
  - `FilmSphere` DSL example scene: three spheres at 300 nm (violet), 500 nm (green), 700 nm (red)
  - 8 GPU integration tests in `FilmRenderSuite`; 8 CLI scenarios in `integration-tests.sh`

### Changed
- **Coverage baseline auto-update** (Task 11.8) — `.coverage_baseline` now updates after successful pre-push hook; baseline updated from 78.01% to 84.90%
- **USER_GUIDE modernization** (Task 11.10) — All deprecated `--object`, `--radius`, `--ior` examples replaced with `--objects 'type=...:key=value'` syntax; old flags marked as deprecated in reference documentation

### Removed
- **GdxTest window tests** (Task 11.7) — Removed 12 libGDX window tests from `GeometrySuite` that required display initialization (flaky in CI); kept two pure toString tests

### Fixed
- **TesseractSponge vertex validation** (Task 11.11) — Added test verifying that all `TesseractSponge2` (surface subdivision) vertices lie within the corresponding `TesseractSponge` (volume removal) region

## [0.5.0] - 2026-02-18

### Added
- **Scala DSL for Scene Description** - Type-safe scene definition language compiled with the project
  - Core DSL types: `Vec3`, `Color`, `Material` with intuitive constructors and implicit conversions
  - Scene objects: `Sphere`, `Cube`, `Sponge` (VolumeFilling, SurfaceUnfolding, CubeSponge)
  - Lights: `Directional` and `Point` lights with tuple position syntax
  - Camera: Position/lookAt configuration with tuple support
  - Plane: Ground plane with axis syntax (`Y at -2`) and solid/checkered colors
  - Caustics: High-quality photon mapping configuration (`Caustics.HighQuality`)
  - Material presets: Glass, Water, Diamond, Chrome, Gold, Copper with `.copy()` customization
  - Material factories: `Material.matte()`, `Material.plastic()`, `Material.metal()`, `Material.glass()`
  - Scene composition with compile-time type checking and IDE support
- **Scene Loader** - Dynamic scene loading via reflection
  - `--scene <classname>` CLI option for loading pre-compiled DSL scenes
  - SceneRegistry for short-name aliases (e.g., `--scene glass-sphere`)
  - Dual loading mechanism: registry lookup + reflection-based class loading
  - Clear error messages for missing scenes or invalid class names
- **9 Example Scenes** - Comprehensive DSL demonstrations
  - `SimpleScene` - Minimal single sphere example
  - `ThreeMaterials` - Glass, Chrome, Gold material showcase
  - `CausticsDemo` - High-quality caustics rendering with glass sphere
  - `CustomMaterials` - 5 custom materials using `.copy()` and factories
  - `ComplexLighting` - Multi-light setup (key, fill, rim, warm/cool accents)
  - `SpongeShowcase` - Three sponge types comparison
  - `MengerShowcase` - Classic Menger Sponge with three-point lighting
  - `GlassSphere` - Glass sphere with caustics on white floor
  - `ReusableComponents` - Pattern for importing common materials/lighting
- **Reusable Component Libraries** - Shared materials and lighting setups
  - `examples.dsl.common.Materials` - 20+ custom materials (TintedGlass, BrushedGold, RoseGold, Pearl, Obsidian, Terracotta, etc.)
  - `examples.dsl.common.Lighting` - 8 pre-configured lighting setups (ThreePointLighting, DramaticLighting, GoldenHourLighting, StudioLighting, RimLighting, ColoredAccentLighting, NightSceneLighting, SoftAmbientLighting)
  - Import and reuse across multiple scenes for consistency
- **DSL Integration Tests** - 164 comprehensive tests
  - PlaneSuite (22 tests) - Axis helpers, solid/checkered planes, validation
  - ExampleScenesSuite (10 tests) - All example scenes load via reflection
  - Material, Light, Camera, Scene, Caustics, Color, Vec3 test suites

### Changed
- Scene definition now supports compile-time type-safe DSL as alternative to CLI
- Example scenes moved from `examples/dsl/` to `menger-app/src/main/scala/examples/dsl/` for proper compilation
- DSL material presets (Glass, Water, Diamond, Chrome, Gold, Copper, Film, Parchment) now delegate to `OptixMaterial` — single source of truth for IOR/roughness/alpha values (M4)
- Redundant Float/Int/Double tuple overloads removed from `Directional`, `Point`, `Sphere`, `Cube`, `Sponge`, `Camera` companions; `Vec3` implicit conversions cover all cases (L15)
- `Plane.toPlaneColorSpec` uses pattern match instead of unsafe `Option.get` (L14)
- `setupShaderBindingTable` in `PipelineManager.cpp` decomposed into `createRaygenRecord`, `createMissRecords`, `createHitgroupRecords` helpers (L7)
- C++ magic numbers replaced with named constants: `NUM_PROGRAM_GROUPS`, `MAX_PHOTON_THREADS_PER_ROW`, `MIN_CONTINUATION_STACK_SIZE`, `DIELECTRIC_ALPHA`, `VERTEX_STRIDE_WITH_ALPHA` (L6, L8, L9, L10, L13)

### Fixed
- **Fractional sponge rendering** - Sponge geometry at fractional levels (e.g., 0.5, 1.5) now renders correctly
- **Duplicate sponge mesh logic** - `buildFractionalMesh` extracted to `FractionalLevelSponge` trait; `SpongeByVolume` and `SpongeBySurface` share the implementation (L12)
- **SceneRegistry short-name lookup** - `SceneIndex` forces eager initialization of all example scene objects at startup so registry names are reliably populated (L16)
- **Zero-vector division** - `normalize()` and `normalize3f()` in `VectorMath.h` now guard against zero-length input (M2)
- **setLights bounds** - `SceneParameters::setLights()` clamps count to `MAX_LIGHTS` and guards against null pointer (M3)
  - Added coverage alpha blending shader path: `vertex_alpha × diffuse + (1 − vertex_alpha) × continuation_ray`
  - Previously, partial alpha triggered the Fresnel refractive path, which had no effect on white/gray materials
  - Fixed z-fighting between skin and sponge meshes by expanding skin vertices 0.0003 world units outward along normals
  - Fix applied to all sponge types: `SpongeByVolume`, `SpongeBySurface`, and 4D sponge projections

## [0.4.3] - 2026-02-05

### Added
- **Sprint Planning Reorganization** - Restructured sprints 10-14 based on completed work
  - Sprint 10: Scala DSL for Scene Description (prioritized for better workflow)
  - Sprint 11: 4D Framework Enhancements (remaining UX features)
  - Sprint 12: Visual Quality & Materials (new sprint from TODO priorities)
  - Sprint 13: Object Animation Foundation
  - Sprint 14: Advanced Animation System
  - Documentation: SPRINT_REORGANIZATION_2026-02.md explains rationale

### Changed
- **Test Performance** - Parallelized integration tests for 1.73x speedup
  - Integration tests now run scenarios in parallel using xargs
  - Total integration test time reduced from ~45s to ~26s
  - All 27 scenarios still validate correctly
- **CLI Cleanup** - Removed legacy CLI options
  - Removed: `--radius`, `--ior`, `--scale`, `--center` (replaced by `--objects` syntax)
  - All examples and documentation updated to use modern `--objects` syntax
  - Backward compatibility: old options show migration message

### Fixed
- **Shadow Ray Direction** - Corrected directional light direction convention for shadow rays
  - Root cause: Commit bb92d30 incorrectly negated light direction, causing shadow rays to trace away from light sources
  - Shadow rays now correctly trace toward light sources, restoring shadow functionality
  - Established convention: `light.direction` points TO the light source (where light comes from)
  - All 26 shadow tests pass, all 87 integration tests pass
  - Documentation updated across Light.scala, USER_GUIDE.md, OptiXData.h, MengerCLIOptions.scala, helpers.cu
  - Reference images regenerated with corrected lighting
- **Parchment Material** - Corrected to be translucent instead of refractive
  - Changed `opacity` from 0.7 to 1.0 (fully opaque)
  - Parchment now behaves as a glowing matte material, not semi-transparent
- **CI Pipeline** - Fixed PushToGithub job missing git history
  - Added `GIT_DEPTH: 0` to fetch complete repository history
  - Ensures GitHub mirror has full commit history for proper release notes
- **Code Quality CI** - Resolved Docker API version mismatch
  - Updated code_quality job to use compatible Docker API version
  - CI pipeline now runs successfully without Docker socket errors

### Documentation
- **Release Checklist** - Added comprehensive release workflow documentation
  - Complete step-by-step guide from preparation to verification
  - Covers version management, testing, CI pipeline, and post-release checks
  - Documents TEST FAILURE PROTOCOL and common issues
  - Available via `/release-checklist` skill

## [0.4.2] - 2026-01-26

### Added
- **4D Menger Sponges (TesseractSponge)** - Fractal 4D geometry rendering
  - `--objects type=tesseract-sponge:level=N` for volume-based 4D Menger sponge (24 × 48^level faces)
  - `--objects type=tesseract-sponge-2:level=N` for surface-based 4D Menger sponge (24 × 16^level faces)
  - Fractional level support (e.g., `level=1.5` truncates to integer level)
  - Level parameter required and must be non-negative
  - Full 4D projection support (rot-xw, rot-yw, rot-zw, eye-w, screen-w)
  - Material support (glass, chrome, etc.) on projected sponge faces
  - Cylindrical edge rendering with `edge-material` and `edge-radius` parameters
- **Generalized 4D Projection Pipeline** - `Mesh4DProjection` class
  - Refactored `TesseractMesh` to accept any `Mesh4D` instance (not just Tesseract)
  - Backward-compatible `TesseractMesh` factory object preserves existing API
  - `TesseractSpongeMesh` and `TesseractSponge2Mesh` factories for convenient sponge creation
  - All 4D meshes now share the same projection, rotation, and translation logic
- **4D Sponge Type System** - Classification and validation
  - Extended `ObjectType` with `tesseract-sponge` and `tesseract-sponge-2`
  - New `ObjectType.is4DSponge()` helper method
  - Both types classified as hypercubes via `ObjectType.isHypercube()`
  - Validation enforces level requirement for 4D sponges in `ObjectSpec`
- **Performance Warnings** - Automatic threshold checks for high-level sponges
  - tesseract-sponge: warns at level ≥2 (55K faces), errors at level >4 (127M faces)
  - tesseract-sponge-2: warns at level ≥3 (98K faces), errors at level >5 (25M faces)
  - Estimated triangle counts logged to inform users of render complexity
  - Warnings are advisory only - no hard rejection of high levels
- **Edge Rendering for All 4D Types** - Generalized cylinder edge extraction
  - `TesseractEdgeSceneBuilder` supports tesseract, tesseract-sponge, tesseract-sponge-2
  - Dynamic edge extraction from any `Mesh4D` (not limited to 32 edges)
  - Edge count grows with sponge level (e.g., level 1 sponge has ~1,152 edges)
  - Instance budget calculation accounts for variable edge counts
- **Tesseract (4D Hypercube)** - Render 4D geometry projected to 3D via OptiX
  - `--objects type=tesseract` for 4D hypercube rendering (16 vertices, 24 faces projected to 3D)
  - 4D projection parameters: `eye-w=W`, `screen-w=W` (default: 3.0, 1.5)
  - 4D rotation parameters: `rot-xw=DEG`, `rot-yw=DEG`, `rot-zw=DEG` (default: 15°, 10°, 0°)
  - Full material support (glass, chrome, etc.) on tesseract faces
  - `TesseractMesh` class for 4D→3D projection with proper normals and UVs
- **Cylinder Primitive** - Custom OptiX primitive for edge rendering
  - Analytical ray-cylinder intersection in CUDA shader
  - Support for 32 cylindrical edges per tesseract
  - `addCylinderInstance()` API for cylinder instances with endpoints and radius
  - CLI: `--objects type=tesseract:edge-material=chrome:edge-radius=0.02`
- **Metallic Reflection on Cylinder Edges** - Single-bounce PBR reflection
  - Cylinder shader uses `handleMetallicOpaque()` for depth 0 metallic materials
  - Diffuse fallback for depth > 0 to prevent stack overflow
  - Stack size increased from 32KB to 48KB for metallic cylinder rendering
  - Chrome and copper edges show realistic mirror-like reflections
- **Interactive 4D Rotation** - Mouse-based manipulation of 4D objects
  - Left-drag: XW plane rotation (horizontal movement controls 4D rotation)
  - Right-drag: YW plane rotation (horizontal movement controls 4D rotation)
  - Middle-drag: ZW plane rotation (horizontal movement controls 4D rotation)
  - Vertical movement on all drags controls 3D camera pitch
  - Camera state preserved during 4D rotation (position, target, up vector)
- **Edge Material Properties** - Separate materials for tesseract edges
  - `edge-material=PRESET` for preset materials on edges (chrome, copper, glass, etc.)
  - `edge-color=#RRGGBB` for custom edge colors
  - `edge-emission=VALUE` for glowing edges (0.0-1.0)
  - `edge-radius=VALUE` for cylinder thickness (default: 0.02)
- **Emission Property** - Self-illuminating materials
  - Added `emission` field to Material case class (0.0-1.0)
  - Emissive materials glow without requiring light sources
  - Film and Parchment preset materials with emission values
- **Headless Rendering** - Batch processing without window display
  - `--headless` flag renders directly to file without displaying window
  - Invisible window creation using LibGDX's `setInitialVisible(false)`
  - Requires `--save-name` to be specified
  - Useful for CI/CD, batch processing, and remote servers
- **Scene Builder Architecture** - Strategy pattern for object type handling
  - `SceneBuilder` trait with validate/buildScene/calculateInstanceCount methods
  - `SphereSceneBuilder` for pure sphere scenes
  - `TriangleMeshSceneBuilder` for cubes and sponges
  - `CubeSpongeSceneBuilder` for GPU-instanced cube sponges
  - `TesseractEdgeSceneBuilder` for tesseracts with cylindrical edges
  - Automatic builder selection based on object types
  - Validation prevents incompatible object combinations
- **Input Abstraction Layer** - Clean separation of LibGDX and rendering logic
  - `InputEvent` ADT for key/mouse events (KeyPress, KeyRelease, MouseDrag)
  - `InputHandler` trait for processing input events
  - `GdxKeyHandler` and `OptiXKeyHandler` for specific handling
  - `GdxCameraHandler` and `OptiXCameraHandler` for camera manipulation
  - `LibGDXInputAdapter` bridges LibGDX callbacks to event system
  - Zero LibGDX dependencies in camera/key handler logic
- **User Guide** - Comprehensive documentation (1630 lines)
  - Quick start guide with installation and first render
  - Basic usage: spheres, cubes, sponges with materials
  - 4D visualization guide: tesseracts, rotation, projection
  - Headless rendering for batch processing
  - Advanced topics: multiple objects, custom lighting, performance
  - Examples gallery with render commands
- **Projection4DSpec** - 4D projection parameter encapsulation
  - Separate case class for 4D-specific parameters (eyeW, screenW, rotations)
  - Default values defined in companion object
  - Used by ObjectSpec for tesseract configuration

### Changed
- **MeshFactory** - Added 4D sponge cases
  - `tesseract-sponge` and `tesseract-sponge-2` now supported in `MeshFactory.create()`
  - Both use 4D projection parameters from `ObjectSpec.projection4D`
- **OptiX Engine** - Integrated performance warnings
  - `warnIfHighLevel()` now handles 4D sponge types with triangle estimates
- **CLI Help** - Updated `--objects` description
  - Clarified level requirement for 4D sponges: `level=L (required)`
  - Generalized 4D parameter descriptions
- OptiX pipeline now includes cylinder custom primitive hit groups
- Stack size increased from 32KB to 48KB for metallic cylinder shaders
- Shader file renamed from `sphere_combined.cu` to `optix_shaders.cu`
- Input handling refactored to use event-based architecture instead of controller pattern
- Camera manipulation extracted to separate handler classes
- Scene building logic extracted from OptiXEngine to dedicated builder classes
- Material extraction logic moved to `MaterialExtractor` utility
- Texture loading logic moved to `TextureManager` utility

### Technical Details
- **Architecture**: All 4D meshes (Tesseract, TesseractSponge, TesseractSponge2) implement `Mesh4D` trait
- **Projection**: 4D faces → 3D quads → 2 triangles per quad
- **Edge Extraction**: Canonical ordering deduplicates edges from quad faces
- **Backward Compatibility**: Existing `TesseractMesh` usage unaffected

### Fixed
- Screenshot vertical flip bug - images now saved with correct orientation
  - Added `flipVertically()` method in ScreenshotFactory
  - OpenGL framebuffer (bottom-left origin) correctly converted to PNG (top-left origin)
- Infinite pipeline rebuild loop for tesseract edge rendering
  - Fixed by properly tracking pipeline state in TesseractEdgeSceneBuilder
- Cylinder module cleanup causing double-free crash
  - Fixed GAS buffer management for cylinder primitives
- Crash when rotating tesseract with chrome edges
  - Resolved by implementing single-bounce reflection strategy

### Tests
- All 1159 tests passing (394 in menger-app, 765 in optix-jni + C++)
- Test coverage: 82.04% (up from 78.01%)
- 51 integration tests passing (basic objects, multi-object, materials, tesseract, headless)
- New test suites:
  - `TesseractMeshSuite` - 18 tests for 4D→3D projection
  - `TesseractIntegrationSuite` - 25 tests for tesseract rendering pipeline
  - `CylinderSuite` - 34 tests for cylinder primitive and intersection
  - `Camera4DRotationSuite` - 21 tests for interactive 4D rotation
  - `InputEventSuite` - 11 tests for input event system
  - `KeyHandlerSuite` - 12 tests for key event handling
  - `CameraHandlerSuite` - 6 tests for camera manipulation

## [0.4.1] - 2026-01-12

### Added
- **Material System** - PBR-based material properties for realistic rendering
  - Material case class with baseColor, metallic, roughness, IOR, alpha
  - Material presets: glass, water, diamond, chrome, gold, copper, metal, plastic, matte
  - Per-object material assignment via CLI: `--objects type=sphere:material=glass`
  - Per-object color override: `--objects type=cube:material=chrome:color=#FF0000`
- **UV Coordinates** - Texture mapping foundation
  - 8-float vertex format: position (3) + normal (3) + UV (2)
  - UV generation for cube and sponge meshes
  - Box mapping for procedural UV assignment
- **Texture Support** - Image-based surface coloring
  - `TextureLoader` utility for PNG/JPEG loading
  - `--texture-dir` CLI option for texture search path
  - Per-object texture assignment: `--objects type=cube:texture=checker.png`
  - Texture sampling in shaders with bilinear filtering
  - Per-instance texture indices in IAS mode
- **Multi-Project Build Structure** - Reorganized into modular subprojects
  - Separate modules: common, mengerApp, native
  - Improved build isolation and dependency management
- **Comprehensive Error Handling** - Robust error reporting and validation
  - Specific exception types: InvalidMaterialException, TextureLoadException, InvalidObjectSpecException
  - Detailed error context with actionable messages
  - Material and object specification validation
- **Test Coverage Improvements** - ~170 new tests for robustness
  - Property-based tests for animation parameters
  - Edge case tests for CLI parsing and object specifications
  - Coverage protection with ratchet mechanism (75.87% threshold)
- **Manual Test Script** - Comprehensive visual regression testing tool
  - Tests materials, textures, multi-object scenes, shadows, and reflections
- **Strategic Debug Logging** - Configurable diagnostic output for troubleshooting

### Changed
- OptiX shaders extended with texture sampling functions
- Vertex format updated from 6 to 8 floats per vertex
- Removed legacy `--object` CLI option (superseded by `--objects`)
- Reduced cognitive complexity across shaders and parsing code
- Extracted shared helper functions and regex patterns to common module

### Fixed
- Reflection formula in `traceReflectedRay` for accurate glass rendering
- Working directory for `sbt run` now correctly uses project root
- Screenshot path handling in ScreenshotFactory

## [0.4.0] - 2026-01-05

### Added
- **Instance Acceleration Structure (IAS)** - Multi-object rendering foundation
  - `addSphereInstance()` API for adding sphere instances with position and material
  - `addTriangleMeshInstance()` API for triangle mesh instances with transforms
  - Per-instance 4x3 transform matrices and material properties
  - GAS registry for geometry type management
  - `optixGetInstanceId()` for per-instance material lookup in shaders
- **Multi-Object CLI** - `--objects` parameter with keyword=value format
  - Support for sphere, cube, sponge-volume, sponge-surface, and cube-sponge types
  - Per-object position, size, color, IOR, and level parameters
  - Example: `--objects type=sphere:pos=-1,0,0:color=#FF0000`
- **Cube-Based Sponge (GPU Instancing)** - Memory-efficient sponge rendering
  - `CubeSpongeGenerator` generates instance transforms instead of merged geometry
  - One base cube mesh shared by all instances (up to 3.2M instances at level 5)
  - 40-80x memory reduction vs. merged mesh approach
  - CLI: `--objects type=cube-sponge:pos=0,0,0:level=2:color=#00FF00`
  - Configurable instance limit via `--max-instances` (default: 64)
- **Rendering Tests for IAS** - 18 tests including repeated render stress tests
- **Integration Tests** - Multi-object and triangle mesh rendering validation
- **Shadow Rays for Triangle Meshes** - Triangle meshes now cast shadows correctly
  - Shadow rays trace against IAS handle in multi-object mode
  - Shadow rays trace against GAS handle in single-object mode
  - Un-ignored test "cast shadows on the plane" now passes

### Fixed
- **CUDA error 700 in IAS mode** - Fixed use-after-free bug in GAS buffer management
  - IAS GAS buffers now managed separately from BufferManager
  - Multiple renders with IAS now work correctly
- **Triangle mesh shadows** - Triangle meshes now cast shadows on plane and other objects
  - params.handle correctly set to GAS/IAS handle depending on mode
  - Shadow ray shader works with both sphere and triangle geometry

## [0.3.9] - 2025-12-01

### Added
- **Triangle Mesh Support** - OptiX can now render triangle meshes (foundation for future geometry)
  - `setTriangleMesh()` API for uploading vertex/index buffers to GPU
  - Per-vertex normals for correct shading
  - Separate hit group programs for spheres and triangles
- **Cube Primitive** - First triangle mesh object, rendered via OptiX
  - 12 triangles with outward-facing normals
  - Demonstrates triangle intersection and shading

### Changed
- OptiX pipeline now supports both sphere and triangle geometry types
- SBT (Shader Binding Table) extended for multiple geometry hit groups

## [0.3.8] - 2025-11-28

### Added
- **Caustics Rendering** (experimental, deferred) - Progressive Photon Mapping groundwork
  - Architecture in place but algorithm issues identified
  - Enable with `--caustics` (may not produce visible results yet)

### Changed
- Refactored C++ architecture: decomposed OptiXWrapper into BufferManager and CausticsRenderer
- Enabled parallel test execution and enforced code quality tools across all subprojects

## [0.3.7] - 2025-11-21

### Added
- **Unified Color Type** - New `menger.common.Color` class for consistent color handling
  - RGBA components (0.0-1.0 range) with validation
  - `Color.fromRGB()`, `Color.fromRGBA()`, `Color.fromHex()` factory methods
  - `toRGBArray` and `toRGBAArray` methods for JNI conversion
- **Custom Plane Colors** - Configure plane colors via `--plane-color` flag
  - Solid color: `--plane-color #RRGGBB`
  - Checkered pattern: `--plane-color RRGGBB:RRGGBB`
- **Color Conversion Utilities** - Extension methods for LibGDX/common Color interop
  - `toCommonColor` extension on LibGDX Color
  - `toGdxColor` extension on menger.common.Color

### Changed
- Light colors now use `Color` type instead of `Vector[3]` for consistency
- `setSphereColor` float overloads are now private; use `Color` API instead

## [0.3.6] - 2025-11-20

### Added
- **Multiple Light Sources** - Configure up to 8 lights via `--light` flag
  - Format: `--light <type>:x,y,z[:intensity[:color]]`
  - Supports directional and point lights
  - Example: `--light directional:1,1,-1:2.0:ffffff --light point:0,5,0:3.0:ff0000`
- **Shadow Rendering** - Realistic hard shadows with `--shadows` flag
  - Transparent objects cast lighter shadows based on material alpha
  - Glass casts light shadows, opaque objects cast dark shadows

## [0.3.5] - 2025-11-17

### Added
- **Fresnel Reflection** - Realistic glass rendering with reflection and refraction blending

### Fixed
- Glass rendering now works correctly (previously showed only refraction)
- Improved transparency rendering accuracy for semi-transparent materials

## [0.3.4] - 2025-11-02

### Added
- **OptiX GPU Ray Tracing** - Hardware-accelerated sphere rendering with `--optix` flag
  - Configure sphere radius with `--sphere-radius <value>`
  - Save screenshots with `--save-name <filename>`
  - Auto-exit after timeout with `--timeout <seconds>`

## [0.3.3] - 2025-10-26

### Added
- OptiX ray tracing support for realistic lighting and materials

## [0.3.2] - 2025-10-23

### Added
- GPU rendering now optional (build works without CUDA/OptiX)

## [0.3.1] - 2025-10-21

### Added
- `--log-level` option to control logging verbosity (ERROR, WARN, INFO, DEBUG)
- `--fps-log-interval` option to control frequency of FPS logging

## [0.3.0] - 2025-10-06

### Added
- Remote GPU development support with AWS spot instances


## [0.2.9] - 2025-10-05

### Added
- Level animation support for all fractal sponge types via `--animate frames=N:level=start-end`
- Overlay rendering mode with `--face-color` and `--line-color` options for wireframe on transparent
  faces
- BlendingAttribute support in material builder for proper alpha transparency
- Comprehensive unit tests for level animation with single and chained animation specifications
- Validation to prevent parameters from being specified both as CLI option and in animation spec
- Validation to prevent conflicting color option combinations
- Documentation for animation parameters including level, rotation, 4D rotation, and projection
  settings
- Documentation for overlay mode with face and line color options
- Strict code quality enforcement with wartremover errors for Var, While, AsInstanceOf, IsInstanceOf,
  Throw
- Strict null checking with scalafix (noNulls = true)
- Compiler flag -Wunused:imports for continuous import validation
- @SuppressWarnings annotations for necessary vars in LibGDX integration and performance-critical code

### Fixed
- Refactored AnimationSpecification to eliminate code duplication in interpolation logic
- Fixed PushToGithub CI job by adding branch fetch before checkout
- Replaced mutable var with functional alternatives (AtomicBoolean, AtomicReference) where possible
- Replaced null checks with Option wrapper for LibGDX compatibility
- Removed 7 unused imports across the codebase
- Fixed scaladoc warnings by filtering out plugin options

### Upgraded
- sbt-scalafix 0.11.1 → 0.14.3
- logback-classic 1.5.18 → 1.5.19 (fixes CVE-2025-11226 security vulnerability)
- scalamock 7.4.1 → 7.5.0

## [0.2.8] - 2025-10-04

### Added
- Scalafix integration for code quality and automated refactoring
- Fractional level support for SpongeBySurface with smooth alpha transitions
- FractionalLevelSponge trait to eliminate code duplication between sponge implementations
- Fractional level support for TesseractSponge and TesseractSponge2 via FractionalRotatedProjection
  wrapper

### Fixed
- Path traversal vulnerability in screenshot filename handling with comprehensive test coverage
- Improved timing precision by replacing System.currentTimeMillis with System.nanoTime
- Made getIntegerModel a lazy val to prevent repeated sponge instantiation in render loop
- Corrected alpha calculation for fractional level sponges to properly transition from full opacity 
  to transparency
- Eliminated code duplication by moving createMaterialWithAlpha to FractionalLevelSponge companion 
  object

### Upgraded
- Updated dependencies: scala-logging 3.9.6, sbt-native-packager 1.11.3, sbt-scoverage 2.3.1, 
  sbt-jupiter-interface 0.11.3

## [0.2.7] - 2025-09-15

### Added
- `--color` option to set the color of the rendered object

### Upgraded
- Scala to 3.7.3
- sbt to 1.11.5

## [0.2.6] - 2025-08-12

### Added
- replaced LibGDX's `Vector4` and `Matrix4` with `Vector[4]` and `Matrix[4]` for future 
  extensibility

### Upgraded
- sbt to 1.11.4

## [0.2.5] - 2025-03-27

### Added
- script parameter animations
- Use named tuples throughout the code

### Upgraded
- Scala to 3.7.2
- sbt to 1.10.11
- Scalamock to 7.4.0

## [0.2.4] - 2025-03-20

### Added
- Clean up code by replacing Tuples with explicit classes

### Upgraded
- ScalaMock to 7.2.0, fixing resulting errors in tests

## [0.2.3] - 2025-03-17

### Added
- Visualize a four-dimensional Menger Sponge analog generated by subdividing each face into 16
  subfaces

### Upgraded
- Scala to 3.6.4
- Scalatest to 3.2.19

## [0.2.2] - 2024-10-30

### Upgraded
- Scala to 3.5.2
- Scalatest to 3.2.18
- Scallop to 5.1.0

## [0.2.1] - 2024-03-26

### Added
- Visualize a four-dimensional Menger Sponge analog generated by subdividing a Tesseract into 48 
  smaller Tesseracts
- Changelog with retroactive entries for previous versions

## [0.2.0] - 2024-03-19

### Added
- Visualize a Tesseract 
- Interactively rotate and change projection distance of the Tesseract

## [0.1.0] - 2024-02-20

### Initial Release
- Visualize Menger Sponge generated by subdividing a cube into 20 smaller cubes
- Visualize Menger Sponge generated by subdividing a face into 12 smaller faces


[0.9.1]: https://github.com/lene/menger/compare/0.9.0...0.9.1
[0.9.0]: https://github.com/lene/menger/compare/0.8.13...0.9.0
[0.8.13]: https://github.com/lene/menger/compare/0.8.12...0.8.13
[0.8.12]: https://github.com/lene/menger/compare/0.8.11...0.8.12
[0.8.11]: https://github.com/lene/menger/compare/0.8.10...0.8.11
[0.8.10]: https://github.com/lene/menger/compare/0.8.9...0.8.10
[0.8.9]: https://github.com/lene/menger/compare/0.8.8...0.8.9
[0.8.8]: https://github.com/lene/menger/compare/0.8.7...0.8.8
[0.8.7]: https://github.com/lene/menger/compare/0.8.6...0.8.7
[0.8.6]: https://github.com/lene/menger/compare/0.8.5...0.8.6
[0.8.5]: https://gitlab.com/lilacashes/menger/-/compare/0.8.4...0.8.5
[0.7.5]: https://gitlab.com/lilacashes/menger/-/compare/0.7.4...0.7.5
[0.7.6]: https://gitlab.com/lilacashes/menger/-/compare/0.7.5...0.7.6
[0.7.4]: https://gitlab.com/lilacashes/menger/-/compare/0.7.3...0.7.4
[0.7.3]: https://gitlab.com/lilacashes/menger/-/compare/0.7.2...0.7.3
[0.7.2]: https://gitlab.com/lilacashes/menger/-/compare/v0.7.1...0.7.2
[0.7.1]: https://gitlab.com/lilacashes/menger/-/compare/v0.7.0...0.7.1
[0.7.0]: https://gitlab.com/lilacashes/menger/-/compare/v0.6.2...0.7.0
[0.7.7]: https://gitlab.com/lilacashes/menger/-/compare/0.7.6...0.7.7
[0.8.1]: https://gitlab.com/lilacashes/menger/-/compare/0.8.0...0.8.1
[0.8.0]: https://gitlab.com/lilacashes/menger/-/compare/0.7.9...0.8.0
[0.7.8]: https://gitlab.com/lilacashes/menger/-/compare/0.7.7...0.7.8
[0.6.1]: https://gitlab.com/lilacashes/menger/-/compare/0.6.0...0.6.1
[0.6.0]: https://gitlab.com/lilacashes/menger/-/compare/0.5.8...0.6.0
[0.5.8]: https://gitlab.com/lilacashes/menger/-/compare/0.5.7...0.5.8
[0.5.7]: https://gitlab.com/lilacashes/menger/-/compare/0.5.6...0.5.7
[0.5.6]: https://gitlab.com/lilacashes/menger/-/compare/0.5.5...0.5.6
[0.5.5]: https://gitlab.com/lilacashes/menger/-/compare/0.5.4...0.5.5
[0.5.4]: https://gitlab.com/lilacashes/menger/-/compare/0.5.3...0.5.4
[0.5.3]: https://gitlab.com/lilacashes/menger/-/compare/0.5.2...0.5.3
[0.5.2]: https://gitlab.com/lilacashes/menger/-/compare/0.5.1...0.5.2
[0.5.1]: https://gitlab.com/lilacashes/menger/-/compare/0.5.0...0.5.1
[0.5.0]: https://gitlab.com/lilacashes/menger/-/compare/0.4.3...0.5.0
[0.4.3]: https://gitlab.com/lilacashes/menger/-/compare/0.4.2...0.4.3
[0.4.2]: https://gitlab.com/lilacashes/menger/-/compare/0.4.1...0.4.2
[0.4.1]: https://gitlab.com/lilacashes/menger/-/compare/0.4.0...0.4.1
[0.4.0]: https://gitlab.com/lilacashes/menger/-/compare/0.3.9...0.4.0
[0.3.9]: https://gitlab.com/lilacashes/menger/-/compare/0.3.8...0.3.9
[0.3.8]: https://gitlab.com/lilacashes/menger/-/compare/0.3.7...0.3.8
[0.3.7]: https://gitlab.com/lilacashes/menger/-/compare/0.3.6...0.3.7
[0.3.6]: https://gitlab.com/lilacashes/menger/-/compare/0.3.5...0.3.6
[0.3.5]: https://gitlab.com/lilacashes/menger/-/compare/0.3.4...0.3.5
[0.3.4]: https://gitlab.com/lilacashes/menger/-/compare/0.3.3...0.3.4
[0.3.3]: https://gitlab.com/lilacashes/menger/-/compare/0.3.2...0.3.3
[0.3.2]: https://gitlab.com/lilacashes/menger/-/compare/0.3.1...0.3.2
[0.3.1]: https://gitlab.com/lilacashes/menger/-/compare/0.3.0...0.3.1
[0.3.0]: https://gitlab.com/lilacashes/menger/-/compare/0.2.9...0.3.0
[0.2.9]: https://gitlab.com/lilacashes/menger/-/compare/0.2.8...0.2.9
[0.2.8]: https://gitlab.com/lilacashes/menger/-/compare/0.2.7...0.2.8
[0.2.7]: https://gitlab.com/lilacashes/menger/-/compare/0.2.6...0.2.7
[0.2.6]: https://gitlab.com/lilacashes/menger/-/compare/0.2.5...0.2.6
[0.2.5]: https://gitlab.com/lilacashes/menger/-/compare/0.2.4...0.2.5
[0.2.4]: https://gitlab.com/lilacashes/menger/-/compare/0.2.3...0.2.4
[0.2.3]: https://gitlab.com/lilacashes/menger/-/compare/0.2.2...0.2.3
[0.2.2]: https://gitlab.com/lilacashes/menger/-/compare/0.2.1...0.2.2
[0.2.1]: https://gitlab.com/lilacashes/menger/-/compare/0.2.0...0.2.1
[0.2.0]: https://gitlab.com/lilacashes/menger/-/compare/0.1.0...0.2.0
[0.1.0]: https://gitlab.com/lilacashes/menger/-/commit/f90eee11

