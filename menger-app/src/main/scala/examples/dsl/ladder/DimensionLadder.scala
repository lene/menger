package examples.dsl.ladder

import scala.language.implicitConversions

import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.Choreography.Segment
import examples.dsl.ladder.Choreography.baseSize
import examples.dsl.ladder.Choreography.bell
import examples.dsl.ladder.Choreography.extrusion
import examples.dsl.ladder.Choreography.minTop
import examples.dsl.ladder.Choreography.scaleOf
import examples.dsl.ladder.Choreography.sizeOf
import examples.dsl.ladder.Choreography.smoothstep
import examples.dsl.ladder.Choreography.standInExtrusion
import examples.dsl.ladder.Choreography.viewOf
import menger.dsl._
import menger.spec.PlaneRotation

/** Everything an experiment may vary without touching the choreography. The last fields are
  * what the experiments of Sprint 38 vary; each default is today's behaviour:
  *  - `sponge3D`: the 3D breath's sponge type (menger#167);
  *  - `crossfade`: how metal and film mix while an object solidifies, unsolidifies, folds or
  *    collapses (menger#169): the materials, and how far from the first to the second, 0 to 1.
  *    The fold shows the film (t = 1) throughout, so a crossfade that does not return the film
  *    at t = 1 changes the fold too;
  *  - `breathMaterial`: the breath's material from its bell value, 0 to 1; `None` mixes metal
  *    into glass (menger#169);
  *  - `framing`: the camera's field of view, margin and what it fits (menger#194);
  *  - `turns`: the schedule of every plane's angle by phase, for a timeline (menger#193). A
  *    higher object turns its planes in list order. A 3D object turns by Euler angles, which
  *    fix the order of the planes among x, y and z: yz, then xz, then xy. It rejects another
  *    order, so that the 3D and the 4D object of a hand-over never differ in orientation;
  *  - `restDepth`: how far below its centre the object reaches in the whole cycle; `None` takes
  *    the stored depths, which hold for the default `turns` and `edgeRadius` (`RestDepth`
  *    measures it for others);
  *  - `tint`: the hue the metal warms towards, how far and when (menger#172); `metal` is the
  *    cold metal, the object wears `tint.warm` of it at its phase;
  *  - `summitGlass`: the glass of the top dimension's breath, where it differs from `glass`. */
final case class Look(
  metal: Material,
  film: Material,
  glass: Material,
  edgeRadius: Float,
  filmRamp: Float,
  keyLight: Sun,
  fillLights: List[Light],
  envMap: String,
  ibl: IBL,
  toneMapping: ToneMapping,
  caustics: Caustics,
  render: RenderSettings,
  depths: Map[Int, Int],
  sponge3D: SpongeType = Mesh,
  crossfade: Look.Crossfade = Look.mix,
  breathMaterial: Option[Float => Material] = None,
  framing: Framing = Framing.default,
  turns: Look.Turns = Look.choreographyTurns,
  restDepth: Option[Float] = None,
  tint: Tint = Tint.none,
  summitGlass: Option[Material] = None
):
  /** This look with the rest depth its `turns` and `edgeRadius` need for `top`, over `cycle`:
    * by default the natural cycle of its own depths, the one a variant renders. */
  def withMeasuredRestDepth(top: Int): Look =
    withMeasuredRestDepth(top, Choreography.naturalCycle(top, depths))

  def withMeasuredRestDepth(top: Int, cycle: Float): Look =
    copy(restDepth = Some(RestDepth.measure(top, this, cycle)))

  /** This look's materials as they stand at `phase`, in `segment` of `timeline`: the metal warmed
    * by the tint, and the glass of the top dimension's breath. */
  def at(timeline: Choreography, segment: Segment, phase: Float): Look =
    val atSummit = segment.kind == Kind.Breath && segment.dimension == timeline.top
    copy(metal = tint.warm(metal, timeline, phase),
      glass = summitGlass.filter(_ => atSummit).getOrElse(glass))

object Look:
  /** The material a fraction `t` of the way from the first to the second. */
  type Crossfade = (Material, Material, Float) => Material

  /** The plane angles of a timeline at a phase: its turns and the turntable. */
  type Turns = Choreography => Float => List[PlaneRotation]

  /** Every field of the materials mixed linearly. */
  val mix: Crossfade = (a, b, t) =>
    def lerp(x: Float, y: Float): Float = x * (1f - t) + y * t
    Material(
      Color(lerp(a.color.r, b.color.r), lerp(a.color.g, b.color.g), lerp(a.color.b, b.color.b),
        lerp(a.color.a, b.color.a)),
      lerp(a.ior, b.ior), lerp(a.roughness, b.roughness), lerp(a.metallic, b.metallic),
      lerp(a.specular, b.specular), lerp(a.emission, b.emission),
      lerp(a.filmThickness, b.filmThickness), lerp(a.dispersion, b.dispersion))

  /** The film's alpha until the last `tail` of the fade from film to metal, then to the metal's;
    * colour, metallic and the rest mix linearly. `t` is the film's share, 1 film and 0 metal. */
  def opaqueLateWith(tail: Float): Crossfade = (metal, film, t) =>
    val share = math.min(1f, math.max(0f, (1f - t - (1f - tail)) / tail))
    val mixed = mix(metal, film, t)
    mixed.copy(color = mixed.color.copy(a = film.color.a + (metal.color.a - film.color.a) * share))

  /** `opaqueLateWith` the last tenth (E5c, menger#169: "opaque late"). The tail is a literal: a
    * `val` declared below it would still be 0 here, in the object's initialisation order. */
  val opaqueLate: Crossfade = opaqueLateWith(0.1f)

  /** The timeline's own plane angles: `Choreography.planeAngles`. */
  val choreographyTurns: Turns = timeline => timeline.planeAngles

  private val skyStrength = 1.5f
  // Decided by user 2026-12-04: "exposure: 1.3" (from 1.0; the sheet of 1.0, 1.3 and 1.6).
  private val exposure = 1.3f
  // How far from the steel to the gold the full tint mixes.
  private val tintStrength = 0.5f

  // Session 2's look (menger#169, #172): `Material.Steel` for the metal, gold for the tint's hue.
  val gold: Color = Color(1.00f, 0.86f, 0.57f)

  // The 8K map behind a 1080p render (decided by user 2026-11-21, menger#173: "8k/1080p").
  private val envMapPath = "assets/hdri/kiara_4_mid-morning_8k.hdr"

  // The breath levels, an interim choice (lene/menger#202; the final depths are the artist's,
  // E3, menger#167). 4D level 3 and 5D level 2 are the largest levels of the nD sponge that fit
  // the triangle budget (16M triangles: 4D level 3 is 1.7M, level 4 is refused by SceneCost at
  // 70M; 5D level 2 is 0.6M, level 3 is refused). 6D goes only to level 1 by the user's decision
  // of 2026-11-27: level 2 is 9.1M triangles, which cost 7 to 13 s of CPU per frame (building and
  // projecting one frame, process CPU, first frame / the next one with the mesh memoised: 13.4 s
  // / 7.2 s; 4D level 3 3.8 s / 1.4 s, 5D level 2 2.5 s / 0.6 s, 6D level 1 1.2 s / 0.3 s).
  // Capped above 3D by `Choreography.breathDepthOf`. Not part of the lazy default look: the
  // length of the cycle derives from them.
  val defaultDepths: Map[Int, Int] = Map(3 -> 5, 4 -> 3, 5 -> 2, 6 -> 1)

  // Lazy: measuring the map's sun reads the 8K file, and a scene index that only lists the ladder
  // must not need the map.
  lazy val default: Look =
    // The sun is the one the mid-morning map shows, measured from it at its physical strength,
    // and left out of the map's own lighting so it counts once. Physical IBL: a matte surface
    // returns albedo * E / pi, with no ambient fill. Tone mapping and plinth albedo decided by
    // user 2026-11-14: "3. 0.28/1.0".
    val sun = Sun.fromEnvMap(envMapPath)
    val tint = Tint(gold, tintStrength, Tint.deepens)
    Look(
      metal = Material.Steel,
      film = Material.Film.copy(ior = 1.0f),
      glass = Material.GlassDispersive,
      edgeRadius = 0.012f,
      filmRamp = 0.25f,
      keyLight = sun,
      // The warm light the stone throws back, and a sky at 1.5 (menger#171).
      fillLights = List(Stage(sun.direction, Stage.restDepth(DimensionLadder.topDimension))
        .bounceLight(sun.intensity)),
      envMap = envMapPath,
      ibl = IBL(strength = skyStrength),
      toneMapping = ToneMapping.ACES(exposure = exposure),
      caustics = Caustics(photonsPerIteration = 200000, iterations = 10),
      // Decided 2026-11-12: accumulation 16, no adaptive AA (~140x on glass, optix-jni#115);
      // revisit when optix-jni#116 (jitter) lands, as accumulation does not smooth edges.
      render = RenderSettings(antialiasing = false, accumulation = 16),
      depths = defaultDepths,
      turns = LadderTurns.combined,
      crossfade = opaqueLate,
      tint = tint,
      summitGlass = Some(tint.tinted(Material.GlassDispersive))
    )

/**
 * Example: the dimension ladder (menger#160), a looping animation. A metal cube breathes into a
 * Menger sponge, folds into 4D, breathes (a surface sponge above 3D, menger#166), folds into 5D
 * and so on up to `topDimension`, then descends to the cube along a different path (planes among
 * the extra axes only), under a mid-morning sky whose sun is the scene's one light. A segment
 * timeline (`segments`) drives everything, and `scene(t)` depends on t only through its phase: scene(0) == scene(T).
 * `sceneAt` takes a `Look` for the parts an experiment may vary (menger#184).
 *
 * The ladder lives in a sub-package, so it is loaded by name only (it stays out of the agent's
 * corpus): --scene examples.dsl.ladder.DimensionLadder --t 30
 */
object DimensionLadder:
  val topDimension = 6 // E4 (menger#168) decides the top; 4 to 8 work
  // Derived, not chosen: the pace of the ascent and of the descent, at the default breath depths.
  val cycleSeconds: Float = Choreography.naturalCycle(topDimension, Look.defaultDepths)
  val durationSeconds = cycleSeconds

  export Choreography.{Kind, Segment, Turn, axisLetters}

  /** The share of a cycle the descent takes, at the default breath depths. */
  def descentFraction(top: Int = topDimension): Float =
    Choreography.descentFraction(top, Look.defaultDepths)

  private def choreography(cycle: Float, top: Int, look: Look): Choreography =
    Choreography(cycle, top, look.depths)

  private def stage(top: Int, look: Look): Stage =
    Stage(look.keyLight.direction,
      look.restDepth.getOrElse(
        Stage.restDepth(top, extraTube = look.edgeRadius - Look.default.edgeRadius)),
      look.framing)

  def segments(cycle: Float = cycleSeconds, top: Int = topDimension): List[Segment] =
    choreography(cycle, top, Look.default).segments

  def segmentAt(phase: Float, cycle: Float = cycleSeconds, top: Int = topDimension)
      : (Segment, Float) =
    choreography(cycle, top, Look.default).segmentAt(phase)

  // The timeline's own wake and settle turns; the default look's schedule adds yz and the extra
  // breath turns to them (`planeAngles`).
  def turns(cycle: Float = cycleSeconds, top: Int = topDimension): List[Turn] =
    choreography(cycle, top, Look.default).turns

  /** The default look's plane angles at `phase`, as its object turns. */
  def planeAngles(phase: Float, cycle: Float = cycleSeconds, top: Int = topDimension)
      : List[PlaneRotation] =
    Look.default.turns(choreography(cycle, top, Look.default))(phase)

  def phaseOf(t: Float, cycle: Float = cycleSeconds): Float =
    choreography(cycle, topDimension, Look.default).phaseOf(t)

  def breathDepth(n: Int): Int =
    Choreography.breathDepthOf(Look.defaultDepths, n)

  def halfExtent(n: Int, last: Float): Float = Choreography.halfExtent(n, last)

  def boundingRadius(n: Int, last: Float = 1f): Float = Choreography.boundingRadius(n, last)

  private case class Skin(material: Material, edgeRadius: Option[Float],
      edgeMaterial: Option[Material])

  // 0 is solid metal, 1 is film with edge tubes.
  private def skin(filminess: Float, look: Look): Skin =
    Skin(look.crossfade(look.metal, look.film, filminess),
      Option.when(filminess > 0f)(look.edgeRadius * filminess),
      Option.when(filminess > 0f)(look.metal))

  private def breathMaterialAt(bellValue: Float, look: Look): Material =
    look.breathMaterial.fold(Look.mix(look.metal, look.glass, bellValue))(_(bellValue))

  // The descent starts from the metal breath, so its first stretch grows the film, and the
  // last collapse lands as the metal cube.
  private def collapseFilm(n: Int, u: Float, top: Int, look: Look): Float =
    val grown = if n == top then smoothstep(u / look.filmRamp) else 1f
    val solidified = if n == minTop then 1f - smoothstep(u) else 1f
    grown * solidified

  // A 3D object turns by the angles of the planes among x, y and z: yz about x, xz about y and xy
  // about z, each turning its second axis towards its first. The renderer applies them in that
  // order, yz first: the planes of a schedule must come in that order, as a higher object turns
  // them in list order and would otherwise differ from the 3D object it hands over from.
  private val turntableOrder = List("yz", "xz", "xy")

  private def turntable(planes: List[PlaneRotation]): Vec3 =
    val among = planes.map(_.plane.letters).filter(turntableOrder.contains)
    val ranks = among.map(turntableOrder.indexOf)
    require(ranks == ranks.sorted,
      s"a 3D object turns its planes in the order ${turntableOrder.mkString(", ")}, got " +
        among.mkString(", "))
    def radians(plane: String): Float =
      math.toRadians(planes.filter(_.plane.letters == plane).map(_.angle.value).sum).toFloat
    Vec3(0f - radians("yz"), radians("xz"), 0f - radians("xy"))

  private def hypercubeOf(n: Int, skin: Skin, last: Float, planes: List[PlaneRotation], pos: Vec3)
      : SceneObject =
    if n == 3 then
      Cube(pos = pos, material = Some(skin.material), size = baseSize,
        edgeRadius = skin.edgeRadius, edgeMaterial = skin.edgeMaterial,
        rotation = turntable(planes))
    else
      val view = viewOf(n, planes)
      Hypercube(n, pos = pos, material = Some(skin.material), size = sizeOf(n),
        edgeRadius = skin.edgeRadius, edgeMaterial = skin.edgeMaterial,
        projection = Some(view), scale = Some(scaleOf(n, last)))

  private def breathObject(n: Int, level: Float, material: Material,
      planes: List[PlaneRotation], pos: Vec3, sponge3D: SpongeType): SceneObject =
    if n == 3 then
      Sponge(sponge3D, pos = pos, level = level, material = Some(material),
        size = baseSize, rotation = turntable(planes))
    else
      HypercubeSponge(n, level, pos = pos,
        material = Some(material), size = sizeOf(n), projection = Some(viewOf(n, planes)))

  /** The object in `segment`, `u` of the way through. While the newest axis of a fold or
    * collapse is flatter than `standInExtrusion`, the lower object stands in: it is the same
    * shape, and the higher object would draw its faces twice. */
  def objectAt(segment: Segment, u: Float, cycle: Float = cycleSeconds, top: Int = topDimension,
      look: Look = Look.default): SceneObject =
    objectIn(choreography(cycle, top, look), segment, u, look)

  private def objectIn(timeline: Choreography, segment: Segment, u: Float, look: Look)
      : SceneObject =
    val phase = segment.start + u * segment.seconds
    val planes = look.turns(timeline)(phase)
    val worn = look.at(timeline, segment, phase)
    val n = segment.dimension
    val last = extrusion(segment, u)
    val pos = stage(timeline.top, look).centre
    val (shown, shownLast) = if last <= standInExtrusion then (n - 1, 1f) else (n, last)
    segment.kind match
      case Kind.Hold => hypercubeOf(3, skin(0f, worn), 1f, planes, pos)
      case Kind.Breath =>
        breathObject(n, timeline.breathDepth(n) * bell(u), breathMaterialAt(bell(u), worn), planes,
          pos, look.sponge3D)
      case Kind.Solidify => hypercubeOf(n, skin(1f - smoothstep(u), worn), 1f, planes, pos)
      case Kind.Unsolidify => hypercubeOf(n, skin(smoothstep(u), worn), 1f, planes, pos)
      case Kind.Fold => hypercubeOf(shown, skin(1f, worn), shownLast, planes, pos)
      case Kind.Collapse =>
        hypercubeOf(shown, skin(collapseFilm(n, u, timeline.top, worn), worn), shownLast,
          planes, pos)

  def sceneAt(t: Float, cycle: Float = cycleSeconds, top: Int = topDimension,
      look: Look = Look.default): Scene =
    val timeline = choreography(cycle, top, look)
    val phase = timeline.phaseOf(t)
    val (segment, u) = timeline.segmentAt(phase)
    val stageOfLook = stage(top, look)
    Scene(
      camera = stageOfLook.cameraAt(segment, u, Stage.sweepDegrees(phase / timeline.cycle)),
      objects = List(stageOfLook.plinth, objectIn(timeline, segment, u, look)),
      lights = look.keyLight :: look.fillLights,
      envMap = Some(look.envMap),
      ibl = Some(look.ibl),
      toneMapping = look.toneMapping,
      caustics = Some(look.caustics),
      render = Some(look.render)
    )

  def scene(t: Float): Scene = sceneAt(t)
