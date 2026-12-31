package examples.dsl.ladder.variants

import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import menger.dsl.Color
import menger.dsl.Material
import menger.dsl.Scene
import menger.dsl.ToneMapping

/** Which metal and which glass, how the breath crosses the refractive switch, and how metal and
  * film cross-fade (menger#169). Every variant is `Look.default` with one field changed, at the
  * moments below; `scene(t)` takes the column index of its sheet (`--at 0,1,2`).
  *
  *  - E5a metal: `E5aChrome`, `E5aTint` (today), `E5aGold`, `E5aCopper`, `E5aSteel`, at
  *    `metalMoments`;
  *  - E5a glass: `E5aGlass` (today), `E5aGlassTint`, `E5aWater`, `E5aDiamond`, `E5aDispersive`,
  *    at `glassMoments`;
  *  - E5b: `E5bLinear` (today), `E5bEarly`, `E5bLate`, `E5bStep`, at the nine bell values of
  *    `iorMoments`, and `E5bClipLinear` and so on for the clip of each row's switch;
  *  - E5c: `E5cMix` (today), `E5cOpaqueLate`, `E5cNoMetal`, `E5cEdgesFirst`, at
  *    `crossfadeMoments`;
  *  - `E5MaskMetal`, `E5MaskGlass`, `E5MaskIor` and `E5MaskCrossfade` draw the same moments of
  *    the same object as flat white on black, for the numbers of `E5Numbers`. */
object E5Materials:
  val timeline: Choreography =
    Choreography(DimensionLadder.cycleSeconds, DimensionLadder.topDimension, Look.default.depths)

  // The hold, the metal cube at the end of the film's solidifying, and the two moments the metal
  // goes nearly black: the start of an Unsolidify and the end of the 4D breath.
  val metalMoments: Vector[Moment] = Vector(
    Moment(Kind.Hold, 3, 0f), Moment(Kind.Solidify, 4, 1f), Moment(Kind.Unsolidify, 4, 0.05f),
    Moment(Kind.Breath, 4, 0.95f))

  // The middle of the 3D, 4D and 5D breaths: the glass is dark at the peaks, most in 5D.
  val glassMoments: Vector[Moment] =
    Vector(3, 4, 5).map(Moment(Kind.Breath, _, 0.5f))

  val bellValues: Vector[Float] = Vector(0f, 0.05f, 0.1f, 0.25f, 0.5f, 0.75f, 0.9f, 0.95f, 1f)

  /** The `u` in the inhale (0 <= u <= 0.5) at which the bell is `value`. */
  def inhaleU(value: Float): Float =
    require(value >= 0f && value <= 1f, s"the bell is between 0 and 1, got $value")
    (math.acos(1.0 - 2.0 * value) / (2.0 * math.Pi)).toFloat

  val iorMoments: Vector[Moment] = bellValues.map(value => Moment(Kind.Breath, 3, inhaleU(value)))

  // The jump at a switch, measured without the object's own change: two moments a hundredth of
  // a bell value to either side of each row's switch, and of a bell value (0.3) where no row
  // switches. Columns come in pairs, the left one before the switch: the neighbouring columns of
  // `iorMoments` are seconds apart, and the turntable and the growing sponge change the picture
  // more than a material does.
  val pairHalfWidth = 0.01f
  val pairCentres: Vector[Float] = Vector(0.1f, 0.05f, 0.95f, 0.5f, 0.3f)
  val pairMoments: Vector[Moment] = pairCentres.flatMap: centre =>
    Vector(centre - pairHalfWidth, centre + pairHalfWidth).map: value =>
      Moment(Kind.Breath, 3, inhaleU(value))

  val crossfadeMoments: Vector[Moment] =
    Vector(0f, 0.25f, 0.5f, 0.75f, 0.9f, 1f).map(Moment(Kind.Solidify, 5, _))

  val steel: Material = Material.metal(Color(0.62f, 0.64f, 0.67f)).copy(roughness = 0.25f)

  def scene(look: Look, moments: Vector[Moment])(t: Float): Scene =
    DimensionLadder.sceneAt(Moment.ofColumn(timeline, moments)(t), look = look)

  private def metalLook(metal: Material): Look = Look.default.copy(metal = metal)
  private def glassLook(glass: Material): Look = Look.default.copy(glass = glass)

  val chrome: Look = metalLook(Material.Chrome)
  val tint: Look = Look.default
  val gold: Look = metalLook(Material.Gold)
  val copper: Look = metalLook(Material.Copper)
  val steelLook: Look = metalLook(steel)

  val glassToday: Look = Look.default
  val glassTint: Look = glassLook(Material.glass(DimensionLadder.tint))
  val water: Look = glassLook(Material.Water)
  val diamond: Look = glassLook(Material.Diamond)
  val dispersive: Look = glassLook(Material.GlassDispersive)

  // A column sits at its bell value to within the float's rounding; a switch at that value must
  // be on the far side of it.
  private val switchTolerance = 1e-4f

  /** The look whose breath turns refractive at `bell`: the IOR jumps from the metal's to the
    * glass's there, while colour, alpha and metallic still mix linearly. */
  def iorJumpsAt(bell: Float): Look =
    Look.default.copy(breathMaterial = Some: value =>
      val mixed = Look.mix(Look.default.metal, Look.default.glass, value)
      mixed.copy(ior =
        if value >= bell - switchTolerance then Look.default.glass.ior
        else Look.default.metal.ior))

  val early: Look = iorJumpsAt(0.05f)
  val late: Look = iorJumpsAt(0.95f)

  /** Metal below the middle of the bell, glass above, nothing in between. */
  val step: Look = Look.default.copy(breathMaterial = Some: value =>
    if value < 0.5f - switchTolerance then Look.default.metal else Look.default.glass)

  // How a cross-fade is told: its `t` is the film's share (1 film, 0 metal), `fade` the way from
  // film to metal. The tail is the share of the fade at its end that the late change takes.
  private val fadeTail = 0.1f
  private val facesGone = 0.5f

  private def fadeOf(t: Float): Float = 1f - t
  private def lerp(from: Float, to: Float, share: Float): Float = from + (to - from) * share
  private def clamped(share: Float): Float = math.min(1f, math.max(0f, share))
  private def withAlpha(material: Material, alpha: Float): Material =
    material.copy(color = material.color.copy(a = alpha))

  /** The film's alpha until the last tenth of the fade, then to the metal's; colour, metallic and
    * the rest mix linearly. */
  val opaqueLate: Look.Crossfade = (metal, film, t) =>
    val tail = clamped((fadeOf(t) - (1f - fadeTail)) / fadeTail)
    withAlpha(Look.mix(metal, film, t), lerp(film.color.a, metal.color.a, tail))

  /** Alpha reaches the metal's at nine tenths of the fade, metallic stays the film's until then
    * and reaches the metal's in the last tenth; colour and the rest mix linearly. */
  val noMetal: Look.Crossfade = (metal, film, t) =>
    val opaque = clamped(fadeOf(t) / (1f - fadeTail))
    val metallic = clamped((fadeOf(t) - (1f - fadeTail)) / fadeTail)
    withAlpha(Look.mix(metal, film, t), lerp(film.color.a, metal.color.a, opaque))
      .copy(metallic = lerp(film.metallic, metal.metallic, metallic))

  /** The film's faces fade to alpha 0 in the first half of the fade; the metal's faces fade in
    * from alpha 0 in the second. The edge tubes are the metal throughout (`DimensionLadder`). */
  val edgesFirst: Look.Crossfade = (metal, film, t) =>
    val fade = fadeOf(t)
    if fade < facesGone then withAlpha(film, film.color.a * (1f - fade / facesGone))
    else withAlpha(metal, metal.color.a * (fade - facesGone) / (1f - facesGone))

  val mixLook: Look = Look.default
  val opaqueLateLook: Look = Look.default.copy(crossfade = opaqueLate)
  val noMetalLook: Look = Look.default.copy(crossfade = noMetal)
  val edgesFirstLook: Look = Look.default.copy(crossfade = edgesFirst)

  // A clip of three seconds of the inhale round the row's switch, as a second after the start of
  // the breath: the IOR crosses 1.05 at bell 0.1 in a linear mix.
  val clipSeconds = 3f
  // The bell value at which a linear mix's IOR crosses the refractive threshold.
  private val refractiveIor = 1.05f
  val linearSwitch: Float = (refractiveIor - Look.default.metal.ior) /
    (Look.default.glass.ior - Look.default.metal.ior)
  private val halfClip = clipSeconds / 2f

  /** The start of the clip that has the moment at which `bell` is reached in its middle, or the
    * start of the breath if that comes first. */
  def clipStart(bell: Float): Float =
    val breath = Moment.of(timeline, Kind.Breath, 3, 0f)
    val switchTime = Moment.of(timeline, Kind.Breath, 3, inhaleU(bell))
    math.max(breath, switchTime - halfClip)

  def clip(look: Look, bell: Float)(t: Float): Scene =
    DimensionLadder.sceneAt(clipStart(bell) + t, look = look)

  /** The scene as the object alone in white on a black background, with no light and no sky: the
    * renderer's own fill shades it to mid grey, which is well above the black. */
  def mask(look: Look, moments: Vector[Moment])(t: Float): Scene =
    val flat = Look.default.copy(
      metal = white, film = white, glass = white, breathMaterial = Some(_ => white),
      crossfade = (_, _, _) => white, depths = look.depths)
    val scene = E5Materials.scene(flat, moments)(t)
    scene.copy(objects = scene.objects.tail, lights = Nil, envMap = None, ibl = None,
      caustics = None, background = Some(Color.Black), toneMapping = ToneMapping.None)

  private val white = Material(color = Color.White)

object E5aChrome:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.chrome, E5Materials.metalMoments)(t)

object E5aTint:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.tint, E5Materials.metalMoments)(t)

object E5aGold:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.gold, E5Materials.metalMoments)(t)

object E5aCopper:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.copper, E5Materials.metalMoments)(t)

object E5aSteel:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.steelLook, E5Materials.metalMoments)(t)

object E5aGlass:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.glassToday, E5Materials.glassMoments)(t)

object E5aGlassTint:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.glassTint, E5Materials.glassMoments)(t)

object E5aWater:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.water, E5Materials.glassMoments)(t)

object E5aDiamond:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.diamond, E5Materials.glassMoments)(t)

object E5aDispersive:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.dispersive, E5Materials.glassMoments)(t)

object E5bLinear:
  def scene(t: Float): Scene = E5Materials.scene(Look.default, E5Materials.iorMoments)(t)

object E5bEarly:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.early, E5Materials.iorMoments)(t)

object E5bLate:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.late, E5Materials.iorMoments)(t)

object E5bStep:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.step, E5Materials.iorMoments)(t)

object E5bPairLinear:
  def scene(t: Float): Scene = E5Materials.scene(Look.default, E5Materials.pairMoments)(t)

object E5bPairEarly:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.early, E5Materials.pairMoments)(t)

object E5bPairLate:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.late, E5Materials.pairMoments)(t)

object E5bPairStep:
  def scene(t: Float): Scene = E5Materials.scene(E5Materials.step, E5Materials.pairMoments)(t)

object E5bClipLinear:
  def scene(t: Float): Scene = E5Materials.clip(Look.default, E5Materials.linearSwitch)(t)

object E5bClipEarly:
  def scene(t: Float): Scene = E5Materials.clip(E5Materials.early, 0.05f)(t)

object E5bClipLate:
  def scene(t: Float): Scene = E5Materials.clip(E5Materials.late, 0.95f)(t)

object E5bClipStep:
  def scene(t: Float): Scene = E5Materials.clip(E5Materials.step, 0.5f)(t)

object E5cMix:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.mixLook, E5Materials.crossfadeMoments)(t)

object E5cOpaqueLate:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.opaqueLateLook, E5Materials.crossfadeMoments)(t)

object E5cNoMetal:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.noMetalLook, E5Materials.crossfadeMoments)(t)

object E5cEdgesFirst:
  def scene(t: Float): Scene =
    E5Materials.scene(E5Materials.edgesFirstLook, E5Materials.crossfadeMoments)(t)

object E5MaskMetal:
  def scene(t: Float): Scene = E5Materials.mask(Look.default, E5Materials.metalMoments)(t)

object E5MaskGlass:
  def scene(t: Float): Scene = E5Materials.mask(Look.default, E5Materials.glassMoments)(t)

object E5MaskIor:
  def scene(t: Float): Scene = E5Materials.mask(Look.default, E5Materials.iorMoments)(t)

object E5MaskPair:
  def scene(t: Float): Scene = E5Materials.mask(Look.default, E5Materials.pairMoments)(t)

object E5MaskCrossfade:
  def scene(t: Float): Scene = E5Materials.mask(Look.default, E5Materials.crossfadeMoments)(t)
