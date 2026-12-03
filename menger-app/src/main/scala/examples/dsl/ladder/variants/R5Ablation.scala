package examples.dsl.ladder.variants

import com.typesafe.scalalogging.LazyLogging
import examples.dsl.ladder.Choreography
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import examples.dsl.ladder.Tint
import menger.dsl.Color
import menger.dsl.IBL
import menger.dsl.Material
import menger.dsl.Scene
import menger.engines.scene.LevelMixing

/** Why four points of the 1080p calibration cost more than R3's (Solidify and Unsolidify of 4D
  * and 5D, t = 60, 84, 102, 120): `Look.default` with one session-2 decision undone at a time,
  * for `frame-budget.sh ... examples.dsl.ladder.variants.R5<Name> --at 60,84`. `R5Probe` prints
  * what is in the scene at those times. */
object R5Ablation:
  private val before = Look.default

  val sharpAlpha: Look = before.copy(crossfade = Look.mix)
  val plainGlass: Look = before.copy(glass = Material.Glass, summitGlass = None)
  val noBounce: Look = before.copy(fillLights = Nil)
  val defaultSky: Look = before.copy(ibl = IBL())
  val coldSteel: Look = before.copy(tint = Tint.none, summitGlass = None)
  val oldMetal: Look = before.copy(metal = Material.metal(Color(0.78f, 0.82f, 0.95f)),
    tint = Tint.none, summitGlass = None)
  // OpaqueLate with the film's alpha held to a tenth of the fade (today's), a third, a half: how
  // soon the object turns opaque in a solidify.
  private def opaqueLateTail(tail: Float): Look.Crossfade = (metal, film, t) =>
    val share = math.min(1f, math.max(0f, (1f - t - (1f - tail)) / tail))
    val mixed = Look.mix(metal, film, t)
    mixed.copy(color = mixed.color.copy(a = film.color.a + (metal.color.a - film.color.a) * share))

  val tail30: Look = before.copy(crossfade = opaqueLateTail(0.3f))
  val tail50: Look = before.copy(crossfade = opaqueLateTail(0.5f))

  // Every decision of session 2 undone: the look of R3 (menger#200).
  val beforeSession2: Look = before.copy(
    metal = Material.metal(Color(0.78f, 0.82f, 0.95f)), glass = Material.Glass,
    crossfade = Look.mix, fillLights = Nil, ibl = IBL(), tint = Tint.none, summitGlass = None)

  def scene(look: Look)(t: Float): Scene = DimensionLadder.sceneAt(t, look = look)

object R5Base:
  def scene(t: Float): Scene = R5Ablation.scene(Look.default)(t)
object R5DefaultCrossfade:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.sharpAlpha)(t)
object R5PlainGlass:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.plainGlass)(t)
object R5NoBounce:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.noBounce)(t)
object R5DefaultSky:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.defaultSky)(t)
object R5ColdSteel:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.coldSteel)(t)
object R5OldMetal:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.oldMetal)(t)
object R5Tail30:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.tail30)(t)
object R5Tail50:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.tail50)(t)
object R5BeforeSession2:
  def scene(t: Float): Scene = R5Ablation.scene(R5Ablation.beforeSession2)(t)

/** `runMain examples.dsl.ladder.variants.R5Probe`: the segment, the object and its material at
  * each t, and whether the band blend draws it twice. */
object R5Probe extends LazyLogging:
  private val times = List(60f, 84f, 102f, 120f)

  def main(args: Array[String]): Unit =
    val timeline = Choreography(DimensionLadder.cycleSeconds, DimensionLadder.topDimension,
      Look.defaultDepths)
    List("default" -> Look.default, "default crossfade" -> R5Ablation.sharpAlpha,
      "before session 2" -> R5Ablation.beforeSession2).foreach: (name, look) =>
      logger.info(s"== $name")
      times.foreach: t =>
        val (segment, u) = timeline.segmentAt(timeline.phaseOf(t))
        val obj = DimensionLadder.sceneAt(t, look = look).objects.last
        val spec = obj.toObjectSpec
        logger.info(f"t $t%5.1f ${segment.kind}(${segment.dimension}) u $u%.2f ${spec.objectType} " +
          s"level ${spec.level} material ${spec.material} edgeRadius ${spec.edgeRadius} " +
          s"edgeMaterial ${spec.edgeMaterial} blendsAcrossSwitch " +
          s"${LevelMixing.blendsAcrossSwitch(spec)}")
