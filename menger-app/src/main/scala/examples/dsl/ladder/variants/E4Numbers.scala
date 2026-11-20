package examples.dsl.ladder.variants

import com.typesafe.scalalogging.LazyLogging
import examples.dsl.ladder.Choreography
import examples.dsl.ladder.DimensionLadder
import menger.dsl.HypercubeSponge
import menger.dsl.ResourceLimits
import menger.dsl.TesseractSpongeType
import menger.engines.scene.SceneCost
import menger.objects.higher_d.NdSpongeVariant

/** The numbers of the E4 card (menger#168) that need no render: for each top the segment table
  * with the cycle length, the level-1 sponge's triangles by `SceneCost`, the largest of the
  * level the limits admit, and the ratio of the largest to the smallest projected cell. Run with
  * `sbt "mengerApp/runMain examples.dsl.ladder.variants.E4Numbers"`. */
object E4Numbers extends LazyLogging:
  private val tops = 5 to 8

  def main(args: Array[String]): Unit =
    tops.foreach(report)

  private def report(top: Int): Unit =
    val variant = TopVariant(top)
    logger.info(s"== top $top: cycle ${variant.cycle} s, depths ${variant.depths.toList.sorted}, " +
      s"rest depth ${variant.look.restDepth.getOrElse(Float.NaN)}")
    logger.info("kind,dimension,start,seconds")
    variant.timeline.segments.foreach: s =>
      logger.info(s"${s.kind},${s.dimension},${s.start},${s.seconds}")
    val sponge = HypercubeSponge(top, TesseractSpongeType.SurfaceSubdividing, 1f)
    val triangles = SceneCost.triangles(sponge.toObjectSpec)
    val limit = ResourceLimits.ndSpongeLevel(NdSpongeVariant.Surface, top)
    val bound = DimensionLadder.boundingRadius(top)
    val cell = DimensionLadder.halfExtent(top, 1f)
    logger.info(s"sponge level 1: $triangles triangles, ResourceLimits max level ${limit.max}")
    logger.info(s"boundingRadius($top) = $bound, halfExtent($top, 1) = $cell")
    val near = cornerScale(top, 1f)
    val far = cornerScale(top, -1f)
    logger.info(
      s"projected scale of the nearest corner $near, of the farthest $far, ratio ${near / far}")

  // How much the stages scale a cell at the (+h, ..., +h) corner (sign 1: the nearest to every
  // eye) or the (-h, ..., -h) one (sign -1: the farthest): the product of the stage factors.
  private def cornerScale(n: Int, sign: Float): Float =
    val half = Choreography.sizeOf(n) / 2f
    val (_, scale) = Choreography.viewOf(n, Nil).stages.foldLeft((List.fill(n)(sign * half), 1f)):
      case ((point, scale), stage) =>
        val factor = (stage.eye - stage.screen) / (stage.eye - point.last)
        (point.init.map(_ * factor), scale * factor)
    scale
