package examples.dsl.ladder.variants

import com.typesafe.scalalogging.LazyLogging
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import menger.dsl.ResourceLimits
import menger.engines.scene.SceneCost
import menger.objects.higher_d.NdSpongeVariant

/** The numbers of the E3 card (menger#167) that need no render: for each variant the depths, the
  * cycle length, the frames of every breath at 30 fps, and the level and triangles (`SceneCost`) of
  * each column's object. Run with `sbt "mengerApp/runMain examples.dsl.ladder.variants.E3Numbers"`. */
object E3Numbers extends LazyLogging:
  private val framesPerSecond = 30

  def main(args: Array[String]): Unit =
    (4 to 6).foreach: n =>
      logger.info(s"ResourceLimits.ndSpongeLevel(Surface, $n) = " +
        s"${ResourceLimits.ndSpongeLevel(NdSpongeVariant.Surface, n)}")
    DepthVariant.names.foreach(name => report(name, DepthVariant.named(name)))

  private def report(name: String, variant: DepthVariant): Unit =
    logger.info(s"== $name: cycle ${variant.cycle} s, depths ${variant.depths.toList.sorted}, " +
      s"rest depth ${variant.look.restDepth.getOrElse(Float.NaN)}")
    variant.timeline.segments.filter(_.kind == Kind.Breath).foreach: s =>
      val frames = math.round(s.seconds * framesPerSecond)
      logger.info(s"breath ${s.dimension}: start ${s.start}, ${s.seconds} s, $frames frames at 30 fps")
    variant.moments.zipWithIndex.foreach: (moment, column) =>
      val segment = variant.timeline.segments.find(s =>
        s.kind == moment.kind && s.dimension == moment.dimension).get
      val obj = DimensionLadder.objectAt(segment, moment.u, variant.cycle, variant.top, variant.look)
      val spec = obj.toObjectSpec
      logger.info(s"column $column: ${moment.kind}(${moment.dimension}) u=${moment.u}: " +
        s"level ${spec.level.getOrElse(Float.NaN)}, ${spec.objectType}, " +
        s"${SceneCost.triangles(spec)} triangles")
