package examples.dsl.ladder.variants

import com.typesafe.scalalogging.LazyLogging
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Stage

/** The numbers of the #193 card (menger#193) that need no render: each row's rest depth next to
  * the default, the largest angle every 3D plane reaches over the cycle, and how far each 3D
  * plane turns in each clip. Run with
  * `sbt "mengerApp/runMain examples.dsl.ladder.variants.R193Numbers"`. */
object R193Numbers extends LazyLogging:
  private val framesPerSecond = 30
  private val planes3D = List("yz", "xz", "xy")
  private val movingThreshold = 0.01f

  def main(args: Array[String]): Unit =
    val timeline = R193Row.today.timeline
    logger.info(s"cycle ${timeline.cycle} s, default rest depth ${Stage.restDepth(6)}")
    R193Place.values.foreach: place =>
      logger.info(s"clip place ${place}: starts at ${place.start(timeline)} s")
    R193Row.named.foreach(report)

  private def angleOf(row: R193Row, plane: String, t: Float): Float =
    row.turns(row.timeline)(t).filter(_.plane.letters == plane).map(_.angle.value).sum

  private def report(entry: (String, R193Row)): Unit =
    val (name, row) = entry
    logger.info(s"== $name: rest depth ${row.look.restDepth.getOrElse(Float.NaN)} " +
      s"(default ${Stage.restDepth(DimensionLadder.topDimension)})")
    val frames = (0 until (row.timeline.cycle * framesPerSecond).toInt).map(_.toFloat / framesPerSecond)
    planes3D.foreach: plane =>
      val angles = frames.map(angleOf(row, plane, _))
      logger.info(s"$name $plane: largest |angle| ${angles.map(math.abs).max}, " +
        s"min ${angles.min}, max ${angles.max}, at the end ${angleOf(row, plane, row.timeline.cycle)}")
    R193Place.values.foreach: place =>
      val start = place.start(row.timeline)
      val ranges = planes3D.map: plane =>
        val angles = (0 to (R193Row.clipSeconds * framesPerSecond).toInt)
          .map(i => angleOf(row, plane, start + i.toFloat / framesPerSecond))
        s"$plane ${angles.head} -> ${angles.last} (range ${angles.min} .. ${angles.max})"
      logger.info(s"$name $place: ${ranges.mkString("; ")}")
      val moving = row.turns(row.timeline)(start).map(_.plane.letters).filterNot(planes3D.contains)
        .flatMap: plane =>
          val first = angleOf(row, plane, start)
          val last = angleOf(row, plane, start + R193Row.clipSeconds)
          Option.when(math.abs(last - first) > movingThreshold)(s"$plane $first -> $last")
      logger.info(s"$name $place extra planes that turn: ${moving.mkString("; ")}")
