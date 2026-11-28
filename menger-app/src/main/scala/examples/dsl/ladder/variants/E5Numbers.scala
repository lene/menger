package examples.dsl.ladder.variants

import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

import com.typesafe.scalalogging.LazyLogging

/** The numbers of the E5 card (menger#169) that are read from images. A mask is a render of the
  * same moment as the object alone, white, on a black background (`E5Mask*`): its pixels above
  * the threshold, far above black, are the object. */
object ImageStats:
  private val maskThreshold = 16
  private val channels = 3
  private val redShift = 16
  private val greenShift = 8
  private val channelMask = 0xff
  private val redWeight = 0.2126
  private val greenWeight = 0.7152
  private val blueWeight = 0.0722

  private def channel(rgb: Int, shift: Int): Int = (rgb >> shift) & channelMask

  /** The luminance of a pixel, 0 to 255. */
  def luminance(rgb: Int): Double =
    redWeight * channel(rgb, redShift) + greenWeight * channel(rgb, greenShift) +
      blueWeight * channel(rgb, 0)

  def isObject(mask: BufferedImage, x: Int, y: Int): Boolean =
    luminance(mask.getRGB(x, y)) >= maskThreshold

  private def pixels(mask: BufferedImage): Seq[(Int, Int)] =
    for y <- 0 until mask.getHeight; x <- 0 until mask.getWidth yield (x, y)

  /** The mean luminance of the image over the object's pixels, 0 to 255; `None` if the object is
    * not in the frame. */
  def meanBrightness(image: BufferedImage, mask: BufferedImage): Option[Double] =
    mean(pixels(mask).filter((x, y) => isObject(mask, x, y)).map((x, y) =>
      luminance(image.getRGB(x, y))))

  /** The mean absolute difference per colour channel, 0 to 255, over the pixels that are in the
    * object in either mask. */
  def meanAbsoluteDifference(a: BufferedImage, b: BufferedImage, maskA: BufferedImage,
      maskB: BufferedImage): Option[Double] =
    mean(pixels(maskA).filter((x, y) => isObject(maskA, x, y) || isObject(maskB, x, y)).map:
      (x, y) =>
        val (pa, pb) = (a.getRGB(x, y), b.getRGB(x, y))
        List(redShift, greenShift, 0).map(s => math.abs(channel(pa, s) - channel(pb, s))).sum
          .toDouble / channels)

  private def mean(values: Seq[Double]): Option[Double] =
    Option.when(values.nonEmpty)(values.sum / values.size)

  /** The largest of the steps between neighbouring columns, and the index of its left column;
    * a step that could not be measured (NaN) is left out. */
  def largestStep(steps: Seq[Double]): Option[(Double, Int)] =
    Option.when(steps.exists(!_.isNaN))(steps.zipWithIndex.filter(!_._1.isNaN).maxBy(_._1))

/** Run with `menger-app/target/universal/stage/bin/e-5-numbers <command> <args>`:
  *  - `segments`: the times of the E5 moments in the default timeline;
  *  - `brightness <sheet dir> <mask dir> <labels> <ats>`: per row and column, the mean luminance
  *    of the cell over the object's mask;
  *  - `jump <sheet dir> <mask dir> <labels> <ats>`: per row, the difference between neighbouring
  *    columns over the object, and the largest. */
object E5Numbers extends LazyLogging:
  private val maskLabel = "mask"

  def main(args: Array[String]): Unit = args.toList match
    case "segments" :: Nil => segments()
    case "brightness" :: sheet :: masks :: labels :: ats :: Nil =>
      brightness(new File(sheet), new File(masks), labels.split(',').toList, ats.split(',').toList)
    case "jump" :: sheet :: masks :: labels :: ats :: Nil =>
      jump(new File(sheet), new File(masks), labels.split(',').toList, ats.split(',').toList)
    case _ => logger.error("usage: E5Numbers segments | brightness|jump SHEET MASKS LABELS ATS")

  private def segments(): Unit =
    val groups = List(
      "metal" -> E5Materials.metalMoments, "glass" -> E5Materials.glassMoments,
      "ior" -> E5Materials.iorMoments, "crossfade" -> E5Materials.crossfadeMoments)
    groups.foreach: (name, moments) =>
      logger.info(s"== $name")
      moments.zipWithIndex.foreach: (moment, column) =>
        val t = Moment.ofColumn(E5Materials.timeline, moments)(column.toFloat)
        logger.info(s"column $column: ${moment.kind}(${moment.dimension}) u ${moment.u} t $t")

  private def cell(dir: File, label: String, at: String): BufferedImage =
    ImageIO.read(new File(dir, s"cells/${label}_t$at.png"))

  private def brightness(sheet: File, masks: File, labels: List[String], ats: List[String])
      : Unit =
    labels.foreach: label =>
      val row = ats.map: at =>
        ImageStats.meanBrightness(cell(sheet, label, at), cell(masks, maskLabel, at))
          .fold("n/a")(value => f"$value%.1f")
      logger.info(s"BRIGHTNESS $label ${row.mkString(" ")}")

  private def jump(sheet: File, masks: File, labels: List[String], ats: List[String]): Unit =
    labels.foreach: label =>
      val steps = ats.zip(ats.tail).map: (left, right) =>
        ImageStats.meanAbsoluteDifference(cell(sheet, label, left), cell(sheet, label, right),
          cell(masks, maskLabel, left), cell(masks, maskLabel, right)).getOrElse(Double.NaN)
      logger.info(s"STEPS $label ${steps.map(s => f"$s%.2f").mkString(" ")}")
      ImageStats.largestStep(steps).foreach: (size, index) =>
        logger.info(f"JUMP $label $size%.2f between columns ${ats(index)} and ${ats(index + 1)}")
