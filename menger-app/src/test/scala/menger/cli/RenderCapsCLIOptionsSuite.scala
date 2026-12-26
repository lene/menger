package menger.cli

import menger.dsl.ResourceLimits
import org.rogach.scallop.exceptions.ScallopException
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The render caps the user decided on 2026-12-10 ("8K, 36k frames", menger#140): the host
  * X server is sized from `--width`/`--height` and the frames go to a writable mount, so neither
  * may be unbounded. */
class RenderCapsCLIOptionsSuite extends AnyFlatSpec with Matchers:

  private val Objects = Seq("--objects", "type=sphere")
  private val FrameSaveName = Seq("--save-name", "f_%04d.png")

  private def parse(args: Seq[String]): SafeMengerCLIOptions = SafeMengerCLIOptions(args)

  private def failureOf(args: Seq[String]): String =
    intercept[ScallopException](parse(args)).getMessage

  "ResourceLimits" should "cap a render at 8K and 36,000 frames" in:
    ResourceLimits.renderMaxWidth shouldBe 7680
    ResourceLimits.renderMaxHeight shouldBe 7680
    ResourceLimits.renderMaxPixels shouldBe 33_177_600L
    ResourceLimits.renderMaxFrames shouldBe 36_000

  "--width" should "accept the cap" in:
    parse(Objects ++ Seq("--width", ResourceLimits.renderMaxWidth.toString))
      .width() shouldBe ResourceLimits.renderMaxWidth

  it should "name the cap when it is exceeded" in:
    val message = failureOf(Objects ++ Seq("--width", "7681", "--height", "100"))
    message should include("--width")
    message should include(ResourceLimits.renderMaxWidth.toString)

  it should "reject zero and negative widths" in:
    failureOf(Objects ++ Seq("--width", "0")) should include("--width")
    failureOf(Objects ++ Seq("--width", "-5")) should include("--width")

  "--height" should "accept the cap" in:
    parse(Objects ++ Seq("--height", ResourceLimits.renderMaxHeight.toString, "--width", "100"))
      .height() shouldBe ResourceLimits.renderMaxHeight

  it should "name the cap when it is exceeded" in:
    val message = failureOf(Objects ++ Seq("--height", "7681", "--width", "100"))
    message should include("--height")
    message should include(ResourceLimits.renderMaxHeight.toString)

  it should "reject zero and negative heights" in:
    failureOf(Objects ++ Seq("--height", "0")) should include("--height")
    failureOf(Objects ++ Seq("--height", "-5")) should include("--height")

  "--width and --height together" should "accept 8K UHD in either orientation" in:
    parse(Objects ++ Seq("--width", "7680", "--height", "4320")).width() shouldBe 7680
    parse(Objects ++ Seq("--width", "4320", "--height", "7680")).height() shouldBe 7680

  it should "reject a pixel count above 8K UHD although each side is within its cap" in:
    val message = failureOf(Objects ++ Seq("--width", "7680", "--height", "7680"))
    message should include("pixels")
    message should include(ResourceLimits.renderMaxPixels.toString)

  "--frames" should "accept the cap" in:
    val args = Seq("--scene", "glass-sphere", "--frames", ResourceLimits.renderMaxFrames.toString)
    parse(args ++ FrameSaveName).tFrames() shouldBe ResourceLimits.renderMaxFrames

  it should "name the cap when it is exceeded" in:
    val over = (ResourceLimits.renderMaxFrames + 1).toString
    val message = failureOf(Seq("--scene", "glass-sphere", "--frames", over) ++ FrameSaveName)
    message should include("--frames")
    message should include(ResourceLimits.renderMaxFrames.toString)

  "--animate" should "reject a frame count above the cap" in:
    val over = ResourceLimits.renderMaxFrames + 1
    val message = failureOf(Objects ++ Seq("--animate", s"frames=$over:rot-y=0-90"))
    message should include("frames")
    message should include(ResourceLimits.renderMaxFrames.toString)

  it should "reject a sequence whose parts add up past the cap" in:
    val half = ResourceLimits.renderMaxFrames / 2 + 1
    val parts = Seq(s"frames=$half:rot-y=0-90", s"frames=$half:rot-y=90-180")
    failureOf(Objects ++ Seq("--animate") ++ parts) should include("frames")

  it should "accept a frame count at the cap" in:
    val spec = s"frames=${ResourceLimits.renderMaxFrames}:rot-y=0-90"
    parse(Objects ++ Seq("--animate", spec)).animate.isSupplied shouldBe true
