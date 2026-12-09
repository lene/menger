package menger.engines

import scala.collection.mutable.ListBuffer
import scala.util.Failure
import scala.util.Success
import scala.util.Try

import menger.common.CausticsConfig
import menger.config.CausticsSettings
import menger.dsl.Camera
import menger.dsl.Scene
import menger.dsl.Sphere
import menger.failure.Fail
import menger.video.EnvMapVideo
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#138: a frame is rebuilt as one transaction: what can refuse it is asked before the
  * scene is torn down, and every step, the configuring included, ends in the one `Try` the
  * engines classify and report. */
class FrameRebuildSuite extends AnyFlatSpec with Matchers:

  private final class Steps(
    checked: Try[Unit] = Success(()),
    clearThrows: Boolean = false,
    built: Try[Int] = Success(7),
    configureThrows: Boolean = false
  ):
    val calls = ListBuffer.empty[String]
    def precheck: Try[Unit] = { calls += "precheck"; checked }
    def clear(): Unit =
      calls += "clear"
      if clearThrows then Fail.internal("clear failed")
    def build: Try[Int] = { calls += "build"; built }
    def configure(value: Int): Unit =
      calls += s"configure $value"
      if configureThrows then Fail.internal("configure failed")
    def run: FrameRebuild.Outcome[Int] =
      FrameRebuild.run(precheck, clear(), build, configure)

  "FrameRebuild.run" should "check, clear, build and configure, in that order" in:
    val steps = Steps()
    val outcome = steps.run
    steps.calls.toList shouldBe List("precheck", "clear", "build", "configure 7")
    outcome.result shouldBe Success(7)
    outcome.cleared shouldBe true

  it should "leave the scene alone when the check refuses it" in:
    val refusal = IllegalArgumentException("scene over budget")
    val steps = Steps(checked = Failure(refusal))
    val outcome = steps.run
    steps.calls.toList shouldBe List("precheck")
    outcome.result shouldBe Failure(refusal)
    outcome.cleared shouldBe false

  it should "not leave the throw of a check to the caller" in:
    val outcome = FrameRebuild.run(
      Fail.internal("check crashed"), (), Success(1), (_: Int) => ())
    outcome.result.isFailure shouldBe true
    outcome.cleared shouldBe false

  it should "report a clear that throws, and not build" in:
    val steps = Steps(clearThrows = true)
    val outcome = steps.run
    steps.calls.toList shouldBe List("precheck", "clear")
    outcome.result.failed.get.getMessage should include("clear failed")
    outcome.cleared shouldBe true

  it should "report a build that failed, and not configure" in:
    val steps = Steps(built = Failure(IllegalArgumentException("no builder")))
    val outcome = steps.run
    steps.calls.toList shouldBe List("precheck", "clear", "build")
    outcome.result.isFailure shouldBe true
    outcome.cleared shouldBe true

  it should "report a configure that throws instead of raising it" in:
    val outcome = Steps(configureThrows = true).run
    outcome.result.failed.get.getMessage should include("configure failed")

  "FrameRebuild.configsAt" should "report a scene function that throws" in:
    val result = FrameRebuild.configsAt(_ => Fail.internal("bad t"), 0.7f, none)
    result.failed.get.getMessage should include("bad t")

  // A scene that is invalid only at t = 0.7 passes the first-frame check: the conversion
  // validates the materials and raises.
  it should "report a scene the conversion refuses" in:
    val invalid = Scene(Camera.Default, List(Sphere(menger.dsl.Material.Glass)),
      envMap = Some("sky.hdr"), envMapVideo = Some(EnvMapVideo("sky.mov")))
    FrameRebuild.configsAt(_ => invalid, 0.7f, none).isFailure shouldBe true

  it should "convert the scene of the frame" in:
    val valid = Scene(Camera.Default, List(Sphere()))
    FrameRebuild.configsAt(_ => valid, 0.1f, none).map(_.scene.objectSpecs.map(_.size)) shouldBe
      Success(Some(1))

  private val none = CausticsSettings(CausticsConfig())
