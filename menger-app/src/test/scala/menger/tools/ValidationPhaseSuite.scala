package menger.tools

import java.io.ByteArrayInputStream
import java.io.File
import java.nio.charset.StandardCharsets.UTF_8
import java.nio.file.Files

import scala.concurrent.duration.DurationInt
import scala.concurrent.duration.FiniteDuration

import menger.tools.SceneValidator.Tag
import menger.tools.SceneValidator.ValidationResult
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import upickle.default.write

/** A slow scene gets a tagged result instead of the wrapper's exit 124 (menger#142): the worker
  * reports the phase it enters, and the supervisor ends a worker that stays in one for longer
  * than the phase's limit. */
class ValidationPhaseSuite extends AnyFlatSpec with Matchers:

  private val Generous = 60.seconds
  private val Short = 1.second
  private val Roomy = 20.seconds
  private val WrapperTimeout = 120.seconds
  private val OkResult = ValidationResult(Tag.Ok, Nil)
  private val phases = ValidationPhase.values.toList

  private def fakeWorker(body: String): List[String] =
    List("bash", "-c", s"read -r nonce\n$body")

  private def phaseMarker(phase: ValidationPhase) =
    s"""printf '\\n%s phase:%s\\n' "$$nonce" ${phase.wire}"""

  private def signedOk =
    val json = write(OkResult)
    s"""json='$json'; mac=$$(printf '%s' "$$json" | openssl dgst -sha256 -hmac "$$nonce" -r | """ +
      s"""cut -d' ' -f1); printf '%s %s %s\\n' "$$nonce" "$$mac" "$$json" """

  private def onlyLimit(phase: ValidationPhase, limit: FiniteDuration)(p: ValidationPhase) =
    if p == phase then limit else Generous

  // --- the limits -----------------------------------------------------------------------------

  // Four phases come round once per sampled time, so their limits do not add up to a bound: each
  // is under the overall deadline, which is under the wrapper's kill.
  "Each phase limit" should "be under the supervisor's limit, which is under the wrapper's" in:
    phases.foreach(p => p.limit should be < ValidationSupervisor.DefaultTimeLimit)
    ValidationSupervisor.DefaultTimeLimit should be < WrapperTimeout

  it should "name the five phases the worker reports" in:
    phases.map(_.wire) shouldBe List("load", "cost", "geometry", "build", "snapshot")
    phases.map(p => ValidationPhase.fromWire(p.wire)) shouldBe phases.map(Some(_))
    ValidationPhase.fromWire("no-such-phase") shouldBe None

  // --- the protocol ---------------------------------------------------------------------------

  "WorkerProtocol.phaseLine" should "start with a line break and the nonce, like a result" in:
    new String(WorkerProtocol.phaseLine("key", ValidationPhase.Cost), UTF_8) shouldBe
      "\nkey phase:cost\n"

  "WorkerOutput.read" should "report phases, which are neither result nor scene output" in:
    val reported = scala.collection.mutable.ListBuffer.empty[String]
    val text = "hello\nN phase:load\nN phase:cost\nN abc {}\nlater\n"
    val captured = WorkerOutput.read(
      new ByteArrayInputStream(text.getBytes(UTF_8)), "N", reported += _)
    reported.toList shouldBe List("load", "cost")
    captured.result shouldBe Some("abc {}")
    captured.sceneOutput shouldBe List("hello")

  // --- the supervisor, against fake workers ---------------------------------------------------

  "ValidationSupervisor.supervise" should "end a worker that overstays a phase, naming it" in:
    for phase <- phases do
      withClue(s"in ${phase.wire}: ") {
        val started = System.nanoTime()
        val result = ValidationSupervisor.supervise(
          fakeWorker(s"${phaseMarker(phase)}; sleep 600"), Generous, onlyLimit(phase, Short))
        val seconds = (System.nanoTime() - started) / 1e9
        result.tag shouldBe Tag.LintFindings
        result.findings.map(_.invariant) shouldBe List(s"phase-timeout:${phase.wire}")
        result.messages.head should startWith(s"phase-timeout:${phase.wire}: ")
        seconds should be < 20.0
      }

  // The margins are wide: a phase takes a tenth of its limit, and a limit is passed by 100 times.
  it should "leave a worker that moves on in time alone, each phase getting its own limit" in:
    val slowButSteady = phases.map(p => s"${phaseMarker(p)}; sleep 0.2").mkString("; ")
    val result = ValidationSupervisor.supervise(
      fakeWorker(s"$slowButSteady; $signedOk"), Generous, _ => Roomy)
    result shouldBe OkResult

  it should "give a phase that is reported again its whole limit again" in:
    // 6 s in all against a limit of 3 s: only a clock that starts again at each report passes
    val snapshots = List.fill(30)(s"${phaseMarker(ValidationPhase.Snapshot)}; sleep 0.2")
    val result = ValidationSupervisor.supervise(
      fakeWorker(s"${snapshots.mkString("; ")}; $signedOk"), Generous,
      onlyLimit(ValidationPhase.Snapshot, 3.seconds))
    result shouldBe OkResult

  it should "answer an overall overrun that began in a phase with phase-timeout:total" in:
    val worker = fakeWorker(s"${phaseMarker(ValidationPhase.Build)}; sleep 600")
    val result = ValidationSupervisor.supervise(worker, 2.seconds, _ => Generous)
    result.tag shouldBe Tag.LintFindings
    result.findings.map(_.invariant) shouldBe List("phase-timeout:total")
    result.messages.head should include("build")

  it should "keep refusing an overall overrun of a worker that reported no phase" in:
    val result = ValidationSupervisor.supervise(fakeWorker("sleep 600"), 2.seconds, _ => Generous)
    result.tag shouldBe Tag.Refused

  it should "keep the result of a worker with no phase reports as it was" in:
    ValidationSupervisor.supervise(fakeWorker(signedOk), Generous, _ => Short) shouldBe OkResult

  it should "not take a phase line of a scene, which lacks the nonce, for a report" in:
    val forged = "printf 'phase:cost\\n'; sleep 4"
    val result = ValidationSupervisor.supervise(
      fakeWorker(s"$forged; $signedOk"), Generous, onlyLimit(ValidationPhase.Cost, 1.second))
    result shouldBe OkResult

  // --- the real worker ------------------------------------------------------------------------

  private def sceneFile(source: String): File =
    val file = Files.createTempFile("phase-scene-", ".scala").toFile
    file.deleteOnExit()
    Files.writeString(file.toPath, source)
    file

  // A scene cannot sleep (the validator rejects Thread.sleep, menger#135), so the slow scenes
  // below compute: a sum of sines over allowed code, about 15 to 20 ms per call once compiled.
  private val BurnIterations = 500000
  private val BurnSource =
    s"  def burn(): Float =\n" +
      s"    (1 to $BurnIterations).foldLeft(0f)((a, i) => a + math.sin(i).toFloat)"

  "The real worker" should "report the cost phase of a scene that is slow in it" in:
    val file = sceneFile(
      s"""import menger.dsl._
        |object SlowInCost:
        |$BurnSource
        |  val scene: Scene = Scene(
        |    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
        |    objects = List(ParametricSurface(
        |      f = (u, v) => Vec3(u, v, u * v + burn() * 0f),
        |      uSteps = 20, vSteps = 20
        |    )),
        |    lights  = List()
        |  )
        |""".stripMargin)
    val result = ValidationSupervisor.supervise(
      ValidationSupervisor.workerCommand(file.getAbsolutePath), Generous,
      onlyLimit(ValidationPhase.Cost, 3.seconds))
    result.tag shouldBe Tag.LintFindings
    result.findings.map(_.invariant) shouldBe List("phase-timeout:cost")

  it should "leave a normal scene's verdict alone" in:
    val file = sceneFile(
      """import menger.dsl._
        |object PhasedOk:
        |  val scene: Scene = Scene(
        |    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
        |    objects = List(Sphere()),
        |    lights  = List()
        |  )
        |""".stripMargin)
    ValidationSupervisor.validate(file.getAbsolutePath) shouldBe SceneValidator.validate(file)

  it should "give each camera sample its own limit, not the whole camera path one" in:
    // 401 samples of about 15 ms each take about 6 s, against a snapshot limit of 3 s
    val file = sceneFile(
      s"""import menger.dsl._
        |object SlowCameraPath:
        |  val durationSeconds: Float = 20f
        |$BurnSource
        |  def scene(t: Float): Scene =
        |    Scene(
        |      camera = Camera(
        |        position = (0f, 0f, 3f + t * 0.01f + burn() * 0f), lookAt = (0f, 0f, 0f)),
        |      objects = List(Sphere()),
        |      lights  = List()
        |    )
        |""".stripMargin)
    val result = ValidationSupervisor.supervise(
      ValidationSupervisor.workerCommand(file.getAbsolutePath), Generous,
      onlyLimit(ValidationPhase.Snapshot, 3.seconds))
    result.tag shouldBe Tag.Ok
    result.cameraPath.size shouldBe SceneSnapshot.MaxCameraPathSamples
