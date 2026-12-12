package menger.tools

import java.io.File
import java.lang.ProcessBuilder.Redirect
import java.lang.management.ManagementFactory
import java.nio.charset.StandardCharsets.UTF_8
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicReference

import scala.annotation.tailrec
import scala.concurrent.Await
import scala.concurrent.ExecutionContext
import scala.concurrent.Future
import scala.concurrent.blocking
import scala.concurrent.duration.Duration
import scala.concurrent.duration.DurationInt
import scala.concurrent.duration.FiniteDuration
import scala.jdk.CollectionConverters._
import scala.util.Failure
import scala.util.Success
import scala.util.Try

import com.typesafe.scalalogging.LazyLogging
import menger.tools.SceneValidator.Finding
import menger.tools.SceneValidator.Tag
import menger.tools.SceneValidator.ValidationResult
import upickle.default.read

/** The validator process that never runs scene code (menger#137). It starts a worker JVM, which
  * compiles, loads and checks the scene ([[SceneValidatorWorker]]), and it alone prints the
  * result. A scene shares its JVM's standard output and can end that JVM, so the verdict could
  * be forged or lost in the same process; here the verdict is the worker's line that carries the
  * nonce ([[WorkerProtocol]]) or, when there is none, `refused`. It is never `ok` on the
  * supervisor's own say-so.
  *
  * The result line is signed with an HMAC keyed by the nonce, so that bytes a scene thread
  * writes into it (a pipe write is atomic only up to 4096 bytes) make it `refused`.
  *
  * KNOWN LIMITATION: the scene's code runs in the worker's own process, so a scene that reads
  * its own memory (a heap dump through the JVM's management interface, a few tens of lines;
  * `/proc/self/mem` too where the JVM is dumpable) finds the nonce there and can sign a forged
  * line that this class cannot tell from the worker's. `ok` holds against a scene that is wrong
  * or greedy and against the attacks above, not against a scene written to forge it. The
  * container is the security boundary, not the nonce. A stronger design (the worker in a second
  * container) is pending the user's decision after menger-scene-agent#58. */
object ValidationSupervisor extends LazyLogging:

  /** Below the 120 s the sandbox wrapper kills the container after: the supervisor can still
    * report `refused`, where the wrapper's kill leaves no result at all. */
  val DefaultTimeLimit: FiniteDuration = 100.seconds

  /** How long a worker that closed its output without a result gets to end by itself. */
  private val ExitGracePeriodSeconds = 2L

  private val WorkerMainClass = SceneValidatorWorker.getClass.getName.stripSuffix("$")

  private val SizingOptionPrefixes = List("-Xmx", "-Xms")

  /** The result for `scenePath`, from a worker JVM started for it. */
  def validate(scenePath: String): ValidationResult =
    supervise(workerCommand(scenePath), DefaultTimeLimit)

  /** The worker runs on the supervisor's own classpath and with its JVM options except the heap
    * size, which is the supervisor's small one (the sandbox's image sizes the worker with
    * `-XX:MaxRAMPercentage`). */
  private[tools] def workerCommand(scenePath: String): List[String] =
    val javaExecutable = new File(new File(System.getProperty("java.home"), "bin"), "java").getPath
    val inherited = ManagementFactory.getRuntimeMXBean.getInputArguments.asScala.toList
      .filterNot(option => SizingOptionPrefixes.exists(option.startsWith))
    List(javaExecutable) ++ inherited ++
      List("-cp", System.getProperty("java.class.path"), WorkerMainClass, scenePath)

  /** Runs `command` as the worker: gives it a fresh nonce on its standard input, reads its
    * standard output for the result line, and ends it as soon as that arrives (a scene may keep
    * the JVM alive with a thread) or when `timeLimit` passes. */
  private[tools] def supervise(
    command: List[String],
    timeLimit: FiniteDuration,
    phaseLimit: ValidationPhase => FiniteDuration = _.limit
  ): ValidationResult =
    Try(new ProcessBuilder(command.asJava).redirectError(Redirect.INHERIT).start()) match
      case Failure(e) =>
        logger.error(s"Starting the validation worker failed: ${command.mkString(" ")}", e)
        ValidationResult(Tag.Refused, List(s"could not start the validation worker: ${e.getMessage}"))
      case Success(worker) => superviseStarted(worker, timeLimit, phaseLimit)

  /** The phase the worker last reported and when (`System.nanoTime`). */
  private final case class Entered(phase: ValidationPhase, atNanos: Long)

  /** How the wait for the worker's output ended. */
  private enum Outcome:
    case Finished(captured: Try[WorkerOutput.Captured])
    /** The overall deadline passed, with the worker last reported in `lastPhase` (None: it never
      * reported one, so the scene is not known to be the slow part). */
    case TimedOut(lastPhase: Option[ValidationPhase])
    case Overran(phase: ValidationPhase)

  /** How often the phase clock is looked at while the worker's output is awaited. */
  private val PollInterval = 100.millis

  private def superviseStarted(
    worker: Process, timeLimit: FiniteDuration, phaseLimit: ValidationPhase => FiniteDuration
  ): ValidationResult =
    val nonce = WorkerProtocol.newNonce()
    sendNonce(worker, nonce)
    val entered = new AtomicReference[Option[Entered]](None)
    def enter(wire: String): Unit =
      ValidationPhase.fromWire(wire).foreach(phase =>
        entered.set(Some(Entered(phase, System.nanoTime()))))
    // A daemon thread of the global pool: if a scene's subprocess keeps the pipe open past
    // the worker's end, the read stays blocked without holding the validator up.
    val output = Future(blocking(WorkerOutput.read(worker.getInputStream, nonce, enter)))(using
      ExecutionContext.global)
    val outcome = awaitOutput(output, entered, System.nanoTime() + timeLimit.toNanos, phaseLimit)
    val exitStatus = outcome match
      case Outcome.Finished(Success(c)) if c.result.isEmpty => exitStatusIfEnded(worker)
      case _ => None
    endProcessTree(worker)
    outcome match
      case Outcome.Finished(Success(c)) => resultOf(c, nonce, exitStatus)
      case Outcome.Overran(phase) => phaseTimeout(phase, phaseLimit(phase))
      case Outcome.TimedOut(Some(phase)) => totalTimeout(phase, timeLimit)
      case Outcome.TimedOut(None) =>
        refusedWithoutResult(
          s"the validation did not finish within ${timeLimit.toSeconds} s and was ended", None)
      case Outcome.Finished(Failure(e)) =>
        logger.error("Reading the validation worker's output failed", e)
        refusedWithoutResult(s"reading the validation worker's output failed: ${e.getMessage}", None)

  /** Waits for the worker's output to end, for the overall deadline, and for each phase the worker
    * reports to end within its own limit (menger#142). */
  @tailrec private def awaitOutput(
    output: Future[WorkerOutput.Captured],
    entered: AtomicReference[Option[Entered]],
    deadlineNanos: Long,
    phaseLimit: ValidationPhase => FiniteDuration
  ): Outcome =
    val now = System.nanoTime()
    val overran = entered.get.filter(e => now - e.atNanos > phaseLimit(e.phase).toNanos)
    if output.isCompleted then Outcome.Finished(Try(Await.result(output, Duration.Zero)))
    else overran match
      case Some(e) => Outcome.Overran(e.phase)
      case None if now >= deadlineNanos => Outcome.TimedOut(entered.get.map(_.phase))
      case None =>
        Try(Await.ready(output, PollInterval))
        awaitOutput(output, entered, deadlineNanos, phaseLimit)

  /** The scene is too slow in `phase`: a finding its author can act on, which the sandbox
    * wrapper's own kill (exit 124, no result) is not. */
  private def phaseTimeout(phase: ValidationPhase, limit: FiniteDuration): ValidationResult =
    lintFinding(
      s"phase-timeout:${phase.wire}",
      s"the validation spent more than ${limit.toSeconds} s in its ${phase.wire} " +
        "phase and was ended: lower the size, level or detail of the scene's objects"
    )

  /** Many phases that each stay within their limit can still add up past the overall deadline
    * (four of them come round once per sampled time of an animation). */
  private def totalTimeout(lastPhase: ValidationPhase, limit: FiniteDuration): ValidationResult =
    lintFinding(
      "phase-timeout:total",
      s"the validation took more than ${limit.toSeconds} s in all (last in its " +
        s"${lastPhase.wire} phase) and was ended: lower the size, level or detail of the " +
        "scene's objects, or the number of animated frames it is checked at"
    )

  private def lintFinding(invariant: String, message: String): ValidationResult =
    ValidationResult(
      Tag.LintFindings, List(s"$invariant: $message"), List(Finding(invariant, message))
    )

  /** A worker that closed its output without a result usually ended with it; one that did not is
    * a scene holding the JVM open, and gets no more than the grace period. */
  private def exitStatusIfEnded(worker: Process): Option[Int] =
    Option.when(worker.waitFor(ExitGracePeriodSeconds, TimeUnit.SECONDS))(worker.exitValue())

  /** The worker reads the nonce before it touches the scene and never again. A worker that is
    * already gone makes this fail; that is the same as any worker with no result. */
  private def sendNonce(worker: Process, nonce: String): Unit =
    Try(worker.getOutputStream).foreach { stdin =>
      Try { stdin.write(s"$nonce\n".getBytes(UTF_8)); stdin.flush() }
      Try(stdin.close())
    }

  private def endProcessTree(worker: Process): Unit =
    worker.descendants().forEach(child => { child.destroyForcibly(); () })
    worker.destroyForcibly()
    val _ = worker.waitFor(ExitGracePeriodSeconds, TimeUnit.SECONDS)

  private def resultOf(
    captured: WorkerOutput.Captured, nonce: String, exitStatus: Option[Int]
  ): ValidationResult =
    captured.result match
      case Some(payload) =>
        WorkerProtocol.authenticated(nonce, payload) match
          case None => refusedWithResultProblem(
            "the worker's result line failed its authentication: something else wrote into it",
            captured)
          case Some(json) =>
            Try(read[ValidationResult](json)).fold(
              e => refusedWithResultProblem(
                s"could not read the worker's result: ${e.getMessage}", captured),
              identity
            )
      case None if captured.resultTooLarge =>
        refusedWithResultProblem(
          s"the worker's result is longer than ${WorkerOutput.MaxResultBytes} bytes", captured)
      case None =>
        val how = exitStatus.fold("the worker was still running when it closed its output and was ended")(
          status => s"the worker ended with exit status $status")
        refusedWithoutResult(how, Some(captured))

  /** The scene ended the validation: it left no result line. */
  private def refusedWithoutResult(detail: String, captured: Option[WorkerOutput.Captured]): ValidationResult =
    ValidationResult(
      Tag.Refused,
      s"the scene ended the validation before a result ($detail)" ::
        captured.toList.flatMap(sceneOutputMessage)
    )

  private def refusedWithResultProblem(problem: String, captured: WorkerOutput.Captured): ValidationResult =
    ValidationResult(Tag.Refused, s"validation failed: $problem" :: sceneOutputMessage(captured).toList)

  /** Marked as the scene's, so that a reader (or the agent's model) does not take it for the
    * validator's own words. */
  private def sceneOutputMessage(captured: WorkerOutput.Captured): Option[String] =
    Option.when(captured.sceneOutput.nonEmpty) {
      val shown = captured.sceneOutput.size
      val header = "scene output (written by the scene, not by the validator; " +
        s"first $shown of ${captured.sceneLines} lines, ${captured.sceneBytes} bytes in all):"
      (header :: captured.sceneOutput.map("  " + _)).mkString("\n")
    }
