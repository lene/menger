package menger.tools

import scala.concurrent.duration.DurationInt
import scala.concurrent.duration.FiniteDuration

/** In an object of their own: the enum's cases are made before its companion's other members. */
private object PhaseLimits:
  /** Compiling a scene takes most of the time. */
  val Load: FiniteDuration = 40.seconds
  val Check: FiniteDuration = 12.seconds

/** The stages of a validation, each with the longest a worker may stay in it (menger#142). The
  * worker reports each it enters ([[WorkerProtocol.phaseLine]]); [[ValidationSupervisor]] ends a
  * worker that overruns its phase and answers with a `phase-timeout:<phase>` finding, so that a
  * slow scene gets a result its author can act on instead of the sandbox wrapper's exit 124.
  *
  * Each limit is under [[ValidationSupervisor.DefaultTimeLimit]], which is under the wrapper's
  * 120 s. A phase that comes round again (the worker reports it once per sampled time of an
  * animation, and per camera sample) gets its limit again, so the limits do not add up to a
  * bound: many phases within their limits can pass the overall deadline, which the supervisor
  * answers with `phase-timeout:total`, and the wrapper's kill is the last backstop. */
enum ValidationPhase(val wire: String, val limit: FiniteDuration):

  /** Compiling and loading the scene, and evaluating it at each sampled time. */
  case Load extends ValidationPhase("load", PhaseLimits.Load)

  /** Making the specs of the scene's objects (a surface is tessellated) and the scene budget. */
  case Cost extends ValidationPhase("cost", PhaseLimits.Check)

  /** The polytope invariants and the contracts of the free-form types. */
  case Geometry extends ValidationPhase("geometry", PhaseLimits.Check)

  /** What the renderer's builders would refuse, asset paths, opaque-only materials, colourings. */
  case Build extends ValidationPhase("build", PhaseLimits.Check)

  /** One snapshot of the evaluated scene, or one evaluation of the scene for the camera path. */
  case Snapshot extends ValidationPhase("snapshot", PhaseLimits.Check)

object ValidationPhase:

  def fromWire(wire: String): Option[ValidationPhase] = values.find(_.wire == wire)

  /** What the validator calls to say it enters a phase. */
  type Reporter = ValidationPhase => Unit

  val NoReport: Reporter = _ => ()
