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
  * The limits add up to less than [[ValidationSupervisor.DefaultTimeLimit]], which is under the
  * wrapper's 120 s: the phase limits are the finer check, the other two its backstops. A phase
  * that comes round again (one per sampled time of an animation) gets its limit again. */
enum ValidationPhase(val wire: String, val limit: FiniteDuration):

  /** Compiling and loading the scene, and evaluating it at each sampled time. */
  case Load extends ValidationPhase("load", PhaseLimits.Load)

  /** Making the specs of the scene's objects (a surface is tessellated) and the scene budget. */
  case Cost extends ValidationPhase("cost", PhaseLimits.Check)

  /** The polytope invariants and the contracts of the free-form types. */
  case Geometry extends ValidationPhase("geometry", PhaseLimits.Check)

  /** What the renderer's builders would refuse, asset paths, opaque-only materials, colourings. */
  case Build extends ValidationPhase("build", PhaseLimits.Check)

  /** The snapshots of the evaluated scene and the camera path. */
  case Snapshot extends ValidationPhase("snapshot", PhaseLimits.Check)

object ValidationPhase:

  def fromWire(wire: String): Option[ValidationPhase] = values.find(_.wire == wire)

  /** What the validator calls to say it enters a phase. */
  type Reporter = ValidationPhase => Unit

  val NoReport: Reporter = _ => ()
