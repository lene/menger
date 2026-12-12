package menger.engines

import scala.util.Failure
import scala.util.Success
import scala.util.Try

import menger.config.CausticsSettings
import menger.dsl.Scene

/** What the animated and the interactive engines share of rebuilding the scene for a frame
  * (menger#138): the order, and the one `Try`. The frame's scene is converted, checked against
  * everything that can refuse it, and only then is the scene the renderer holds torn down, so a
  * refused frame leaves that scene (and the 4D states tracking it) as it was. A failure of any
  * step, one that throws included, ends in the `Try` the engines classify with
  * [[FrameBuildFailure]] and report, so that a frame that cannot be built never kills the window
  * or the export. */
object FrameRebuild:

  /** How a rebuild ended: `cleared` is whether the renderer's instances were torn down, which
    * is what the caller's tracked state and its planes depend on. */
  final case class Outcome(result: Try[Unit], cleared: Boolean)

  /** The configuration of the scene `sceneFunction` gives at `t`; the function, the conversion
    * and its validation can all refuse a scene that was valid at the first frame. */
  def configsAt(
    sceneFunction: Float => Scene, t: Float, causticsSettings: CausticsSettings
  ): Try[SceneConverter.SceneConfigs] =
    Try(SceneConverter.convert(sceneFunction(t), causticsSettings))

  /** `precheck`, then `clear`, then `build`, then `configure`, each only if the one before
    * succeeded. `precheck` is pure: it must not touch the renderer. The callers' `build` checks
    * the budget again (`BaseEngine.building`, and the generic path once more): cheap and pure,
    * so left as it is. */
  // ponytail: the budget is estimated up to three times per rebuild (precheck, building, and
  // buildSceneFromConfigs' own building); one estimate passed through would do.
  def run(
    precheck: => Try[Unit], clear: => Unit, build: => Try[Unit], configure: => Unit
  ): Outcome =
    Try(precheck).flatten match
      case Failure(refusal) => Outcome(Failure(refusal), cleared = false)
      case Success(_) =>
        val result = for
          _ <- Try(clear)
          _ <- Try(build).flatten
          _ <- Try(configure)
        yield ()
        Outcome(result, cleared = true)
