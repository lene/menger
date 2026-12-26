package menger.engines

import menger.scene.LoadError

/** The window-title notes of a live reload (usability review 2026-10, session 6, menger#148): a
  * rejected reload and a scene of the other kind used to be only a log line, so the window looked
  * frozen. The notes are the scene agent's wording, shortened to fit a title. */
object ReloadNote:
  val FailedPrefix: String = "reload failed: "
  /** A title is one line; a compiler message or a budget text is cut to this. */
  val MaxReasonLength: Int = 60
  private val Ellipsis = "…"

  def failed(failure: SceneFailure): String = FailedPrefix + shortReason(failure)

  def kindChanged(toAnimated: Boolean): String =
    s"restart to pick up the ${if toAnimated then "animated" else "static"} scene"

  private def shortReason(failure: SceneFailure): String =
    val full = failure match
      case SceneFailure.Load(LoadError.CompileFailed(_, first :: _)) => first.text
      case other                                                     => other.message
    val line = full.linesIterator.map(_.trim).find(_.nonEmpty).getOrElse("")
    if line.length <= MaxReasonLength then line
    else line.take(MaxReasonLength - Ellipsis.length) + Ellipsis

/** A window title: the base with the notes that are set, each after a bar. The scene agent's
  * contained window copies only the first characters of the title, so the notes that matter most
  * come first: the reload note, which says why the window does not change, before the long 4D
  * view state and the transient rendering note. */
object WindowTitle:
  val Separator: String = " | "

  def compose(base: String, notes: Seq[Option[String]]): String =
    base + notes.flatten.map(Separator + _).mkString

  /** The interactive window's title. */
  def interactive(
    base: String, reloadNote: Option[String], state4D: Option[String], rendering: Boolean
  ): String =
    compose(base, List(reloadNote, state4D, Option.when(rendering)(WithPreview.RenderingNote)))

  /** The preview window's title: `status` is its frame, failure and playback text. */
  def preview(
    status: String, reloadNote: Option[String], rendering: Option[String],
    slowFrame: Option[String], state4D: Option[String]
  ): String =
    compose(status, List(reloadNote, rendering, slowFrame, state4D))
