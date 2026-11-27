package menger.spec

/** What a scene or command line that still names a removed sponge is told to use instead
  * (lene/menger#202, AD-38). One table for the object type names the CLI parses and the DSL
  * names a scene file compiles against: a removed name is otherwise just "unknown", with no
  * hint that it existed. */
object RemovedTypes:

  private val RemovedIn = "0.10.0"

  private val Reason =
    "the surface-subdivision sponges lacked part of the sponge's surface, AD-38"

  /** Removed name -> what to use instead. */
  val replacements: Map[String, String] = Map(
    "sponge-surface" -> "sponge-volume",
    "sponge-2" -> "sponge-volume",
    "SurfaceUnfolding" -> "VolumeFilling"
  )

  private def explain(name: String, replacement: String): String =
    s"$name was removed in $RemovedIn ($Reason); use $replacement"

  /** The message for an object type name that was removed (any case). */
  def forObjectType(objectType: String): Option[String] =
    val lower = objectType.toLowerCase
    replacements.collectFirst { case (name, replacement) if name == lower =>
      explain(name, replacement)
    }

  /** The message for each removed DSL name (not an object type name, which is a string a scene
    * cannot misspell into a compile error) that a compiler message mentions, to append to it. */
  def mentionedIn(compilerMessage: String): List[String] =
    replacements.toList.sortBy(_._1).collect {
      case (name, replacement) if !name.contains('-') && compilerMessage.contains(name) =>
        explain(name, replacement)
    }
