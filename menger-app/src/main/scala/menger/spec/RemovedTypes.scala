package menger.spec

/** What a scene or command line that still names a removed sponge is told to do instead
  * (lene/menger#202, AD-38). One table for the object type names the CLI parses and the DSL
  * names a scene file compiles against: a removed name is otherwise just "unknown", with no
  * hint that it existed. */
object RemovedTypes:

  private val RemovedIn = "0.10.0"

  private val Reason =
    "the surface-subdivision sponges lacked part of the sponge's surface, AD-38"

  private val LeaveOutSpongeType =
    "leave out the spongeType argument: the volume sponge is the only one left"

  /** Removed name -> what to do instead. */
  val advice: Map[String, String] = Map(
    "sponge-surface" -> "use sponge-volume",
    "sponge-2" -> "use sponge-volume",
    "SurfaceUnfolding" -> "use VolumeFilling",
    "tesseract-sponge-surface" -> "use tesseract-sponge-volume",
    "tesseract-sponge-2" -> "use tesseract-sponge-volume",
    "n-sponge-surface" -> "use n-sponge-volume",
    "SurfaceSubdividing" -> LeaveOutSpongeType,
    "VolumeRemoving" -> LeaveOutSpongeType,
    "TesseractSpongeType" -> LeaveOutSpongeType
  )

  private def explain(name: String, todo: String): String =
    s"$name was removed in $RemovedIn ($Reason); $todo"

  /** The message for an object type name that was removed (any case). */
  def forObjectType(objectType: String): Option[String] =
    val lower = objectType.toLowerCase
    advice.collectFirst { case (name, todo) if name == lower => explain(name, todo) }

  /** The message for each removed DSL name (not an object type name, which is a string a scene
    * cannot misspell into a compile error) that a compiler message mentions, to append to it. */
  def mentionedIn(compilerMessage: String): List[String] =
    advice.toList.sortBy(_._1).collect {
      case (name, todo) if !name.contains('-') && compilerMessage.contains(name) =>
        explain(name, todo)
    }
