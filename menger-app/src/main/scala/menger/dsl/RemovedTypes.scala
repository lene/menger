package menger.dsl

/** What a scene or command line that still names a removed or renamed sponge is told to do
  * instead (lene/menger#202, AD-38). One table for the object type names the CLI parses and the
  * DSL names a scene file compiles against: a removed name is otherwise just "unknown", with no
  * hint that it existed. */
object RemovedTypes:

  private val RemovedIn = "0.10.0"

  private val Reason =
    "the surface-subdivision sponges lacked part of the sponge's surface, AD-38"

  // VolumeRemoving is the value that stayed, TesseractSpongeType its enum: what went is the
  // parameter, not the sponge they chose
  private val ParameterGone =
    "the spongeType parameter is gone, AD-38: the mesh sponge is the only one left"

  // cube-sponge: one GPU instance per whole cube (menger#76 deprecated it, #205 compared it, #210
  // retired it); sponge-recursive-ias is the instanced sponge that stays
  private val InstancedCubes =
    "its instanced cubes drew the walls where two cubes touch, and the mesh sponge draws the " +
      "same sponge exactly, AD-39"

  private val LeaveOutSpongeType = "leave out the spongeType argument"

  private def removed(name: String, todo: String, reason: String = Reason): String =
    s"$name was removed in $RemovedIn ($reason); $todo"

  private def renamed(name: String, newName: String): String =
    s"$name was renamed to $newName in $RemovedIn (AD-38)"

  /** Removed or renamed name -> the message to give for it. */
  val messages: Map[String, String] = Map(
    "sponge-surface" -> removed("sponge-surface", "use sponge"),
    "sponge-2" -> removed("sponge-2", "use sponge"),
    "SurfaceUnfolding" -> removed("SurfaceUnfolding", "use SpongeType.Mesh"),
    "tesseract-sponge-surface" -> removed("tesseract-sponge-surface", "use tesseract-sponge"),
    "tesseract-sponge-2" -> removed("tesseract-sponge-2", "use tesseract-sponge"),
    "n-sponge-surface" -> removed("n-sponge-surface",
      "use n-sponge, which exists only in the DSL (HypercubeSponge), not as a CLI type"),
    "SurfaceSubdividing" -> removed("SurfaceSubdividing",
      s"$LeaveOutSpongeType: the mesh sponge is the only one left"),
    "VolumeRemoving" -> removed("VolumeRemoving", LeaveOutSpongeType, ParameterGone),
    "TesseractSpongeType" -> removed("TesseractSpongeType", LeaveOutSpongeType, ParameterGone),
    "cube-sponge" -> removed("cube-sponge", "use sponge, or sponge-recursive-ias for levels above 5",
      InstancedCubes),
    "CubeSponge" -> removed("CubeSponge",
      "use SpongeType.Mesh, or SpongeType.RecursiveIAS for levels above 5", InstancedCubes),
    "sponge-volume" -> renamed("sponge-volume", "sponge"),
    "tesseract-sponge-volume" -> renamed("tesseract-sponge-volume", "tesseract-sponge"),
    "n-sponge-volume" -> renamed("n-sponge-volume", "n-sponge"),
    "VolumeFilling" -> renamed("VolumeFilling", "SpongeType.Mesh")
  )

  /** The message for an object type name that was removed or renamed (any case). */
  def forObjectType(objectType: String): Option[String] =
    val lower = objectType.toLowerCase
    messages.collectFirst { case (name, message) if name == lower => message }

  /** The message for each removed or renamed DSL name (not an object type name, which is a
    * string a scene cannot misspell into a compile error) that a compiler message mentions, to
    * append to it. */
  def mentionedIn(compilerMessage: String): List[String] =
    messages.toList.sortBy(_._1).collect {
      case (name, message) if !name.contains('-') && compilerMessage.contains(name) => message
    }
