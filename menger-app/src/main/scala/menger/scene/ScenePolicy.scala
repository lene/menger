package menger.scene

import scala.util.matching.Regex

/** Which symbols a scene may reference, by full name. The names are resolved by the compiler
  * (see [[SceneVocabularyPhase]]), so spelling does not matter: a renamed import, a type alias, a
  * given or a `${...}` splice all end in the same symbol.
  *
  * Allowed: the manifest's compile surface ([[RestrictedClasspath.CompileSurface]], the one
  * source the agent reads too, msa#28), `scala.math`, the collections (the mutable ones
  * excepted) and the minimum of the standard library that ordinary scenes need. Anything not
  * listed is rejected. [[Denied]] names what must stay rejected whatever is allowed above it.
  *
  * Not a security boundary: the container is. This gives a model a clear rejection at compile
  * time instead of a sandbox failure at run time. */
object ScenePolicy:

  /** Rejected first, so no entry of the allowlist can admit them: the JDK, process control,
    * reflection, threads, console and file I/O, the mutable collections (the issue allows the
    * immutable ones) and `getClass` wherever it is a member of. `java.lang.String` and the
    * compiler's own `java.lang.Object.<init>` are let through by [[Exempt]]. */
  private val Denied: List[String] = List(
    "java", "javax", "jdk", "sun",
    "scala.sys", "scala.reflect", "scala.concurrent", "scala.jdk", "scala.io", "scala.Console",
    "scala.util.Properties", "scala.collection.mutable", "scala.collection.concurrent",
    "scala.collection.convert"
  )

  /** A member name that is denied on any owner (it is `Any`'s, and so everything's). */
  private val DeniedMember = "getClass"

  /** What the compiler or the language needs from the JDK, to the exclusion of the rest of
    * `java.*`: a `String` is a `java.lang.String` and its methods (`length`, `trim`, ...) are the
    * ones a scene calls on a string literal or an interpolated string; every class's constructor
    * calls `java.lang.Object.<init>`. */
  private val Exempt: List[String] = List("java.lang.String", "java.lang.Object.<init>")

  private val ObjectMembers = List(
    "==", "!=", "##", "equals", "hashCode", "toString", "isInstanceOf", "asInstanceOf", "eq", "ne"
  )

  private val AnyOwners = List("scala.Any", "scala.AnyRef", "java.lang.Object")

  /** The members of `scala.package` and `Predef` that name collections and options, plus
    * `println`/`print`: a debugging line in a scene is not a threat (the validator's result
    * does not travel on the scene's output, menger#137), while `scala.Console` itself, which
    * can read the input, stays denied. */
  private val Language: List[String] =
    List("List", "Nil", "Seq", "IndexedSeq", "Vector", "Iterable", "::", "Either", "Left", "Right",
      "Range", "Serializable").map("scala.package." + _) ++
      List("Map", "Set", "String", "ArrowAssoc", "->", "identity", "require", "assert",
        "augmentString", "wrapString", "$conforms", "println", "print").map("scala.Predef." + _) ++
      List("intWrapper", "floatWrapper", "doubleWrapper", "genericWrapArray")
        .map("scala.LowPriorityImplicits." + _)

  private val AllowedPrefixes: List[String] =
    RestrictedClasspath.CompileSurface ++ List(
      "scala.math", "scala.language", "scala.collection", "scala.Option", "scala.Some",
      "scala.None", "scala.Conversion", "scala.ValueOf", "scala.StringContext", "scala.Product",
      "scala.Equals", "scala.Unit", "scala.Any", "scala.AnyVal", "scala.Nothing", "scala.Boolean",
      "scala.Char", "scala.Byte", "scala.Short", "scala.Int", "scala.Long", "scala.Float",
      "scala.Double", "scala.Array", "scala.PartialFunction", "scala.runtime.RichInt",
      "scala.runtime.RichFloat",
      "scala.runtime.RichDouble", "scala.runtime.RichLong", "scala.runtime.RichChar",
      "scala.runtime.RichBoolean", "scala.runtime.RichShort", "scala.runtime.RichByte"
    ) ++ Language

  private val AllowedPatterns: List[Regex] = List("""scala\.(Tuple|Function)\d+(\..*)?""".r)

  private def isUnder(fullName: String, prefix: String): Boolean =
    fullName == prefix || fullName.startsWith(prefix + ".")

  private def memberOf(fullName: String, owners: List[String], members: List[String]): Boolean =
    owners.exists(owner => members.exists(member => fullName == s"$owner.$member"))

  val Description: String =
    s"A scene may use ${RestrictedClasspath.CompileSurface.mkString(", ")}, scala.math and the " +
      "immutable collections only."

  def isAllowed(fullName: String): Boolean =
    if Exempt.exists(isUnder(fullName, _)) then true
    else if fullName.endsWith(s".$DeniedMember") then false
    else if Denied.exists(isUnder(fullName, _)) then false
    else
      memberOf(fullName, AnyOwners, ObjectMembers) ||
        AllowedPrefixes.exists(isUnder(fullName, _)) ||
        AllowedPatterns.exists(_.matches(fullName))
