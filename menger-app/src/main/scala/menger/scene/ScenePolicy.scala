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

  /** Member names that are denied on any owner: `getClass` is `Any`'s, and so everything's;
    * `runtimeClass` is the way from a `ClassTag` to a `java.lang.Class`. */
  private val DeniedMembers = List("getClass", "runtimeClass")

  /** The `Throwable`s a scene may construct: the ones `scala.package` has an alias for, whose
    * `java` classes' constructors are then let through (and nothing else of them). */
  private val ExceptionAliases = List(
    "Throwable", "Exception", "RuntimeException", "IllegalArgumentException",
    "UnsupportedOperationException", "IndexOutOfBoundsException", "NullPointerException",
    "ClassCastException", "NumberFormatException", "ArithmeticException",
    "ArrayIndexOutOfBoundsException", "StringIndexOutOfBoundsException"
  )

  /** What the compiler or the language needs from the JDK and `scala.reflect`, to the exclusion
    * of the rest: a `String` is a `java.lang.String` and its methods (`length`, `trim`, ...) are
    * the ones a scene calls on a string literal or an interpolated string; every class's
    * constructor calls `java.lang.Object.<init>`; an `Array` operation or `String.split` takes
    * an implicit `ClassTag`, which a scene may name and have summoned (its `runtimeClass` is
    * denied above, and so is anything that returns a `java.lang.Class`); and the constructors of
    * the exceptions above (`throw` itself is `<special-ops>.throw`). */
  private val Exempt: List[String] =
    List("java.lang.String", "java.lang.Object.<init>", "scala.reflect.ClassTag",
      "java.util.NoSuchElementException.<init>", "<special-ops>.throw") ++
      ExceptionAliases.map(name => s"java.lang.$name.<init>")

  private val ObjectMembers = List(
    "==", "!=", "##", "equals", "hashCode", "toString", "isInstanceOf", "asInstanceOf", "eq", "ne"
  )

  private val AnyOwners = List("scala.Any", "scala.AnyRef", "java.lang.Object")

  /** The members of `scala.package` and `Predef` that name collections and options, plus
    * `println`/`print`: a debugging line in a scene is not a threat (the validator's result
    * does not travel on the scene's output, menger#137), while `scala.Console` itself, which
    * can read the input, stays denied. */
  private val Language: List[String] =
    (List("List", "Nil", "Seq", "IndexedSeq", "Vector", "Iterable", "Iterator", "::", "Either",
      "Left", "Right", "Range", "Serializable", "BigInt", "BigDecimal", "NoSuchElementException") ++
      ExceptionAliases).map("scala.package." + _) ++
      List("Map", "Set", "String", "ArrowAssoc", "->", "identity", "require", "assert", "???",
        "augmentString", "wrapString", "$conforms", "println", "print").map("scala.Predef." + _) ++
      List("intWrapper", "floatWrapper", "doubleWrapper", "genericWrapArray")
        .map("scala.LowPriorityImplicits." + _)

  private val AllowedPrefixes: List[String] =
    RestrictedClasspath.CompileSurface ++ List(
      "scala.math", "scala.language", "scala.collection", "scala.Option", "scala.Some",
      "scala.None", "scala.Conversion", "scala.ValueOf", "scala.StringContext", "scala.Product",
      "scala.Equals", "scala.Unit", "scala.Any", "scala.AnyVal", "scala.Nothing", "scala.Boolean",
      "scala.Char", "scala.Byte", "scala.Short", "scala.Int", "scala.Long", "scala.Float",
      "scala.Double", "scala.Array", "scala.PartialFunction", "scala.util.Try",
      "scala.util.Success", "scala.util.Failure", "scala.util.Random"
    ) ++ Language

  /** The exception classes themselves, as a type or a name to construct, without their members:
    * `getMessage` and the rest of `java.lang.Throwable` stay out. */
  private val ExactNames: Set[String] =
    (ExceptionAliases.map("java.lang." + _) :+ "java.util.NoSuchElementException").toSet

  private val AllowedPatterns: List[Regex] = List(
    """scala\.runtime\.Arrays(\..*)?""".r,
    """scala\.(Predef|LowPriorityImplicits)\.(\w+ArrayOps|wrap\w*Array)""".r,
    """scala\.(Tuple|Function)\d+(\..*)?""".r,
    """scala\.runtime\.Rich[A-Za-z]+(\..*)?""".r
  )

  private def isUnder(fullName: String, prefix: String): Boolean =
    fullName == prefix || fullName.startsWith(prefix + ".")

  private def memberOf(fullName: String, owners: List[String], members: List[String]): Boolean =
    owners.exists(owner => members.exists(member => fullName == s"$owner.$member"))

  val Description: String =
    s"A scene may use ${RestrictedClasspath.CompileSurface.mkString(", ")}, scala.math and the " +
      "immutable collections only."

  def isAllowed(fullName: String): Boolean =
    if DeniedMembers.exists(member => fullName.endsWith(s".$member")) then false
    else if Exempt.exists(isUnder(fullName, _)) || ExactNames.contains(fullName) then true
    else if Denied.exists(isUnder(fullName, _)) then false
    else
      memberOf(fullName, AnyOwners, ObjectMembers) ||
        AllowedPrefixes.exists(isUnder(fullName, _)) ||
        AllowedPatterns.exists(_.matches(fullName))
