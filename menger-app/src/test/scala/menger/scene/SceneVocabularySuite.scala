package menger.scene

import java.io.File
import java.nio.file.Files

import dotty.tools.dotc.util.NoSourcePosition
import menger.tools.SceneValidator
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#135: the symbols a scene references are held to [[ScenePolicy]] on the typed tree, so
  * what the agent's text check can only list spellings of is rejected by name resolution. The
  * snippets of the first two tables are the agent's own (`tests/test_gauntlet_allowlist.py`:
  * `HOSTILE_SNIPPETS`, `HIDDEN_REFERENCES`); the third lists what text matching misses. */
class SceneVocabularySuite extends AnyFlatSpec with Matchers:

  private val Header = "import menger.dsl._\nobject HostileScene:\n"

  /** The line of the first statement of the object body in [[Header]]. */
  private val FirstBodyLine = 3

  private def sceneFile(source: String): File =
    val file = Files.createTempFile("menger-vocabulary-", ".scala").toFile
    file.deleteOnExit()
    Files.writeString(file.toPath, source)
    file

  private def hostile(snippet: String): File =
    sceneFile(Header + snippet.linesIterator.map("  " + _).mkString("\n") + "\n")

  private def diagnosticsOf(file: File): List[LoadError.Diagnostic] =
    SceneCompiler.compile(file, SceneVocabulary.Enforced) match
      case Left(LoadError.CompileFailed(_, diagnostics)) => diagnostics
      case other => fail(s"expected a compile failure, got $other")

  private def rejectionsOf(snippet: String): List[LoadError.Diagnostic] =
    diagnosticsOf(hostile(snippet))

  private val AgentHostileSnippets: List[(String, String)] = List(
    "import scala.sys.process.*" -> "scala.sys.process",
    "import scala.sys.process.{given, *}" -> "scala.sys.process",
    "import java.lang.Runtime as R" -> "java.lang.Runtime",
    "import menger.dsl.*, java.io.File" -> "java.io.File",
    "import _root_.java.net.URL" -> "java.net.URL",
    "import scala.sys.process.given" -> "scala.sys.process",
    "import scala.sys.process.`*`" -> "scala.sys.process",
    "val p = scala.sys.process.stringToProcess(\"ls\")" -> "scala.sys.process",
    "val r = _root_.java.lang.Runtime.getRuntime" -> "java.lang.Runtime",
    "val e = System.getenv(\"HOME\")" -> "java.lang.System",
    "val r = Runtime.getRuntime" -> "java.lang.Runtime",
    "val p = ProcessBuilder(\"ls\")" -> "java.lang.ProcessBuilder",
    "val c = Class.forName(\"x\")" -> "java.lang.Class",
    "sys.exit(1)" -> "scala.sys",
    "val t = Thread(() => ())" -> "java.lang.Thread",
    "val l = getClass.getClassLoader" -> "getClass"
  )

  private val AgentHiddenReferences: List[(String, String, String)] = List(
    ("interpolated splice", "val k = s\"${System.getenv(\"KEY\")}\"", "java.lang.System"),
    ("brace inside splice string", "val k = s\"${ \"}\" + System.getenv(\"KEY\") }\"",
      "java.lang.System"),
    ("splice inside splice", "val k = s\"${ s\"${System.getenv(\"KEY\")}\" }\"",
      "java.lang.System"),
    ("triple-quoted splice", "val k = s\"\"\"${System.getenv(\"KEY\")}\"\"\"", "java.lang.System"),
    ("member getClass", "val l = this.getClass.getClassLoader", "getClass"),
    ("spaced dots", "val f = java . nio . file . Files . readString(null)", "java.nio.file.Files"),
    ("comment between segments", "val f = java/**/.nio.file.Files.readString(null)",
      "java.nio.file.Files"),
    ("dot on the next line", "val f = java\n    .nio.file.Files.readString(null)",
      "java.nio.file.Files")
  )

  /** What a text match cannot see, each ending in a symbol the policy names. */
  private val EvasionsOfTextMatching: List[(String, String, String)] = List(
    ("renamed import chained through export",
      "object Hole:\n  import java.lang.System as S\n  export S.getenv as secret\n" +
        "val e = Hole.secret(\"HOME\")", "java.lang.System"),
    ("export of a member of a JDK object",
      "object Hole:\n  export java.lang.System.getenv as secret\nval e = Hole.secret(\"HOME\")",
      "java.lang.System.getenv"),
    ("type alias", "type F = java.io.File\nval f = new F(\"x\")", "java.io.File"),
    ("given instance", "given java.io.File = new java.io.File(\"x\")", "java.io.File"),
    ("given conversion", "given Conversion[String, java.net.URL] = s => java.net.URI(s).toURL",
      "java.net.URL"),
    ("backticked package", "val s = `java`.net.Socket(\"1.1.1.1\", 53)", "java.net.Socket"),
    ("backticked scala package", "val p = `scala`.sys.process.stringToProcess(\"ls\")",
      "scala.sys.process"),
    ("backticked import", "import `scala`.sys.process.*", "scala.sys.process"),
    ("reading standard input", "val in = Console.in", "scala.Console"),
    ("a member call on a value", "val l = Sphere().getClass", "getClass"),
    ("classOf", "val c = classOf[String]", "scala.Predef.classOf"),
    ("reflection", "val m = scala.reflect.classTag[String]", "scala.reflect"),
    ("a thread through concurrent", "val f = scala.concurrent.Future.unit", "scala.concurrent"),
    ("a mutable collection", "val b = scala.collection.mutable.ArrayBuffer(1)",
      "scala.collection.mutable"),
    ("a thrown JDK exception", "def f(): Nothing = throw new java.io.IOException(\"x\")",
      "java.io.IOException"),
    ("the class of a ClassTag", "val c = scala.reflect.ClassTag.Int.runtimeClass",
      "runtimeClass"),
    ("a class returned through a ClassTag", "val c = scala.reflect.ClassTag(Class.forName(\"x\"))",
      "java.lang.Class"),
    ("a hostile argument of a transparent inline call",
      "transparent inline def f(x: String) = 1\nval n = f(System.getenv(\"HOME\"))",
      "java.lang.System")
  )

  "SceneCompiler with the vocabulary enforced" should "reject the agent's hostile snippets" in:
    AgentHostileSnippets.foreach: (snippet, symbol) =>
      withClue(snippet) {
        val messages = rejectionsOf(snippet).map(_.message)
        messages.exists(_.contains(symbol)) shouldBe true
      }

  it should "reject each reference the agent's text check once missed" in:
    AgentHiddenReferences.foreach: (label, snippet, symbol) =>
      withClue(label) {
        val rejections = rejectionsOf(snippet)
        rejections.map(_.message).exists(_.contains(symbol)) shouldBe true
        rejections.flatMap(_.line).forall(_ >= FirstBodyLine) shouldBe true
      }

  it should "reject each evasion a text match cannot see, naming the symbol" in:
    EvasionsOfTextMatching.foreach: (label, snippet, symbol) =>
      withClue(label) {
        rejectionsOf(snippet).map(_.message).exists(_.contains(symbol)) shouldBe true
      }

  it should "report the line of the reference" in:
    val source = Header + "  val fine = 1\n  val e = System.getenv(\"HOME\")\n"
    val rejection = diagnosticsOf(sceneFile(source)).find(_.message.contains("java.lang.System"))
    rejection.flatMap(_.line) shouldBe Some(FirstBodyLine + 1)

  it should "report the line of a splice, not of the string's start" in:
    val source = Header + "  val a = 1\n  val k = s\"${System.getenv(\"K\")}\"\n"
    diagnosticsOf(sceneFile(source)).flatMap(_.line).distinct shouldBe List(FirstBodyLine + 1)

  it should "name the allowed vocabulary in the message" in:
    rejectionsOf("val e = System.getenv(\"HOME\")").map(_.message) should contain(
      s"java.lang.System.getenv is not allowed in a scene. ${ScenePolicy.Description}"
    )

  it should "allow what an ordinary scene uses" in:
    val file = sceneFile(
      """import scala.math._
        |import menger.dsl._
        |object OrdinaryScene:
        |  case class Ring(count: Int, label: String)
        |  val ring = Ring(3, "ring")
        |  val wider = ring.copy(count = 4)
        |  val radii = Map("inner" -> 1f, "outer" -> 2f)
        |  val angles = for i <- 0 until wider.count yield i * 2f * Pi.toFloat / wider.count
        |  val title = s"${wider.label} of ${wider.count}: $radii"
        |  val height = math.sin(angles.sum.toDouble).toFloat * radii("outer") / 2f - 1f
        |  val scene: Scene = Scene(
        |    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
        |    objects = angles.toList.map(a => Sphere(pos = Vec3(cos(a).toFloat, height, 0f))),
        |    lights = List()
        |  )
        |""".stripMargin
    )
    SceneCompiler.compile(file, SceneVocabulary.Enforced) shouldBe a[Right[?, ?]]

  it should "allow the harmless parts of the standard library a scene may reach for" in:
    val file = sceneFile(
      """import scala.reflect.ClassTag
        |import scala.util.{Failure, Random, Success, Try}
        |import menger.dsl._
        |object HarmlessScene:
        |  val digits = Iterator.from(1).take(3).toList
        |  val sum = BigDecimal("1.5") + BigDecimal(2) + BigInt(3).toInt
        |  val parsed = Try("12".toInt) match
        |    case Success(n) => n
        |    case Failure(_) => 0
        |  val jitter = Random(7).nextFloat()
        |  def later: Int = ???
        |  def positive(n: Int): Int =
        |    if n < 0 then throw IllegalArgumentException("negative") else n
        |  def broken(): Nothing = throw new RuntimeException("broken")
        |  def unsupported(): Nothing = throw UnsupportedOperationException("no")
        |  val doubled = Array(1, 2, 3).map(_ * 2)
        |  val parts = "a,b,c".split(",")
        |  def filled[T: ClassTag](n: Int): Array[T] = new Array[T](n)
        |  val floats = filled[Float](3)
        |  val scene: Scene = Scene(
        |    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
        |    objects = List(Sphere()),
        |    lights = List()
        |  )
        |""".stripMargin
    )
    SceneCompiler.compile(file, SceneVocabulary.Enforced) shouldBe a[Right[?, ?]]

  it should "name a rejected throw as throw, not as the compiler's special operation" in:
    val violation = SceneVocabularyPhase.Violation("<special-ops>.throw", NoSourcePosition)
    violation.message should startWith("throw is not allowed in a scene")

  it should "leave a type error as the compiler's own error" in:
    val diagnostics = diagnosticsOf(sceneFile(Header + "  val n: Int = \"text\"\n"))
    diagnostics.map(_.message).exists(_.contains("is not allowed in a scene")) shouldBe false

  "SceneCompiler with the vocabulary unchecked" should "still compile a scene that uses the JDK" in:
    SceneCompiler.compile(hostile("val e = System.getenv(\"HOME\")")) shouldBe a[Right[?, ?]]

  "SceneVocabulary.fromEnvironment" should "enforce unless the operator switches it off" in:
    val switch = SceneVocabulary.SwitchVariable
    SceneVocabulary.fromEnvironment(Map.empty) shouldBe SceneVocabulary.Enforced
    SceneVocabulary.fromEnvironment(Map(switch -> "on")) shouldBe SceneVocabulary.Enforced
    SceneVocabulary.fromEnvironment(Map(switch -> "off")) shouldBe SceneVocabulary.Unchecked

  "SceneVocabulary.ofWindow" should "enforce only when the launcher asks for it" in:
    val switch = SceneVocabulary.SwitchVariable
    SceneVocabulary.ofWindow(Map.empty) shouldBe SceneVocabulary.Unchecked
    SceneVocabulary.ofWindow(Map(switch -> "off")) shouldBe SceneVocabulary.Unchecked
    SceneVocabulary.ofWindow(Map(switch -> "on")) shouldBe SceneVocabulary.Enforced

  "SceneLoader" should "reject a scene outside the vocabulary when it is enforced" in:
    val file = hostile("val e = System.getenv(\"HOME\")")
    SceneLoader.load(file.getPath, SceneVocabulary.Enforced) match
      case Left(LoadError.CompileFailed(_, diagnostics)) =>
        diagnostics.map(_.message).mkString should include("is not allowed in a scene")
      case other => fail(s"expected a compile failure, got $other")

  "SceneValidator" should "report a reference outside the vocabulary as compile-errors" in:
    val result = SceneValidator.validate(hostile("val e = System.getenv(\"HOME\")"))
    result.tag shouldBe SceneValidator.Tag.CompileErrors
    val diagnostics = result.loadError.map(_.diagnostics).getOrElse(Nil)
    diagnostics.map(d => d.line -> d.message.contains("java.lang.System")) should contain(
      FirstBodyLine -> true
    )
