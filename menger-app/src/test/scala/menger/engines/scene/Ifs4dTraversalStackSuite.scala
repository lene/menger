package menger.engines.scene

import java.nio.file.Files
import java.nio.file.Path

import menger.dsl.ResourceLimits
import menger.geometry.Ifs4dLevels
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The 4D IFS intersection shaders walk their tree depth-first with a fixed per-thread stack. A
  * node popped at depth d pushes all its children, so the deepest stack the walk reaches is
  * `level * (children - 1) + 1`. A stack below that at the DSL's level ceiling drops whole
  * subtrees without a trace (lene/menger#206). The shader sources are the subject: this suite
  * reads them, since no GPU can show a dropped sub-pixel subtree.
  */
class Ifs4dTraversalStackSuite extends AnyFlatSpec with Matchers:

  private case class Shader(file: String, generatorsName: String, stackMacro: String)

  private val shaders = List(
    Shader("hit_menger4d.cu", "menger4d_generators", "M4D_MAX_STACK"),
    Shader("hit_sierpinski4d.cu", "sierpinski4d_generators", "S4D_MAX_STACK"),
    Shader("hit_hexadecachoron4d.cu", "hexadecachoron4d_generators", "H4D_MAX_STACK")
  )

  private val nativeDir = "menger-geometry/src/main/native"

  private def nativeFile(relative: String): String =
    val candidates = List(Path.of(nativeDir, relative), Path.of("..", nativeDir, relative))
    Files.readString(candidates.find(Files.exists(_)).getOrElse(candidates.head))

  private def shaderSource(shader: Shader): String = nativeFile(s"shaders/${shader.file}")

  private val StackCapacityCall = """IFS4D_STACK_CAPACITY\((\w+)\)""".r

  private def generatorCount(shader: Shader): Int =
    val declaration = s"""${shader.generatorsName}\\[(\\d+)\\]\\[4\\]""".r
    declaration.findFirstMatchIn(shaderSource(shader)).map(_.group(1).toInt).get

  private def shaderCeiling(): Int =
    """#define\s+IFS4D_MAX_LEVEL\s+(\d+)""".r
      .findFirstMatchIn(nativeFile("include/MengerGeometryData.h")).map(_.group(1).toInt).get

  private def worstCaseDepth(level: Int, children: Int): Int = level * (children - 1) + 1

  private def stackCapacity(shader: Shader): Int =
    val definition = s"""#define\\s+${shader.stackMacro}\\s+([^\\n]+)""".r
      .findFirstMatchIn(shaderSource(shader)).map(_.group(1).trim).get
    definition match
      case StackCapacityCall(_) => worstCaseDepth(shaderCeiling(), generatorCount(shader))
      case literal => literal.toInt

  shaders.foreach { shader =>
    s"${shader.file} traversal stack" should "hold the worst case at the DSL's level ceiling" in:
      val needed = worstCaseDepth(ResourceLimits.ifs4dMaxLevel, generatorCount(shader))
      withClue(s"${shader.stackMacro} for ${generatorCount(shader)} generators: ") {
        stackCapacity(shader) should be >= needed
      }

    it should "assert its capacity against the ceiling at compile time" in:
      shaderSource(shader).contains(s"static_assert(${shader.stackMacro}") shouldBe true

    it should "not skip a push when the stack is full" in:
      shaderSource(shader).contains(s"<= ${shader.stackMacro}") shouldBe false
  }

  "The shaders' level ceiling" should "equal the DSL's ifs4dMaxLevel" in:
    shaderCeiling() shouldBe ResourceLimits.ifs4dMaxLevel

  it should "equal the ceiling the renderer enforces" in:
    shaderCeiling() shouldBe Ifs4dLevels.Max
