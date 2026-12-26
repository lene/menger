package menger.engines.scene

import java.nio.file.Files
import java.nio.file.Path

import scala.annotation.tailrec

import menger.dsl.ResourceLimits
import menger.geometry.Ifs4dLevels
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The 4D IFS intersection shaders walk their tree depth-first with a fixed per-thread stack. A
  * node popped at depth d pushes all its children, so the deepest stack the walk reaches is
  * `level * (children - 1) + 1`. A stack below that at the DSL's level ceiling drops whole
  * subtrees without a trace (lene/menger#206). The shader sources are the subject: this suite
  * reads them, since no GPU can show a dropped sub-pixel subtree. The capacity is evaluated from
  * the header's own `IFS4D_STACK_CAPACITY` formula and the argument each shader passes to it, and
  * compared with the worst case written out here.
  */
class Ifs4dTraversalStackSuite extends AnyFlatSpec with Matchers:

  private case class Shader(
    file: String, generatorsName: String, stackMacro: String, countMacro: String
  )

  private val shaders = List(
    Shader("hit_menger4d.cu", "menger4d_generators", "M4D_MAX_STACK", "M4D_GENERATOR_COUNT"),
    Shader("hit_sierpinski4d.cu", "sierpinski4d_generators", "S4D_MAX_STACK",
      "S4D_GENERATOR_COUNT"),
    Shader("hit_hexadecachoron4d.cu", "hexadecachoron4d_generators", "H4D_MAX_STACK",
      "H4D_GENERATOR_COUNT")
  )

  private val nativeDir = "menger-geometry/src/main/native"
  private val header = "include/MengerGeometryData.h"

  private def nativeFile(relative: String): String =
    val candidates = List(Path.of(nativeDir, relative), Path.of("..", nativeDir, relative))
    Files.readString(candidates.find(Files.exists(_)).getOrElse(candidates.head))

  private def withoutComments(source: String): String =
    source.replaceAll("(?s)/\\*.*?\\*/", " ").replaceAll("//[^\\n]*", " ")

  private def shaderCode(shader: Shader): String = withoutComments(nativeFile(s"shaders/${shader.file}"))

  private val StackCapacityCall = """IFS4D_STACK_CAPACITY\((\w+)\)""".r

  private def generatorCount(shader: Shader): Int =
    val declaration = s"""${shader.generatorsName}\\[(\\d+)\\]\\[4\\]""".r
    declaration.findFirstMatchIn(shaderCode(shader)).map(_.group(1).toInt).get

  private def shaderCeiling(): Int =
    """#define\s+IFS4D_MAX_LEVEL\s+(\d+)""".r
      .findFirstMatchIn(withoutComments(nativeFile(header))).map(_.group(1).toInt).get

  private def capacityFormula(): String =
    """#define\s+IFS4D_STACK_CAPACITY\(children\)\s+([^\n]+)""".r
      .findFirstMatchIn(withoutComments(nativeFile(header))).map(_.group(1).trim).get

  private def capacityOf(children: Int): Int =
    evaluate(capacityFormula().replace("IFS4D_MAX_LEVEL", shaderCeiling().toString)
      .replace("children", children.toString))

  /** Integer expressions of numbers, + - * and parentheses, as the capacity formula is written. */
  private def evaluate(expression: String): Int =
    val tokens = """\d+|[-+*()]""".r.findAllIn(expression).toList
    val (value, rest) = sum(tokens)
    withClue(s"unparsed tail of '$expression': ") { rest shouldBe empty }
    value

  private def sum(tokens: List[String]): (Int, List[String]) =
    val (first, rest) = product(tokens)
    sumTail(first, rest)

  @tailrec
  private def sumTail(acc: Int, tokens: List[String]): (Int, List[String]) = tokens match
    case "+" :: rest =>
      val (next, after) = product(rest)
      sumTail(acc + next, after)
    case "-" :: rest =>
      val (next, after) = product(rest)
      sumTail(acc - next, after)
    case _ => (acc, tokens)

  private def product(tokens: List[String]): (Int, List[String]) =
    val (first, rest) = factor(tokens)
    productTail(first, rest)

  @tailrec
  private def productTail(acc: Int, tokens: List[String]): (Int, List[String]) = tokens match
    case "*" :: rest =>
      val (next, after) = factor(rest)
      productTail(acc * next, after)
    case _ => (acc, tokens)

  private def factor(tokens: List[String]): (Int, List[String]) = tokens match
    case "(" :: rest =>
      val (value, after) = sum(rest)
      after match
        case ")" :: remaining => (value, remaining)
        case _ => fail(s"missing ')' in the capacity formula before ${after.mkString(" ")}")
    case number :: rest if number.forall(_.isDigit) => (number.toInt, rest)
    case _ => fail(s"cannot read the capacity formula at ${tokens.mkString(" ")}")

  private def worstCaseDepth(level: Int, children: Int): Int = level * (children - 1) + 1

  private def stackDefinition(shader: Shader): String =
    s"""#define\\s+${shader.stackMacro}\\s+([^\\n]+)""".r
      .findFirstMatchIn(shaderCode(shader)).map(_.group(1).trim).get

  private def stackCapacity(shader: Shader): Int = stackDefinition(shader) match
    case StackCapacityCall(argument) =>
      withClue(s"${shader.stackMacro} must size itself from its own generator count: ") {
        argument shouldBe shader.countMacro
      }
      capacityOf(generatorCount(shader))
    case literal => literal.toInt

  shaders.foreach { shader =>
    s"${shader.file} traversal stack" should "hold the worst case at the DSL's level ceiling" in:
      val needed = worstCaseDepth(ResourceLimits.ifs4dMaxLevel, generatorCount(shader))
      withClue(s"${shader.stackMacro} for ${generatorCount(shader)} generators: ") {
        stackCapacity(shader) should be >= needed
      }

    it should "assert its capacity against the ceiling at compile time" in:
      val assertion = s"""static_assert\\(\\s*${shader.stackMacro}\\s*>=""".r
      assertion.findAllIn(shaderCode(shader)).size shouldBe 1

    it should "name its stack macro only in the definition, the assert and the array" in:
      s"""\\b${shader.stackMacro}\\b""".r.findAllIn(shaderCode(shader)).size shouldBe 3

    it should "not skip a push when the stack is full" in:
      shaderCode(shader) should not include "top +"
  }

  "The header's IFS4D_STACK_CAPACITY" should "give level * (children - 1) + 1" in:
    List(2, 5, 8, 48).foreach { children =>
      capacityOf(children) shouldBe worstCaseDepth(shaderCeiling(), children)
    }

  "The shaders' level ceiling" should "equal the DSL's ifs4dMaxLevel" in:
    shaderCeiling() shouldBe ResourceLimits.ifs4dMaxLevel

  it should "equal the ceiling the renderer enforces" in:
    shaderCeiling() shouldBe Ifs4dLevels.Max
