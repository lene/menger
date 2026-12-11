package menger.tools

import java.io.File
import java.nio.file.Files

import scala.sys.process.Process
import scala.sys.process.ProcessLogger

import menger.engines.WindowEvents
import menger.engines.WindowStateFile
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Every producer of the result the scene agent parses, and the window's events and state, held
  * to contracts/process-result.json -- one contract instead of each side encoding its own reading
  * (review 2026-10-14, menger#82, #100). The agent holds its parser to its copy of the file. */
class ProcessContractSuite extends AnyFlatSpec with Matchers:

  private val repoRoot: File =
    Iterator.iterate(new File(sys.props("user.dir")).getAbsoluteFile)(_.getParentFile)
      .takeWhile(_ != null) // scalafix:ok DisableSyntax.null
      .find(d => new File(d, "contracts/process-result.json").isFile)
      .getOrElse(fail("contracts/process-result.json not found above the working directory"))

  private val contract = ujson.read(Files.readString(new File(repoRoot, "contracts/process-result.json").toPath))

  private def conformsToContract(json: String): Unit =
    val result = ujson.read(json).obj
    contract("requiredFields").obj.foreach { (field, kind) =>
      withClue(s"$field in $json") {
        result.contains(field) shouldBe true
        typeOf(result(field)) shouldBe kind.str
      }
    }
    result("schemaVersion").str shouldBe contract("schemaVersion").str
    contract("exitCodes").obj.keySet should contain(result("tag").str)

  private def typeOf(value: ujson.Value): String = value match
    case _: ujson.Str => "string"
    case _: ujson.Arr => "array"
    case _: ujson.Num => "number"
    case _: ujson.Obj => "object"
    case _            => "other"

  "SceneValidator" should "use the contract's schema version and exit codes" in:
    SceneValidator.SchemaVersion shouldBe contract("schemaVersion").str
    SceneValidator.Tag.values.foreach { tag =>
      val wire = upickle.default.write(tag).stripPrefix("\"").stripSuffix("\"")
      withClue(wire) { SceneValidator.exitCodeFor(tag) shouldBe contract("exitCodes")(wire).num.toInt }
    }

  // menger-app's render-lock refusal (`menger.app.Main.refusedResultJson`) writes this same ValidationResult and exits with `exitCodeFor(Refused)`.
  it should "print a result that conforms to the contract" in:
    val refused = SceneValidator.ValidationResult(SceneValidator.Tag.Refused, List("usage"))
    conformsToContract(upickle.default.write(refused))

  // The optional fields are checked by kind when they have a value (an absent one is written as
  // null), so a loadError that is not an object fails here.
  it should "print a loadError that matches the contract's optional field" in:
    val failed = SceneValidator.ValidationResult(
      SceneValidator.Tag.CompileErrors, List("Compilation of 'x.scala' failed"),
      loadError = Some(SceneValidator.LoadFailure("compile_failed",
        List(SceneValidator.LoadFailure.Diagnostic(3, "Found: Int"))))
    )
    val json = upickle.default.write(failed)
    conformsToContract(json)
    val result = ujson.read(json).obj
    contract("optionalFields").obj.foreach { (field, kind) =>
      result.get(field).filter(_ != ujson.Null).foreach(v =>
        withClue(field) { typeOf(v) shouldBe kind.str })
    }
    result("loadError")("kind").str shouldBe "compile_failed"
    result("loadError")("diagnostics")(0)("line").num.toInt shouldBe 3

  private def runScript(script: String, args: String*): (Int, String) =
    val out = new StringBuilder
    val exit = Process(new File(repoRoot, s"docker/scene-validator/$script").getPath +: args)
      .!(ProcessLogger(line => out.append(line).append('\n'), _ => ()))
    (exit, out.toString)

  for script <- List("run-sandboxed.sh", "run-render-window.sh") do
    s"$script" should "refuse a missing scene with the contract's result and exit code" in:
      val args = if script == "run-render-window.sh" then List("--scene", "/nope/x.scala")
                 else List("/nope/x.scala")
      val (exit, stdout) = runScript(script, args*)
      conformsToContract(stdout.trim)
      ujson.read(stdout)("tag").str shouldBe "refused"
      exit shouldBe contract("exitCodes")("refused").num.toInt

  // run-sandboxed.sh holds the validator's output to this table (menger#137).
  "refused-result.sh" should "carry the contract's tag-to-exit-code table" in:
    val line = Files.readAllLines(new File(repoRoot, "docker/scene-validator/refused-result.sh").toPath)
      .toArray.map(_.toString).find(_.startsWith("TAG_EXIT_CODES=")).getOrElse(fail("no TAG_EXIT_CODES"))
    val table = line.stripPrefix("TAG_EXIT_CODES=").stripPrefix("\"").takeWhile(_ != '"')
      .split(" ").map(_.split(":")).map(pair => pair(0) -> pair(1).toInt).toMap
    table shouldBe contract("exitCodes").obj.map((tag, code) => tag -> code.num.toInt).toMap

  "The window's events and state" should "match the contract's kinds and versions" in:
    val events = contract("windowEvents")
    WindowEvents.Kind.values.map(_.wire).toSet shouldBe events("kinds").arr.map(_.str).toSet
    WindowEvents.Version shouldBe events("version").num.toInt
    val line = ujson.read(WindowEvents.line(WindowEvents.Kind.Up, "x")).obj
    line.keySet shouldBe events("fields").obj.keySet
    // Optional fields are written only when they have a value (msa#64).
    val everything = ujson.read(WindowEvents.line(
      WindowEvents.Kind.Reloaded, "x", sceneSha256 = "h", firstFrameFollows = true)).obj
    everything.keySet shouldBe events("fields").obj.keySet ++ events("optionalFields").obj.keySet
    WindowStateFile.SchemaVersion shouldBe contract("windowStateSchemaVersion").str
