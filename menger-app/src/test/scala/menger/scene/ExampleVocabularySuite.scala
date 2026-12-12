package menger.scene

import java.io.File

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#135: every example scene that compiles by itself stays inside the scene vocabulary.
  * `ExampleScenesSuite` loads the examples by class name, which never compiles them, so it
  * cannot say. The scenes the agent imitates are held to it by `CorpusExporterSuite`; this holds
  * the rest of `examples/dsl`. */
class ExampleVocabularySuite extends AnyFlatSpec with Matchers:

  private val ExamplesDir = new File("src/main/scala/examples/dsl")

  /** Skipped, because they name each other and compile only together: the dimension ladder's
    * files (the `ladder` directory), and `SceneIndex`, which registers every scene by name. */
  private val CrossFileDirectories = Set("ladder")
  private val CrossFileFiles = Set("SceneIndex.scala")

  /** A guard against the scan finding nothing (a moved directory): 46 files compiled by
    * themselves when this was written. */
  private val MinimumStandaloneExamples = 40

  private def scalaFiles(dir: File): List[File] =
    Option(dir.listFiles()).toList.flatten.sortBy(_.getName).flatMap: entry =>
      if entry.isDirectory then
        if CrossFileDirectories.contains(entry.getName) then Nil else scalaFiles(entry)
      else if entry.getName.endsWith(".scala") && !CrossFileFiles.contains(entry.getName) then
        List(entry)
      else Nil

  "The example scenes that compile by themselves" should "stay inside the scene vocabulary" in:
    val files = scalaFiles(ExamplesDir)
    files.size should be >= MinimumStandaloneExamples
    val failures = files.flatMap: file =>
      SceneCompiler.compile(file, SceneVocabulary.Enforced).left.toOption
        .map(error => s"${file.getName}: ${error.message}")
    failures shouldBe empty
