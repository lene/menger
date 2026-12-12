package menger.tools

import java.nio.file.Files

import scala.jdk.CollectionConverters.IteratorHasAsScala

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import upickle.default.read

class CorpusExporterSuite extends AnyFlatSpec with Matchers:

  // CorpusExporter's own default source dir ("menger-app/src/main/scala/examples/dsl") is
  // relative to the repo root, matching `run / baseDirectory`'s override in build.sbt for
  // `sbt "mengerApp/runMain ..."` invocations. `Test / fork` has no such override, so sbt's
  // working directory for this suite is menger-app/ itself -- one path segment shorter.
  private val TestSourceDir = "src/main/scala/examples/dsl"

  /** Story 3's acceptance criterion, as a literal: the corpus carries exactly these many
    * example scenes. Update deliberately when a scene is added or removed. */
  // + Plinth (menger#156), TesseractToPenteract (menger#162), HexeractTurning (menger#163),
  // SunKeyLight (menger#158), PenteractFold (menger#164), PenteractSpongeBreath (menger#166),
  // DimensionLadder (menger#160), then DimensionLadder moved to examples.dsl.ladder and left the
  // corpus (menger#184), then NarrowFieldOfView (menger#201), then ColouredTesseract and
  // ColouredPenteractSponge (menger#192)
  private val ExpectedSceneCount = 43

  private def freshTempPath(): String =
    val dir = Files.createTempDirectory("corpus-exporter-suite")
    dir.resolve("dsl-corpus.json").toString

  "CorpusExporter.resolveOutputPath" should "default to target/dsl-corpus.json when no args given" in:
    CorpusExporter.resolveOutputPath(Array.empty) shouldBe "target/dsl-corpus.json"

  it should "use the first argument when supplied" in:
    CorpusExporter.resolveOutputPath(Array("some/other/path.json")) shouldBe "some/other/path.json"

  "CorpusExporter.resolveSourceDir" should "default to examples/dsl when no second arg given" in:
    CorpusExporter.resolveSourceDir(Array("out.json")) shouldBe
      "menger-app/src/main/scala/examples/dsl"

  it should "use the second argument when supplied" in:
    CorpusExporter.resolveSourceDir(Array("out.json", "some/other/dir")) shouldBe "some/other/dir"

  "CorpusExporter.run" should "write a valid, versioned JSON corpus at the given path" in:
    val outputPath = freshTempPath()
    val result = CorpusExporter.run(Array(outputPath, TestSourceDir))

    result shouldBe Right(())
    Files.exists(java.nio.file.Paths.get(outputPath)) shouldBe true

    val json = Files.readString(java.nio.file.Paths.get(outputPath))
    val corpus = read[CorpusExporter.CorpusManifest](json)

    corpus.schemaVersion should not be empty
    corpus.scalaVersion shouldBe "3.8.3"
    corpus.optixJniVersion shouldBe "0.5.12"
    corpus.minDriverVersion shouldBe "580.65"

  it should "report a clear, non-empty error and not throw on an unwritable path" in:
    val blockingFile = Files.createTempFile("corpus-exporter-blocker", "")
    try
      val target = blockingFile.resolve("dsl-corpus.json").toString
      val result = CorpusExporter.run(Array(target, TestSourceDir))

      result.isLeft shouldBe true
      result.left.getOrElse("") should include(target)
    finally
      Files.deleteIfExists(blockingFile)

  it should "fail fast with a clear message when the source directory does not exist" in:
    val outputPath = freshTempPath()
    val result = CorpusExporter.run(Array(outputPath, "does/not/exist"))

    result.isLeft shouldBe true
    result.left.getOrElse("") should include("does/not/exist")

  "The generated corpus" should "exclude SceneIndex.scala (a registration index, not a scene)" in:
    val corpus = corpusFor(freshTempPath())
    corpus.scenes.map(_.name) should not contain "SceneIndex"

  it should "list only .scala files directly under the source directory" in:
    val corpus = corpusFor(freshTempPath())
    corpus.scenes.foreach(_.path should endWith(".scala"))

  it should "carry each scene's full source text" in:
    val corpus = corpusFor(freshTempPath())
    val simpleScene = corpus.scenes.find(_.name == "SimpleScene").getOrElse(
      fail("SimpleScene missing from generated corpus")
    )
    simpleScene.source should include("object SimpleScene")

  // Review round 2: this recomputed the expected count with the same listing and the same
  // SceneIndex.scala exclusion the implementation uses, so it passed for any count -- story 3's
  // "exactly 32 example scenes" acceptance criterion was not actually pinned by anything. The
  // literal is the point: adding or losing a corpus scene is a deliberate act that should
  // update this number.
  it should "carry exactly the example scenes story 3 specifies, plus later additions" in:
    val corpus = corpusFor(freshTempPath())
    corpus.scenes should have size ExpectedSceneCount

  it should "carry every scene file currently present in examples/dsl" in:
    val corpus = corpusFor(freshTempPath())
    val expectedCount = java.nio.file.Files.list(
      java.nio.file.Paths.get(TestSourceDir)
    ).iterator().asScala
      .filter(p => Files.isRegularFile(p) && p.getFileName.toString.endsWith(".scala"))
      .count(p => p.getFileName.toString != "SceneIndex.scala")
    corpus.scenes should have size expectedCount

  it should "exclude shared presets under examples/dsl/common (the scan is non-recursive)" in:
    val corpus = corpusFor(freshTempPath())
    corpus.scenes.map(_.path).foreach(_ should not include "common/")

  // menger#115: the corpus is what the scene agent learns from, and a scene it writes stands
  // alone -- an `examples.*` import resolves only inside this repository, so the agent's
  // allowlist rejects it and the prompt had to warn against imitating it.
  it should "carry only self-contained scenes (no imports from examples.*)" in:
    val corpus = corpusFor(freshTempPath())
    val crossImports = corpus.scenes.filter(_.source.linesIterator.exists(
      _.trim.startsWith("import examples.")))
    crossImports.map(_.name) shouldBe empty

  // menger#149: the agent is shown every corpus example in every prompt and imitates it, so each
  // must compile by itself through the same restricted classpath a generated scene gets.
  // CausticsMeshValidation used to need CausticsCanonical from another file ("Not found").
  // menger#135: and each stays inside the scene vocabulary, which the validator enforces on the
  // typed tree: the corpus is what the agent imitates.
  it should "carry only scenes that compile on their own through SceneCompiler" in:
    val corpus = corpusFor(freshTempPath())
    val dir = Files.createTempDirectory("corpus-standalone")
    val failures = corpus.scenes.flatMap: scene =>
      val file = dir.resolve(scene.name + ".scala")
      Files.writeString(file, scene.source)
      menger.scene.SceneCompiler.compile(file.toFile, menger.scene.SceneVocabulary.Enforced)
        .left.toOption.map(err => s"${scene.name}: $err")
    failures shouldBe empty

  private def corpusFor(outputPath: String): CorpusExporter.CorpusManifest =
    CorpusExporter.run(Array(outputPath, TestSourceDir)) shouldBe Right(())
    read[CorpusExporter.CorpusManifest](Files.readString(java.nio.file.Paths.get(outputPath)))
