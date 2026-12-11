package menger.tools

import java.nio.file.Files

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import upickle.default.read

class ManifestGeneratorSuite extends AnyFlatSpec with Matchers:

  private def freshTempPath(): String =
    val dir = Files.createTempDirectory("manifest-generator-suite")
    dir.resolve("dsl-manifest.json").toString

  "ManifestGenerator.resolveOutputPath" should "default to target/dsl-manifest.json when no args given" in:
    ManifestGenerator.resolveOutputPath(Array.empty) shouldBe "target/dsl-manifest.json"

  it should "use the first argument when supplied" in:
    ManifestGenerator.resolveOutputPath(Array("some/other/path.json")) shouldBe "some/other/path.json"

  "ManifestGenerator.run" should "write a valid, versioned JSON manifest at the given path" in:
    val outputPath = freshTempPath()
    val result = ManifestGenerator.run(Array(outputPath))

    result shouldBe Right(())
    Files.exists(java.nio.file.Paths.get(outputPath)) shouldBe true

    val json = Files.readString(java.nio.file.Paths.get(outputPath))
    val manifest = read[ManifestGenerator.DslManifest](json)

    manifest.schemaVersion should not be empty
    manifest.scalaVersion shouldBe "3.8.3"
    manifest.optixJniVersion shouldBe "0.5.11"
    manifest.minDriverVersion shouldBe "580.65"

  // Usability review 2026-09 (F28): names, types and defaults alone left the scene agent
  // guessing units and conventions -- it lit every scene from below.
  it should "carry the DSL's conventions and per-field semantics" in:
    val outputPath = freshTempPath()
    ManifestGenerator.run(Array(outputPath)) shouldBe Right(())
    val manifest = read[ManifestGenerator.DslManifest](
      Files.readString(java.nio.file.Paths.get(outputPath))
    )

    manifest.conventions shouldBe DslSemantics.conventions
    val directional = manifest.lights.find(_.name == "Directional").get
    directional.fields.find(_.name == "direction").flatMap(_.description).get should
      include("travels")

  it should "attach every DslSemantics field description to a field that exists" in:
    val outputPath = freshTempPath()
    ManifestGenerator.run(Array(outputPath)) shouldBe Right(())
    val manifest = read[ManifestGenerator.DslManifest](
      Files.readString(java.nio.file.Paths.get(outputPath))
    )
    val allTypes = manifest.objects ++ manifest.lights ++ manifest.sceneComposition ++
      List(manifest.plane, manifest.cameraPath, manifest.renderSettings)
    val described = (for
      t <- allTypes
      f <- t.fields
      if f.description.isDefined
    yield (t.name, f.name)).toSet
    // The (type, field) table, plus the descriptions given by field name on every type that has
    // the field (proceduralType/proceduralScale, menger#81) -- each from a table entry.
    val byFieldName = (for
      t <- allTypes
      f <- t.fields
      if DslSemantics.descriptionOf("<none>", f.name).isDefined
    yield (t.name, f.name)).toSet
    described shouldBe DslSemantics.fieldDescriptions.keySet ++ byFieldName

  // Usability review 2026-09 (T1#3): a manifest that names a field but not its ceiling still
  // lets an agent request an unbounded sponge level or L-system iteration count.
  it should "carry min/max on every field DslSemantics.limitsOf knows about" in:
    val manifest = manifestFor(freshTempPath())
    val sponge = manifest.objects.find(_.name == "Sponge").get
    // Without a literal spongeType, the smaller of the mesh sponges' maxima (Mesh's).
    sponge.fields.find(_.name == "level").get.max shouldBe Some(
      menger.dsl.ResourceLimits.spongeLevel.max.toDouble
    )
    val lsystem = manifest.objects.find(_.name == "LSystem").get
    lsystem.fields.find(_.name == "iterations").get.max shouldBe Some(
      menger.dsl.ResourceLimits.lsystemMaxIterations.toDouble
    )
    val parametricSurface = manifest.objects.find(_.name == "ParametricSurface").get
    parametricSurface.fields.find(_.name == "uSteps").get.min shouldBe Some(1d)

  // Usability review 2026-10, session 3 (F59): one `Sponge.level` limit for every sponge type
  // made the agent clamp a RecursiveIAS level of 5.8 to 5 although the engine accepts [1, 14).
  it should "carry per-spongeType level bounds in limitsBy" in:
    val manifest = manifestFor(freshTempPath())
    def level(typeName: String) =
      manifest.objects.find(_.name == typeName).get.fields.find(_.name == "level").get
    val sponge = level("Sponge").limitsBy.get
    sponge.field shouldBe "spongeType"
    sponge.values("RecursiveIAS") shouldBe ManifestGenerator.BoundsManifest(
      min = Some(menger.dsl.ResourceLimits.recursiveIasMinLevel.toDouble),
      max = Some(menger.dsl.ResourceLimits.recursiveIasMaxLevel.toDouble),
      warnAt = None
    )
    sponge.values("Mesh").max shouldBe Some(
      menger.dsl.ResourceLimits.spongeLevel.max.toDouble
    )
    sponge.values.keySet should not contain "SurfaceUnfolding"
    // Removed (menger#210): not a value any more.
    sponge.values.keySet should not contain "CubeSponge"
    // the sponges of 4D and up have no spongeType any more: one limit, no limitsBy
    level("TesseractSponge").limitsBy shouldBe None
    level("TesseractSponge").max shouldBe Some(
      menger.dsl.ResourceLimits.tesseractSpongeLevel.max.toDouble
    )
    level("HypercubeSponge").limitsBy shouldBe None

  it should "leave limitsBy empty for a field whose limits do not depend on another field" in:
    val manifest = manifestFor(freshTempPath())
    val sphere = manifest.objects.find(_.name == "Sphere").get
    sphere.fields.find(_.name == "size").get.limitsBy shouldBe None

  // F74: the manifest used to say all angles are radians; the 4D rotation fields are degrees.
  it should "state the 4D rotation units as degrees" in:
    val manifest = manifestFor(freshTempPath())
    val units = manifest.conventions.find(_.startsWith("Units:")).get
    units should include ("DEGREES")
    units should include ("rotXW")

  it should "leave min/max as None for a field with no known limit" in:
    val manifest = manifestFor(freshTempPath())
    val sphere = manifest.objects.find(_.name == "Sphere").get
    val sizeField = sphere.fields.find(_.name == "size").get
    sizeField.min shouldBe None
    sizeField.max shouldBe None

  it should "write to target/dsl-manifest.json when no output path is given" in:
    // Review round 2: this used to `deleteIfExists` the real default path before and after,
    // destroying a manifest a developer or the agent workflow had generated and making the
    // suite unsafe to run alongside anything reading it. The path is part of the contract
    // under test, so it still writes there -- but whatever was there is put back.
    val defaultPath = java.nio.file.Paths.get("target/dsl-manifest.json")
    val saved = if Files.exists(defaultPath) then Some(Files.readAllBytes(defaultPath)) else None
    try
      val result = ManifestGenerator.run(Array.empty)
      result shouldBe Right(())
      Files.exists(defaultPath) shouldBe true
    finally
      saved match
        case Some(bytes) => Files.write(defaultPath, bytes)
        case None        => Files.deleteIfExists(defaultPath)

  it should "report a clear, non-empty error and not throw on an unwritable path" in:
    // A regular file cannot be treated as a directory: Files.createDirectories on a path
    // whose parent is an existing plain file fails with an IOException -- deterministic
    // regardless of OS user/permission bits (unlike chmod-based approaches, which no-op
    // for a root-run test process).
    val blockingFile = Files.createTempFile("manifest-generator-blocker", "")
    try
      val target = blockingFile.resolve("dsl-manifest.json").toString
      val result = ManifestGenerator.run(Array(target))

      result.isLeft shouldBe true
      result.left.getOrElse("") should include(target)
    finally
      Files.deleteIfExists(blockingFile)

  "The generated manifest" should "list exactly the 24 SceneObject case classes" in:
    val manifest = manifestFor(freshTempPath())
    manifest.objects.map(_.name).toSet shouldBe Set(
      "Sphere", "Cube", "Sponge", "Tesseract", "TesseractSponge",
      "PentachoronGasket", "ParametricSurface", "Curve", "LSystem",
      // the regular 4D polytopes, usability review 2026-09 (F17)
      "Pentachoron", "Hexadecachoron", "Icositetrachoron", "Hexacosichoron", "Hecatonicosachoron",
      // the n-cube of dimension 4..8 (menger#163)
      "Hypercube",
      // the n-dimensional Menger sponge (menger#166)
      "HypercubeSponge",
      // formerly command-line only (2026-10)
      "Tetrahedron", "Octahedron", "Dodecahedron", "Icosahedron", "Cone",
      "Menger4D", "HexadecachoronGasket",
      // menger#156
      "Cylinder"
    )
    manifest.objects should have size 24

  // menger#156: the agent learns the cylinder's end points, radius and opaque-only material
  // from the manifest alone.
  it should "describe the Cylinder's placement fields and opaque-only material" in:
    val manifest = manifestFor(freshTempPath())
    val cylinder = manifest.objects.find(_.name == "Cylinder").getOrElse(fail("no Cylinder"))
    val fields = cylinder.fields.map(f => f.name -> f).toMap
    for name <- List("p0", "p1", "radius", "size", "rotation", "material") do
      withClue(name) { fields(name).description shouldBe defined }
    fields("radius").description.get should include("size / 2")
    fields("p0").description.get should include("both or neither")
    fields("rotation").description.get should include("Ignored when `p0`/`p1` are given")
    fields("material").description.get should include("opaque")
    manifest.conventions.mkString("\n") should include(SceneValidator.OpaqueOnlyInvariant)

  // CAP-7 ("absence is decidable"): a field typed `menger.dsl.SpongeType` is unusable unless
  // the manifest also says which values that type admits. These are mandatory constructor
  // arguments, so without them the object cannot be constructed from the manifest alone
  // (review round 2).
  it should "enumerate the admissible values of every mandatory-argument enum" in:
    val manifest = manifestFor(freshTempPath())
    val enums = manifest.enums.map(e => e.name -> e.values).toMap
    enums.keySet should not contain "TesseractSpongeType" // removed, AD-38
    enums("SpongeType") should contain allOf ("Mesh", "RecursiveIAS")
    enums("SpongeType") should not contain "SurfaceUnfolding" // removed, AD-38
    enums("SpongeType") should not contain "CubeSponge" // removed, menger#210
    enums("AreaLightShape") should not be empty
    enums("DenoiseMode") should not be empty

  // menger#164: the JVM erases a Scale's singleton dimension, so the manifest renders it as the
  // DSL writes it.
  it should "render the type of the per-axis scale fields" in:
    val manifest = manifestFor(freshTempPath())
    def scaleType(objectName: String): String =
      manifest.objects.find(_.name == objectName).get.fields.find(_.name == "scale").get.`type`
    scaleType("Tesseract") shouldBe "scala.Option<menger.common.Vector.Scale[N]>"
    scaleType("Hypercube") shouldBe "scala.Option<menger.common.Vector.Scale[?]>"

  // menger#166: a sponge has holes, so something inside it stays visible: the `holed` trait.
  it should "mark HypercubeSponge as holed, like the other sponges" in:
    val manifest = manifestFor(freshTempPath())
    def traits(objectName: String): List[String] =
      manifest.objects.find(_.name == objectName).get.traits
    traits("HypercubeSponge") should contain("holed")
    traits("TesseractSponge") should contain("holed")
    traits("Hypercube") should not contain "holed"

  it should "carry the scene-composition types an agent needs to assemble a scene" in:
    val manifest = manifestFor(freshTempPath())
    manifest.sceneComposition.map(_.name) should contain allOf ("Camera", "Scene", "Caustics")

  it should "list exactly the 14 Material presets" in:
    val manifest = manifestFor(freshTempPath())
    manifest.materials.map(_.name).toSet shouldBe Set(
      "Glass", "Water", "Diamond", "GlassDispersive", "DiamondDispersive",
      "Ruby", "Chrome", "Gold", "Copper", "Steel", "Film", "Parchment", "Plastic", "Matte"
    )
    manifest.materials should have size 14

  // lene/menger-scene-agent#66: a metal preset is told apart from another metal by its colour
  // alone, so the manifest carries every preset's colour as [r, g, b, a].
  it should "carry the colour of the Gold preset, read off the preset" in:
    val gold = manifestFor(freshTempPath()).materials.find(_.name == "Gold").get
    gold.color shouldBe List(1.0f, 0.84f, 0.0f, 1.0f)

  it should "carry an RGBA colour for every Material preset" in:
    val manifest = manifestFor(freshTempPath())
    manifest.materials.foreach: material =>
      withClue(s"colour of ${material.name}: ") {
        material.color should have size 4
        material.color.foreach(c => c should (be >= 0.0f and be <= 1.0f))
      }

  it should "list exactly the 4 Light case classes" in:
    val manifest = manifestFor(freshTempPath())
    manifest.lights.map(_.name).toSet shouldBe Set("Directional", "Point", "AreaLight", "Sun")

  it should "list Placement's mode functions" in:
    val manifest = manifestFor(freshTempPath())
    manifest.placement.map(_.name).toSet shouldBe Set("grid", "ring", "spiral", "scatter")

  it should "list Color's presets" in:
    val manifest = manifestFor(freshTempPath())
    manifest.colorPresets.toSet should contain allOf ("White", "Black", "Red", "Green", "Blue", "Gray")

  it should "carry Plane's constructor fields" in:
    val manifest = manifestFor(freshTempPath())
    manifest.plane.name shouldBe "Plane"
    manifest.plane.fields.map(_.name) shouldBe List("axisPosition", "color", "checkered", "material")

  it should "carry CameraPath's constructor fields" in:
    val manifest = manifestFor(freshTempPath())
    manifest.cameraPath.name shouldBe "CameraPath"
    manifest.cameraPath.fields.map(_.name) shouldBe List("positions", "lookAt", "up")

  it should "carry RenderSettings's fields and its Default/HighQuality presets" in:
    val manifest = manifestFor(freshTempPath())
    manifest.renderSettings.name shouldBe "RenderSettings"
    manifest.renderSettings.fields.map(_.name) shouldBe List(
      "transparentShadows", "antialiasing", "aaMaxDepth",
      "aaThreshold", "maxRayDepth", "accumulation", "denoise", "ambient"
    )
    manifest.renderSettingsPresets.toSet shouldBe Set("Default", "HighQuality")

  it should "list the AxisHelper axes (X, Y, Z) planes can be placed on" in:
    val manifest = manifestFor(freshTempPath())
    manifest.planeAxes.toSet shouldBe Set("X", "Y", "Z")

  it should "carry Bezier.cubic among CameraPath's helpers" in:
    val manifest = manifestFor(freshTempPath())
    val cubic = manifest.cameraPathHelpers.find(_.name == "cubic").getOrElse(
      fail("Bezier.cubic missing from generated manifest")
    )
    cubic.parameters.map(_.name) shouldBe List("p0", "p1", "p2", "p3", "t")

  it should "capture Placement.scatter's seed default, not omit it" in:
    val manifest = manifestFor(freshTempPath())
    val scatter = manifest.placement.find(_.name == "scatter").getOrElse(
      fail("Placement.scatter missing from generated manifest")
    )
    val seedParam = scatter.parameters.find(_.name == "seed").getOrElse(
      fail("Placement.scatter's seed parameter missing from generated manifest")
    )
    seedParam.default shouldBe Some("42")

  it should "capture a field's default value rather than omitting it" in:
    val manifest = manifestFor(freshTempPath())
    val sphere = manifest.objects.find(_.name == "Sphere").getOrElse(
      fail("Sphere missing from generated manifest")
    )
    val sizeField = sphere.fields.find(_.name == "size").getOrElse(
      fail("Sphere.size missing from generated manifest")
    )
    sizeField.default shouldBe defined
    sizeField.default.get should include("1.0")

  it should "leave a genuinely required field's default as None" in:
    val manifest = manifestFor(freshTempPath())
    val sponge = manifest.objects.find(_.name == "Sponge").getOrElse(
      fail("Sponge missing from generated manifest")
    )
    val levelField = sponge.fields.find(_.name == "level").getOrElse(
      fail("Sponge.level missing from generated manifest")
    )
    levelField.default shouldBe None

  // Usability review 2026-09, session 2 (F36, msa#15): the agent animated a tesseract sponge
  // to level 3 because only the hard `max` reached the manifest, not the slowness threshold.
  it should "carry warnAt on every field that has a slowness threshold" in:
    val manifest = manifestFor(freshTempPath())
    def level(typeName: String) =
      manifest.objects.find(_.name == typeName).get.fields.find(_.name == "level").get
    level("Sponge").warnAt shouldBe
      Some(menger.dsl.ResourceLimits.spongeLevel.warnAt.toDouble)
    level("TesseractSponge").warnAt shouldBe
      Some(menger.dsl.ResourceLimits.tesseractSpongeLevel.warnAt.toDouble)
    manifest.objects.find(_.name == "Sphere").get.fields.find(_.name == "size").get
      .warnAt shouldBe None

  // Session 2 (F37/F40, msa#14): the proceduralType presets lived only in the agent's prompt.
  it should "describe the procedural presets on every object that has proceduralType" in:
    val manifest = manifestFor(freshTempPath())
    for obj <- manifest.objects do
      val fields = obj.fields.map(f => f.name -> f).toMap
      withClue(obj.name) {
        fields("proceduralType").description.get should
          (include("5 wood") and include("8 xyz_rgb") and include("11 xyz_rgb_local"))
        fields("proceduralScale").description.get should include("1 / size")
      }

  // Session 2: F43 (msa#9) colouring of a 4D object follows the projected position; menger#21
  // texture maps need UVs that 4D objects, edges, cylinders and curves don't have; menger#52
  // each 4D object has its own projection.
  it should "state how 4D objects are coloured, textured and projected" in:
    val conventions = manifestFor(freshTempPath()).conventions.mkString("\n")
    conventions should include("projected 3D position")
    conventions should include("no UV coordinates")
    conventions should include("own `projection`")
    conventions should not include ("must share the same `projection`")

  private def manifestFor(outputPath: String): ManifestGenerator.DslManifest =
    ManifestGenerator.run(Array(outputPath)) shouldBe Right(())
    read[ManifestGenerator.DslManifest](Files.readString(java.nio.file.Paths.get(outputPath)))
