package menger.tools

import java.io.File
import java.nio.file.Files

import menger.dsl.FieldConstraints
import menger.dsl.ProceduralPresets
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers
import upickle.default.write

/** The manifest as the single source the agent derives its vocabulary from (review 2026-10-14,
  * menger#81, #83, #114, msa#28): each section comes from the code that owns it, and its JSON
  * shape changes only with a schemaVersion bump. */
class ManifestContentSuite extends AnyFlatSpec with Matchers:

  private val manifest = ManifestGenerator.buildManifest()

  "proceduralPresets" should "be exactly optix-jni's ProceduralType ids" in:
    val optixIds = io.github.lene.optix.ProceduralType.getClass.getDeclaredMethods.toList
      .filter(m => m.getParameterCount == 0 && m.getReturnType == classOf[Int])
      .map(_.invoke(io.github.lene.optix.ProceduralType))
      .collect { case id: java.lang.Integer => id.intValue }
      .toSet
    manifest.proceduralPresets.map(_.id).toSet shouldBe optixIds
    manifest.proceduralPresets.map(_.name) shouldBe ProceduralPresets.All.map(_.name)

  // The agent's hand list had the first six; Parchment (40% opaque) lets light through too.
  "materials" should "mark the presets that let light through" in:
    manifest.materials.filter(_.transparent).map(_.name).toSet shouldBe
      Set("Glass", "Water", "Diamond", "GlassDispersive", "DiamondDispersive", "Ruby", "Film",
        "Parchment")

  "traits" should "mark holed objects and positioned lights" in:
    manifest.objects.filter(_.traits.contains("holed")).map(_.name).toSet shouldBe
      DslSemantics.holedTypes
    manifest.lights.filter(_.traits.contains("positioned")).map(_.name).toSet shouldBe
      Set("Point", "AreaLight")

  "every bounded field" should "carry its bounds in the manifest" in:
    val types = (manifest.objects ++ manifest.lights ++ manifest.sceneComposition :+
      manifest.renderSettings).map(t => t.name -> t).toMap
    FieldConstraints.fields.foreach { case ((typeName, field), bounds) =>
      withClue(s"$typeName.$field") {
        val f = types.get(typeName).flatMap(_.fields.find(_.name == field))
        f shouldBe defined
        (f.get.min, f.get.max) shouldBe (bounds.min, bounds.max)
      }
    }
    manifest.productCaps.map(c => (c.`type`, c.fields)) shouldBe
      List(("ParametricSurface", List("uSteps", "vSteps")))

  // menger#175: the agent chooses the ambient model from the manifest alone.
  "the ambient model" should "be a RenderSettings field the agent can set, with its choices" in:
    val ambient = manifest.renderSettings.fields.find(_.name == "ambient").get
    ambient.default shouldBe Some("None")
    manifest.enums.find(_.name == "Ambient").map(_.values) shouldBe
      Some(List("Constant", "Occlusion"))
    val occlusion = manifest.sceneComposition.find(_.name == "Occlusion").get
    occlusion.fields.map(f => (f.name, f.default)) shouldBe
      List(("samples", Some("16")), ("radius", Some("Infinity")))
    val bounds = occlusion.fields.map(f => f.name -> (f.min, f.max)).toMap
    bounds("samples") shouldBe (Some(1d), Some(64d))
    bounds("radius")._1 shouldBe Some(0.01d)
    bounds("radius")._2 shouldBe None

  it should "be explained in a convention: what it does, the default, the noise" in:
    val convention = manifest.conventions.find(_.contains("Ambient")).getOrElse(fail("no convention"))
    convention should (include("Ambient.Constant") and include("Ambient.Occlusion") and
      include("radius") and include("grain"))

  // menger#95: the unit of an angle used to be a prose convention; it is read off the field's
  // type now (FieldUnits), so a field retyped Degrees <-> Radians changes it here.
  "angle-valued fields" should "state their unit" in:
    val types = (manifest.objects ++ manifest.sceneComposition).map(t => t.name -> t).toMap
    def unit(typeName: String, field: String): Option[String] =
      types(typeName).fields.find(_.name == field).flatMap(_.unit)
    unit("Projection4DSpec", "rotXW") shouldBe Some("degrees")
    unit("Projection4DSpec", "rotYW") shouldBe Some("degrees")
    unit("Projection4DSpec", "rotZW") shouldBe Some("degrees")
    unit("LSystem", "angleDegrees") shouldBe Some("degrees")
    unit("Camera", "fov") shouldBe Some("degrees")
    unit("Sphere", "rotation") shouldBe Some("radians")
    unit("Transform", "rotation") shouldBe Some("radians")

  // The fitness function for menger#95: a field named like an angle (rot..., ...Angle..., fov)
  // that is a raw Float has no unit, so a new one fails here until it is typed Degrees/Radians.
  it should "include every field whose name says it is an angle" in:
    val angleNamed = """(?i).*(rot|angle|fov).*""".r
    val unitless = (manifest.objects ++ manifest.sceneComposition).flatMap { t =>
      t.fields.collect { case f if angleNamed.matches(f.name) && f.unit.isEmpty =>
        s"${t.name}.${f.name}"
      }
    }
    unitless shouldBe empty

  it should "leave other numeric fields without a unit" in:
    val types = (manifest.objects ++ manifest.sceneComposition).map(t => t.name -> t).toMap
    types("Projection4DSpec").fields.find(_.name == "eyeW").flatMap(_.unit) shouldBe None
    types("Sphere").fields.find(_.name == "size").flatMap(_.unit) shouldBe None

  // menger#162: the nD view of a 4D object is part of the scene composition the agent writes.
  "the nD projection" should "be in the scene composition, with its angles in degrees" in:
    val types = manifest.sceneComposition.map(t => t.name -> t).toMap
    types.keys should contain allOf ("ProjectionSpec", "PlaneRotation", "ProjectionStage")
    types("ProjectionSpec").fields.map(_.name) shouldBe
      List("dimension", "planes", "eye", "screen", "stages")
    types("PlaneRotation").fields.find(_.name == "angle").flatMap(_.unit) shouldBe Some("degrees")
    val dimension = types("ProjectionSpec").fields.find(_.name == "dimension").get
    (dimension.min, dimension.max) shouldBe (Some(4d), Some(8d))

  it should "be explained in the conventions, not denied" in:
    val text = manifest.conventions.mkString(" ")
    text should include ("ProjectionSpec")
    text should include ("x y z w v u t s")
    text should not include "There is no 5D object"

  "compileSurface" should "list packages only, including menger.spec" in:
    manifest.compileSurface.packages should contain allOf ("menger.dsl", "menger.spec")
    manifest.compileSurface.packages shouldBe sorted

  "Caustics" should "call its radius-reduction factor radiusReduction, not alpha" in:
    val fields = manifest.sceneComposition.find(_.name == "Caustics").get.fields.map(_.name)
    fields should contain ("radiusReduction")
    fields should not contain "alpha"

  it should "export its intensity with the range (0, 100]" in:
    val intensity = manifest.sceneComposition.find(_.name == "Caustics").get
      .fields.find(_.name == "intensity").get
    intensity.max shouldBe Some(100d)
    intensity.min.exists(m => m > 0d && m < 1e-30) shouldBe true

  it should "tell the agent that intensity, not photons, brightens the caustics" in:
    val text = manifest.conventions.mkString(" ")
    text should include ("Caustics.intensity")
    text should include ("multiplies the caustic radiance before tone mapping")
    text should include ("saturates to white")
    text should include ("do NOT make the caustics brighter")

  "contentRevision" should "ignore version pins and follow content" in:
    ManifestGenerator.contentRevisionOf(manifest.copy(optixJniVersion = "9.9.9")) shouldBe
      manifest.contentRevision
    ManifestGenerator.contentRevisionOf(manifest.copy(conventions = Nil)) should not be
      manifest.contentRevision

  // The manifest's JSON shape (every key path) is pinned with the schemaVersion that describes
  // it, so a shape change without a version bump fails here. After a deliberate change: bump
  // SchemaVersion, then UPDATE_MANIFEST_SHAPE=1 sbt "mengerApp/testOnly *ManifestContentSuite".
  "schemaVersion" should "change whenever the manifest's shape changes" in:
    val shapeFile = new File(sys.props("user.dir"), "src/test/resources/manifest-shape.txt")
    val current =
      (ManifestGenerator.SchemaVersion :: keyPathsSorted(ujson.read(write(manifest)))).mkString("\n")
    if sys.env.contains("UPDATE_MANIFEST_SHAPE") then Files.writeString(shapeFile.toPath, current + "\n")
    val pinned = Files.readString(shapeFile.toPath).trim
    val pinnedVersion = pinned.linesIterator.next()
    withClue(s"manifest shape pinned for $pinnedVersion differs; bump SchemaVersion and re-pin: ") {
      current shouldBe pinned
    }

  private def keyPaths(value: ujson.Value, prefix: String = ""): List[String] = value match
    case o: ujson.Obj => o.value.toList.flatMap((k, v) => (prefix + k) :: keyPaths(v, prefix + k + "."))
    case a: ujson.Arr => a.value.toList.flatMap(keyPaths(_, prefix)).distinct
    case _            => Nil
  private def keyPathsSorted(value: ujson.Value): List[String] = keyPaths(value).distinct.sorted
