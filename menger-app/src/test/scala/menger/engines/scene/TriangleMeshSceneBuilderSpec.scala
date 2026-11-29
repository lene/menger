package menger.engines.scene

import menger.cli.ObjectSpecParser
import menger.spec.ObjectSpec
import menger.common.Material
import menger.common.ProfilingConfig
import menger.common.Vector
import menger.objects.Cube
import menger.objects.HoleCaps
import menger.spec.ObjectType
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class TriangleMeshSceneBuilderSpec extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  val builder = TriangleMeshSceneBuilder(".")

  // === Compatibility Tests for Sprint 9 Fixes ===

  "TriangleMeshSceneBuilder.isCompatible" should "allow same 4D types with matching projection" in:
    val spec1 = ObjectSpecParser.parse("type=tesseract:rot-xw=45").toOption.get
    val spec2 = ObjectSpecParser.parse("type=tesseract:rot-xw=45").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  it should "allow different 4D types with matching projection parameters" in:
    // Issue 3: Mix different 4D types
    val spec1 = ObjectSpecParser.parse("type=tesseract:rot-xw=45:rot-yw=30").toOption.get
    val spec2 = ObjectSpecParser.parse("type=tesseract-sponge:level=1:rot-xw=45:rot-yw=30").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  // menger#52: each 4D spec is projected with its own parameters.
  it should "allow 4D types with different projection parameters" in:
    val spec1 = ObjectSpecParser.parse("type=tesseract:rot-xw=45").toOption.get
    val spec2 = ObjectSpecParser.parse("type=tesseract-sponge:level=1:rot-xw=30").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  it should "allow mixed 4D and non-4D types (TD-5: each spec gets its own mesh+GAS)" in:
    val spec1 = ObjectSpecParser.parse("type=tesseract").toOption.get
    val spec2 = ObjectSpecParser.parse("type=cube").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  it should "allow cube + sponge (TD-5: distinct triangle-mesh types coexist)" in:
    val spec1 = ObjectSpecParser.parse("type=cube").toOption.get
    val spec2 = ObjectSpecParser.parse("type=sponge:level=1").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  it should "allow multiple cubes" in:
    val spec1 = ObjectSpecParser.parse("type=cube").toOption.get
    val spec2 = ObjectSpecParser.parse("type=cube").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  it should "allow sponges of same level" in:
    val spec1 = ObjectSpecParser.parse("type=sponge:level=2").toOption.get
    val spec2 = ObjectSpecParser.parse("type=sponge:level=2").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  it should "allow sponges of different levels" in:
    val spec1 = ObjectSpecParser.parse("type=sponge:level=1").toOption.get
    val spec2 = ObjectSpecParser.parse("type=sponge:level=2").toOption.get
    builder.isCompatible(spec1, spec2) shouldBe true

  // === ObjectType classification for 4D types ===

  "ObjectType.isProjected4D" should "identify all 4D projected types" in:
    // Issue 1: Rotation detection uses this
    ObjectType.isProjected4D("tesseract") shouldBe true
    ObjectType.isProjected4D("tesseract-sponge") shouldBe true

  it should "not classify non-4D types" in:
    ObjectType.isProjected4D("sphere") shouldBe false
    ObjectType.isProjected4D("cube") shouldBe false
    ObjectType.isProjected4D("sponge") shouldBe false

  // === Validation Tests ===

  "TriangleMeshSceneBuilder.validate" should "accept compatible 4D types" in:
    val specs = List(
      ObjectSpecParser.parse("type=tesseract").toOption.get,
      ObjectSpecParser.parse("type=tesseract-sponge:level=1").toOption.get
    )
    builder.validate(specs, 100) shouldBe Right(())

  it should "accept cube + tesseract (TD-5 resolved: distinct mesh types coexist)" in:
    val specs = List(
      ObjectSpecParser.parse("type=cube").toOption.get,
      ObjectSpecParser.parse("type=tesseract").toOption.get
    )
    builder.validate(specs, 100) shouldBe Right(())

  it should "accept 4D specs with different projection parameters (menger#52)" in:
    val specs = List(
      ObjectSpecParser.parse("type=tesseract:rot-xw=45").toOption.get,
      ObjectSpecParser.parse("type=tesseract-sponge:level=1:rot-xw=30").toOption.get
    )
    builder.validate(specs, 100) shouldBe Right(())

  it should "accept fractional level for sponge-recursive-ias" in:
    val spec = ObjectSpecParser.parse("type=sponge-recursive-ias:level=2.5").toOption.get
    builder.validate(List(spec), 100) shouldBe Right(())

  it should "reject level >= 14 for sponge-recursive-ias" in:
    val spec = ObjectSpecParser.parse("type=sponge-recursive-ias:level=14").toOption.get
    val result = builder.validate(List(spec), 100)
    result shouldBe a[Left[?, ?]]

  // === calculateInstanceCount Tests ===

  "TriangleMeshSceneBuilder.calculateInstanceCount" should "return 2 for fractional sponge-recursive-ias" in:
    val spec = ObjectSpecParser.parse("type=sponge-recursive-ias:level=2.5").toOption.get
    builder.calculateInstanceCount(List(spec)) shouldBe 2L

  it should "return 1 for integer sponge-recursive-ias" in:
    val spec = ObjectSpecParser.parse("type=sponge-recursive-ias:level=2").toOption.get
    builder.calculateInstanceCount(List(spec)) shouldBe 1L

  // The band of the refractive switch (LevelMixing): a plain and a refractive drawing.
  private def bandSponge(level: String) =
    ObjectSpecParser.parse(s"type=sponge:level=$level:material=glass:ior=1.06").toOption.get

  it should "count the plain and the two refractive levels of a fractional sponge in the band" in:
    builder.calculateInstanceCount(List(bandSponge("1.5"))) shouldBe 3L

  it should "count the plain and the refractive drawing of a whole-level sponge in the band" in:
    builder.calculateInstanceCount(List(bandSponge("2"))) shouldBe 2L

  it should "count both sides of a fractional 4D sponge in the band" in:
    val spec = ObjectSpecParser.parse(
      "type=tesseract-sponge:level=1.5:material=glass:ior=1.06").toOption.get
    builder.calculateInstanceCount(List(spec)) shouldBe 4L

  it should "count a fractional sponge above the band as its two levels" in:
    val spec = ObjectSpecParser.parse("type=sponge:level=1.5:material=glass").toOption.get
    builder.calculateInstanceCount(List(spec)) shouldBe 2L

  // What `buildScene` uploads and registers for a sponge in the band: the drawings by role.
  private def drawings(definition: String, mixed: Boolean = true) =
    val spec = ObjectSpecParser.parse(definition).toOption.get
    builder.drawingsOf(spec, MaterialExtractor.extract(spec), mixed)

  private val glass106 = "material=glass:ior=1.06"

  "TriangleMeshSceneBuilder.drawingsOf" should "draw a fractional sponge in the band as three" in:
    val ops = drawings(s"type=sponge:level=1.5:$glass106")
    ops.map(_.role) shouldBe List(
      Some(builder.LevelRole.Plain), Some(builder.LevelRole.Upper), Some(builder.LevelRole.Lower))
    ops.head.material.ior shouldBe LevelMixing.RefractiveIor
    ops.tail.map(_.material.ior) shouldBe List(1.06f, 1.06f)

  it should "draw a whole-level sponge in the band as plain and lower" in:
    val ops = drawings(s"type=sponge:level=2:$glass106")
    ops.map(_.role) shouldBe List(Some(builder.LevelRole.Plain), Some(builder.LevelRole.Lower))
    LevelMixing.isRefractive(ops.head.material) shouldBe false
    LevelMixing.isRefractive(ops.last.material) shouldBe true

  it should "draw a fractional 4D sponge's plain side as level n + 1 and level n's caps" in:
    val ops = drawings(s"type=tesseract-sponge:level=1.5:$glass106")
    ops.map(_.role) shouldBe List(
      Some(builder.LevelRole.Plain), Some(builder.LevelRole.Plain),
      Some(builder.LevelRole.Upper), Some(builder.LevelRole.Lower))
    ops.map(_.isHoleCaps) shouldBe List(false, true, false, false)

  it should "draw a fractional glass sponge outside the band as its two levels, as before" in:
    drawings("type=sponge:level=1.5:material=glass").map(_.role) shouldBe
      List(Some(builder.LevelRole.Upper), Some(builder.LevelRole.Lower))

  it should "draw a sponge that is not mixed as one mesh, with no role" in:
    drawings(s"type=sponge:level=1.5:$glass106", mixed = false).map(_.role) shouldBe List(None)

  it should "draw as many meshes as calculateInstanceCount counts instances" in:
    List(
      s"type=sponge:level=1.5:$glass106", s"type=sponge:level=2:$glass106",
      s"type=tesseract-sponge:level=1.5:$glass106", s"type=tesseract-sponge:level=2:$glass106",
      "type=tesseract-sponge:level=1.5:material=glass", "type=sponge:level=1.5:material=glass",
      "type=sponge:level=1.5:material=matte"
    ).foreach: definition =>
      val spec = ObjectSpecParser.parse(definition).toOption.get
      withClue(definition):
        drawings(definition).size.toLong shouldBe builder.calculateInstanceCount(List(spec))

  // === validate: instance count ===

  "TriangleMeshSceneBuilder.validate" should "reject too many instances" in:
    val specs = List.fill(100)(ObjectSpecParser.parse("type=cube").toOption.get)
    val result = builder.validate(specs, 50)
    result shouldBe a[Left[?, ?]]
    result.left.getOrElse("") should include("Too many")

  // === recursive-IAS fractional levels (menger#55) ===

  // Usability review 2026-09, session 2 (F35 leftover): a fractional recursive-IAS sponge laid
  // the whole coarse level over the fine one at alpha 1 - frac; only its hole caps should fade.
  private val cube = Cube(center = Vector.Zero[3], scale = 1f).toTriangleMesh

  "TriangleMeshSceneBuilder.recursiveIASInstances" should
    "add the fine level on the cube and fade only the coarse level's hole caps" in:
      val instances = TriangleMeshSceneBuilder.recursiveIASInstances(1.25f, cube, Material.Film)
      instances should have size 2
      val (fineLeaf, fineLevel, fineMaterial, fineCoverage) = instances.head
      fineLeaf shouldBe cube
      fineLevel shouldBe 2
      fineMaterial shouldBe Material.Film
      fineCoverage shouldBe 1f
      val (coarseLeaf, coarseLevel, coarseMaterial, coarseCoverage) = instances(1)
      coarseLeaf.vertices.toSeq shouldBe HoleCaps.of(cube).vertices.toSeq
      coarseLevel shouldBe 1
      // menger#56: the caps fade by instance coverage and keep their material, so a refractive
      // material keeps its absorption (scaling alpha could not fade glass or film caps).
      coarseMaterial shouldBe Material.Film
      coarseCoverage shouldBe (0.75f +- 1e-6f)

  it should "add only the plain cube for an integer level" in:
    TriangleMeshSceneBuilder.recursiveIASInstances(2f, cube, Material.Film) shouldBe
      List((cube, 2, Material.Film, 1f))

  "TriangleMeshSceneBuilder.holeCapsCoverage" should "be 1 minus the fractional part" in:
    TriangleMeshSceneBuilder.holeCapsCoverage(1.25f) shouldBe (0.75f +- 1e-6f)
    TriangleMeshSceneBuilder.holeCapsCoverage(2.9f) shouldBe (0.1f +- 1e-5f)
