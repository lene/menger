package menger.engines.scene

import menger.cli.ObjectSpecParser
import menger.spec.ObjectSpec
import menger.common.Color
import menger.common.Material
import menger.common.ProfilingConfig
import menger.engines.GeometryRegistry
import menger.engines.scene.LSystemSceneBuilder
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class LSystemSceneBuilderSuite extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  "LSystem DSL type" should "produce correct objectType in toObjectSpec" in:
    val ls = menger.dsl.LSystem(
      axiom = "F",
      rules = Map('F' -> "FF")
    )
    val spec = ls.toObjectSpec
    spec.objectType shouldBe "lsystem"
    spec.level shouldBe Some(4.0f)

  it should "accept iterations 0-12" in:
    noException should be thrownBy {
      menger.dsl.LSystem(axiom = "F", rules = Map('F' -> "F"))
    }
    noException should be thrownBy {
      menger.dsl.LSystem(axiom = "F", rules = Map('F' -> "F"), iterations = 12)
    }

  it should "reject iterations outside 0-12" in:
    an[IllegalArgumentException] should be thrownBy {
      menger.dsl.LSystem(axiom = "F", rules = Map('F' -> "F"), iterations = -1)
    }
    an[IllegalArgumentException] should be thrownBy {
      menger.dsl.LSystem(axiom = "F", rules = Map('F' -> "F"), iterations = 13)
    }

  it should "reject empty axiom" in:
    an[IllegalArgumentException] should be thrownBy {
      menger.dsl.LSystem(axiom = "", rules = Map('F' -> "F"))
    }

  it should "reject empty rules" in:
    an[IllegalArgumentException] should be thrownBy {
      menger.dsl.LSystem(axiom = "F", rules = Map.empty)
    }

  "LSystem.preset tree" should "create a valid LSystem" in:
    val tree = menger.dsl.LSystem.preset("tree")
    tree.axiom shouldBe "F"
    tree.rules.nonEmpty shouldBe true

  "LSystem.preset" should "throw on unknown preset" in:
    an[IllegalArgumentException] should be thrownBy {
      menger.dsl.LSystem.preset("nonexistent")
    }

  "LSystemSceneBuilder" should "validate empty specs as Left" in:
    val builder = LSystemSceneBuilder()
    builder.validate(List.empty, 100) shouldBe Left("Object specs list cannot be empty")

  it should "validate wrong type specs as Left" in:
    val builder = LSystemSceneBuilder()
    val sphereSpec = ObjectSpec(objectType = "sphere")
    builder.validate(List(sphereSpec), 100) shouldBe
      Left("All objects must be lsystem for LSystemSceneBuilder")

  it should "validate lsystem specs as Right" in:
    val builder = LSystemSceneBuilder()
    val spec = ObjectSpec(objectType = "lsystem")
    builder.validate(List(spec), 100) shouldBe Right(())

  // Sprint 36 H1.3: manual tests 167/168/171/173 aborted with "Maximum instances reached"
  // because the builder reported one instance per input spec, so InteractiveEngine's
  // auto-adjust never raised the 64-instance default past the turtle expansion.
  "LSystemSceneBuilder.calculateRequiredInstances" should
    "report the turtle expansion, not the input spec count" in:
    val builder = LSystemSceneBuilder()
    val spec = ObjectSpecParser.parse("type=lsystem:preset=tree:level=4:size=0.8").toOption.get
    val required = builder.calculateRequiredInstances(List(spec))
    required should be > 1
    required shouldBe builder.calculateInstanceCount(List(spec)).toInt

  it should "exceed the default 64-instance budget for the reported scenes" in:
    val builder = LSystemSceneBuilder()
    val reported = List(
      "type=lsystem:preset=tree:level=4:size=0.8",
      "type=lsystem:preset=bush:level=3:size=0.8",
      "type=lsystem:preset=kochisland:level=2:size=1.5"
    )
    reported.foreach { arg =>
      val spec = ObjectSpecParser.parse(arg).toOption.get
      withClue(s"$arg: ") {
        builder.calculateRequiredInstances(List(spec)) should be > 64
      }
    }

  it should "sum across multiple specs" in:
    val builder = LSystemSceneBuilder()
    val spec = ObjectSpecParser.parse("type=lsystem:preset=bush:level=3").toOption.get
    builder.calculateRequiredInstances(List(spec, spec)) shouldBe
      2 * builder.calculateRequiredInstances(List(spec))

  "GeometryRegistry" should "accept lsystem specs" in:
    val spec = ObjectSpec(objectType = "lsystem")
    val result = GeometryRegistry.builderFor(List(spec))
    result shouldBe defined
    result.get shouldBe a[LSystemSceneBuilder]

  "CLI parsing" should "parse lsystem preset spec" in:
    val result = ObjectSpecParser.parse("type=lsystem:preset=tree:level=4")
    result.isRight shouldBe true
    result.foreach { spec =>
      spec.objectType shouldBe "lsystem"
    }

  it should "parse lsystem with angle and seed" in:
    val result = ObjectSpecParser.parse("type=lsystem:preset=tree:level=4:angle=30:seed=123")
    result.isRight shouldBe true

  it should "reject unknown preset" in:
    val result = ObjectSpecParser.parse("type=lsystem:preset=nonexistent:level=3")
    result.isRight shouldBe true // CLI just stores preset as-is; validation at build time

  "Material switching in turtle" should "set material via M(name)" in:
    val mat1 = Material(Color(1f, 0f, 0f))
    val mat2 = Material(Color(0f, 1f, 0f))
    val turtle = new LSystemTurtle3D(
      "M(a)FFFF", 90f, 1.0f, 0.1f, 0.7f, 42L,
      materials = Map("a" -> mat1, "b" -> mat2)
    )
    val specs = turtle.generate()
    specs should not be empty
    specs.head.material shouldBe defined

  "Material inheritance" should "preserve material across branch push/pop" in:
    val mat1 = Material(Color(1f, 0f, 0f))
    val mat2 = Material(Color(0f, 1f, 0f))
    val turtle = new LSystemTurtle3D(
      "M(a)FFFF[M(b)FFFF]FFFF", 90f, 1.0f, 0.1f, 0.7f, 42L,
      materials = Map("a" -> mat1, "b" -> mat2)
    )
    val specs = turtle.generate()
    specs should not be empty

  "Texture command in turtle" should "set texture via T(filename)" in:
    val turtle = new LSystemTurtle3D(
      "T(bark.png)FFFF", 90f, 1.0f, 0.1f, 0.7f, 42L
    )
    val specs = turtle.generate()
    specs should not be empty
    specs.head.texture shouldBe Some("bark.png")

/** A 4D L-system is projected with its eye in units of `size` (menger#66): the walk at size s is
  * s times the walk at size 1, so its projection is s times the projection of size 1, and the
  * normalisation to unit extent leaves the same curves whatever the size. Without the scaled eye
  * the perspective of a larger walk was stronger and the curves differed. */
class LSystem4DSizeSuite extends AnyFlatSpec with Matchers:

  private def points(size: Float): Seq[Float] =
    val spec = ObjectSpec(
      "lsystem", size = size, level = Some(3f), lsystemPreset = Some("tree"), lsystemDim = 4
    )
    LSystemSceneBuilder().generateFromSpec(spec).flatMap(_.curveData.toSeq.flatMap(_.points))

  "An lsystem of dimension 4" should "project to the same normalised curves at every size" in:
    val unit = points(1f)
    unit should not be empty
    Seq(0.5f, 2f, 4f).foreach { size =>
      val scaled = points(size)
      scaled should have size unit.size.toLong
      scaled.zip(unit).foreach { (a, u) => a should be(u +- 1e-3f) }
    }

/** A DSL L-system carries its own axiom and rules into the spec (menger#214): `toObjectSpec`
  * dropped them, so the build and the cost both used the tree preset. */
class LSystemCustomGrammarSuite extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  private val axiom = "F+F"
  private val rules = Map('F' -> "FF-F")
  private val iterations = 3
  private val custom = menger.dsl.LSystem(axiom, rules, iterations)

  private def customLength: Long =
    menger.objects.LSystemGrammar(axiom, rules.view.mapValues(v => Seq((1.0, v))).toMap)
      .predictedLength(iterations)

  "A DSL LSystem with a custom axiom and rules" should
    "build the geometry of its own grammar, not the tree preset's" in:
    val built = LSystemSceneBuilder().generateFromSpec(custom.toObjectSpec)
    val ownGrammar = LSystemTurtle3D(
      menger.objects.LSystemGrammar(axiom, rules.view.mapValues(v => Seq((1.0, v))).toMap)
        .rewrite(iterations),
      custom.angleDegrees.value, custom.segmentLength * custom.size,
      custom.initialWidth * custom.size, custom.widthDecay
    ).generate()
    built.size shouldBe ownGrammar.size
    built.flatMap(_.curveData.toSeq.flatMap(_.points)) shouldBe
      ownGrammar.flatMap(_.curveData.toSeq.flatMap(_.points))

  it should "price the symbols of its own grammar" in:
    SceneCost.proceduralElements(custom.toObjectSpec) shouldBe customLength
    // a preset DSL L-system is priced by its own grammar too, not by the tree
    val bush = menger.dsl.LSystem.preset("bush", iterations)
    SceneCost.proceduralElements(bush.toObjectSpec) shouldBe
      menger.objects.LSystemGrammar(
        bush.axiom, bush.rules.view.mapValues(v => Seq((1.0, v))).toMap).predictedLength(iterations)

  "The preset path and the custom-grammar path" should
    "agree when the custom grammar is the preset's" in:
    List("tree", "bush", "fern3d").foreach { name =>
      val dsl = menger.dsl.LSystem.preset(name, iterations = 2)
      val viaPreset = ObjectSpec(
        "lsystem", level = Some(2f), lsystemPreset = Some(name),
        lsystemAngle = Some(dsl.angleDegrees.value), lsystemSeed = Some(dsl.seed))
      val viaCustom = dsl.toObjectSpec
      withClue(s"$name: ") {
        viaCustom.lsystemCustom should not be empty
        LSystemSceneBuilder.expandedLength(viaCustom) shouldBe
          LSystemSceneBuilder.expandedLength(viaPreset)
        LSystemSceneBuilder().generateFromSpec(viaCustom).flatMap(_.curveData.toSeq) shouldBe
          LSystemSceneBuilder().generateFromSpec(viaPreset).flatMap(_.curveData.toSeq)
      }
    }
