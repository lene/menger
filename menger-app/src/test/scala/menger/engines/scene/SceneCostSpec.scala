package menger.engines.scene

import menger.common.ConfigurationException
import menger.common.Material
import menger.dsl.HexadecachoronGasket
import menger.dsl.Menger4D
import menger.dsl.PentachoronGasket
import menger.dsl.RenderSettings
import menger.dsl.ResourceLimits
import menger.objects.LSystemGrammar
import menger.objects.LSystemPresets
import menger.objects.SpongeMesh
import menger.objects.higher_d.NdSponge
import menger.spec.CurveData
import menger.spec.ObjectSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// Review 2026-10-14, menger#80/#106: each field had its own cap, the product had none.
class SceneCostSpec extends AnyFlatSpec with Matchers:

  private def sponge(level: Float, material: Option[Material] = None) =
    ObjectSpec(objectType = "sponge", level = Some(level), material = material)

  private def fits(specs: List[ObjectSpec], accumulation: Int = 1,
                   caustics: SceneCost.CausticsLoad = SceneCost.CausticsLoad.None) =
    SceneCost.check(SceneCost.estimate(specs, accumulation, caustics)).isRight

  "SceneCost" should "admit one level-5 sponge but not two" in:
    fits(List(sponge(5f))) shouldBe true
    fits(List(sponge(5f), sponge(5f))) shouldBe false

  it should "count both whole levels of a fractional level" in:
    SceneCost.triangles(sponge(4.5f)) shouldBe
      SpongeMesh.triangleCount(4) + SpongeMesh.triangleCount(5)

  it should "multiply level-mix worlds by accumulation" in:
    val glass = (1 to 4).toList.map(_ => sponge(1.5f, Some(Material.Glass)))
    SceneCost.rendersPerFrame(glass, 1) shouldBe 16
    SceneCost.rendersPerFrame(glass :+ sponge(1.5f, Some(Material.Glass)), 1) shouldBe 6
    SceneCost.rendersPerFrame(glass, 8) shouldBe 128
    fits(glass, accumulation = 8) shouldBe true
    fits(glass, accumulation = 9) shouldBe false

  it should "count three renders for a fractional sponge inside the refractive switch's band" in:
    val inBand = sponge(1.5f, Some(Material.Glass.copy(ior = 1.06f)))
    SceneCost.rendersPerFrame(List(inBand), 1) shouldBe 3
    SceneCost.rendersPerFrame(List(inBand, inBand), 1) shouldBe 9

  it should "count both sides of a sponge inside the band in the triangles it holds" in:
    val clear = sponge(1.5f, Some(Material.Glass))
    SceneCost.triangles(sponge(1.5f, Some(Material.Glass.copy(ior = 1.06f)))) shouldBe
      2 * SceneCost.triangles(clear)

  // The cliff at the band's edge, documented in LevelMixing: it is the budget, not a bug.
  it should "refuse two fractional objects in the band that fit just outside it" in:
    def pair(ior: Float) = List.fill(2)(sponge(1.5f, Some(Material.Glass.copy(ior = ior))))
    SceneCost.rendersPerFrame(pair(1.5f), 16) shouldBe 64
    SceneCost.rendersPerFrame(pair(1.07f), 16) shouldBe 144
    fits(pair(1.5f), accumulation = 16) shouldBe true
    fits(pair(1.07f), accumulation = 16) shouldBe false

  it should "not count an object whose band side weighs nothing as another alternative" in:
    val entering = sponge(1.5f, Some(Material.Glass.copy(ior = LevelMixing.BlendFromIor + 1e-4f)))
    val glass = sponge(1.5f, Some(Material.Glass))
    SceneCost.rendersPerFrame(List.fill(3)(glass) :+ entering, 1) shouldBe 8
    SceneCost.rendersPerFrame(List.fill(3)(glass), 1) shouldBe 8

  it should "judge a scene of many mixed objects without overflowing" in:
    SceneCost.rendersPerFrame(List.fill(40)(sponge(1.5f, Some(Material.Glass))), 1) shouldBe 41

  it should "count the 4D fractals and the recursive-IAS sponge in the band as two levels" in:
    val material = Some(Material.Glass.copy(ior = 1.07f))
    val specs = List(
      ObjectSpec(objectType = "sponge-recursive-ias", level = Some(2.5f), material = material),
      ObjectSpec(objectType = "sierpinski4d", level = Some(1.5f), material = material))
    SceneCost.rendersPerFrame(specs, 1) shouldBe 4

  it should "bound caustics photons per frame" in:
    fits(List(sponge(1f)), caustics = SceneCost.CausticsLoad(500_000L, 20L)) shouldBe true
    fits(List(sponge(1f)), caustics = SceneCost.CausticsLoad(10_000_000L, 1000L)) shouldBe
      false

  // menger#132: refused from the level, before a level-4 mesh is built to count its edges.
  it should "admit edge tubes on a sponge up to level 3, not 3.5 or 4" in:
    def edged(level: Float) = sponge(level).copy(edgeRadius = Some(0.01f))
    fits(List(edged(3f))) shouldBe true
    fits(List(edged(3.5f))) shouldBe false
    fits(List(edged(4f))) shouldBe false
    fits(List(sponge(4f))) shouldBe true

  it should "name every exceeded budget" in:
    val over = SceneCost.Estimate(ResourceLimits.sceneMaxTriangles + 1,
      ResourceLimits.sceneMaxRendersPerFrame + 1, ResourceLimits.sceneMaxPhotonsPerFrame + 1,
      ResourceLimits.edgeTubeSpongeMaxLevel + 1)
    val message = SceneCost.check(over).left.getOrElse("")
    message should (include("triangles") and include("renders per frame") and include("photons")
      and include("edge tubes"))

  // Session 6, msa#48: the rejection names a level that fits, not only the totals.
  it should "name the highest level at which the most expensive object fits" in:
    val specs = List(sponge(5f), sponge(5.8f))
    val fit = SceneCost.fittingLevel(specs)
    fit.map(_.objectType) shouldBe Some("sponge")
    fit.map(_.level) shouldBe Some(4)
    fit.map(_.sceneTriangles) shouldBe
      Some(SpongeMesh.triangleCount(5) + SpongeMesh.triangleCount(4))
    SceneCost.checkTriangles(specs).left.getOrElse("") should
      include("the sponge fits at level 4")

  it should "name no level for a scene within the budget" in:
    SceneCost.fittingLevel(List(sponge(5f))) shouldBe None

  // lene/menger#202: 24 * 48^level costed level 3 at 5.3M triangles; the mesh has 1.67M
  it should "cost a tesseract sponge by its exact faces, as the n-sponge's" in:
    def tesseractSponge(level: Float) =
      ObjectSpec(objectType = "tesseract-sponge", level = Some(level))
    SceneCost.triangles(tesseractSponge(3f)) shouldBe 1_671_168L
    SceneCost.triangles(tesseractSponge(3f)) shouldBe
      NdSponge.faceCount(4, 3, NdSponge.DefaultMaxCentreCoordinates) * 2
    SceneCost.triangles(tesseractSponge(2.5f)) shouldBe 39_936L + 1_671_168L

  "RenderSettings.accumulation" should "be capped" in:
    noException should be thrownBy RenderSettings(accumulation = ResourceLimits.renderAccumulationMax)
    an[IllegalArgumentException] should be thrownBy
      RenderSettings(accumulation = ResourceLimits.renderAccumulationMax + 1)

  "The 4D IFS fractals" should "reject a level above the 4D IFS ceiling" in:
    val tooHigh = ResourceLimits.ifs4dMaxLevel + 1f
    an[IllegalArgumentException] should be thrownBy PentachoronGasket(level = tooHigh)
    an[IllegalArgumentException] should be thrownBy Menger4D(level = tooHigh)
    an[IllegalArgumentException] should be thrownBy HexadecachoronGasket(level = tooHigh)

  // menger#166: an n-sponge's triangles are two per face, and its faces are counted exactly
  // (menger#183: nothing is built).
  private def ndSponge(n: Int, level: Float, k: Int = 1): ObjectSpec =
    ObjectSpec(
      objectType = "n-sponge",
      level = Some(level), dimension = Some(n), maxCentreCoordinates = Some(k)
    )

  private val TrianglesPerFace = ResourceLimits.TrianglesPerFace
  private val Budget = ResourceLimits.sceneMaxTriangles

  "SceneCost for an n-sponge" should "count the faces exactly, however loose the bound" in:
    // 5D, level 2: 1,003,520 faces by the bound, 320,000 in fact (the squares where the boundary
    // bends, menger#202), so that nine of them are 5.8M triangles, 18M by their bounds.
    val spec = ndSponge(5, 2f)
    NdSponge.upperBoundFaces(5, 2, 1) should be > 320000L
    SceneCost.triangles(spec) shouldBe TrianglesPerFace * 320000L
    val scene = List.fill(9)(spec)
    val estimate = SceneCost.estimate(scene, 1, SceneCost.CausticsLoad.None)
    estimate.triangles shouldBe 9 * TrianglesPerFace * 320000L
    estimate.fittingLevel shouldBe None
    fits(scene) shouldBe true
    SceneCost.checkTriangles(scene) shouldBe Right(())

  it should "refuse a level whose exact count is over the budget, and name the level that fits" in:
    // 6D sponge, level 2, has 4,546,560 faces: one fits, two do not (18.2M triangles).
    val spec = ndSponge(6, 2f)
    SceneCost.triangles(spec) shouldBe TrianglesPerFace * 4546560L
    fits(List(spec)) shouldBe true
    fits(List(spec, spec)) shouldBe false
    val fit = SceneCost.fittingLevel(List(spec, spec))
    fit.map(_.objectType) shouldBe Some("n-sponge")
    fit.map(_.level) shouldBe Some(1)
    SceneCost.checkTriangles(List(spec, spec)).left.getOrElse("") should
      include("the n-sponge fits at level 1")

  it should "refuse a level past the bound's headroom without building it" in:
    // 7D sponge, level 2: 223M faces by the bound, far over 4x the budget; a build would not fit.
    val spec = ndSponge(7, 2f)
    val bound = NdSponge.upperBoundFaces(7, 2, 1)
    ResourceLimits.ndSpongeBoundAdmits(bound) shouldBe false
    SceneCost.triangles(spec) should be > Budget
    fits(List(spec)) shouldBe false
    SceneCost.fittingLevel(List(spec)).map(_.level) shouldBe Some(1)

  it should "count a fractional level as both whole levels, the upper one too" in:
    val lower = ndSponge(5, 1f)
    val upper = ndSponge(5, 2f)
    SceneCost.triangles(ndSponge(5, 1.4f)) shouldBe
      SceneCost.triangles(lower) + SceneCost.triangles(upper)

  it should "not build a mesh to cost a sponge" in:
    // the counter is per thread and `estimate` runs on this one: no other suite moves it
    val before = NdSponge.meshesBuiltOnThisThread
    SceneCost.estimate(List(ndSponge(6, 2f)), 1, SceneCost.CausticsLoad.None)
    SceneCost.estimate(List.fill(3)(ndSponge(5, 2f)), 1, SceneCost.CausticsLoad.None)
    NdSponge.meshesBuiltOnThisThread shouldBe before

  it should "fail with a configuration error for a spec without a dimension" in:
    val spec = ndSponge(5, 1f).copy(dimension = None)
    a[ConfigurationException] should be thrownBy SceneCost.triangles(spec)

  it should "still refuse a scene whose exact counts are over the budget" in:
    // 26 x 640,000 = 16.6M triangles in fact; without the 25 others no level of the last fits
    val scene = List.fill(26)(ndSponge(5, 2f))
    val estimate = SceneCost.estimate(scene, 1, SceneCost.CausticsLoad.None)
    estimate.triangles shouldBe 26 * TrianglesPerFace * 320000L
    SceneCost.check(estimate).left.getOrElse("") should include("triangles in total")

  // k > 1 keeps more sub-cubes: the faces differ from k = 1 at the same level (menger#166).
  it should "count another k exactly: 5D, level 1, k = 2" in:
    val spec = ndSponge(5, 1f, k = 2)
    SceneCost.triangles(spec) shouldBe TrianglesPerFace * NdSponge.faceCount(5, 1, 2)
    // 2,880 faces, not more than k = 1's 4,160: the squares where the boundary bends
    NdSponge.faceCount(5, 1, 2) shouldBe 2880L
    fits(List(spec)) shouldBe true

  it should "refuse a larger k whose bound is past the headroom, and name the level that fits" in:
    // 6D sponge, level 2, k = 2: 59M faces by the bound, which a k = 1 sponge would not have
    val spec = ndSponge(6, 2f, k = 2)
    ResourceLimits.ndSpongeBoundAdmits(NdSponge.upperBoundFaces(6, 2, 2)) shouldBe false
    fits(List(spec)) shouldBe false
    fits(List(ndSponge(6, 2f))) shouldBe true
    SceneCost.fittingLevel(List(spec)).map(_.level) shouldBe Some(1)

  "The n-sponge level limit" should "admit the highest level by its bound and no higher one" in:
    for n <- 4 to 8 do
      val max = ResourceLimits.ndSpongeLevel(n).max
      def boundAt(level: Int) = NdSponge.upperBoundFaces(n, level, 1)
      ResourceLimits.ndSpongeBoundAdmits(boundAt(max)) shouldBe true
      val next = max + 1
      if NdSponge.isBuildable(n, next, 1) then
        ResourceLimits.ndSpongeBoundAdmits(boundAt(next)) shouldBe false

  // menger#142: an L-system and a curve cost nothing to SceneCost, so a scene of them was never
  // over budget, however long the string its turtle expands.
  private def lsystem(level: Float, preset: String = "tree") =
    ObjectSpec(objectType = "lsystem", level = Some(level), lsystemPreset = Some(preset))

  private def curve(controlPoints: Int) =
    ObjectSpec(
      objectType = "curve",
      curveData = Some(CurveData(
        Vector.fill(3 * controlPoints)(0f), Vector.fill(controlPoints)(0.1f)
      ))
    )

  private def elementsOf(specs: ObjectSpec*): Long =
    SceneCost.estimate(specs.toList, 1, SceneCost.CausticsLoad.None).proceduralElements

  private def treeLength(level: Int): Long =
    val (axiom, rules, _, _, _, _, _) = LSystemPresets("tree")
    LSystemGrammar(axiom, rules.view.mapValues(v => Seq((1.0, v))).toMap).predictedLength(level)

  "SceneCost's procedural elements" should "count the symbols an L-system expands to" in:
    elementsOf(lsystem(4f)) shouldBe treeLength(4)

  it should "count the control points of a curve" in:
    elementsOf(curve(7)) shouldBe 7L

  it should "cost nothing for an unknown preset, which is reported elsewhere" in:
    SceneCost.estimate(List(lsystem(4f, "no-such-preset")), 1, SceneCost.CausticsLoad.None)
      .proceduralElements shouldBe 0L

  it should "refuse an L-system whose expansion is over the budget, naming it" in:
    val estimate = SceneCost.estimate(List(lsystem(12f)), 1, SceneCost.CausticsLoad.None)
    estimate.proceduralElements should be > ResourceLimits.sceneMaxProceduralElements
    SceneCost.check(estimate).left.getOrElse("") should include("L-system")

  it should "add up over the objects of a scene" in:
    val one = treeLength(7)
    val copies = (ResourceLimits.sceneMaxProceduralElements / one).toInt + 1
    fits(List(lsystem(7f))) shouldBe true
    fits(List.fill(copies)(lsystem(7f))) shouldBe false

  it should "price a huge L-system without expanding it" in:
    val threads = java.lang.management.ManagementFactory
      .getPlatformMXBean(classOf[com.sun.management.ThreadMXBean])
    val id = Thread.currentThread.threadId
    val before = threads.getThreadAllocatedBytes(id)
    val _ = SceneCost.estimate(List(lsystem(12f)), 1, SceneCost.CausticsLoad.None)
    (threads.getThreadAllocatedBytes(id) - before) should be < MaxEstimateAllocation

  private val MaxEstimateAllocation = 1_000_000L
