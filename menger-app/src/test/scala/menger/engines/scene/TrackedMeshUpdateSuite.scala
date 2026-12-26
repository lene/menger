package menger.engines.scene

import scala.util.Try

import io.github.lene.optix.OptiXRenderer
import io.github.lene.optix.testing.OptiXTestHooks
import menger.cli.ObjectSpecParser
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.common.TriangleMeshData
import menger.common.Vector
import menger.engines.GeometryRegistry
import menger.geometry.MengerRenderer
import menger.spec.ObjectRotation
import menger.spec.ObjectSpec
import org.scalatest.BeforeAndAfterEach
import org.scalatest.Outcome
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** menger#191: a frame that keeps an object's integer level and the way its fractional level is
  * drawn is moved in place -- the caps' coverage, the material, the level mix, the pose -- and
  * renders exactly like a fresh build of the frame, without building a mesh or a geometry
  * acceleration structure. */
class TrackedMeshUpdateSuite extends AnyFlatSpec with Matchers with BeforeAndAfterEach:
  given ProfilingConfig = ProfilingConfig.disabled

  private val Size = ImageSize(120, 90)
  private val MaxInstances = 64
  private val Turned = 30f

  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var rendererOpt: Option[MengerRenderer] = None

  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  private def renderer: MengerRenderer =
    rendererOpt.getOrElse(throw new IllegalStateException("Renderer not initialized"))

  override def withFixture(test: NoArgTest): Outcome =
    if rendererOpt.isDefined then super.withFixture(test)
    else cancel("OptiX native library not available")

  override def beforeEach(): Unit =
    super.beforeEach()
    try
      if OptiXRenderer.isLibraryLoaded && MengerRenderer.isLibraryLoaded then
        val r = MengerRenderer()
        if r.initialize(MaxInstances) then
          r.setCamera(Vector[3](0f, 0.5f, 4f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 45f)
          r.setLight(Vector[3](0.4f, -0.6f, -0.5f), 1f)
          r.addPlane(1, true, FloorY)  // planes survive clearAllInstances
          rendererOpt = Some(r)
    catch case _: Throwable => ()

  override def afterEach(): Unit =
    try rendererOpt.foreach(_.dispose())
    finally
      rendererOpt = None
      super.afterEach()

  private def sponge(level: Float, material: String, extra: String = ""): ObjectSpec =
    ObjectSpecParser.parse(s"type=sponge:level=$level:size=1.5:material=$material$extra")
      .fold(e => fail(e), identity)

  private val ball = ObjectSpec("sphere", x = 1.6f, size = 0.4f)

  private def buildFixed(fixed: List[ObjectSpec]): Try[Unit] =
    GeometryRegistry.builderFor(fixed).get.validateAndBuild(fixed, renderer, MaxInstances)

  // The floor catches the sponge's shadow, which sees the caps' vertex alpha (menger#57).
  private val FloorY = -1f

  private def build(specs: List[ObjectSpec]): TrackedMeshes.State =
    TrackedMeshes.build(specs, renderer, ".", _ => MaxInstances, buildFixed).get
      .getOrElse(fail("the scene was not tracked"))

  private def fullBuilds: Long = OptiXTestHooks.iasUpdateCounts(renderer).fullBuilds

  /** The frame moved in place from `before` to `after` renders as a fresh build of `after`, and
    * costs no full build of the instance acceleration structure: a merged mesh's vertex alpha is
    * copied into the device buffer, which leaves its geometry acceleration structure as it is. */
  private def movedLikeFresh(before: List[ObjectSpec], after: List[ObjectSpec]): Unit =
    val state = build(before)
    val first = renderer.render(Size)
    val buildsBefore = fullBuilds

    TrackedMeshes.canUpdateInPlace(before, after) shouldBe true
    val updated = TrackedMeshes.updateInPlace(state, after, renderer)
    updated.specs shouldBe after
    val moved = renderer.render(Size)
    fullBuilds shouldBe buildsBefore

    renderer.clearAllInstances()
    build(after)
    val fresh = renderer.render(Size)

    moved should not equal first
    moved shouldEqual fresh

  "A fractional opaque 3D sponge" should "move to another fraction, material and pose in place" in:
    val bronze = ":color=#CC8033"
    movedLikeFresh(
      List(sponge(2.2f, "chrome")),
      List(sponge(2.7f, "chrome", bronze).copy(
        x = 0.3f, rotation = ObjectRotation(0f, Turned, 0f)))
    )

  it should "render like a fresh build at every fraction of the level, floor shadow included" in:
    val fractions = List(2.1f, 2.3f, 2.5f, 2.7f, 2.9f)
    val state = build(List(sponge(fractions.head, "chrome")))
    val inPlace = fractions.tail.scanLeft((state, renderer.render(Size))) { case ((s, _), level) =>
      val next = TrackedMeshes.updateInPlace(s, List(sponge(level, "chrome")), renderer)
      (next, renderer.render(Size))
    }.map(_._2)
    val fresh = fractions.tail.map { level =>
      renderer.clearAllInstances()
      build(List(sponge(level, "chrome")))
      renderer.render(Size)
    }
    inPlace.tail.zip(fresh).foreach { (moved, expected) => moved shouldEqual expected }

  it should "be one merged mesh whose caps' vertex alpha is what the update writes" in:
    val state = build(List(sponge(2.25f, "chrome")))
    state.instancesPerSpec.head.size shouldBe 1
    state.capsInstancePerSpec.head shouldBe empty
    state.slotsPerSpec.head shouldBe empty
    state.alphaMeshesPerSpec.head.size shouldBe 1
    val merged = state.alphaMeshesPerSpec.head.head
    val stride = TriangleMeshData.VertexStrideWithAlpha
    val alphaAt = (vertex: Int) => merged.caps(vertex * stride + stride - 1)
    merged.capsVertexCount * stride shouldBe merged.caps.length
    alphaAt(0) shouldBe 0.75f +- 1e-6f
    alphaAt(merged.capsVertexCount - 1) shouldBe 0.75f +- 1e-6f
    val _ = TrackedMeshes.updateInPlace(state, List(sponge(2.5f, "chrome")), renderer)
    alphaAt(0) shouldBe 0.5f +- 1e-6f
    alphaAt(merged.capsVertexCount - 1) shouldBe 0.5f +- 1e-6f

  // updateCpuTriangleMesh must replace the mesh of its slot, whichever meshes the scene holds.
  private def sponges(levels: (Float, Float)): List[ObjectSpec] = List(
    sponge(levels._1, "chrome").copy(x = -1.1f),
    sponge(levels._2, "chrome", ":color=#CC8033").copy(x = 1.1f, size = 1.0f)
  )

  "Two fractional sponges at different positions" should
    "both move to another fraction in place" in:
    movedLikeFresh(sponges((2.2f, 1.6f)), sponges((2.7f, 1.3f)))

  they should "move one fraction in place and leave the other mesh alone" in:
    movedLikeFresh(sponges((2.2f, 1.6f)), sponges((2.2f, 1.3f)))
    renderer.clearAllInstances()
    movedLikeFresh(sponges((2.2f, 1.6f)), sponges((2.7f, 1.6f)))

  "A fractional sponge beside a cube mesh" should "move to another fraction in place" in:
    val cube = ObjectSpec("cube", x = 1.6f, size = 0.7f)
    movedLikeFresh(List(sponge(2.2f, "chrome"), cube), List(sponge(2.8f, "chrome"), cube))

  // The renderer's device allocations fail from now on, as if the card were full: writing the
  // caps' vertex alpha must not need one (the merged mesh is not built again, nor its
  // acceleration structure; menger#191, lene/optix-jni#143).
  "Writing a fractional sponge's new vertex alpha" should "allocate nothing on the device" in:
    val state = build(List(sponge(2.2f, "chrome")))
    val _ = renderer.render(Size)
    try
      OptiXTestHooks.failNextDeviceAllocations(renderer, 1)
      val updated = TrackedMeshes.updateInPlace(state, List(sponge(2.6f, "chrome")), renderer)
      updated.specs shouldBe List(sponge(2.6f, "chrome"))
    finally OptiXTestHooks.failNextDeviceAllocations(renderer, 0)
    val moved = renderer.render(Size)
    renderer.clearAllInstances()
    build(List(sponge(2.6f, "chrome")))
    moved shouldEqual renderer.render(Size)

  "A fractional glass sponge" should "move to another fraction in place, its two levels mixed" in:
    movedLikeFresh(List(sponge(1.3f, "glass")), List(sponge(1.6f, "glass")))
    renderer.levelMixCount shouldBe 1

  "A fractional sponge in the band of the refractive switch" should
    "move to another share and fraction in place" in:
    movedLikeFresh(
      List(sponge(1.4f, "glass", ":ior=1.04")), List(sponge(1.5f, "glass", ":ior=1.07")))

  "A whole-level sponge in the band" should "move to another share in place" in:
    movedLikeFresh(
      List(sponge(2f, "glass", ":ior=1.04")), List(sponge(2f, "glass", ":ior=1.07")))

  "A sphere beside the sponge" should "stay while the sponge moves in place" in:
    val before = List(ball, sponge(2.2f, "chrome"))
    val after = List(ball, sponge(2.6f, "chrome"))
    TrackedMeshes.isTrackable(before) shouldBe true
    val state = build(before)
    state.instancesPerSpec.head shouldBe empty
    val first = renderer.render(Size)
    val _ = TrackedMeshes.updateInPlace(state, after, renderer)
    val moved = renderer.render(Size)
    renderer.clearAllInstances()
    build(after)
    moved should not equal first
    moved shouldEqual renderer.render(Size)

  "TrackedMeshes.canUpdateInPlace" should "refuse a crossed level and a changed class" in:
    val frame = List(sponge(2.5f, "chrome"))
    TrackedMeshes.canUpdateInPlace(frame, List(sponge(3.1f, "chrome"))) shouldBe false
    TrackedMeshes.canUpdateInPlace(frame, List(sponge(2f, "chrome"))) shouldBe false
    TrackedMeshes.canUpdateInPlace(frame, List(sponge(2.5f, "glass"))) shouldBe false
    TrackedMeshes.canUpdateInPlace(frame, List(sponge(2.6f, "glass", ":ior=1.07"))) shouldBe false
    TrackedMeshes.canUpdateInPlace(frame, List(sponge(2.6f, "chrome"))) shouldBe true
