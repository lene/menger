package menger.engines.scene

import java.util.concurrent.atomic.AtomicReference

import scala.collection.mutable

import io.github.lene.optix.MeshSlot
import io.github.lene.optix.OptiXRenderer
import menger.cli.ObjectSpecParser
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.common.Vector
import menger.engines.GeometryRegistry
import menger.engines.RotationFastPath
import menger.engines.SceneGroups
import menger.engines.WithAnimation
import menger.spec.ObjectSpec
import org.scalatest.BeforeAndAfterEach
import org.scalatest.Outcome
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The window and a headless render of the same 4D file and t look the same (usability session 4,
  * F97, lene/menger#73): the animated window moves a 4D scene in place from the previous frame
  * (TrackedMesh4D, the rotation fast path, TrackedEdges4D, TrackedMixed4D), the static window and
  * headless build it from scratch group by group (SceneGroups.buildOrder, GeometryRegistry). For
  * edge-rendered and procedural-coloured objects, each in-place path has to render exactly what
  * the general build renders, both as built and after a 4D rotation. */
class FourDPathAgreementSuite extends AnyFlatSpec with Matchers with BeforeAndAfterEach:
  given ProfilingConfig = ProfilingConfig.disabled

  private val Size = ImageSize(200, 150)
  private val MaxInstances = 4096
  private val FrameBefore = 30
  private val FrameAfter = 40
  private val Procedural = "procedural=xyz_rgb_local"
  private val Edges = "edge-material=chrome:edge-radius=0.03"

  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var rendererOpt: Option[OptiXRenderer] = None

  @SuppressWarnings(Array("org.wartremover.warts.Throw"))
  private def renderer: OptiXRenderer =
    rendererOpt.getOrElse(throw new IllegalStateException("Renderer not initialized"))

  override def withFixture(test: NoArgTest): Outcome =
    if rendererOpt.isDefined then super.withFixture(test)
    else cancel("OptiX native library not available")

  override def beforeEach(): Unit =
    super.beforeEach()
    try
      val _ = OptiXRenderer.isLibraryLoaded
      val r = new OptiXRenderer()
      if r.initialize(MaxInstances) then
        r.setCamera(Vector[3](0f, 0.5f, 4f), Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), 45f)
        r.setLight(Vector[3](0.4f, -0.6f, -0.5f), 1f)
        rendererOpt = Some(r)
    catch case _: Throwable => ()

  override def afterEach(): Unit =
    try rendererOpt.foreach(_.dispose())
    finally
      rendererOpt = None
      super.afterEach()

  private def spec(s: String): ObjectSpec =
    ObjectSpecParser.parse(s).fold(e => fail(s"bad spec '$s': $e"), identity)

  /** A tesseract and a 24-cell, side by side; `extras` per object, at 4D rotation `rotXW`. */
  private def object4D(
    objectType: String, x: Float, material: String, extras: Seq[String], rotXW: Int
  ): ObjectSpec =
    spec((Seq(s"type=$objectType", "size=0.6", s"pos=$x,0,0", s"material=$material",
      s"rot-xw=$rotXW") ++ extras).mkString(":"))

  private def pair(material: String, left: Seq[String], right: Seq[String])(rotXW: Int) =
    List(
      object4D("tesseract", -1.1f, material, left, rotXW),
      object4D("24-cell", 1.1f, material, right, rotXW)
    )

  /** An in-place path: builds a scene and returns the function that moves it to the next frame,
    * false when the path declines and the caller would rebuild. */
  private type Mover = List[ObjectSpec] => Boolean
  private final case class Path(label: String, start: List[ObjectSpec] => Mover)

  private val meshPath = Path("TrackedMesh4D", specs =>
    val state = AtomicReference(
      TrackedMesh4D.build(specs, renderer, ".", _ => MaxInstances).get
        .getOrElse(fail("no mesh slots recorded"))
    )
    next =>
      TrackedMesh4D.canUpdateInPlace(state.get.specs, next) && {
        state.set(TrackedMesh4D.updateInPlace(state.get, next, renderer))
        true
      }
  )

  // The animated window's own 4D-only path: WithAnimation records the slots like this.
  private val rotationFastPath = Path("RotationFastPath", specs =>
    val slots = mutable.Map.empty[Int, mutable.ArrayBuffer[MeshSlot]]
    TriangleMeshSceneBuilder(
      ".", mesh4DRecorder = (i, slot) => slots.getOrElseUpdate(i, mutable.ArrayBuffer.empty) += slot
    ).validateAndBuild(specs, renderer, MaxInstances).get
    val slotsPerSpec = specs.indices.map(i => slots(i).toVector).toVector
    val prev = AtomicReference(specs)
    next =>
      RotationFastPath.tryFastPath(
        next, renderer, prev.get, slotsPerSpec, RotationFastPath.meshSlotUpdater
      ) && { prev.set(next); true }
  )

  private val edgesPath = Path("TrackedEdges4D", specs =>
    val state = AtomicReference(
      TrackedEdges4D.build(specs, renderer, ".", _ => MaxInstances).get
        .getOrElse(fail("no edge tracks recorded"))
    )
    next =>
      TrackedEdges4D.update(state.get, next, renderer).exists(moved => { state.set(moved); true })
  )

  private val mixedPath = Path("TrackedMixed4D", specs =>
    val state = AtomicReference(
      TrackedMixed4D.build(specs, renderer, ".", MaxInstances).get
        .getOrElse(fail("no tracks recorded"))
    )
    next =>
      TrackedMixed4D.update(state.get, next, renderer).exists(moved => { state.set(moved); true })
  )

  /** What the static window and headless build: each `SceneGroups.buildOrder` group with the
    * builder GeometryRegistry picks for it. */
  private def renderGeneral(specs: List[ObjectSpec]): Array[Byte] =
    renderer.clearAllInstances()
    SceneGroups.buildOrder(specs).foreach { group =>
      GeometryRegistry.builderFor(group, ".").getOrElse(fail(s"no builder: $group"))
        .validateAndBuild(group, renderer, MaxInstances).get
    }
    renderer.render(Size)

  /** What the animated window renders after `from`, moved in place to `to`: the frame as built,
    * then the frame after the move. */
  private def renderTracked(
    path: Path, scene: Int => List[ObjectSpec]
  ): (Array[Byte], Array[Byte]) =
    renderer.clearAllInstances()
    val move = path.start(scene(FrameBefore))
    val built = renderer.render(Size)
    withClue(s"${path.label} declined the rotation: ") { move(scene(FrameAfter)) shouldBe true }
    (built, renderer.render(Size))

  private def agreesWithGeneralBuild(path: Path, scene: Int => List[ObjectSpec]): Unit =
    val (built, moved) = renderTracked(path, scene)
    withClue(s"${path.label}, as built: ") { built shouldEqual renderGeneral(scene(FrameBefore)) }
    withClue(s"${path.label}, moved in place: ") {
      moved shouldEqual renderGeneral(scene(FrameAfter))
    }
    moved should not equal built

  // The procedural has to show on each path, so the agreement is not two equally plain images.
  private def showsProcedural(path: Path, withProcedural: Int => List[ObjectSpec],
    without: Int => List[ObjectSpec]): Unit =
    withClue(s"${path.label} renders the procedural colour: ") {
      renderTracked(path, withProcedural)._2 should not equal renderTracked(path, without)._2
    }

  for material <- List("matte", "film") do

    // Faces and edge tubes, every object: the static window and headless take
    // TesseractEdgeSceneBuilder.
    val edged = pair(material, Seq(Procedural, Edges), Seq(Procedural, Edges))
    "An edge-rendered, procedural-coloured 4D scene" should
      s"render as the general build does, $material, in place by TrackedEdges4D" in:
      agreesWithGeneralBuild(edgesPath, edged)

    // Some objects with edges, some without: a mixed group scene, built group by group.
    val mixed = pair(material, Seq(Procedural, Edges), Seq(Procedural))
    "A partly edge-rendered, procedural-coloured 4D scene" should
      s"render as the general build does, $material, in place by TrackedMixed4D" in:
      agreesWithGeneralBuild(mixedPath, mixed)

    // No edges: the in-place mesh paths, which the animated window takes for 4D-only scenes.
    val plain = pair(material, Seq(Procedural), Seq(Procedural))
    "A procedural-coloured 4D scene without edges" should
      s"render as the general build does, $material, in place by TrackedMesh4D" in:
      agreesWithGeneralBuild(meshPath, plain)

    it should s"render as the general build does, $material, via the rotation fast path" in:
      agreesWithGeneralBuild(rotationFastPath, plain)

  "The in-place paths" should "show the procedural colour on faces that have edge tubes" in:
    val withProcedural = pair("matte", Seq(Procedural, Edges), Seq(Procedural, Edges))
    val without = pair("matte", Seq(Edges), Seq(Edges))
    showsProcedural(edgesPath, withProcedural, without)
    showsProcedural(
      mixedPath, pair("matte", Seq(Procedural, Edges), Seq(Procedural)),
      pair("matte", Seq(Edges), Seq.empty)
    )

  it should "show the procedural colour on faces without edge tubes" in:
    showsProcedural(
      meshPath, pair("matte", Seq(Procedural), Seq(Procedural)), pair("matte", Seq.empty, Seq.empty)
    )
    showsProcedural(
      rotationFastPath,
      pair("matte", Seq(Procedural), Seq(Procedural)), pair("matte", Seq.empty, Seq.empty)
    )

  it should "show the procedural colour on film faces, with and without edge tubes" in:
    showsProcedural(
      meshPath, pair("film", Seq(Procedural), Seq(Procedural)), pair("film", Seq.empty, Seq.empty)
    )
    showsProcedural(
      edgesPath, pair("film", Seq(Procedural, Edges), Seq(Procedural, Edges)),
      pair("film", Seq(Edges), Seq(Edges))
    )

  it should "show the edge tubes" in:
    val withEdges = pair("matte", Seq(Procedural, Edges), Seq(Procedural, Edges))
    val without = pair("matte", Seq(Procedural), Seq(Procedural))
    withClue("the edge scene shows tubes: ") {
      renderTracked(edgesPath, withEdges)._2 should not equal renderGeneral(without(FrameAfter))
    }

  // The animated window sent every 4D-only scene to the in-place mesh path, which has no edge
  // tubes (F97, 8a): an edge-rendered scene is not 4D-only, whatever else it has.
  "Scene routing" should "send edge-rendered scenes to a path that builds the tubes" in:
    val edged = pair("matte", Seq(Procedural, Edges), Seq(Procedural, Edges))(0)
    val mixed = pair("matte", Seq(Procedural, Edges), Seq(Procedural))(0)
    val plain = pair("matte", Seq(Procedural), Seq(Procedural))(0)
    WithAnimation.is4DOnlyTriangleMeshScene(edged) shouldBe false
    WithAnimation.is4DOnlyTriangleMeshScene(mixed) shouldBe false
    WithAnimation.is4DOnlyTriangleMeshScene(plain) shouldBe true
    TrackedEdges4D.isEdgeScene(edged) shouldBe true
    TrackedMixed4D.isMixedScene(mixed) shouldBe true
