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
  * the general build renders, both as built and after a 4D rotation. A scene that also holds a
  * sphere is rebuilt by the general path every frame: the 4D objects must look the same there. */
class FourDPathAgreementSuite extends AnyFlatSpec with Matchers with BeforeAndAfterEach:
  import FourDPathAgreementSuite.*
  import ImageMeasure.*
  given ProfilingConfig = ProfilingConfig.disabled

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
        r.setCamera(CameraEye, CameraTarget, CameraUp, FieldOfViewDegrees)
        r.setLight(LightDirection, LightIntensity)
        rendererOpt = Some(r)
    catch case _: Throwable => ()

  override def afterEach(): Unit =
    try rendererOpt.foreach(_.dispose())
    finally
      rendererOpt = None
      super.afterEach()

  private def spec(s: String): ObjectSpec =
    ObjectSpecParser.parse(s).fold(e => fail(s"bad spec '$s': $e"), identity)

  private def object4D(
    objectType: String, x: Float, material: String, extras: Seq[String], rotXW: Int
  ): ObjectSpec =
    spec((Seq(s"type=$objectType", s"size=$ObjectSize", s"pos=$x,0,0", s"material=$material",
      s"rot-xw=$rotXW") ++ extras).mkString(":"))

  /** A tesseract and a 24-cell, side by side; `left` and `right` are their extra parameters. */
  private def pair(material: String, left: Seq[String], right: Seq[String])(rotXW: Int) =
    List(
      object4D("tesseract", -ObjectSpacing, material, left, rotXW),
      object4D("24-cell", ObjectSpacing, material, right, rotXW)
    )

  private val sphere = spec(s"type=sphere:size=$SphereRadius:pos=0,$SphereY,0:material=matte")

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
    * builder GeometryRegistry picks for it. A scene with a sphere is built so every frame. */
  private def renderGeneral(specs: List[ObjectSpec]): Array[Byte] =
    renderer.clearAllInstances()
    SceneGroups.buildOrder(specs).foreach { group =>
      GeometryRegistry.builderFor(group, ".").getOrElse(fail(s"no builder: $group"))
        .validateAndBuild(group, renderer, MaxInstances).get
    }
    renderer.render(Size)

  /** An empty scene renders a different background, so one object is parked far out of view. */
  private def background(): Array[Byte] =
    renderGeneral(List(object4D("tesseract", OffscreenX, "matte", Seq.empty, 0)))

  /** The frame as built, then the frame after the move: what the animated window renders. */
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

  private def objectRegion(image: Array[Byte], backdrop: Array[Byte]): IndexedSeq[Int] =
    covered(image, backdrop, BackgroundTolerance)

  // Plain (white) faces have no hue; xyz_rgb_local gives each face its position as a colour.
  private def showsProcedural(
    label: String, withProcedural: Array[Byte], without: Array[Byte]
  ): Unit =
    val region = objectRegion(withProcedural, background())
    val (coloured, plain) = (meanChroma(withProcedural, region), meanChroma(without, region))
    info(f"$label: mean chroma with procedural $coloured%.1f, without $plain%.1f")
    withClue(s"$label, procedural: ") { (coloured - plain) should be > MinChromaGain }

  private def showsTubes(label: String, withTubes: Array[Byte], without: Array[Byte]): Unit =
    val differs = differing(withTubes, without, allPixels(withTubes), TubeTolerance)
    info(s"$label: $differs pixels differ with the edge tubes")
    withClue(s"$label, edge tubes: ") { differs should be > MinTubePixels }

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
    val edged = pair("matte", Seq(Procedural, Edges), Seq(Procedural, Edges))
    showsProcedural(
      "TrackedEdges4D", renderTracked(edgesPath, edged)._2,
      renderGeneral(pair("matte", Seq(Edges), Seq(Edges))(FrameAfter))
    )
    val mixed = pair("matte", Seq(Procedural, Edges), Seq(Procedural))
    showsProcedural(
      "TrackedMixed4D", renderTracked(mixedPath, mixed)._2,
      renderGeneral(pair("matte", Seq(Edges), Seq.empty)(FrameAfter))
    )

  it should "show the procedural colour on faces without edge tubes" in:
    val plain = pair("matte", Seq(Procedural), Seq(Procedural))
    val without = renderGeneral(pair("matte", Seq.empty, Seq.empty)(FrameAfter))
    showsProcedural("TrackedMesh4D", renderTracked(meshPath, plain)._2, without)
    showsProcedural("RotationFastPath", renderTracked(rotationFastPath, plain)._2, without)

  it should "show the edge tubes" in:
    val edged = pair("matte", Seq(Procedural, Edges), Seq(Procedural, Edges))
    val mixed = pair("matte", Seq(Procedural, Edges), Seq(Procedural))
    showsTubes(
      "TrackedEdges4D", renderTracked(edgesPath, edged)._2,
      renderGeneral(pair("matte", Seq(Procedural), Seq(Procedural))(FrameAfter))
    )
    showsTubes(
      "TrackedMixed4D", renderTracked(mixedPath, mixed)._2,
      renderGeneral(pair("matte", Seq(Procedural), Seq(Procedural))(FrameAfter))
    )

  // F97, task 4: the colouring "disappeared when a 3D sphere was added". A scene with a sphere
  // takes no in-place path; the general build rebuilds it every frame. Its 4D objects have to
  // look as they do in the 4D-only scene the animated window moves in place.
  private def sphereDoesNotChange4D(
    material: String, path: Path, scene: Int => List[ObjectSpec]
  ): Unit =
    val animated = renderTracked(path, scene)._2
    val withSphere = renderGeneral(scene(FrameAfter) :+ sphere)
    val region = objectRegion(animated, background())
    val wrong = differing(animated, withSphere, region, SphereTolerance)
    val spherePixels = differing(animated, withSphere, allPixels(animated), SphereTolerance)
    info(f"${path.label}, $material: $wrong of ${region.size} object pixels differ with the " +
      f"sphere ($spherePixels pixels differ in all)")
    withClue(s"${path.label}, $material, the sphere must be in the render: ") {
      spherePixels should be > MinSpherePixels
    }
    withClue(s"${path.label}, $material, the 4D objects with a sphere present: ") {
      wrong.toDouble should be <= region.size * MaxSphereInfluence
    }

  "A scene with a sphere added" should "render its 4D objects as the animated 4D-only scene" in:
    for material <- List("matte", "film") do
      sphereDoesNotChange4D(
        material, edgesPath, pair(material, Seq(Procedural, Edges), Seq(Procedural, Edges))
      )
      sphereDoesNotChange4D(
        material, mixedPath, pair(material, Seq(Procedural, Edges), Seq(Procedural))
      )
      sphereDoesNotChange4D(
        material, meshPath, pair(material, Seq(Procedural), Seq(Procedural))
      )

  // The same absolute checks as without the sphere, now in the scene the general build rebuilds.
  it should "keep the procedural colour and the edge tubes of the 4D objects" in:
    def withSphere(left: Seq[String], right: Seq[String]) =
      renderGeneral(pair("matte", left, right)(FrameAfter) :+ sphere)
    val plainFaces = withSphere(Seq(Procedural), Seq(Procedural))
    val bareFaces = withSphere(Seq.empty, Seq.empty)

    val edged = withSphere(Seq(Procedural, Edges), Seq(Procedural, Edges))
    showsProcedural("edged 4D objects and a sphere", edged, withSphere(Seq(Edges), Seq(Edges)))
    showsTubes("edged 4D objects and a sphere", edged, plainFaces)

    val mixed = withSphere(Seq(Procedural, Edges), Seq(Procedural))
    val partlyEdged = "partly edged 4D objects and a sphere"
    showsProcedural(partlyEdged, mixed, withSphere(Seq(Edges), Seq.empty))
    showsTubes(partlyEdged, mixed, plainFaces)

    showsProcedural("plain 4D objects and a sphere", plainFaces, bareFaces)

  // Issue task 4.4: the colouring is visible on glass and not on film; the procedural has no
  // effect on film, or the thin edge lattice hides it. Measured against the same film scene
  // without the procedural.
  "A procedural on film" should "differ measurably from film without it" in:
    val filmPair = (extra: Seq[String]) => pair("film", extra, extra)(FrameAfter)
    val withProcedural = renderGeneral(filmPair(Seq(Procedural)))
    val without = renderGeneral(filmPair(Seq.empty))
    val region = objectRegion(withProcedural, background())
    val difference = meanDifference(withProcedural, without, region)
    val chroma = (meanChroma(withProcedural, region), meanChroma(without, region))
    info(f"film, no edges: mean channel difference $difference%.1f, chroma $chroma")
    difference should be > MinFilmDifference

  it should "differ measurably with the edge lattice of a tesseract sponge present" in:
    val sponge = (extra: Seq[String]) => List(spec(
      (Seq("type=tesseract-sponge", "level=1", "size=1", "material=film") ++ extra).mkString(":")
    ))
    val lattice = Seq(s"edge-material=chrome:edge-radius=$LatticeEdgeRadius")
    val bareProcedural = renderGeneral(sponge(Seq(Procedural)))
    val bare = renderGeneral(sponge(Seq.empty))
    val latticeProcedural = renderGeneral(sponge(Seq(Procedural) ++ lattice))
    val latticeOnly = renderGeneral(sponge(lattice))
    val region = objectRegion(bareProcedural, background())
    // The faces seen between the tubes: the object without the pixels the tubes change.
    val tubePixels = differingAt(latticeOnly, bare, region, TubeTolerance)
    val faces = region.diff(tubePixels)
    val bareDifference = meanDifference(bareProcedural, bare, region)
    val latticeDifference = meanDifference(latticeProcedural, latticeOnly, faces)
    info(f"sponge L1 film: procedural effect without edges $bareDifference%.1f over " +
      f"${region.size} pixels; with the lattice $latticeDifference%.1f over the ${faces.size} " +
      f"face pixels between the tubes (${tubePixels.size} tube pixels); mean channel difference")
    bareDifference should be > MinFilmDifference
    latticeDifference should be > MinFilmDifference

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

object FourDPathAgreementSuite:
  val Size: ImageSize = ImageSize(200, 150)
  val MaxInstances = 4096
  val FrameBefore = 30
  val FrameAfter = 40
  val Procedural = "procedural=xyz_rgb_local"
  val Edges = "edge-material=chrome:edge-radius=0.03"

  val CameraEye: Vector[3] = Vector[3](0f, 0.5f, 4f)
  val CameraTarget: Vector[3] = Vector[3](0f, 0f, 0f)
  val CameraUp: Vector[3] = Vector[3](0f, 1f, 0f)
  val FieldOfViewDegrees = 45f
  val LightDirection: Vector[3] = Vector[3](0.4f, -0.6f, -0.5f)
  val LightIntensity = 1f

  // The tesseract (left) and 24-cell (right): circumradius, spacing from the centre.
  val ObjectSize = 0.6f
  val ObjectSpacing = 1.1f
  val OffscreenX = 100f
  // Low in the frame, clear of both objects.
  val SphereRadius = 0.25f
  val SphereY = -1.3f

  // The edge lattice of the issue's task 4.4: tubes of 0.01 diameter.
  val LatticeEdgeRadius = "0.005"

  // Summed absolute channel difference (0..765) below which two pixels count as equal.
  val BackgroundTolerance = 8
  val TubeTolerance = 8
  val SphereTolerance = 8

  // Measured 2026-12-09 on the 200x150 render (matte faces; objects cover ~1100-1400 pixels):
  // the procedural raises the mean chroma of the object by 21 (with tubes, which tint the plain
  // faces too), 52 (partly edged), 73 (no tubes), 15 (edged next to a sphere). Half the
  // smallest gain.
  val MinChromaGain = 7.5
  // Pixels that change when the tubes are added: 554 to 1350. About half the smallest.
  val MinTubePixels = 250
  // The sphere changes 512 to 528 pixels outside the 4D objects. About half.
  val MinSpherePixels = 250
  // 4D object pixels that change when a sphere is added: 0 to 16 (1.4 %), reflections of the
  // sphere in the faces. A lost procedural changes about half of them.
  val MaxSphereInfluence = 0.03
  // Mean channel difference (0..255) of film with vs without the procedural: 26 on the plain
  // film objects, 30 on the sponge. A measurable difference, not noise: about a third.
  val MinFilmDifference = 8.0
