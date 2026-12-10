package menger.engines.scene

import java.util.concurrent.atomic.AtomicReference

import scala.util.Try

import io.github.lene.optix.InstanceId
import io.github.lene.optix.MeshSlot
import io.github.lene.optix.OptiXRenderer
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.common.x
import menger.common.y
import menger.common.z
import menger.config.CausticsSettings
import menger.config.ExecutionConfig
import menger.config.TAnimationConfig
import menger.dsl.Camera
import menger.dsl.Directional
import menger.dsl.Material
import menger.dsl.Scene
import menger.dsl.Sphere
import menger.dsl.Tesseract
import menger.dsl.Vec3
import menger.engines.AnimationEngine
import menger.engines.FrameRebuild
import menger.engines.PreviewEngine
import menger.engines.SceneConverter
import menger.geometry.MengerRenderer
import menger.optix.OptiXRendererWrapper
import menger.spec.Degrees
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
import org.scalatest.Outcome
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The window and a headless render of the same animated 4D file look the same, through the
  * engines' own routing (F97, lene/menger#73). FourDPathAgreementSuite proves each in-place path
  * renders what the general build renders, but drives the paths through its own glue: if
  * WithAnimation stopped calling the tracked build, cleared the wrong state or fell back wrongly,
  * it would not notice. Here the engines render the frames of a DSL scene function, on a
  * renderer that records what the engine did to it, and
  *  - the frames are rendered exactly as an engine that builds every frame from scratch
  *    (`BaseEngine.buildSceneFromConfigs`) renders them at the same t, and
  *  - the route the engine took to its second frame is the one the scene is meant to take: moved
  *    in place, or cleared and rebuilt.
  * The animation engine is the export's and the animated window's; the preview engine is the
  * window of `--preview`, which has its own tracked states. */
class FourDEngineRoutingSuite extends AnyFlatSpec with Matchers:
  import FourDEngineRoutingSuite.*
  import FourDPathAgreementSuite.FrameAfter
  import FourDPathAgreementSuite.FrameBefore
  import ImageMeasure.*
  given ProfilingConfig = ProfilingConfig.disabled

  override def withFixture(test: NoArgTest): Outcome =
    if Try(OptiXRenderer.isLibraryLoaded && MengerRenderer.isLibraryLoaded).getOrElse(false)
    then super.withFixture(test)
    else cancel("OptiX native library not available")

  private val engines: List[(String, (Float => Scene) => Engine)] = List(
    ("animation engine", scene => RoutedAnimation(scene)),
    ("preview engine", scene => RoutedPreview(scene))
  )

  /** Renders `scene` at the two frames with the engine under test and, for what it should look
    * like, with the general build; what the engine did between the frames comes along. */
  private def renderBoth(engineFor: (Float => Scene) => Engine, scene: Float => Scene): Frames =
    val engine = engineFor(scene)
    val general = GeneralBuildAnimation(scene)
    def render(source: Engine, t: Int): Array[Byte] =
      source.frameAt(t.toFloat).getOrElse(fail(s"no render at t=$t"))
    try
      val built = render(engine, FrameBefore)
      val before = engine.log.counts
      val moved = render(engine, FrameAfter)
      Frames(
        built, moved, engine.log.counts - before,
        render(general, FrameBefore), render(general, FrameAfter)
      )
    finally
      engine.release()
      general.release()

  private def agrees(frames: Frames): Unit =
    withClue("the first frame: ") { frames.built shouldEqual frames.builtGeneral }
    withClue("the frame after it: ") { frames.moved shouldEqual frames.movedGeneral }
    val changed = differing(frames.moved, frames.built, allPixels(frames.moved), MovedTolerance)
    info(s"$changed pixels differ between the frames")
    withClue("the rotation must be visible in the render: ") { changed should be > MinMovedPixels }

  for
    (engineName, engineFor) <- engines
    material <- List(Material.Matte, Material.Film)
  do
    val name = if material == Material.Matte then "matte" else "film"

    // Faces and edge tubes, every object: TrackedEdges4D.
    s"The $engineName, given an edge-rendered, procedural-coloured 4D scene" should
      s"move it in place and render as the general build does, $name" in:
      val frames = renderBoth(engineFor, pair(material, edged = Seq(true, true)))
      agrees(frames)
      Route.of(frames.route) shouldBe Route.MovedEdgesAndFaces

    // Some objects with edges, some without: TrackedMixed4D.
    s"The $engineName, given a partly edge-rendered 4D scene" should
      s"move it in place and render as the general build does, $name" in:
      val frames = renderBoth(engineFor, pair(material, edged = Seq(true, false)))
      agrees(frames)
      Route.of(frames.route) shouldBe Route.MovedEdgesAndFaces

    // No edges: the in-place mesh path (RotationFastPath, TrackedMesh4D).
    s"The $engineName, given a procedural-coloured 4D scene without edges" should
      s"move it in place and render as the general build does, $name" in:
      val frames = renderBoth(engineFor, pair(material, edged = Seq(false, false)))
      agrees(frames)
      Route.of(frames.route) shouldBe Route.MovedMeshes

    // F97, task 4: the colouring "disappeared when a 3D sphere was added". That scene is not
    // 4D-only, so every frame is cleared and rebuilt, and it has to look as the general build.
    s"The $engineName, given a 4D scene with a sphere" should
      s"rebuild it every frame and render as the general build does, $name" in:
      val frames = renderBoth(engineFor, pair(material, edged = Seq(true, true), withSphere = true))
      agrees(frames)
      Route.of(frames.route) shouldBe Route.Rebuilt

object FourDEngineRoutingSuite:
  import FourDPathAgreementSuite.CameraEye
  import FourDPathAgreementSuite.CameraTarget
  import FourDPathAgreementSuite.CameraUp
  import FourDPathAgreementSuite.FieldOfViewDegrees
  import FourDPathAgreementSuite.FrameAfter
  import FourDPathAgreementSuite.FrameBefore
  import FourDPathAgreementSuite.LightDirection
  import FourDPathAgreementSuite.LightIntensity
  import FourDPathAgreementSuite.ObjectSize
  import FourDPathAgreementSuite.ObjectSpacing
  import FourDPathAgreementSuite.SphereRadius
  import FourDPathAgreementSuite.SphereY
  import FourDPathAgreementSuite.Size

  // The rotation (degrees) is the scene's t, so two frames are the two rotations of the
  // agreement suite; the animation is these two frames.
  private val FrameCount = 2
  private val EdgeRadius = 0.03f
  // xyz_rgb_local: every face takes its position as its colour.
  private val ProceduralXyzRgbLocal = 11

  // A route that moved nothing would render the first frame twice. Measured on the 200x150
  // render: 335 (film, no edges) to 1036 pixels differ between the frames; half the smallest.
  val MinMovedPixels = 160
  val MovedTolerance = 8

  private val camera = Camera(
    position = Vec3(CameraEye.x, CameraEye.y, CameraEye.z),
    lookAt = Vec3(CameraTarget.x, CameraTarget.y, CameraTarget.z),
    up = Vec3(CameraUp.x, CameraUp.y, CameraUp.z),
    fov = Some(Degrees(FieldOfViewDegrees))
  )
  private val light = Directional(
    Vec3(LightDirection.x, LightDirection.y, LightDirection.z), LightIntensity
  )

  /** A tesseract on each side, edge-rendered or not, and optionally a sphere low in the frame;
    * rotated by t degrees in the xw plane. */
  def pair(
    material: Material, edged: Seq[Boolean], withSphere: Boolean = false
  )(t: Float): Scene =
    val tesseracts = edged.zip(Seq(-ObjectSpacing, ObjectSpacing)).map { (isEdged, x) =>
      Tesseract(
        pos = Vec3(x, 0f, 0f),
        material = Some(material),
        size = ObjectSize,
        proceduralType = ProceduralXyzRgbLocal,
        projection = Some(Projection4DSpec(rotXW = Degrees(t))),
        edgeRadius = Option.when(isEdged)(EdgeRadius),
        edgeMaterial = Option.when(isEdged)(Material.Chrome)
      )
    }
    val sphere = Option.when(withSphere)(
      Sphere(pos = Vec3(0f, SphereY, 0f), material = Some(Material.Matte), size = SphereRadius)
    )
    Scene(camera = camera, objects = tesseracts.toList ++ sphere.toList, lights = List(light))

  /** What an engine did to its renderer: instance clears, and the in-place moves of edge
    * cylinders and of GPU-projected meshes. */
  final case class Counts(clears: Int, cylinderMoves: Int, meshMoves: Int):
    def -(earlier: Counts): Counts = Counts(
      clears - earlier.clears, cylinderMoves - earlier.cylinderMoves,
      meshMoves - earlier.meshMoves
    )

  final class RenderLog:
    private val state = AtomicReference(Counts(0, 0, 0))
    def counts: Counts = state.get
    def clear(): Unit = { state.updateAndGet(c => c.copy(clears = c.clears + 1)); () }
    def moveCylinders(): Unit =
      state.updateAndGet(c => c.copy(cylinderMoves = c.cylinderMoves + 1)); ()
    def moveMesh(): Unit = { state.updateAndGet(c => c.copy(meshMoves = c.meshMoves + 1)); () }

  /** How a frame reached the renderer. */
  enum Route:
    case Rebuilt, MovedEdgesAndFaces, MovedMeshes, Untouched

  object Route:
    def of(counts: Counts): Route =
      if counts.clears > 0 then Rebuilt
      else if counts.cylinderMoves > 0 && counts.meshMoves > 0 then MovedEdgesAndFaces
      else if counts.meshMoves > 0 then MovedMeshes
      else Untouched

  /** The renders of both frames by the engine and by the general build, and the route the
    * engine took to its second frame. */
  final case class Frames(
    built: Array[Byte], moved: Array[Byte], route: Counts,
    builtGeneral: Array[Byte], movedGeneral: Array[Byte]
  )

  /** The real renderer, counting the calls that tell the routes apart. */
  private final class RecordingRenderer(log: RenderLog) extends MengerRenderer:
    override def clearAllInstances(): Unit =
      log.clear()
      super.clearAllInstances()

    override def updateCylinderInstances(
      ids: Array[InstanceId], p0: Array[Float], p1: Array[Float], radii: Array[Float]
    ): Unit =
      log.moveCylinders()
      super.updateCylinderInstances(ids, p0, p1, radii)

    override def updateMesh4DProjection(
      meshIndex: MeshSlot, eyeW: Float, screenW: Float, rotXW: Float, rotYW: Float,
      rotZW: Float, centerX: Float, centerY: Float, centerZ: Float
    ): Unit =
      log.moveMesh()
      super.updateMesh4DProjection(
        meshIndex, eyeW, screenW, rotXW, rotYW, rotZW, centerX, centerY, centerZ
      )

  /** An engine rendering the frames of a scene function on a recording renderer. */
  trait Engine:
    def log: RenderLog
    def frameAt(t: Float): Option[Array[Byte]]
    def release(): Unit

  private val TwoFrames = TAnimationConfig(
    startT = FrameBefore.toFloat, endT = FrameAfter.toFloat, frames = FrameCount,
    savePattern = "unused-%d.png"
  )

  private def recordingWrapper(log: RenderLog): OptiXRendererWrapper =
    new OptiXRendererWrapper(ExecutionConfig().maxInstances):
      override protected def newRenderer: OptiXRenderer = RecordingRenderer(log)

  /** The engine of the export and of the animated window. */
  private class RoutedAnimation(scene: Float => Scene)(using ProfilingConfig)
      extends AnimationEngine(
        sceneFunction = scene,
        animConfig = TwoFrames,
        executionConfig = ExecutionConfig(),
        renderConfig = RenderConfig.Default,
        causticsSettings = CausticsSettings.Disabled
      ) with Engine:
    val log: RenderLog = RenderLog()

    override protected val rendererWrapper: OptiXRendererWrapper = recordingWrapper(log)

    /** What `render()` does between the GL calls. */
    def frameAt(t: Float): Option[Array[Byte]] =
      val configs = FrameRebuild.configsAt(scene, t, CausticsSettings.Disabled).get
      prepareFrame(configs, t, Size)
      rendererWrapper.renderScene(Size)

    def release(): Unit = rendererWrapper.dispose()

  /** The engine of the `--preview` window, which tracks its 4D scenes on its own. */
  private final class RoutedPreview(scene: Float => Scene)(using ProfilingConfig)
      extends PreviewEngine(
        initialSceneFunction = scene,
        initialPreviewConfig = TwoFrames,
        executionConfig = ExecutionConfig(),
        renderConfig = RenderConfig.Default,
        causticsSettings = CausticsSettings.Disabled
      ) with Engine:
    val log: RenderLog = RenderLog()

    override protected val rendererWrapper: OptiXRendererWrapper = recordingWrapper(log)

    def frameAt(t: Float): Option[Array[Byte]] =
      val configs = FrameRebuild.configsAt(scene, t, CausticsSettings.Disabled).get
      prepareFrame(configs, t.toDouble, Size)
      rendererWrapper.renderScene(Size)

    def release(): Unit = rendererWrapper.dispose()

  /** The same engine with the geometry of every frame built from scratch, as the static window
    * and a headless render of one frame build it (`BaseEngine.buildSceneFromConfigs`). */
  private final class GeneralBuildAnimation(scene: Float => Scene)(using ProfilingConfig)
      extends RoutedAnimation(scene):
    override private[menger] def updateFrameGeometry(
      configs: SceneConverter.SceneConfigs, newSpecs: List[ObjectSpec],
      renderer: OptiXRenderer, t: Float
    ): Try[Unit] =
      restoringAfter(renderer, configs, newSpecs, t):
        clearScene(renderer)
        buildSceneFromConfigs(configs, renderer)
