package menger.engines

import io.github.lene.optix.OptiXRenderer
import menger.common.CausticsConfig
import menger.common.Light
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.common.Vector
import menger.config.CameraConfig
import menger.config.CausticsSettings
import menger.config.OptiXEngineConfig
import menger.config.SceneConfig
import menger.dsl.Camera
import menger.dsl.Caustics
import menger.dsl.Scene
import menger.dsl.Sphere
import menger.optix.CameraState
import menger.scene.LoadError
import menger.optix.SceneConfigurator
import menger.spec.ObjectSpec
import org.scalamock.scalatest.MockFactory
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// Review 2026-10-14 (menger#101): a reload is checked before the current scene is torn down,
// and a scene over the budget never reaches the renderer on any build path. The mocked renderer
// has no expectations, so any call on it fails the test.
class LiveReloadSuite extends AnyFlatSpec with Matchers with MockFactory:

  given ProfilingConfig = ProfilingConfig.disabled

  private val sponge5 = ObjectSpec(objectType = "sponge", level = Some(5f))

  "LiveReload.precheck" should "accept a scene the renderer can build" in:
    TestEngine().check(List(ObjectSpec("sphere"), ObjectSpec("cube"))).isSuccess shouldBe true

  it should "refuse a scene over the scene budget" in:
    val result = TestEngine().check(List(sponge5, sponge5))
    result.failed.get.getMessage should include("scene over budget")

  // menger#138: the engine still holds the previous scene's accumulation when a reload is checked.
  it should "judge the reloaded scene on its own accumulation frames" in:
    val result = TestEngine().check(List(ObjectSpec("sphere")), accumulation = 256)
    result.failed.get.getMessage should include("renders per frame")

  // The F94 scene: edges of a level-3 tesseract sponge need more instances than the renderer has.
  it should "refuse a scene its builder rejects, with the validator's own reason" in:
    val edges =
      ObjectSpec(objectType = "tesseract-sponge", level = Some(3f), edgeRadius = Some(0.02f))
    TestEngine().check(List(edges)).failed.get.getMessage should include("instances")

  "BaseEngine.buildSceneFromConfigs" should "refuse an over-budget scene before the renderer" in:
    val renderer = mock[OptiXRenderer]
    val result = TestEngine().build(configsFor(List(sponge5, sponge5)), renderer)
    result.failed.get.getMessage should include("scene over budget")

  it should "judge a frame's scene on the frame's own accumulation frames" in:
    val renderer = mock[OptiXRenderer]
    val frame = configsFor(List(ObjectSpec("sphere"))).copy(accumulationFrames = 256)
    TestEngine().build(frame, renderer).failed.get.getMessage should include("renders per frame")

  // Reloading to a scene without `Caustics` is a fresh start: what the command line says, not
  // what the scene loaded before had.
  "InteractiveEngine.convertForReload" should "give a scene without caustics the command line's" in:
    val cliCaustics = CausticsSettings(CausticsConfig(enabled = true, iterations = 3), 2f)
    val loadedBefore = CausticsSettings(CausticsConfig(enabled = true, iterations = 9), 5f)
    val engine = interactiveEngine(caustics = loadedBefore, fallbackCaustics = cliCaustics)

    engine.convertForReload(Scene(Camera.Default, List(Sphere()))).caustics shouldBe cliCaustics

  it should "give a scene with caustics its own, intensity included" in:
    val engine = interactiveEngine(
      CausticsSettings.Disabled, CausticsSettings(CausticsConfig(enabled = true), 2f))
    val scene = Scene(Camera.Default, List(Sphere()), caustics = Some(Caustics(intensity = 7f)))

    engine.convertForReload(scene).caustics shouldBe
      CausticsSettings(Caustics(intensity = 7f).toCausticsConfig, 7f)

  // Usability review 2026-10, session 6 (menger#148): a rejected reload and a scene of another
  // kind used to be only a log line, so the window looked frozen. The title says it.
  "LiveReload" should "show a failed reload in the window title" in:
    val engine = TestEngine()
    engine.failReload(SceneFailure.Invalid("scene over budget"))
    engine.notes.last shouldBe Some("reload failed: scene over budget")

  it should "drop the note at the next good reload" in:
    val engine = TestEngine()
    engine.failReload(SceneFailure.Invalid("scene over budget"))
    engine.reload()
    engine.notes.last shouldBe None

  it should "show the latest failure, not an earlier one" in:
    val engine = TestEngine()
    engine.failReload(SceneFailure.Invalid("first"))
    engine.failReload(SceneFailure.Invalid("second"))
    engine.notes.last shouldBe Some("reload failed: second")

  it should "ask for a restart when the scene became animated" in:
    val engine = TestEngine()
    engine.changeKind(toAnimated = true)
    engine.notes.last shouldBe Some("restart to pick up the animated scene")

  it should "ask for a restart when the scene became static" in:
    val engine = TestEngine()
    engine.changeKind(toAnimated = false)
    engine.notes.last shouldBe Some("restart to pick up the static scene")

  "ReloadNote.failed" should "name the first compiler error of a scene that did not compile" in:
    val error = LoadError.CompileFailed(
      "S.scala", List(LoadError.Diagnostic(Some(12), "not found: value foo"),
                      LoadError.Diagnostic(Some(30), "other")))
    ReloadNote.failed(SceneFailure.Load(error)) shouldBe
      "reload failed: line 12: not found: value foo"

  it should "keep a long reason to one line of at most the maximum length" in:
    val note = ReloadNote.failed(SceneFailure.Invalid("x" * 500 + "\nsecond line"))
    val reason = note.stripPrefix(ReloadNote.FailedPrefix)
    reason.length shouldBe ReloadNote.MaxReasonLength
    reason should endWith("…")
    note should not include "\n"

  it should "keep only the first line of a short reason" in:
    ReloadNote.failed(SceneFailure.Invalid("too big\nmore")) shouldBe "reload failed: too big"

  "WindowTitle.compose" should "append the notes that are set, in order, separated by bars" in:
    WindowTitle.compose("Menger Sponges", List(Some("a"), None, Some("b"))) shouldBe
      "Menger Sponges | a | b"

  it should "be the bare title without notes" in:
    WindowTitle.compose("Menger Sponges", List(None, None)) shouldBe "Menger Sponges"

  "BuildPrecheck" should "find nothing in an empty scene" in:
    BuildPrecheck.problems(Nil) shouldBe empty

  private def interactiveEngine(
    caustics: CausticsSettings, fallbackCaustics: CausticsSettings
  ): InteractiveEngine =
    InteractiveEngine(OptiXEngineConfig.Testing.copy(
      scene = SceneConfig.multiObject(List(ObjectSpec("sphere"))),
      caustics = caustics, fallbackCaustics = fallbackCaustics))

  private def configsFor(specs: List[ObjectSpec]): SceneConverter.SceneConfigs =
    SceneConverter.SceneConfigs(
      scene = SceneConfig.multiObject(specs),
      camera = CameraConfig.Default,
      lights = List.empty,
      caustics = CausticsSettings(CausticsConfig())
    )

  private final class TestEngine extends BaseEngine(64) with LiveReload:
    private val eye = Vector[3](0f, 0f, 3f)
    override protected def sceneConfigurator: SceneConfigurator =
      SceneConfigurator(eye, Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), Array.empty[Light])
    override protected def cameraState: CameraState =
      CameraState(eye, Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f))
    override protected def renderConfig: RenderConfig = RenderConfig.Default
    override protected def textureDir: String = "."
    override protected def eventsFor: Option[java.io.File] = None

    // What the window would be told to show, in order.
    val notes = scala.collection.mutable.ListBuffer.empty[Option[String]]
    override protected def showReloadNote(note: Option[String]): Unit = notes += note

    private val file = java.io.File("scene.scala")
    def failReload(failure: SceneFailure): Unit = reloadFailed(file, failure)
    def reload(): Unit = reloaded("scene", "1 object(s)")
    def changeKind(toAnimated: Boolean): Unit = kindChanged(file, toAnimated)

    def check(specs: List[ObjectSpec], accumulation: Int = 1): scala.util.Try[Unit] =
      precheck(specs, accumulation)
    def build(configs: SceneConverter.SceneConfigs, renderer: OptiXRenderer): scala.util.Try[Unit] =
      buildSceneFromConfigs(configs, renderer)
