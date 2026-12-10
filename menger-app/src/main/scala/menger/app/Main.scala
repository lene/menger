package menger.app

import java.lang.management.ManagementFactory
import java.nio.file.Paths

import scala.jdk.CollectionConverters._
import scala.jdk.OptionConverters._

import ch.qos.logback.classic.Level
import ch.qos.logback.classic.Logger
import com.badlogic.gdx.ApplicationListener
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3Application
import com.badlogic.gdx.backends.lwjgl3.Lwjgl3ApplicationConfiguration
import menger.assets.EnvMapSuns
import menger.cli.LightSpec
import menger.cli.MengerCLIOptions
import menger.cli.MengerExitException
import menger.common.Const
import menger.common.FogConfig
import menger.common.ImageSize
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.config.CameraConfig
import menger.config.EnvironmentConfig
import menger.config.ExecutionConfig
import menger.config.OptiXEngineConfig
import menger.config.PlaneConfig
import menger.config.SceneConfig
import menger.config.TAnimationConfig
import menger.dsl.DenoiseMode
import menger.dsl.LoadedScene
import menger.engines.AnimationEngine
import menger.engines.BaseEngine
import menger.engines.CliAnimationEngine
import menger.engines.InteractiveEngine
import menger.engines.PreviewEngine
import menger.engines.RenderEngine
import menger.engines.RenderLock
import menger.engines.SceneConverter
import menger.engines.SceneFailure
import menger.engines.VideoEngine
import menger.failure.Fail
import menger.optix.OptiXWarmUp
import menger.scene.RestrictedClasspath
import menger.tools.SceneValidator
import org.slf4j.LoggerFactory
import upickle.default.write

object Main:

  /** Shell convention for "killed by SIGINT": 128 + 2. */
  private val InterruptedExitCode = 130

  def main(args: Array[String]): Unit =
    try
      val opts = MengerCLIOptions(args.toList)
      configureLogging(opts.logLevel().toUpperCase)
      opts.display.toOption match
        // SA-AD-6: the display target is an explicit, injected parameter. A native windowing
        // library (GLFW/X11, via LWJGL) only ever reads DISPLAY from the process environment
        // at init time -- nothing in-process can override it once the JVM has started, so the
        // only way to honor an injected value is to re-exec as a child process that has it
        // set from the start. When --display is absent this branch is never taken, so every
        // existing invocation keeps today's in-process, ambient-environment behavior exactly.
        //
        // `!opts.headless()` (review round 2): a headless run opens no window, so DISPLAY is
        // irrelevant to it and the re-exec bought nothing but a second full JVM startup.
        case Some(display) if display.trim.isEmpty =>
          Fail.configuration("--display was given an empty value")
        case Some(display) if !opts.headless() => sys.exit(reExecWithDisplay(args, display))
        case _ => launchInProcess(opts)
    catch
      case e: MengerExitException => sys.exit(e.code)
      case e: Exception =>
        System.err.println(s"Error: ${e.getMessage}")
        // A bug's stack trace (menger#96, #103): nothing the user can do explains it, while a bad
        // option or a missing ffmpeg needs only its message. It used to print "Error: null".
        if SceneFailure.of(e).isBug then e.printStackTrace()
        sys.exit(1)

  /** SA-AD-16: the GPU is a single exclusive resource. Only the genuine interactive window --
    * a real-time session an `InteractiveEngine` drives for however long the user keeps it
    * open -- is gated; headless/preview/video/animation runs are one-shot batch renders
    * already sequential-only by existing convention (SA-AD-11), and this story's own
    * Boundaries explicitly excludes them from locking. A pure predicate, kept separate from
    * `launchInProcess`'s side-effecting match, so the discrimination itself (not just that
    * the code compiles) is directly unit-testable without touching `Lwjgl3Application`. */
  def shouldLock(rendering: RenderEngine, opts: MengerCLIOptions): Boolean =
    rendering match
      case _: InteractiveEngine => !opts.headless()
      // A real-time looping preview is an open-ended window session too, not a batch render.
      case p: PreviewEngine if p.realtime || p.everyFrame || p.loop => !opts.headless()
      case _ => false

  /** A run that opens a window for the user rather than rendering a fixed set of frames or a
    * single frozen t. */
  def isInteractiveWindow(opts: MengerCLIOptions): Boolean =
    !opts.headless() && !opts.tFrames.isSupplied && !opts.freezeT.isSupplied &&
      !opts.saveName.isSupplied

  /** Only labels the frame counter in the window title; real-time playback follows the clock. */
  private val RealtimePreviewNominalFrames = 100

  /** SA-AD-16's decision, composed: does this engine need the lock, and if so can it be had?
    * `None` means "run unlocked" (a batch render), `Some(Right(handle))` means the caller
    * holds it, `Some(Left(reason))` means refuse.
    *
    * Extracted in review round 2: `shouldLock`, `RenderLock.tryAcquire` and
    * `refusedResultJson` were each unit-tested in isolation but nothing composed them, so
    * deleting the entire guarded branch in `launchInProcess` left every test green -- the
    * sprint's headline GPU-exclusivity guarantee had no test that could observe whether it
    * was wired in at all. Only the `sys.exit` remains untestable. */
  def acquireLockIfNeeded(
    rendering: RenderEngine, opts: MengerCLIOptions
  ): Option[Either[String, RenderLock.Handle]] =
    if shouldLock(rendering, opts) then Some(RenderLock.tryAcquire(opts.renderLockPath()))
    else None

  private def launchInProcess(opts: MengerCLIOptions): Unit =
    val config = getConfig(opts)
    // A scene may take the sun from its env map (Sun.fromEnvMap) while it is built: it needs to
    // know where the maps are, and a render needs them to be there. Here, not in createEngine:
    // the setting is process-wide, and a test that creates an engine must not switch it for
    // every other test of its JVM.
    EnvMapSuns.configure(opts.textureDir(), strict = true)
    val rendering = createEngine(opts)
    rendering match
      case app: ApplicationListener =>
        // The warm-up runs inside the lock where there is one (the interactive window and the
        // real-time preview); a batch engine holds none and renders on the GPU unlocked too.
        def open(): Unit = openWindow(rendering, opts, () => Lwjgl3Application(app, config))
        acquireLockIfNeeded(rendering, opts) match
          case Some(Left(reason)) => reportRefusedAndExit(reason)
          case Some(Right(lock)) =>
            try open()
            finally lock.close()
          case None => open()
      case _ => Fail.internal("Engine must implement ApplicationListener")

  /** menger#146: the OptiX shaders compile in `warmUp`, before `start` opens the window -- done
    * on the window's GL thread, a cold compile (34-40 s) makes the desktop declare the window
    * "not responding" and take its input. A headless run opens no visible window and is left
    * as it was. Both steps are parameters so the order is unit-testable without a GPU or a
    * display. */
  def startWindow(opts: MengerCLIOptions, warmUp: () => Unit, start: () => Unit): Unit =
    if !opts.headless() then warmUp()
    start()

  /** `launchInProcess`'s way to a window: the warm-up for `rendering`'s frames (its denoising,
    * the window's size) and then `start`. The warm-up is a parameter only so a test can see what
    * it was given; the default is the one that runs. */
  def openWindow(
    rendering: RenderEngine, opts: MengerCLIOptions, start: () => Unit,
    warmUp: (Boolean, ImageSize) => Unit = warmUpOptiX
  ): Unit =
    val denoise = rendering match
      case engine: BaseEngine => engine.framesDenoiseMode == DenoiseMode.Final
      case _ => false
    startWindow(opts, () => warmUp(denoise, ImageSize(opts.width(), opts.height())), start)

  private def warmUpOptiX(denoise: Boolean, windowSize: ImageSize): Unit =
    OptiXWarmUp.run(denoise, windowSize, notice = System.err.println)

  /** Reuses `SceneValidator`'s SA-AD-5 tagged-result JSON shape rather than inventing a second
    * "refused" contract -- one tagged-result vocabulary across the validation gauntlet and
    * the render-exclusivity check. Pure JSON construction, kept separate from `sys.exit` so
    * the contract itself is directly testable (mirroring `buildReExecProcessBuilder`'s own
    * separation from `reExecWithDisplay`). `Main` already matches `ArchitectureSpec`'s
    * `.*Main.*` exemption for stdout/`sys.exit`, so no separate isolation object is needed. */
  def refusedResultJson(reason: String): String =
    write(SceneValidator.ValidationResult(SceneValidator.Tag.Refused, List(reason)), indent = 2)

  // `refused` exits with its contract code (contracts/process-result.json), the validator's 2; it
  // exited 1, the scene-defect code (review 2026-10-14, menger#100).
  private def reportRefusedAndExit(reason: String): Unit =
    print(refusedResultJson(reason))
    print(System.lineSeparator())
    sys.exit(SceneValidator.exitCodeFor(SceneValidator.Tag.Refused))

  /** Pure command/environment construction, kept separate from `reExecWithDisplay` so tests
    * can assert the child's environment carries the injected `DISPLAY` value without
    * actually starting a process (this environment has no real display to render into).
    * Strips every `--display`/`--display=value` occurrence from `rawArgs` before forwarding
    * them to the child (review round: stripping only the first occurrence left a second one
    * in place, which would re-trigger this same re-exec branch in the child and recurse) --
    * otherwise the child would see `--display` again and re-exec itself forever.
    *
    * Classpath: `RestrictedClasspath.fullClasspath` (story 5), not a bare
    * `System.getProperty("java.class.path")` (review round) -- that module's own doc comment
    * already established why the system property alone is incomplete under sbt's layered
    * classloaders ("neither alone is complete"); reusing the existing, already-correct
    * enumeration here rather than re-deriving a narrower one avoids reintroducing the same
    * gap in a second place. */
  /** The parent's own JVM options, minus the ones that must not be inherited by a child.
    *
    * Review round 2: the child was started as a bare `java -cp <cp> Main <args>`, dropping
    * every `-D` and `-X` the parent runs with. `menger-app/build.sbt` supplies
    * `-Djava.library.path=<mengerGeometry native>:/usr/local/cuda/lib64` through
    * `run / javaOptions`, and the packaged launcher does the same -- system properties are not
    * environment, so `ProcessBuilder`'s inherited environment never carried them. The child
    * therefore could not load libmengergeometry.so, which is the whole point of the window it
    * was re-exec'd to open.
    *
    * `-agentlib`/`-javaagent`/`-agentpath` are dropped: a debugger or profiler agent bound to
    * a fixed port in the parent makes the child fail to start on the same port. */
  private val NonInheritableJvmOptionPrefixes =
    List("-agentlib:", "-agentpath:", "-javaagent:")

  def inheritedJvmOptions: List[String] =
    ManagementFactory.getRuntimeMXBean.getInputArguments.asScala.toList
      .filterNot(opt => NonInheritableJvmOptionPrefixes.exists(opt.startsWith))

  def buildReExecProcessBuilder(rawArgs: Array[String], display: String): ProcessBuilder =
    val javaBin = Paths.get(System.getProperty("java.home"), "bin", "java").toString
    val classpath = RestrictedClasspath.fullClasspath
    val childArgs = stripDisplayFlag(rawArgs)
    val command =
      (List(javaBin) ++ inheritedJvmOptions ++ List("-cp", classpath, "menger.app.Main") ++
        childArgs.toList).asJava
    val builder = ProcessBuilder(command)
    builder.environment().put("DISPLAY", display)
    builder.inheritIO()
    builder

  private def stripDisplayFlag(args: Array[String]): Array[String] =
    val withoutValues = args.indices.filterNot { i =>
      args(i) == "--display" || (i > 0 && args(i - 1) == "--display")
    }
    withoutValues.map(args).filterNot(_.startsWith("--display=")).toArray

  /** Ties the child's lifetime to the parent's: without this, a parent terminated while
    * blocked in `waitFor()` (review round) would leave the child running detached --
    * orphaned, and still holding the render lock the whole point of this re-exec is to
    * eventually pass through to.
    *
    * The hook covers an *orderly* JVM shutdown -- SIGTERM, `sys.exit`, a supervisor's normal
    * stop. It does not and cannot cover SIGKILL, which the JVM never observes (review round 2
    * corrects the earlier comment here, which claimed both). A SIGKILL'd parent still orphans
    * the child; the OS releasing the render lock on the child's own exit is the backstop. */
  private def reExecWithDisplay(rawArgs: Array[String], display: String): Int =
    val process = buildReExecProcessBuilder(rawArgs, display).start()
    val shutdownHook = new Thread(() => if process.isAlive then process.destroy())
    Runtime.getRuntime.addShutdownHook(shutdownHook)
    try
      try process.waitFor()
      catch
        // Review round 2: this escaped to main's generic `case e: Exception`, which reports
        // exit 1 and loses both the child and its status. Kill the child we own, restore the
        // interrupt flag for anything above us, and report the conventional 128+SIGINT.
        case _: InterruptedException =>
          process.destroyForcibly()
          Thread.currentThread().interrupt()
          InterruptedExitCode
    finally
      try Runtime.getRuntime.removeShutdownHook(shutdownHook)
      catch case _: IllegalStateException => () // already shutting down -- hook will run anyway

  private def configureLogging(levelName: String): Unit =
    val level = Level.valueOf(levelName)
    // SLF4J returns the interface, but we need Logback's implementation to set the level
    LoggerFactory.getLogger(org.slf4j.Logger.ROOT_LOGGER_NAME) match
      case logger: Logger =>
        logger.setLevel(level)
      case other =>
        val className = other.getClass.getName
        System.err.println(s"Warning: Expected Logback Logger but got $className")
        System.err.println("Logging level not set.")

  def getConfig(opts: MengerCLIOptions): Lwjgl3ApplicationConfiguration =
    val config = Lwjgl3ApplicationConfiguration()
    config.disableAudio(true)
    config.setTitle(menger.input.GdxRuntime.DefaultWindowTitle)
    config.setWindowedMode(opts.width(), opts.height())
    config.setBackBufferConfig(
      Const.Display.colorBits, Const.Display.colorBits,
      Const.Display.colorBits, Const.Display.colorBits,
      Const.Display.depthBits, Const.Display.stencilBits,
      opts.antialiasSamples()
    )
    // OptiX rendering requires fixed resolution for optimal performance
    config.setResizable(false)
    // Headless mode: render without displaying window (for CI/CD, batch processing)
    if opts.headless() then
      config.setInitialVisible(false)
      config.setDecorated(false)
    config

  def createEngine(opts: MengerCLIOptions): RenderEngine =
    given ProfilingConfig = opts.profileMinMs.toOption match
      case Some(minMs) => ProfilingConfig.enabled(minMs)
      case None => ProfilingConfig.disabled

    opts.scene.toOption match
      case Some(sceneName) => createSceneBasedEngine(opts, sceneName)
      case None => createCliBasedOptiXEngine(opts)

  // F5/F57: only a real scene FILE can be hand-edited and picked up live, and only in an actual
  // interactive window -- a headless/frames/freeze-t run is a one-shot batch render that will
  // already have exited before any edit could matter.
  private def sceneFileToWatch(opts: MengerCLIOptions, sceneName: String): Option[java.io.File] =
    Some(new java.io.File(sceneName))
      .filter(f => isInteractiveWindow(opts) && sceneName.endsWith(".scala") && f.isFile)

  private def createSceneBasedEngine(opts: MengerCLIOptions, sceneName: String)(using ProfilingConfig): RenderEngine =
    // Ensure all example scene objects are initialized so short names are registered
    val _ = examples.dsl.SceneIndex

    import menger.scene.SceneLoader
    SceneLoader.load(sceneName) match
      case Right(LoadedScene.Animated(fn)) if opts.preview() =>
        val animConfig = TAnimationConfig(
          startT      = opts.startT(),
          endT        = opts.endT(),
          frames      = opts.tFrames.toOption.getOrElse(100),
          savePattern = ""
        )
        PreviewEngine(
          initialSceneFunction = fn,
          initialPreviewConfig = animConfig,
          executionConfig = buildExecutionConfig(opts),
          renderConfig    = opts.renderConfig,
          causticsSettings = opts.causticsSettings,
          denoiseModeOverride = cliDenoiseOverride(opts),
          ambientOverride = opts.ambient.toOption,
          userSetMaxInstances = opts.userSetMaxInstances,
          watchScenePath = sceneFileToWatch(opts, sceneName),
          idlePause       = opts.idlePauseSeconds().toDouble,
          loop            = opts.loop()
        )

      case Right(LoadedScene.Animated(fn)) if opts.tFrames.isSupplied =>
        // Multi-frame animation: create VideoEngine (with ffmpeg) or AnimationEngine (frames only)
        val animConfig = TAnimationConfig(
          startT = opts.startT(),
          endT = opts.endT(),
          frames = opts.tFrames(),
          savePattern = opts.saveName()
        )
        if opts.video.isSupplied then
          VideoEngine(
            sceneFunction = fn,
            animConfig = animConfig,
            executionConfig = buildExecutionConfig(opts),
            renderConfig = opts.renderConfig,
            causticsSettings = opts.causticsSettings,
            videoOutputPath = opts.video(),
            videoQuality = opts.videoQuality(),
            keepFrames = opts.keepFrames(),
            denoiseModeOverride = cliDenoiseOverride(opts),
            ambientOverride = opts.ambient.toOption,
            userSetMaxInstances = opts.userSetMaxInstances
          )
        else
          AnimationEngine(
            sceneFunction = fn,
            animConfig = animConfig,
            executionConfig = buildExecutionConfig(opts),
            renderConfig = opts.renderConfig,
            causticsSettings = opts.causticsSettings,
            denoiseModeOverride = cliDenoiseOverride(opts),
            ambientOverride = opts.ambient.toOption,
            userSetMaxInstances = opts.userSetMaxInstances
          )

      case Right(animated @ LoadedScene.Animated(fn))
          if animated.duration.isDefined && isInteractiveWindow(opts) =>
        // The scene declares its duration in seconds: play it looping, in real time or (with
        // `--playback every-frame`) rendering every frame -- what the scene agent's render
        // window needs to show an animation at all.
        val everyFrame = opts.playback() == MengerCLIOptions.EveryFramePlayback
        val duration = animated.duration.getOrElse(0f)
        PreviewEngine(
          initialSceneFunction = fn,
          initialPreviewConfig = TAnimationConfig(
            startT      = 0f,
            endT        = duration,
            frames      =
              if everyFrame then PreviewEngine.everyFrameCount(duration)
              else RealtimePreviewNominalFrames,
            savePattern = ""
          ),
          executionConfig = buildExecutionConfig(opts),
          renderConfig    = opts.renderConfig,
          causticsSettings = opts.causticsSettings,
          denoiseModeOverride = cliDenoiseOverride(opts),
          ambientOverride = opts.ambient.toOption,
          realtime        = !everyFrame,
          userSetMaxInstances = opts.userSetMaxInstances,
          watchScenePath = sceneFileToWatch(opts, sceneName),
          everyFrame      = everyFrame,
          idlePause       = opts.idlePauseSeconds().toDouble
        )

      case Right(loadedScene) =>
        // Static scene or animated scene evaluated at fixed t
        val freezeT = opts.freezeT.toOption.getOrElse(0f)
        val dslScene = loadedScene match
          case LoadedScene.Static(scene) => scene
          case LoadedScene.Animated(fn) => fn(freezeT)
        // F5: only a real scene FILE can be hand-edited and picked up live, and only in an
        // actual interactive window -- a headless/frames/freeze-t run is a one-shot batch
        // render that will already have exited before any edit could matter.
        createOptiXEngineFromDslScene(opts, dslScene, freezeT, sceneFileToWatch(opts, sceneName))

      case Left(loadError) =>
        val error = loadError.message
        System.err.println(s"Failed to load scene '$sceneName': $error")
        sys.exit(1)

  private def createOptiXEngineFromDslScene(
    opts: MengerCLIOptions, dslScene: menger.dsl.Scene, renderT: Float = 0f,
    watchScenePath: Option[java.io.File] = None
  )(using ProfilingConfig): InteractiveEngine =
    val configs = SceneConverter.convert(dslScene, opts.causticsSettings)
    val mergedRender = opts.renderConfigOver(configs.render.getOrElse(RenderConfig.Default)).copy(
      toneMappingOperator = configs.toneMappingOperator,
      toneMappingExposure = configs.toneMappingExposure,
    )
    val mergedDenoise = cliDenoiseOverride(opts).getOrElse(configs.denoiseMode)
    val mergedAccumulation =
      if opts.accumulationFrames.isSupplied then opts.accumulationFrames()
      else configs.accumulationFrames
    val engineConfig = OptiXEngineConfig(
      scene = configs.scene,
      camera = configs.camera,
      environment = EnvironmentConfig(
        planes = configs.planes,
        lights = configs.lights,
        background = configs.background,
        fog = configs.fog,
        envMap = configs.envMap,
        envMapVideo = configs.envMapVideo,
        iblEnabled = configs.iblEnabled,
        iblStrength = configs.iblStrength,
        iblSamples = configs.iblSamples,
        iblSunExclusion = configs.iblSunExclusion
      ),
      execution = buildExecutionConfig(opts),
      render = mergedRender,
      caustics = configs.caustics,
      fallbackCaustics = opts.causticsSettings,
      cross = opts.crossConfig,
      denoiseMode = mergedDenoise,
      accumulationFrames = mergedAccumulation,
      ambient = opts.ambientOver(configs.ambient)
    )
    InteractiveEngine(engineConfig, opts.userSetMaxInstances, renderT, watchScenePath)

  private def createCliBasedOptiXEngine(opts: MengerCLIOptions)(using ProfilingConfig): RenderEngine =
    val engineConfig = OptiXEngineConfig(
      scene = SceneConfig(objectSpecs = opts.objects.toOption.map(GlobalRotation(opts, _))),
      camera = CameraConfig(
        position = opts.cameraPos(),
        lookAt = opts.cameraLookat(),
        up = opts.cameraUp()
      ),
      environment = EnvironmentConfig(
        planes = opts.plane.toOption.toList.map(p => PlaneConfig(
          p,
          opts.planeColor.toOption,
          opts.planeMaterial.toOption.flatMap(s => menger.common.Material.fromName(s).toScala)
        )),
        lights = opts.light.toOption.getOrElse(List.empty).map(LightSpec.toCommonLight),
        envMap = opts.envMap.toOption,
        fog = opts.fog.toOption.map(f => FogConfig(f.density, f.color))
      ),
      execution = buildExecutionConfig(opts),
      render = opts.renderConfig,
      caustics = opts.causticsSettings,
      fallbackCaustics = opts.causticsSettings,
      cross = opts.crossConfig,
      denoiseMode = opts.denoiseMode,
      accumulationFrames = opts.accumulationFrames(),
      ambient = opts.ambient.toOption
    )
    opts.animate.toOption match
      case Some(animSpec) =>
        CliAnimationEngine(engineConfig, animSpec, opts.saveName.toOption)
      case None =>
        InteractiveEngine(engineConfig, opts.userSetMaxInstances)

  private def buildExecutionConfig(opts: MengerCLIOptions): ExecutionConfig =
    ExecutionConfig(
      fpsLogIntervalMs = opts.fpsLogInterval(),
      timeout = opts.timeout(),
      saveName = opts.saveName.toOption,
      enableStats = opts.stats() || opts.headless() || opts.statsJson.isSupplied,
      maxInstances = opts.maxInstances(),
      textureDir = opts.textureDir(),
      allowUniformRender = opts.allowUniformRender(),
      statsJsonPath = opts.statsJson.toOption
    )

  private def cliDenoiseOverride(opts: MengerCLIOptions): Option[DenoiseMode] =
    if opts.denoiseModeSupplied then Some(opts.denoiseMode) else None
