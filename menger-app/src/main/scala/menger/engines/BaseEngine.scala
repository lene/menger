package menger.engines

import java.util.concurrent.atomic.AtomicLong
import java.util.concurrent.atomic.AtomicReference

import scala.util.Failure
import scala.util.Try

import com.badlogic.gdx.Game
import com.typesafe.scalalogging.LazyLogging
import io.github.lene.optix.OptiXRenderer
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.dsl.Ambient
import menger.dsl.DenoiseMode
import menger.engines.scene.SceneBuilder
import menger.engines.scene.SceneCost
import menger.engines.scene.TrackedMeshes
import menger.engines.scene.TriangleBudget
import menger.engines.scene.VramBudget
import menger.failure.Fail
import menger.input.OptiXRenderResources
import menger.optix.CameraState
import menger.optix.OptiXRendererWrapper
import menger.optix.SceneConfigurator
import menger.spec.ObjectSpec
import menger.spec.ObjectType

abstract class BaseEngine(maxInstances: Int)(using protected val profilingConfig: ProfilingConfig)
    extends Game with RenderEngine with LazyLogging:

  protected val rendererWrapper: OptiXRendererWrapper = OptiXRendererWrapper(maxInstances)
  protected val renderResources: OptiXRenderResources = OptiXRenderResources(0, 0)
  protected def sceneConfigurator: SceneConfigurator
  protected def cameraState: CameraState
  /** Concrete engines provide their effective `RenderConfig`; used by
    * scene-build to honour render-quality flags such as `--gpu-project-4d`. */
  protected def renderConfig: RenderConfig
  protected def denoiseMode: DenoiseMode = DenoiseMode.Off
  /** The denoising the engine's frames use: what a window's warm-up must prepare (menger#146). */
  private[menger] def framesDenoiseMode: DenoiseMode = denoiseMode
  protected def accumulationFrames: Int = 1
  // The ambient model to set; None leaves the renderer's own default (occlusion).
  protected def ambient: Option[Ambient] = None

  protected def configureOutputMode(renderer: OptiXRenderer): Unit =
    renderer.setDenoisingEnabled(denoiseMode == DenoiseMode.Final)
    if accumulationFrames > 1 then renderer.setAccumulationFrames(accumulationFrames)
    applyAmbient(renderer, ambient)

  protected def ambientFor(configs: SceneConverter.SceneConfigs): Option[Ambient] = configs.ambient

  // A frame's denoising: an engine with a command-line override applies it to every frame.
  protected def denoiseModeFor(configs: SceneConverter.SceneConfigs): DenoiseMode =
    configs.denoiseMode

  protected def applyAmbient(renderer: OptiXRenderer, model: Option[Ambient]): Unit =
    model.foreach(a => renderer.setAmbient(AmbientMapping.toModel(a)))

  /** The settings a frame of `configs` sets before its build, for the engines whose scene
    * brings its own per frame. */
  protected def frameSettingsFor(
    configs: SceneConverter.SceneConfigs
  ): ReinitRestore.FrameSettings =
    ReinitRestore.FrameSettings(
      configs.render.getOrElse(renderConfig),
      denoiseModeFor(configs),
      configs.accumulationFrames,
      ambientFor(configs)
    )

  /** The settings of an engine that has one set for all its frames (or until a reload). */
  protected def engineFrameSettings: ReinitRestore.FrameSettings =
    ReinitRestore.FrameSettings(renderConfig, denoiseMode, accumulationFrames, ambient)

  // The sky the renderer holds: set again only when a builder's reinitialize dropped it or the
  // scene's env map changed, not on every rebuild (an HDR is re-read from disk), menger#198.
  private val appliedSky = new AtomicReference[Option[IblSetup.Sky]](None)

  protected def skyApplied: Option[IblSetup.Sky] = appliedSky.get

  /** The static env map of the first scene. An env-map video, set after it, replaces it as the
    * background. */
  protected def applyFirstSky(renderer: OptiXRenderer, envMap: Option[String]): Unit =
    appliedSky.set(IblSetup.applySky(renderer, textureDir, envMap, None, 0f, appliedSky.get))

  /** Sets what the renderer lost in a build that started with `capacityBefore` instances, or got
    * new values of (`force`): the one way every engine does it, see [[ReinitRestore]]. */
  protected def restoreAfterBuild(
    renderer: OptiXRenderer,
    held: ReinitRestore.Held,
    settings: ReinitRestore.FrameSettings,
    capacityBefore: Int,
    force: Boolean = false
  )(configureEnvMapVideo: Boolean => Unit): Unit =
    // A reinitialize that failed leaves a renderer without a native handle and capacity 0: there
    // is nothing to set on it, and a restore would only raise errors of its own.
    if renderer.maxInstances > 0 then appliedSky.set(ReinitRestore.restore(
      renderer, textureDir, held, settings, capacityBefore, appliedSky.get, force
    )(configureEnvMapVideo))

  /** Removes every instance and forgets the 4D states that tracked them (menger#138). */
  protected def clearSceneForgetting(renderer: OptiXRenderer, tracked: TrackedStates[?]): Unit =
    clearScene(renderer)
    tracked.forgetAll()

  /** Runs `rebuild`, a build that may reinitialize the renderer (which drops the frame's
    * settings, the caustics, the env map and the lighting, menger#198), then sets again what
    * the reinitialize dropped. The capacity is read before the build: it is how the
    * reinitialize is recognised. */
  protected def restoring[A](
    renderer: OptiXRenderer,
    held: ReinitRestore.Held,
    settings: ReinitRestore.FrameSettings
  )(configureEnvMapVideo: Boolean => Unit)(rebuild: => A): A =
    val capacityBefore = renderer.maxInstances
    val result = rebuild
    restoreAfterBuild(renderer, held, settings, capacityBefore)(configureEnvMapVideo)
    result

  // Override in concrete engines that need auto-adjustment (e.g. InteractiveEngine)
  protected def computeEffectiveMaxInstances(builder: SceneBuilder, specs: List[ObjectSpec]): Int =
    maxInstances

  /** The instance budget for `specs`: the configured `maxInstances`, or -- unless the user set
    * it explicitly -- twice what the scene needs when that exceeds it. */
  protected def autoAdjustedMaxInstances(
    builder: SceneBuilder,
    specs: List[ObjectSpec],
    userSetMaxInstances: Boolean
  ): Int =
    if userSetMaxInstances then maxInstances
    else
      val required = builder.calculateRequiredInstances(specs)
      val adjusted = BaseEngine.adjustedMaxInstances(required, maxInstances)
      if adjusted != maxInstances then
        logger.info(
          s"Auto-adjusting max instances: $maxInstances → $adjusted " +
          s"(scene requires $required)"
        )
      adjusted

  /** Compute the max-instances budget required to host `specs`, accounting for
    * mixed-scene splits (`SceneGroups.buildOrder`). Mirrors the dispatch logic in
    * `buildMixedSceneObjects` so the renderer can be reinitialised at the right size before
    * scene construction. */
  protected def requiredMaxInstancesFor(specs: List[ObjectSpec]): Int =
    if specs.isEmpty then maxInstances
    else maxInstancesForGroups(SceneGroups.buildOrder(specs))

  /** Each builder may have a very different instance footprint (edge rendering adds one
    * cylinder per edge, mesh builders are 1:1); take the max
    * so the dominant group lifts the limit when needed. */
  private def maxInstancesForGroups(groups: List[List[ObjectSpec]]): Int =
    groups.map { group =>
      GeometryRegistry.builderFor(group, textureDir)
        .map(b => computeEffectiveMaxInstances(b, group)).getOrElse(0)
    }.maxOption.getOrElse(0)

  // Must be provided by concrete engine — where texture assets live
  protected def textureDir: String

  // Triangles of the scene on the GPU: set when a build succeeds, zero when the scene is cleared
  // or a build fails. The next check counts them as free, since a rebuild clears them first
  // (menger#179).
  private val residentTriangles = AtomicLong(0L)

  /** The device's free memory; None until the renderer exists, or when the query fails.
    * Overridable so a test can play a GPU of any size. */
  protected def freeGpuMemoryBytes: Option[Long] = rendererWrapper.freeGpuMemoryBytes

  protected def firstRenderPending: Boolean = !rendererWrapper.hasRendered

  protected def maxHeapBytes: Long = Runtime.getRuntime.maxMemory

  private def gpuMemory: Option[VramBudget.GpuMemory] =
    freeGpuMemoryBytes.map(VramBudget.GpuMemory(_, residentTriangles.get, firstRenderPending))

  /** Refuses a scene over the scene-wide budget before any mesh is allocated, on every build
    * path -- start, reload, preview, animation (review 2026-10-14, menger#80/#107). The triangle
    * budget is the smaller of what the free GPU memory takes and what the JVM heap takes
    * (menger#179), the fixed `ResourceLimits.sceneMaxTriangles` where the GPU memory cannot be
    * read; the other budgets are `ResourceLimits`'. Caustics are left out: the validator checks
    * them from the DSL scene. A pure query: building a scene goes through [[building]].
    * `accumulation` is the candidate scene's own accumulation frames, not the engine's, which
    * are the previous scene's until the candidate is adopted (menger#138). */
  protected def withinBudget(specs: List[ObjectSpec], accumulation: Int): Try[Unit] =
    estimateWithinBudget(specs, accumulation).map(_ => ())

  /** [[withinBudget]], with the estimate the scene was passed on. */
  protected def estimateWithinBudget(
    specs: List[ObjectSpec], accumulation: Int
  ): Try[SceneCost.Estimate] =
    val budget = TriangleBudget.resolve(gpuMemory, maxHeapBytes)
    val estimate =
      SceneCost.estimate(specs, accumulation, SceneCost.CausticsLoad.None, budget.triangles)
    val origin = if estimate.triangles > budget.triangles && budget.origin.nonEmpty
      then s" [${budget.origin}]" else ""
    SceneCost.check(estimate)
      .left.map(problem => IllegalArgumentException(problem + origin))
      .map(_ => estimate)
      .toTry

  /** Checks the scene against the budget, then runs `build`: a build that succeeds leaves the
    * scene's triangles on the GPU, a failed one leaves none (it clears the old scene first). */
  protected def building(specs: List[ObjectSpec], accumulation: Int)(
    build: => Try[Unit]
  ): Try[Unit] =
    estimateWithinBudget(specs, accumulation).flatMap(recordingResident(_)(build))

  /** Runs `build` of a scene already checked as `estimate`, and records what is resident. */
  protected def recordingResident(estimate: SceneCost.Estimate)(build: => Try[Unit]): Try[Unit] =
    val built = Try(build).flatten
    residentTriangles.set(if built.isSuccess then estimate.triangles else 0L)
    built

  /** Removes every instance; what the scene held on the GPU counts as free from here on. */
  protected def clearScene(renderer: OptiXRenderer): Unit =
    renderer.clearAllInstances()
    residentTriangles.set(0L)

  protected def buildSceneFromSpecs(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    building(specs, accumulationFrames)(buildSpecsWithinBudget(specs, renderer))

  private def buildSpecsWithinBudget(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    RenderModeSelector.classify(specs) match
      case _ if SceneGroups.hasMixedEdge4D(specs) =>
        Try(buildMixedSceneObjects(specs, renderer))

      case SceneType.SimpleMixed(allSpecs, _) =>
        val analyticalCount = allSpecs.count(s => ObjectType.isAnalyticalPrimitive(s.objectType))
        logger.info(
          s"Mixed scene: $analyticalCount analytical + ${allSpecs.size - analyticalCount} mesh objects"
        )
        Try(buildMixedSceneObjects(allSpecs, renderer))

      case SceneType.Unsupported(allSpecs) =>
        val objectTypes = allSpecs.map(_.objectType).distinct
        Failure(UnsupportedOperationException(
          "Cannot mix analytical primitives with multiple different triangle mesh types. " +
          s"Objects: ${objectTypes.mkString(", ")}. " +
          "Analytical primitives can be mixed with one mesh type at a time."
        ))

      case sceneType =>
        GeometryRegistry.builderFor(specs, textureDir) match
          case Some(builder) =>
            val effectiveMaxInstances = computeEffectiveMaxInstances(builder, specs)
            builder.validateAndBuild(specs, renderer, effectiveMaxInstances)
          case None =>
            Failure(UnsupportedOperationException(s"No builder available for $sceneType"))

  protected def buildSceneFromConfigs(
    configs: SceneConverter.SceneConfigs,
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    val specs = configs.scene.objectSpecs.getOrElse(List.empty)
    building(specs, configs.accumulationFrames)(buildConfigSpecsWithinBudget(specs, renderer))

  private def buildConfigSpecsWithinBudget(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Try[Unit] =
    val sceneType = RenderModeSelector.classify(specs)
    sceneType match
      case _ if SceneGroups.hasMixedEdge4D(specs) =>
        Try(buildMixedSceneObjects(specs, renderer))
      case SceneType.TriangleMeshes(_) =>
        GeometryRegistry.builderFor(specs, textureDir) match
          case Some(builder) =>
            val effectiveMaxInstances = computeEffectiveMaxInstances(builder, specs)
            builder.validateAndBuild(specs, renderer, effectiveMaxInstances)
          case None => Failure(UnsupportedOperationException(s"No builder for $sceneType"))
      case SceneType.SimpleMixed(allSpecs, _) =>
        Try(buildMixedSceneObjects(allSpecs, renderer))
      case other =>
        GeometryRegistry.builderFor(specs, textureDir) match
          case Some(builder) =>
            val effectiveMaxInstances = computeEffectiveMaxInstances(builder, specs)
            builder.validateAndBuild(specs, renderer, effectiveMaxInstances)
          case None =>
            Failure(UnsupportedOperationException(s"Unsupported scene type: $other"))

  protected def rebuildGeometry(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Unit =
    // checked before clearing, so a refused scene leaves the old one standing
    building(specs, accumulationFrames)(Try(rebuildGeometryChecked(specs, renderer))).get

  private def rebuildGeometryChecked(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Unit =
    clearScene(renderer)
    RenderModeSelector.classify(specs) match
      case _ if SceneGroups.hasMixedEdge4D(specs) =>
        buildMixedSceneObjects(specs, renderer)

      case SceneType.SimpleMixed(allSpecs, _) =>
        logger.debug(s"Rebuilding mixed scene: ${allSpecs.size} objects")
        buildMixedSceneObjects(allSpecs, renderer)

      case SceneType.Unsupported(_) =>
        Fail.unsupported("rebuilding a complex mixed scene")

      case sceneType =>
        GeometryRegistry.builderFor(specs, textureDir) match
          case Some(builder) =>
            val effectiveMaxInstances = computeEffectiveMaxInstances(builder, specs)
            builder.validateAndBuild(specs, renderer, effectiveMaxInstances).get
          case None =>
            logger.warn(s"Cannot rebuild scene type: $sceneType")
            Fail.unsupported(s"rebuilding a scene of type $sceneType")

  /** Builds a scene `TrackedMeshes.isTrackable` takes, remembering its handles in `tracked` for
    * the frames that move it in place (menger#191); what is no tracked mesh is built group by
    * group as a mixed scene is. */
  protected def buildTrackedMeshes(
    tracked: TrackedStates[TrackedMeshes.State],
    specs: List[ObjectSpec],
    renderer: OptiXRenderer
  ): Try[Unit] =
    TrackedMeshes.build(
      specs, renderer, textureDir, computeEffectiveMaxInstances(_, specs),
      fixed => Try(buildMixedSceneObjects(fixed, renderer))
    )(using profilingConfig).map(tracked.mesh.set)

  /** Moves the tracked meshes to `specs` in place; false when there are none, they cannot take
    * the frame, or the device cannot hold the old and the new mesh of a vertex alpha update at
    * once (`TrackedMeshes.transientBytes`: the renderer builds the new one before it frees the
    * old one, a rebuild frees first), and the caller rebuilds. A move that throws is a rebuild
    * too, and the half-moved state goes: it used to escape `render()` and end the animation
    * (menger#103). */
  protected def moveTrackedMeshes(
    tracked: TrackedStates[TrackedMeshes.State],
    specs: List[ObjectSpec],
    renderer: OptiXRenderer
  ): Boolean =
    val moved = tracked.mesh.get.flatMap(InPlaceMove.attempt(_) { state =>
      Option.when(
        TrackedMeshes.canUpdateInPlace(state.specs, specs) &&
          deviceHolds(TrackedMeshes.transientBytes(state, specs))
      )(TrackedMeshes.updateInPlace(state, specs, renderer))
    })
    tracked.mesh.set(moved)
    moved.isDefined

  // Unknown free memory (no renderer, query failed) is no reason to refuse.
  private def deviceHolds(transientBytes: Long): Boolean =
    val free = freeGpuMemoryBytes
    val holds = free.forall(_ >= transientBytes)
    if !holds then
      val neededMiB = transientBytes / VramBudget.BytesPerMiB
      val freeMiB = free.getOrElse(0L) / VramBudget.BytesPerMiB
      logger.debug(
        s"Frame reuse is off for this frame: the old and the new mesh need $neededMiB MiB at " +
          s"once, $freeMiB MiB are free; rebuilding")
    holds

  /** Builds each `SceneGroups.buildOrder` group with its own builder: triangle meshes
    * TriangleMeshSceneBuilder (H-sponge-showcase-crash fix), edge-rendered 4D objects
    * TesseractEdgeSceneBuilder -- first, since it may reinitialize the renderer. */
  private def buildMixedSceneObjects(
    specs: List[ObjectSpec],
    renderer: io.github.lene.optix.OptiXRenderer
  ): Unit =
    val groups = SceneGroups.buildOrder(specs)
    val effectiveMaxInstances = maxInstancesForGroups(groups)
    groups.foreach { group =>
      GeometryRegistry.builderFor(group, textureDir)
        .map(_.validateAndBuild(group, renderer, effectiveMaxInstances).get)
        .getOrElse {
          val types = group.map(_.objectType).distinct.mkString(", ")
          Fail.unsupported(s"a scene builder for the types $types")
        }
    }

  // Default lifecycle — concrete engines override what they need
  override def create(): Unit = {}
  override def render(): Unit = {}
  override def resize(width: Int, height: Int): Unit = {}
  override def dispose(): Unit =
    renderResources.dispose()
    rendererWrapper.dispose()
    residentTriangles.set(0L)
  override def pause(): Unit  = {}
  override def resume(): Unit = {}

object BaseEngine:

  // The configured budget, or twice the scene's requirement (capped) when that exceeds it.
  def adjustedMaxInstances(required: Int, configured: Int): Int =
    if required > 0 && required > configured then
      Math.min(required * 2, menger.common.Const.maxInstancesLimit)
    else configured
