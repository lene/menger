package menger.engines

import com.typesafe.scalalogging.LazyLogging
import menger.common.CausticsConfig
import menger.common.Const
import menger.common.FogConfig
import menger.common.Light
import menger.common.RenderConfig
import menger.common.{Color => CommonColor}
import menger.config.CameraConfig
import menger.config.CausticsSettings
import menger.config.IblSunExclusion
import menger.config.PlaneConfig
import menger.config.SceneConfig
import menger.dsl.Ambient
import menger.dsl.DenoiseMode
import menger.dsl.EnvMapSunMeasurement
import menger.dsl.EnvMapSunSource
import menger.dsl.Material
import menger.dsl.RenderSettings
import menger.dsl.Scene
import menger.dsl.SceneNode
import menger.dsl.Sun
import menger.dsl.ToneMapping
import menger.dsl.Transform
import menger.engines.scene.MaterialExtractor
import menger.spec.ObjectRotation
import menger.spec.ObjectSpec
import menger.video.EnvMapVideo

/** Extracted conversion from DSL Scene to rendering configs.
  *
  * Reusable by both Main (single scene) and AnimatedOptiXEngine (per-frame scene).
  */
object SceneConverter extends LazyLogging:

  /** Objects at or below this IOR refract negligibly and seed no caustics. */
  private val RefractiveIorThreshold = 1.05f

  case class SceneConfigs(
    scene: SceneConfig,
    camera: CameraConfig,
    lights: List[Light],
    caustics: CausticsSettings,
    background: Option[CommonColor] = None,
    planes: List[PlaneConfig] = List.empty,
    render: Option[RenderConfig] = None,
    fog: Option[FogConfig] = None,
    envMap: Option[String] = None,
    envMapVideo: Option[EnvMapVideo] = None,
    toneMappingOperator: Int = 0,
    toneMappingExposure: Float = 1.0f,
    iblEnabled: Boolean = false,
    iblStrength: Float = 1.0f,
    iblSamples: Int = 1,
    iblSunExclusion: Option[IblSunExclusion] = None,
    accumulationFrames: Int = 1,
    denoiseMode: DenoiseMode = DenoiseMode.Off,
    ambient: Option[Ambient] = None,
  )

  /** @param measureSun the sun of an env map, by its path: what leaves the map's own sun out of
    *                   its image-based lighting (the default reads and caches the `.hdr`)
    * @param knownObjectSpecs the specs of `dslScene.objects`, if the caller has made them (a
    *                   scene-graph scene's are flattened with their transforms regardless) */
  def convert(
    dslScene: Scene,
    fallbackCaustics: CausticsSettings,
    measureSun: String => Option[EnvMapSunMeasurement] = EnvMapSunSource.measure,
    knownObjectSpecs: Option[List[ObjectSpec]] = None
  ): SceneConfigs =
    validateEnvironmentMaps(dslScene)
    validateSceneMaterials(dslScene)
    val objectSpecs = dslScene.root match
      case Some(node) => flattenNode(node, Transform.Identity, None)
      case None       => knownObjectSpecs.getOrElse(dslScene.objects.map(_.toObjectSpec))
    val scene      = SceneConfig.multiObject(objectSpecs)
    val camera     = CameraConfig(
      position = dslScene.camera.position.toCommonVector,
      lookAt   = dslScene.camera.lookAt.toCommonVector,
      up       = dslScene.camera.up.toCommonVector,
      horizontalFov = dslScene.camera.fov.map(_.value).getOrElse(Const.Renderer.horizontalFov)
    )
    val lights     = dslScene.lights.map(_.toCommonLight)
    val causticsSettings = dslScene.caustics
      .map(c => CausticsSettings(c.toCausticsConfig, c.intensity)).getOrElse(fallbackCaustics)
    val caustics   = causticsSettings.config
    warnCausticsPreconditions(caustics, objectSpecs, lights)
    val background = dslScene.background.map(_.toCommonColor)
    val planes     = dslScene.planes.map(p => PlaneConfig(p.toPlaneSpec, Some(p.toPlaneColorSpec), p.material))
    val colouredTransparent = objectSpecs.exists(SceneConverter.isColouredTransparent)
    val render     = renderSettingsFor(dslScene.render, colouredTransparent, caustics.enabled)
      .map(effectiveRenderConfig(_, dslScene.toneMapping, colouredTransparent))
      .map(r => if caustics.enabled then r.copy(transparentShadows = true) else r)
    val fog        = dslScene.fog.map(f => FogConfig(f.density, f.color.toCommonColor))
    val envMap     = dslScene.envMap
    val envMapVideo = dslScene.envMapVideo
    val (tmOp, tmExp) = toToneMappingParams(dslScene.toneMapping)
    val (iblEnabled, iblStrength, iblSamples) = dslScene.ibl match
      case Some(ibl) if dslScene.envMap.isDefined || dslScene.envMapVideo.isDefined =>
        (true, ibl.strength, ibl.samples)
      case Some(_) =>
        logger.warn("IBL requested but no envMap set — IBL disabled")
        (false, 1.0f, 1)
      case None =>
        (false, 1.0f, 1)
    val iblSunExclusion    = if iblEnabled then sunExclusionOf(dslScene, measureSun) else None
    val accumulationFrames = dslScene.render.map(_.accumulation).getOrElse(1)
    val denoiseMode        = dslScene.render.map(_.denoise).getOrElse(DenoiseMode.Off)
    val ambient            = dslScene.render.flatMap(_.ambient)
    SceneConfigs(
      scene,
      camera,
      lights,
      causticsSettings,
      background,
      planes,
      render,
      fog,
      envMap,
      envMapVideo,
      tmOp,
      tmExp,
      iblEnabled,
      iblStrength,
      iblSamples,
      iblSunExclusion,
      accumulationFrames,
      denoiseMode,
      ambient
    )

  /** The cone of the scene's env map to leave out of its image-based lighting: the map's own sun,
    * when a `Sun` of the scene was measured from that very map (`Sun.fromEnvMap`) and stands
    * for it. Another map's sun, or a hand-made `Sun`, says nothing about this map.
    */
  private def sunExclusionOf(
    dslScene: Scene, measureSun: String => Option[EnvMapSunMeasurement]
  ): Option[IblSunExclusion] =
    dslScene.envMap
      .filter(path => dslScene.lights.exists {
        case sun: Sun => sun.measuredFromEnvMap.contains(path)
        case _        => false
      })
      .flatMap(measureSun)
      .map(sun => IblSunExclusion(sun.directionToSun.toCommonVector, sun.halfAngleDegrees))

  /** Flatten a SceneNode tree to a list of ObjectSpecs.
    *
    * Transform accumulation:
    *   child world transform = accumulate(parentWorld, node.transform)
    *   Applied to each leaf: position shifted by world translation + world scale,
    *   size multiplied by world scale, rotations added.
    *
    * Material inheritance:
    *   The nearest ancestor SceneNode.material applies to all descendants unless a
    *   descendant sets its own material. A geometry's own material takes highest precedence.
    *
    * @param node              Current node to process
    * @param parentWorldTransform World transform accumulated from the root to this node's parent
    * @param inheritedMaterial   Material resolved from ancestor nodes (nearest ancestor wins)
    * @return Flattened list of ObjectSpecs with world transforms and materials applied
    */
  def flattenNode(
    node: SceneNode,
    parentWorldTransform: Transform,
    inheritedMaterial: Option[Material]
  ): List[ObjectSpec] =
    val worldTransform    = Transform.accumulate(parentWorldTransform, node.transform)
    val effectiveMaterial = node.material.orElse(inheritedMaterial)
    val leafSpecs = node.geometry.toList.map { obj =>
      applyWorldTransform(applyInheritedMaterial(obj.toObjectSpec, effectiveMaterial), worldTransform)
    }
    val childSpecs = node.children.flatMap(child =>
      flattenNode(child, worldTransform, effectiveMaterial)
    )
    leafSpecs ++ childSpecs

  private def applyWorldTransform(spec: ObjectSpec, world: Transform): ObjectSpec =
    spec.copy(
      x    = world.translation.x + world.scale * spec.x,
      y    = world.translation.y + world.scale * spec.y,
      z    = world.translation.z + world.scale * spec.z,
      size = world.scale * spec.size,
      rotation = ObjectRotation(
        world.rotation.x + spec.rotX,
        world.rotation.y + spec.rotY,
        world.rotation.z + spec.rotZ
      )
    )

  private def applyInheritedMaterial(spec: ObjectSpec, inherited: Option[Material]): ObjectSpec =
    inherited match
      case None           => spec
      case Some(material) =>
        if spec.material.isDefined then spec
        else spec.copy(material = Some(material.toCoreMaterial))

  private def validateSceneMaterials(dslScene: Scene): Unit =
    dslScene.objects.foreach(_.materialsToValidate.foreach(warnMaterial))

  private def validateEnvironmentMaps(dslScene: Scene): Unit =
    require(
      dslScene.envMap.isEmpty || dslScene.envMapVideo.isEmpty,
      "envMap and envMapVideo are mutually exclusive"
    )

  private def warnMaterial(material: Material): Unit =
    material.validate().foreach(w => logger.warn(s"[Material] $w"))

  /** Caustics need a refractive/reflective caster and a light to emit photons from. Missing
    * either yields an empty caustic map — warn (never fail) so a misconfigured scene is obvious.
    */
  private def warnCausticsPreconditions(
    caustics: CausticsConfig, objects: List[ObjectSpec], lights: List[Light]
  ): Unit =
    if caustics.enabled then
      // ponytail: a refractive material preset applied without an explicit `ior=` isn't
      // inspected here; a missed object only suppresses the hint, never blocks the render.
      if !objects.exists(_.ior > RefractiveIorThreshold) then
        logger.warn(s"[Caustics] enabled but no refractive object (ior > $RefractiveIorThreshold)" +
          " in scene — the caustic map will be empty")
      if lights.isEmpty then
        logger.warn("[Caustics] enabled but scene has no lights — no photons will be emitted")

  // Tone-mapping operator ids passed to the GPU. These MUST stay in sync with the TONEMAP_*
  // constants and applyToneMapping in optix-jni/src/main/native/shaders/helpers.cu, which every
  // shader that turns a radiance into a display value (surfaces, the env map background in
  // miss_plane.cu, caustics) calls.
  private object ToneMapOp:
    val None     = 0
    val Reinhard = 1
    val Aces     = 2

  private def toToneMappingParams(tm: ToneMapping): (Int, Float) = tm match
    case ToneMapping.None          => (ToneMapOp.None, 1.0f)
    case ToneMapping.Reinhard(exp) => (ToneMapOp.Reinhard, exp)
    case ToneMapping.ACES(exp)     => (ToneMapOp.Aces, exp)

  /** `RenderSettings.toRenderConfig` alone never carries tone mapping -- it's a separate
    * top-level `Scene` field, not part of `RenderSettings` -- so every consumer of
    * `SceneConfigs.render` that calls `renderer.setRenderConfig` directly (an animation frame
    * after the first, `--preview`, the F5 live-reload path) reset tone mapping to off,
    * because `RenderApi.setRenderConfig` also pushes `RenderConfig`'s own (always-default)
    * tone-mapping fields to the GPU (usability review 2026-09, T2#8). Folding it in here,
    * once, is the fix all of those call sites pick up for free. */
  private def effectiveRenderConfig(
    settings: RenderSettings, toneMapping: ToneMapping, colouredTransparent: Boolean
  ): RenderConfig =
    val (tmOp, tmExp) = toToneMappingParams(toneMapping)
    settings.toRenderConfigFor(colouredTransparent)
      .copy(toneMappingOperator = tmOp, toneMappingExposure = tmExp)

  /** The scene's render settings, or the defaults when transparent shadows must be on without
    * them: for a coloured transparent object (`TransparentShadows.Auto`; decided by user
    * 2026-10-23: "yes" to Auto for a scene without render settings, menger#128), and with
    * caustics, which turn transparent shadows on whatever the scene says (decided by user
    * 2026-10-23: "caustics should always imply transparent shadows"). Otherwise None, so the
    * command line's render settings stay in force for the scene. */
  private def renderSettingsFor(
    render: Option[RenderSettings], colouredTransparent: Boolean, caustics: Boolean
  ): Option[RenderSettings] =
    render.orElse(Option.when(colouredTransparent || caustics)(RenderSettings.Default))

  // A colour channel spread below this reads as grey, white or black: clear glass, not coloured.
  private val GreySpread = 0.05f

  /** A transparent object whose shadow can show a colour: its material or colour is tinted, or
    * a procedural pattern colours it (`TransparentShadows.Auto`, menger#128). */
  def isColouredTransparent(spec: ObjectSpec): Boolean =
    val material = MaterialExtractor.extract(spec)
    val c = material.color
    val spread = math.max(c.r, math.max(c.g, c.b)) - math.min(c.r, math.min(c.g, c.b))
    c.a < 1f && (spec.procedural.proceduralType != 0 || spread > GreySpread)
