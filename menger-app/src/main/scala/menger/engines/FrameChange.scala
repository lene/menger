package menger.engines

import menger.config.PlaneConfig
import menger.engines.scene.TrackedMesh4D
import menger.spec.ObjectSpec

/** What a new frame changes in the scene the renderer already holds, so that a frame rebuilds
  * only what it must (menger#86). Camera, lights, background and fog are set on every frame
  * anyway; they never need a rebuild. */
enum FrameChange:
  /** Same objects, planes and environment map: nothing to rebuild. */
  case Unchanged
  /** The same meshes and acceleration structures serve this frame: only a level's fraction, a
    * material, a pose or a 4D view differ, which are set on the instances the renderer holds
    * (`TrackedMesh4D`, menger#191). The engine falls back to a rebuild when it holds no tracked
    * scene to update, or the update fails. */
  case InPlace
  case Rebuild

object FrameChange:

  /** The part of a frame that its instances are built from. */
  final case class Geometry(
    specs: List[ObjectSpec],
    planes: List[PlaneConfig],
    envMap: Option[String],
    animatedTextures: Boolean
  )

  object Geometry:
    def of(configs: SceneConverter.SceneConfigs): Geometry =
      val specs = configs.scene.objectSpecs.getOrElse(List.empty)
      Geometry(specs, configs.planes, configs.envMap, WithAnimation.hasVideoSources(configs, specs))

  /** A frame with a video texture is never unchanged: its frames advance with t. Equality is
    * conservative: a spec holding a function or a mesh array compares by reference, so a scene
    * function that creates a new one per frame rebuilds, as before. */
  def classify(
    previous: Option[Geometry], next: Geometry, allowInPlace: Boolean = true
  ): FrameChange =
    if previous.contains(next) && !next.animatedTextures then Unchanged
    else if allowInPlace && previous.exists(canUpdateInPlace(_, next)) then InPlace
    else Rebuild

  // Planes and the environment map are instances and a texture of their own: they are never
  // moved, and neither is a video frame, which advances with t.
  private def canUpdateInPlace(previous: Geometry, next: Geometry): Boolean =
    !previous.animatedTextures && !next.animatedTextures &&
      previous.planes == next.planes && previous.envMap == next.envMap &&
      TrackedMesh4D.canUpdateInPlace(previous.specs, next.specs)
