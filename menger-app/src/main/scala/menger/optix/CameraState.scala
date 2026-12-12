package menger.optix

import com.typesafe.scalalogging.LazyLogging
import io.github.lene.optix._
import menger.common.Const
import menger.common.ImageSize
import menger.common.Vector
import menger.config.CameraConfig

class CameraState(
  initialPos: Vector[3],
  initialLookat: Vector[3],
  initialUp: Vector[3],
  initialHorizontalFov: Float = Const.Renderer.horizontalFov
) extends LazyLogging:

  // Track the most recently set camera so updateCameraAspectRatio can re-apply it
  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var currentEye:    Vector[3] = initialPos
  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var currentLookAt: Vector[3] = initialLookat
  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var currentUp:     Vector[3] = initialUp
  // Horizontal FOV in degrees (aspect-ratio independent), from the scene; an animated scene may
  // change it from frame to frame.
  @SuppressWarnings(Array("org.wartremover.warts.Var"))
  private var currentHorizontalFov: Float = initialHorizontalFov

  /** The horizontal field of view later camera updates use unless they give their own. */
  def setHorizontalFov(degrees: Float): Unit =
    currentHorizontalFov = degrees

  def updateCamera(
    renderer: OptiXRenderer,
    eye: Vector[3],
    lookAt: Vector[3],
    up: Vector[3],
    horizontalFov: Float = currentHorizontalFov
  ): Unit =
    currentEye           = eye
    currentLookAt        = lookAt
    currentUp            = up
    currentHorizontalFov = horizontalFov
    renderer.setCamera(eye, lookAt, up, horizontalFovDegrees = horizontalFov)
    logger.debug(s"Updated camera: eye=(${eye(0)},${eye(1)},${eye(2)}), lookAt=(${lookAt(0)},${lookAt(1)},${lookAt(2)}), up=(${up(0)},${up(1)},${up(2)})")

  /** A frame's camera from the scene: view and field of view together. */
  def applySceneCamera(renderer: OptiXRenderer, camera: CameraConfig): Unit =
    updateCamera(renderer, camera.position, camera.lookAt, camera.up, camera.horizontalFov)

  /** A scene file's camera taking over the view (a live reload). `setView` moves the view and
    * ends in an `updateCamera` that gives no field of view of its own, so the file's angle is set
    * first: the other way round, the view would be drawn with the previous angle. */
  def adoptFileCamera(camera: CameraConfig)(
    setView: (Vector[3], Vector[3], Vector[3]) => Unit
  ): Unit =
    setHorizontalFov(camera.horizontalFov)
    setView(camera.position, camera.lookAt, camera.up)

  def updateCameraAspectRatio(renderer: OptiXRenderer, size: ImageSize): Unit =
    // Update cached image dimensions BEFORE re-applying the camera
    renderer.updateImageDimensions(size)
    renderer.setCamera(currentEye, currentLookAt, currentUp, horizontalFovDegrees = currentHorizontalFov)
