package menger.dsl

import menger.spec.Degrees

/** Camera configuration for scene rendering.
  *
  * @param position Camera eye position in world space
  * @param lookAt Point the camera is looking at
  * @param up Camera up vector (typically (0, 1, 0))
  * @param fov Horizontal field of view in degrees, 1 to 179, whatever the image's aspect ratio
  *            (a taller image shows more above and below, not more to the sides). `None` is the
  *            renderer's default, 45 degrees. A smaller angle zooms in, a larger one widens the
  *            view; to frame a scene by moving the eye instead, change `position`.
  */
case class Camera(
  position: Vec3 = Vec3(0f, 0f, 3f),
  lookAt: Vec3 = Vec3.Zero,
  up: Vec3 = Vec3(0f, 1f, 0f),
  fov: Option[Degrees] = None
):
  fov.foreach(angle => FieldConstraints.checkFloat("Camera", "fov", angle.value))

object Camera:
  /** Default camera: looking at origin from (0, 0, 3) */
  val Default: Camera = new Camera()
