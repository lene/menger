package examples.dsl

import scala.language.implicitConversions

import menger.dsl._
import menger.spec.Degrees

/**
 * Example: a camera with a narrow field of view
 *
 * `Camera.fov` is the HORIZONTAL field of view in degrees (1-179), the same whatever the image's
 * aspect ratio; left out it is 45 degrees. A smaller angle zooms in on the middle of the view
 * without moving the eye, so this scene stands the camera far back and sets 35 degrees to bring
 * the three spheres to the frame's width, with the flat perspective of a long lens.
 *
 * Usage: --scene examples.dsl.NarrowFieldOfView
 */
object NarrowFieldOfView:
  val scene = Scene(
    camera = Camera(
      position = (0f, 2f, 9f),
      lookAt = (0f, 0f, 0f),
      fov = Some(Degrees(35f))
    ),
    objects = List(
      Sphere(pos = (-1.9f, 0f, 0f), material = Material.Glass, size = 1f),
      Sphere(pos = (0f, 0f, 0f), material = Material.Chrome, size = 1f),
      Sphere(pos = (1.9f, 0f, 0f), material = Material.Gold, size = 1f)
    ),
    lights = List(
      Directional(direction = (1f, -1f, -1f), intensity = 1.2f),
      Directional(direction = (-1f, -0.5f, -1f), intensity = 0.5f)
    ),
    // The checkered floor shows the flat perspective of the narrow field, and gives the chrome
    // and the glass something to reflect and refract.
    planes = List(Plane.checkered(Y at -1, ("#FFFFFF", "#808080")))
  )

  SceneRegistry.register("narrow-field-of-view", scene)
