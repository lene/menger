package examples.dsl

import scala.language.implicitConversions

import menger.dsl._

/**
 * Example: a tesseract coloured per vertex by its w coordinate (menger#192).
 *
 * `Colouring.coordinates` gives the colour function the vertex's coordinates before projection,
 * `p(0)` x to `p(3)` w, after the view's rotation and in units of the tesseract's `size`, so w
 * runs from about -1 to 1. The colour multiplies the material's: here a white matte one, so the
 * tesseract shows the colour itself, blue on the side near the eye (w towards the eye is
 * positive) and red on the far side, with the colours blending across each face.
 *
 * Usage: --scene examples.dsl.ColouredTesseract
 */
object ColouredTesseract:
  private val wRange = 2f
  private val green = 0.35f
  private val size = 1.8f

  private def unit(x: Float): Float = math.min(1f, math.max(0f, x))

  // 0 at w = -1 and 1 at w = 1
  private def nearness(w: Float): Float = unit((w + 1f) / wRange)

  val colouring = Colouring.coordinates(p =>
    Color(1f - nearness(p(3)), green, nearness(p(3)), 1f)
  )

  val scene = Scene(
    camera = Camera(position = (0f, 2f, 5f), lookAt = (0f, 0f, 0f)),
    objects = List(
      Tesseract(material = Some(Material.Matte.copy(color = Color.White)), size = size,
        colouring = Some(colouring))
    ),
    lights = List(
      Directional(direction = (1f, -1f, -1f), intensity = 1.5f),
      Directional(direction = (-1f, -0.5f, 1f), intensity = 0.5f)
    ),
    planes = List(Plane(Y at -2, color = "#303030"))
  )

  SceneRegistry.register("coloured-tesseract", scene)
