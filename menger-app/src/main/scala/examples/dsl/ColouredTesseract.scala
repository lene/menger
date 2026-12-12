package examples.dsl

import scala.language.implicitConversions

import menger.dsl._
import menger.spec.Projection4DSpec

/**
 * Example: two tesseracts coloured per vertex (menger#192).
 *
 * The colour function multiplies the material's colour: both have a white matte one, so each
 * shows the colour itself, blending across every face.
 *
 * The left one is coloured by `Colouring.viewCoordinates`, the vertex's coordinates `p` as the
 * projection receives them, after the view's rotation and in units of the tesseract's `size`:
 * w runs from about -1 to 1, red on the far side (w towards the eye is positive) to blue on the
 * near side, and the colours stay where they are in space as the tesseract turns through them.
 *
 * The right one is coloured by `Colouring.objectCoordinates`, the vertex in the tesseract's own
 * frame before any rotation: x, y and z give red, green and blue, painted on the tesseract so
 * that they turn with it.
 *
 * Both are turned in the xw and yw planes, so that the far cell shows beside the near one: without
 * a 4D turn the near cell hides the far one and the depth colouring shows a single colour.
 *
 * Usage: --scene examples.dsl.ColouredTesseract
 */
object ColouredTesseract:
  private val wRange = 2f
  private val green = 0.35f
  private val size = 1.5f
  private val offset = 1.7f
  private val turned = Some(Projection4DSpec(rotXW = 30f, rotYW = 20f))
  // an own-frame coordinate is in -0.5 to 0.5 in units of size
  private val unitCentre = 0.5f

  private def unit(x: Float): Float = math.min(1f, math.max(0f, x))

  // 0 at w = -1 and 1 at w = 1
  private def nearness(w: Float): Float = unit((w + 1f) / wRange)

  val byDepth = Colouring.viewCoordinates(p =>
    Color(1f - nearness(p(3)), green, nearness(p(3)), 1f)
  )

  val painted = Colouring.objectCoordinates(p =>
    Color(unit(p(0) + unitCentre), unit(p(1) + unitCentre), unit(p(2) + unitCentre), 1f)
  )

  private val material = Some(Material.Matte.copy(color = Color.White))

  val scene = Scene(
    camera = Camera(position = (0f, 2f, 6.5f), lookAt = (0f, 0f, 0f)),
    objects = List(
      // menger's camera has +x on the image's left
      Tesseract(pos = Vec3(offset, 0f, 0f), material = material, size = size,
        projection = turned, colouring = Some(byDepth)),
      Tesseract(pos = Vec3(-offset, 0f, 0f), material = material, size = size,
        projection = turned, colouring = Some(painted))
    ),
    lights = List(
      Directional(direction = (1f, -1f, -1f), intensity = 1.5f),
      Directional(direction = (-1f, -0.5f, 1f), intensity = 0.5f)
    ),
    planes = List(Plane(Y at -2, color = "#303030"))
  )

  SceneRegistry.register("coloured-tesseract", scene)
