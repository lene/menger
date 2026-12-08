package examples.dsl

import scala.language.implicitConversions

import menger.dsl._
import menger.spec.PlaneRotation
import menger.spec.ProjectionSpec
import menger.spec.ProjectionStage

/**
 * Example: a sponge of five dimensions coloured by its eye distance at each of the two
 * down-projections (menger#192).
 *
 * `Colouring.eyeDistances` gives the colour function `d`: `d(0)` is the distance of the vertex
 * from the eye of the first projection (5D to 4D, along v), `d(1)` its distance from the eye of
 * the second (4D to 3D, along w), in units of the sponge's `size`. A vertex near an eye is
 * magnified by that projection; here the nearer, the brighter the red (`d(0)`) and the green
 * (`d(1)`), over a blue that stays. The colour multiplies the white matte material's.
 *
 * It is turned in the planes xv and xw, so the distances, and with them the colours, are not
 * those of the unturned sponge.
 *
 * Usage: --scene examples.dsl.ColouredPenteractSponge
 */
object ColouredPenteractSponge:
  private val dimension = 5
  private val level = 1f
  private val size = 1.6f
  private val stageEye = 4f
  private val stageScreen = 0.8f
  private val stageCount = 2
  private val stages = List.fill(stageCount)(ProjectionStage(stageEye, stageScreen))
  private val xvTurn = 25f
  private val xwTurn = 35f
  // the eye distances of this view lie between about 2.5 and 5.5
  private val nearest = 2.5f
  private val farthest = 5.5f
  private val blue = 0.6f

  private def unit(x: Float): Float = math.min(1f, math.max(0f, x))

  // 1 at the nearest distance, 0 at the farthest
  private def brightness(distance: Float): Float =
    unit((farthest - distance) / (farthest - nearest))

  val colouring = Colouring.eyeDistances(d =>
    Color(brightness(d(0)), brightness(d(1)), blue, 1f)
  )

  val scene = Scene(
    camera = Camera(position = (2.5f, 2f, 4f), lookAt = (0f, 0f, 0f)),
    objects = List(
      HypercubeSponge(
        dimension, level, material = Some(Material.Matte.copy(color = Color.White)), size = size,
        projection = Some(ProjectionSpec(
          dimension,
          planes = List(PlaneRotation("xv", xvTurn), PlaneRotation("xw", xwTurn)),
          stages = stages
        )),
        colouring = Some(colouring)
      )
    ),
    lights = List(
      Directional(direction = (1f, -1f, -1f), intensity = 1.5f),
      Directional(direction = (-1f, -0.5f, 1f), intensity = 0.5f)
    ),
    planes = List(Plane(Y at -2, color = "#303030"))
  )

  SceneRegistry.register("coloured-penteract-sponge", scene)
