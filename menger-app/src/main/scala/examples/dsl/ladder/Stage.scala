package examples.dsl.ladder

import examples.dsl.ladder.Choreography.Segment
import menger.dsl._
import menger.spec.Degrees

/** The plinth the object rests above and the camera that frames both, as `framing` says. The
  * camera stands with the sun behind it, so it needs the sun's direction; the object's centre
  * stays at one height, so that its lowest point over the whole cycle, `restDepth` below the
  * centre, just clears the plinth. */
final case class Stage(sunDirection: Vec3, restDepth: Float, framing: Framing = Framing.default):
  import Stage._

  val plinth: Cylinder =
    Cylinder(p0 = Some(Vec3(0f, plinthTopY - plinthThickness, 0f)),
      p1 = Some(Vec3(0f, plinthTopY, 0f)), radius = Some(plinthRadius),
      material = Some(Material.matte(plinthColor)))

  // Where the camera stands, as a horizontal direction from the axis, with the sun behind it.
  private val awayFromSun =
    rotateAboutY(Vec3(sunDirection.x, 0f, sunDirection.z), cameraYawDegrees.toDouble).normalize

  // The direction from the aim to the camera, turned `azimuth` degrees round the vertical axis;
  // 0 is where the sun's side puts it, and then the result is exactly the unturned direction.
  private def directionAt(azimuth: Float): Vec3 =
    val turned = rotateAboutY(awayFromSun, azimuth.toDouble)
    val lift = math.toRadians(cameraElevationDegrees)
    Vec3(turned.x * math.cos(lift).toFloat, math.sin(lift).toFloat,
      turned.z * math.cos(lift).toFloat)

  private def viewUpOf(direction: Vec3): Vec3 = (Vec3.UnitY - direction * direction.y).normalize

  private def plinthFrontBottomOf(direction: Vec3): Vec3 =
    Vec3(direction.x, 0f, direction.z).normalize * plinthRadius +
      Vec3(0f, plinthTopY - plinthThickness, 0f)

  private val cameraDirection = directionAt(0f)

  /** Where the object's centre stays, at every t: its lowest point, in the lowest frame of the
    * cycle, is the clearance above the plinth. */
  val centre: Vec3 = Vec3(0f, plinthTopY + plinthClearance + restDepth, 0f)

  // The camera distance from `aim` at which `point` fits the frame: it projects at across /
  // (along + distance), `across` and `along` its offsets from the aim, at most the half tangent.
  private def fitDistance(point: Vec3, aim: Vec3, across: Vec3, along: Vec3, halfTan: Float)
      : Float =
    val offset = point - aim
    math.abs(offset.dot(across)) / (halfTan * framing.margin) + offset.dot(along)

  // The height above the centre the camera must keep in the frame: what `fit` says of the object.
  private def reachAbove(dimension: Int, last: Float): Float = framing.fit match
    case Fit.Bound  => Choreography.boundingRadius(dimension, last)
    case Fit.Extent => Choreography.halfExtent(dimension, last)

  // The plinth's colour scaled to a largest channel of 1: the stone's warm tint at full strength.
  private def stoneTint: Color =
    val colour = plinth.material.fold(Color.White)(_.color)
    val largest = math.max(colour.r, math.max(colour.g, colour.b))
    Color(colour.r / largest, colour.g / largest, colour.b / largest)

  /** The light the stone throws back at the object (menger#171): a point light between the camera
    * and the object, whose light at the object's centre is `bounceShare` of the sun's. Its falloff
    * is 1 / (1 + d^2) at distance d, so the intensity is scaled up by that. */
  def bounceLight(sunIntensity: Float): Point =
    val towardsCamera = Vec3(cameraDirection.x, 0f, cameraDirection.z).normalize
    val position = towardsCamera * bounceRadius + Vec3(0f, plinthTopY + bounceHeight, 0f)
    val distance = (position - centre).magnitude
    Point(position = position, color = stoneTint,
      intensity = bounceShare * sunIntensity * (1f + distance * distance))

  /** Aimed at the object's centre (decided by user 2026-12-11: "aim at object centre"), at the
    * distance that fits the object, the plinth's edge and width as seen from between the object
    * and the plinth, the distance it always had ("Keep the dolly"): the plinth's lower edge may
    * be cut off at the bottom of the frame. `azimuth` degrees round the vertical axis through the
    * aim (menger#209): the distance, the height and the tilt stay, so the object's framing,
    * symmetric about that axis, holds. */
  def cameraAt(segment: Segment, u: Float, azimuth: Float = 0f): Camera =
    val direction = directionAt(azimuth)
    val viewUp = viewUpOf(direction)
    val last = Choreography.extrusion(segment, u)
    val aim = centre
    val fitAim = Vec3(0f, (centre.y + plinthTopY) / 2f, 0f)
    val objectTop = centre + Vec3(0f, reachAbove(segment.dimension, last), 0f)
    val dolly = Choreography.halfExtent(segment.dimension, last) / Choreography.halfExtent(3, 1f)
    val tanHalfFovX = framing.tanHalfFovX
    val tanHalfFovY = tanHalfFovX / frameAspect
    val distance = List(cameraDistance * dolly, plinthRadius / (tanHalfFovX * framing.margin),
      fitDistance(objectTop, fitAim, viewUp, direction, tanHalfFovY),
      fitDistance(plinthFrontBottomOf(direction), fitAim, viewUp, direction, tanHalfFovY)).max
    Camera(
      position = aim + direction * distance,
      lookAt = aim,
      fov = Some(Degrees(framing.fovDegrees))
    )

object Stage:
  // The camera swings this far either way round the object's vertical axis over one cycle, 30
  // degrees in all, to show more of the background (menger#209). Decided by user 2026-12-11: "a
  // simple, slow steady sweep by 30 degrees over the entire duration of the animation, staying
  // centered on the object on the plinth" and, at the loop's seam, "Eased sweep there and back".
  val sweepAmplitudeDegrees = 15f

  /** The camera's azimuth in degrees, `share` of the way through the cycle: a sine of one period
    * per cycle, so that it is 0 at both ends and moves the same way there, and slowest at its
    * extremes. */
  def sweepDegrees(share: Float): Float =
    (sweepAmplitudeDegrees * math.sin(2.0 * math.Pi * share)).toFloat

  // `v` turned `degrees` round the vertical axis, x towards -z; 0 degrees returns v's x and z
  // bit for bit (cos 0 = 1, sin 0 = 0).
  private def rotateAboutY(v: Vec3, degrees: Double): Vec3 =
    val turn = math.toRadians(degrees)
    Vec3((v.x * math.cos(turn) + v.z * math.sin(turn)).toFloat, v.y,
      (-v.x * math.sin(turn) + v.z * math.cos(turn)).toFloat)

  private[ladder] val plinthTopY = -0.45f
  private val plinthThickness = 0.2f
  private val plinthRadius = 1.8f
  // The warm grey the plinth had (0.85, 0.82, 0.76), scaled to a largest channel of 0.28, for
  // physical lighting (albedo * E / pi). Decided by user 2026-11-14: "3. 0.28/1.0".
  private val plinthColor = Color(0.28f, 0.27012f, 0.25035f)
  // The bounce light stands this far from the plinth's axis toward the camera, this high above the
  // plinth's top; its light at the object's centre is this share of the sun's. Outside the plinth's
  // edge: above the plinth it left a dark patch in a bright ring on the top (moved out, decided by
  // user 2026-12-04: "move the bounce light out").
  private val bounceRadius = plinthRadius + 0.2f
  private val bounceHeight = 0.15f
  private val bounceShare = 0.08f
  // 0.01 above the plinth's top cap: a bottom face on the cap itself speckles the refraction.
  private[ladder] val plinthClearance = 0.01f
  // How far below its centre the object reaches, edge tubes included, in the lowest frame of the
  // cycle of each top dimension: the minimum over every frame at 30 fps and both ends of every
  // segment, for `Look.default`'s breath depths (the interim ones of lene/menger#202, 5, 3, 2, 1)
  // and edge radius, rounded up to 1e-5. RestHeightSuite recomputes it. Recomputed over the
  // derived 180 s cycle (menger#160, the old pace): tops 6, 7 and 8 moved, with the turns of
  // the cycle; 4 and 5 are as they were at 180 s. Recomputed for the default look's combined turn
  // schedule (`LadderTurns`, menger#200): the swing in 3D and the yz turn in 4D lower the object's
  // lowest corner, top 6 by 0.0140; the user accepted the object standing higher by 0.04 to 0.05.
  // The lowest point of a frame is its n-cube's lowest corner, and the cycle's lowest frame is a
  // solidifying cube mid-turn, so the object touches the plinth once per cycle and floats above
  // it otherwise.
  private val restDepths = Map(4 -> 1.02198f, 5 -> 1.12766f, 6 -> 1.35214f, 7 -> 1.68001f,
    8 -> 2.22399f)

  /** The depth below the centre to rest on for `top`; a thicker tube than the default look's
    * reaches `extraTube` further down. */
  private[ladder] def restDepth(top: Int, extraTube: Float = 0f): Float =
    restDepths(top) + math.max(0f, extraTube)

  // The sun behind the camera: 160 degrees round from the sun's rays puts the view 20 degrees off
  // them, 8 degrees down. The object is the star, not the sun, so it is lit face-on and its
  // shadows fall behind it, onto the plinth. Aimed at the object's centre. The field
  // of view of the `Framing` (45 degrees by default) is HORIZONTAL: fit the video's 16:9 frame,
  // 9/16 as tall as wide.
  private val cameraDistance = 4.5f
  private val cameraYawDegrees = 160f
  private val cameraElevationDegrees = 8f
  private val frameAspect = 16f / 9f
