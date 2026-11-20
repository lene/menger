package examples.dsl.ladder.variants

import com.typesafe.scalalogging.LazyLogging
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Framing
import examples.dsl.ladder.WorldMesh
import examples.dsl.ladder.WorldMesh.Point
import menger.dsl.Camera
import menger.dsl.Cylinder
import menger.dsl.Vec3

/** Where a world point falls in the frame of a camera, from geometry alone: x and y in units of
  * the frame's half width and half height, so that the frame is -1 to 1 on both axes. */
object F194Projection:
  val frameAspect: Float = 16f / 9f

  final case class Screen(x: Float, y: Float)

  /** The extent of a point set on the screen: its corners, in frame units. */
  final case class Extent(minX: Float, maxX: Float, minY: Float, maxY: Float):
    /** The share of the frame's height (width) the extent spans. */
    def heightShare: Float = (maxY - minY) / 2f
    def widthShare: Float = (maxX - minX) / 2f
    def cropped: Boolean = minX < -1f || maxX > 1f || minY < -1f || maxY > 1f

    /** The box round both extents. */
    def union(other: Extent): Extent =
      Extent(math.min(minX, other.minX), math.max(maxX, other.maxX),
        math.min(minY, other.minY), math.max(maxY, other.maxY))

    /** How far the extent reaches from the frame's centre, in half frames: 1 is the border. */
    def reach: Float = List(-minX, maxX, -minY, maxY).max

  /** `point` seen by `camera` with a horizontal field of `fovDegrees` and a 16:9 frame. */
  def project(camera: Camera, fovDegrees: Float, point: Vec3): Screen =
    val view = (camera.lookAt - camera.position).normalize
    val right = view.cross(camera.up).normalize
    val up = right.cross(view)
    val offset = point - camera.position
    val depth = offset.dot(view)
    val halfTanX = math.tan(math.toRadians(fovDegrees / 2.0)).toFloat
    Screen(offset.dot(right) / depth / halfTanX,
      offset.dot(up) / depth / (halfTanX / frameAspect))

  /** The extent of `points`, each swollen by `radius` (an edge tube) in every direction on the
    * screen; `radius` 0 for bare points. */
  def extentOf(camera: Camera, fovDegrees: Float, points: Seq[Vec3], radius: Float = 0f): Extent =
    val view = (camera.lookAt - camera.position).normalize
    val halfTanX = math.tan(math.toRadians(fovDegrees / 2.0)).toFloat
    val boxes = points.map: point =>
      val screen = project(camera, fovDegrees, point)
      val depth = (point - camera.position).dot(view)
      val (swellX, swellY) = (radius / depth / halfTanX, radius / depth / (halfTanX / frameAspect))
      (screen.x - swellX, screen.x + swellX, screen.y - swellY, screen.y + swellY)
    Extent(boxes.map(_._1).min, boxes.map(_._2).max, boxes.map(_._3).min, boxes.map(_._4).max)

/** The numbers of the #194 card (menger#194) that need no render: for each framing, over every
  * frame of the cycle at 30 fps, the share of the frame's height the object and the plinth fill
  * at their largest and smallest, and every frame where a corner falls outside the frame. The
  * object is its hull (a sponge lies inside its n-cube, a projection keeps the hull), swollen by
  * its edge tubes; the plinth is its two rims. Run with
  * `sbt "mengerApp/runMain examples.dsl.ladder.variants.F194Numbers"`.
  *
  * The renderer's field of view is fixed at 45 degrees; a variant of another field renders only
  * when the launcher is started with `-Dmenger.horizontalFovDegrees=<degrees>`. */
object F194Numbers extends LazyLogging:
  import F194Projection.*

  private val framesPerSecond = 30
  private val rimSamples = 90

  private final case class Frame(
    t: Float, label: String, objectExtent: Extent, plinthExtent: Extent)

  def main(args: Array[String]): Unit =
    val timeline = F194Framing.timeline
    logger.info(s"cycle ${timeline.cycle} s, ${frameTimes.length} frames at $framesPerSecond fps")
    val hulls = frameTimes.map(hullAt)
    F194Framing.rows.foreach((name, framing) => report(name, framing, hulls))
    F194Framing.rows.foreach((name, framing) => reportMoments(name, framing))

  private def frameTimes: Vector[Float] =
    Vector.tabulate((F194Framing.timeline.cycle * framesPerSecond).toInt)(
      _.toFloat / framesPerSecond)

  // The framing moves only the camera, so the object and the plinth of a frame are the same in
  // every row: their points are found once.
  private final case class Hull(t: Float, points: Seq[Vec3], tube: Float, rim: Seq[Vec3])

  private def hullAt(t: Float): Hull =
    val scene = DimensionLadder.sceneAt(t, look = F194Framing.look(F194Framing.today))
    val spec = scene.objects.last.toObjectSpec
    val hull = spec.copy(level = spec.level.map(_ => 0f))
    val points = WorldMesh.corners(hull).map(toVec).toSeq
    val rim = scene.objects.collect { case c: Cylinder => c }.flatMap(rimOf)
    Hull(t, points, spec.edgeRadius.getOrElse(0f), rim)

  private def toVec(p: Point): Vec3 = Vec3(p._1, p._2, p._3)

  private def rimOf(plinth: Cylinder): Seq[Vec3] =
    val (bottom, top) = (plinth.p0.getOrElse(Vec3.Zero), plinth.p1.getOrElse(Vec3.Zero))
    val radius = plinth.radius.getOrElse(0f)
    for
      end <- Seq(bottom, top)
      i <- 0 until rimSamples
      angle = 2.0 * math.Pi * i / rimSamples
    yield end + Vec3((radius * math.cos(angle)).toFloat, 0f, (radius * math.sin(angle)).toFloat)

  private def frameOf(framing: Framing, hull: Hull): Frame =
    val timeline = F194Framing.timeline
    val camera = DimensionLadder.sceneAt(hull.t, look = F194Framing.look(framing)).camera
    val (segment, u) = timeline.segmentAt(timeline.phaseOf(hull.t))
    Frame(hull.t, s"${segment.kind}(${segment.dimension}) u=${"%.2f".format(u)}",
      extentOf(camera, framing.fovDegrees, hull.points, hull.tube),
      extentOf(camera, framing.fovDegrees, hull.rim))

  private def report(name: String, framing: Framing, hulls: Vector[Hull]): Unit =
    val frames = hulls.map(frameOf(framing, _))
    logger.info(s"== $name: fov ${framing.fovDegrees}, margin ${framing.margin}, fit ${framing.fit}")
    summarise("object", frames, _.objectExtent)
    summarise("plinth", frames, _.plinthExtent)
    summariseUnion(frames)

  // How much of the frame the object and the plinth together use: the slack the margin leaves.
  private def summariseUnion(frames: Vector[Frame]): Unit =
    def both(f: Frame) = f.objectExtent.union(f.plinthExtent)
    val tightest = frames.maxBy(f => both(f).reach)
    val loosest = frames.minBy(f => both(f).reach)
    val (low, high) = (frames.map(f => both(f).heightShare).min, frames.map(both(_).heightShare).max)
    logger.info(f"object and plinth together: height ${low * 100}%.1f to ${high * 100}%.1f %% of the " +
      f"frame; reach from the centre, tightest ${both(tightest).reach}%.3f at t=${tightest.t}%.2f s, " +
      f"${tightest.label}; loosest ${both(loosest).reach}%.3f at t=${loosest.t}%.2f s, ${loosest.label}")

  private def summarise(what: String, frames: Vector[Frame], pick: Frame => Extent): Unit =
    val largest = frames.maxBy(f => pick(f).heightShare)
    val smallest = frames.minBy(f => pick(f).heightShare)
    def line(f: Frame) =
      f"${pick(f).heightShare * 100}%.1f %% of the height (width ${pick(f).widthShare * 100}%.1f %%)" +
        f" at t=${f.t}%.2f s, ${f.label}"
    logger.info(s"$what largest: ${line(largest)}")
    logger.info(s"$what smallest: ${line(smallest)}")
    val cropped = frames.filter(f => pick(f).cropped)
    if cropped.isEmpty then logger.info(s"$what cropped: no frame")
    else
      val overshoot = cropped.map: f =>
        val e = pick(f)
        List(-e.minX, e.maxX, -e.minY, e.maxY).max
      logger.info(f"$what cropped: ${cropped.length} frames, t ${cropped.head.t}%.2f to " +
        f"${cropped.last.t}%.2f s, worst overshoot ${(overshoot.max - 1f) * 100}%.1f %% of a half frame, " +
        s"in ${cropped.map(_.label.takeWhile(_ != ' ')).distinct.mkString(", ")}")

  private def reportMoments(name: String, framing: Framing): Unit =
    val timeline = F194Framing.timeline
    F194Framing.moments.zipWithIndex.foreach: (moment, column) =>
      val t = Moment.ofColumn(timeline, F194Framing.moments)(column.toFloat)
      val frame = frameOf(framing, hullAt(t))
      val o = frame.objectExtent
      logger.info(f"MOMENT $name col $column ${moment.kind}(${moment.dimension}) u=${moment.u} " +
        f"t=$t%.3f: object height ${o.heightShare * 100}%.1f %%, width ${o.widthShare * 100}%.1f %%, " +
        f"x ${o.minX}%.3f..${o.maxX}%.3f, y ${o.minY}%.3f..${o.maxY}%.3f, " +
        f"plinth height ${frame.plinthExtent.heightShare * 100}%.1f %%, cropped " +
        s"${o.cropped || frame.plinthExtent.cropped}")
