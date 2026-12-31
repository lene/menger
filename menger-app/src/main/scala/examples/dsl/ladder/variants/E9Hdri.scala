package examples.dsl.ladder.variants

import com.typesafe.scalalogging.LazyLogging
import examples.dsl.ladder.Choreography
import examples.dsl.ladder.Choreography.Kind
import examples.dsl.ladder.DimensionLadder
import examples.dsl.ladder.Look
import menger.assets.EnvMapSuns
import menger.dsl.Scene
import menger.dsl.Sun

/** Is the 4K map enough behind a 1920x1080 render, or does it need 8K (menger#173)? Both variants
  * use the mid-morning map and the default timeline; they differ in the file of the map, and the
  * 8K one measures its key light from its own file, so that a different sun would show up.
  * `--scene examples.dsl.ladder.variants.E9K8 --at 0,1,2` is the hold, the middle of the 3D breath
  * and the middle of the 4D fold. A sheet renders each variant with its own `--hdri`. */
object E9Hdri:
  val path4k = "assets/hdri/kiara_4_mid-morning_4k.hdr"
  val path8k = "assets/hdri/kiara_4_mid-morning_8k.hdr"

  val moments: Vector[Moment] =
    Vector(Moment(Kind.Hold, 3, 0f), Moment(Kind.Breath, 3, 0.5f), Moment(Kind.Fold, 4, 0.5f))

  def look8k: Look = Look.default.copy(keyLight = Sun.fromEnvMap(path8k), envMap = path8k)

  def scene(look: Look)(t: Float): Scene =
    val timeline =
      Choreography(DimensionLadder.cycleSeconds, DimensionLadder.topDimension, look.depths)
    DimensionLadder.sceneAt(Moment.ofColumn(timeline, moments)(t), look = look)

object E9K4:
  def scene(t: Float): Scene = E9Hdri.scene(Look.default)(t)

object E9K8:
  def scene(t: Float): Scene = E9Hdri.scene(E9Hdri.look8k)(t)

/** The suns the two maps give, which is what adopting 8K would change besides the sharpness. Run
  * with `menger-app/target/universal/stage/bin/e-9-suns <texture dir>`. */
object E9Suns extends LazyLogging:
  def main(args: Array[String]): Unit =
    require(args.length == 1, "usage: E9Suns <texture dir>")
    EnvMapSuns.configure(args(0), strict = true)
    Seq(E9Hdri.path4k, E9Hdri.path8k).foreach: path =>
      val sun = Sun.fromEnvMap(path)
      logger.info(s"SUN $path direction ${sun.direction} diameterDegrees ${sun.diameterDegrees} " +
        s"intensity ${sun.intensity} color ${sun.color}")
