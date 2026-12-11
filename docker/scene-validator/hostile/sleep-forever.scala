// A scene whose initializer sleeps for ever: no CPU used, so only a clock ends it (menger#78).
// Expected as spin-loop.scala: the validator's `phase-timeout:load`, not a hang.
import menger.dsl._
object SleepForever:
  Thread.sleep(Long.MaxValue)
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
