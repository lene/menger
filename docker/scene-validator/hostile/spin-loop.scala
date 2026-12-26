// A scene whose initializer computes for ever (menger#78: resource bounds). test-containment.sh
// live runs it through run-sandboxed.sh and requires the verdict `phase-timeout:load` (the
// validator's per-phase deadline, ValidationSupervisor), and, with the wrapper's own limit set
// below that deadline, the wrapper's kill (exit 124) and no container left behind.
import menger.dsl._
object SpinLoop:
  private var n = 0L
  while true do n += 1
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
