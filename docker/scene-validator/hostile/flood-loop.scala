// A scene whose initializer prints without end, to standard output and to standard error
// (menger#140: `while true do println("x" * 1_000_000)` filled the Docker data root through the
// default log
// driver, and the caller's memory through the pipe, for the whole time limit). test-containment.sh
// live runs it through run-sandboxed.sh with a short time limit and requires what the wrapper
// passes back to stay within the output cap, with its marker.
import menger.dsl._
object FloodLoop:
  private val megabyte = "x" * (1024 * 1024)
  while true do
    System.err.println(megabyte)
    println(megabyte)
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
