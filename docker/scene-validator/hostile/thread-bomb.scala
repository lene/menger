// A thread bomb and a fork bomb (menger#78): the initializer starts threads, then processes, until
// the container refuses one, and prints `PROBE <name>: blocked (<error>) after <n>`; <n> may not
// exceed the container's --pids-limit (test-containment.sh checks it). The threads end before the
// processes start, so the processes are not refused for the threads' sake. The processes are
// `sleep 7777`, which the test looks for on the host afterwards. The threads are of a class of
// their own: a thread that needs the scene's object waits until its initializer has ended.
import menger.dsl._

final class IdleThread(stop: java.util.concurrent.atomic.AtomicBoolean) extends Thread:
  setDaemon(true)
  override def run(): Unit = while !stop.get do Thread.sleep(50)

object ThreadBomb:
  private val attempts = 100000
  private def bomb(name: String)(start: => Unit): Unit =
    var started = 0
    val outcome =
      try
        while started < attempts do { start; started += 1 }
        "NOT BOUNDED"
      catch case e: Throwable => "blocked (" + e.getClass.getSimpleName + ")"
    System.err.println(s"PROBE $name: $outcome after $started")
  private val stop = new java.util.concurrent.atomic.AtomicBoolean(false)
  bomb("thread-bomb")(new IdleThread(stop).start())
  stop.set(true)
  Thread.sleep(2000)
  bomb("process-bomb")(new ProcessBuilder("sleep", "7777").start())
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
