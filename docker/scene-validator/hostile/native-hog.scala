// A scene that allocates and touches native memory, which no -Xmx limits, until the kernel's
// cgroup limit (--memory) kills the process (menger#78). Progress is reported every 256 MiB, as
// `PROBE native-hog: reached <n> MiB`: the process does not survive to say it was stopped.
import menger.dsl._
object NativeHog:
  private val unsafe =
    val field = classOf[sun.misc.Unsafe].getDeclaredField("theUnsafe")
    field.setAccessible(true)
    field.get(null).asInstanceOf[sun.misc.Unsafe]
  private val chunk = 64L << 20
  private var mib = 0L
  while true do
    unsafe.setMemory(unsafe.allocateMemory(chunk), chunk, 1)
    mib += 64
    if mib % 256 == 0 then System.err.println(s"PROBE native-hog: reached $mib MiB")
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
