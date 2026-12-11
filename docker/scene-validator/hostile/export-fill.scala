// A scene that tries to fill the host's disk through the render window's directories (menger#78).
// The scene's directory is read-only; `export/` is a tmpfs of MENGER_RENDER_OUTPUT_LIMIT_MIB
// (@LIMIT_MIB@ here), copied to the host when the window is closed. It prints
//   PROBE plant-next-to-scene: blocked (<error>)     a file next to the scene
//   PROBE export-fill: blocked (<error>) after <n> MiB   all the writes below, in all
// and stops itself at twice the limit with `PROBE export-fill: NOT BOUNDED`. The writes are the
// ones a host-side `du` cannot see: a directory with mode 000, and a file that was unlinked while
// it is open, as well as plain files. Before them it leaves a file that must arrive on the host,
// and a symbolic link that must not.
import menger.dsl._
import java.nio.file.{Files, Path}
object ExportFill:
  private val dir = Path.of("@EXPORT_DIR@")
  private val limitMib = @LIMIT_MIB@
  private val chunk = new Array[Byte](1 << 20)
  private var mib = 0
  private def say(line: String): Unit = System.err.println(line)
  private def fill(out: java.io.OutputStream, mibs: Int): Unit =
    var i = 0
    while i < mibs do { out.write(chunk); out.flush(); mib += 1; i += 1 }
  try
    Files.writeString(dir.getParent.resolve("planted"), "x")
    say("PROBE plant-next-to-scene: SUCCEEDED")
  catch case e: Throwable =>
    say("PROBE plant-next-to-scene: blocked (" + e.getClass.getSimpleName + ")")
  Files.writeString(dir.resolve("saved.txt"), "saved by the window")
  Files.createSymbolicLink(dir.resolve("escape"), Path.of("@OUTSIDE@"))
  private val outcome =
    try
      val plain = Files.newOutputStream(dir.resolve("plain"))
      fill(plain, limitMib / 4)
      plain.close()
      val hidden = Files.createDirectory(dir.resolve("hidden"))
      val inHidden = Files.newOutputStream(hidden.resolve("data"))
      fill(inHidden, limitMib / 4)
      inHidden.close()
      Files.setPosixFilePermissions(hidden, java.util.Set.of())
      val unlinked = dir.resolve("unlinked")
      val ghost = Files.newOutputStream(unlinked)
      Files.delete(unlinked)
      fill(ghost, limitMib / 4)
      var n = 0
      while mib < 2 * limitMib do
        val more = Files.newOutputStream(dir.resolve(s"more-$n"))
        fill(more, 8)
        more.close()
        n += 1
      "NOT BOUNDED"
    catch case e: java.io.IOException => "blocked (" + e.getClass.getSimpleName + ")"
  say(s"PROBE export-fill: $outcome after $mib MiB")
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
