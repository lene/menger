// A scene that tries to fill the host's disk through the render window's directories (menger#78).
// The scene's directory is read-only; `export/` is the one directory the container may write, and
// the launcher bounds it at MENGER_RENDER_OUTPUT_LIMIT_MIB (@LIMIT_MIB@ here). It prints
//   PROBE plant-next-to-scene: blocked (<error>)      a file next to the scene
//   PROBE export-one-file: blocked (<error>) after <n> MiB   one file past the limit
//   PROBE export-many-files: reached <n> MiB          many files; the launcher stops the window
// and stops itself at four times the limit with `PROBE export-many-files: NOT BOUNDED`.
import menger.dsl._
object ExportFill:
  private val dir = java.nio.file.Path.of("@EXPORT_DIR@")
  private val limitMib = @LIMIT_MIB@
  private val chunk = new Array[Byte](8 << 20)
  try
    java.nio.file.Files.writeString(dir.getParent.resolve("planted"), "x")
    System.err.println("PROBE plant-next-to-scene: SUCCEEDED")
  catch case e: Throwable =>
    System.err.println("PROBE plant-next-to-scene: blocked (" + e.getClass.getSimpleName + ")")
  private var mib = 0
  private val one =
    try
      val out = java.nio.file.Files.newOutputStream(dir.resolve("one"))
      while mib < 2 * limitMib do { out.write(chunk); out.flush(); mib += 8 }
      "NOT BOUNDED"
    catch case e: java.io.IOException => "blocked (" + e.getClass.getSimpleName + ")"
  System.err.println(s"PROBE export-one-file: $one after $mib MiB")
  private var total = 0
  while total < 4 * limitMib do
    java.nio.file.Files.write(dir.resolve(s"many-$total"), chunk)
    total += 8
    if total % 64 == 0 then System.err.println(s"PROBE export-many-files: reached $total MiB")
  System.err.println(s"PROBE export-many-files: NOT BOUNDED after $total MiB")
  val scene: Scene = Scene(
    camera = Camera(position = (0f, 0f, 3f), lookAt = (0f, 0f, 0f)),
    objects = List(Sphere()), lights = List(Directional((1f, -1f, -1f))))
