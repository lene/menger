package menger.engines

import java.io.File
import java.nio.charset.StandardCharsets
import java.nio.file.Files
import java.time.Instant

import menger.common.Light
import menger.common.ProfilingConfig
import menger.common.RenderConfig
import menger.common.Vector
import menger.optix.CameraState
import menger.optix.SceneConfigurator
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// msa#64: the scene agent told a window still on its cold first frame from an old or hung one only
// by guessing, and took any `reloaded` for the answer to its latest write. `first_frame` says the
// first frame is on screen; `sceneSha256` says which version of the scene a reload is about.
class WindowEventsSuite extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  private type Fields = scala.collection.mutable.Map[String, ujson.Value]

  private val now = Instant.parse("2026-12-11T10:00:00Z")

  private def parsed(line: String): Fields = ujson.read(line).obj

  "WindowEvents.line" should "name the first frame's own kind" in:
    parsed(WindowEvents.line(WindowEvents.Kind.FirstFrame, "", now))("kind").str shouldBe
      "first_frame"

  it should "carry the hash of the scene source a reload answers" in:
    val line = parsed(WindowEvents.line(
      WindowEvents.Kind.Reloaded, "1 object(s)", now, sceneSha256 = "abc123"))

    line("sceneSha256").str shouldBe "abc123"

  it should "leave the hash out of an event it is not about" in:
    parsed(WindowEvents.line(WindowEvents.Kind.FrameSlow, "slow", now)).keySet shouldBe
      Set("v", "kind", "detail", "time")

  it should "say on `up` that a first_frame follows, so an older window can be told apart" in:
    val up = parsed(WindowEvents.line(WindowEvents.Kind.Up, "", now, firstFrameFollows = true))

    up("firstFrameFollows").bool shouldBe true

  // menger#78: a contained window's scene directory is read-only, so its launcher asks for the
  // events on stdout, marked, and writes them to the file next to the scene itself.
  "WindowEvents.markedLine" should "be the marker, one space, and the JSON line" in:
    val json = WindowEvents.line(WindowEvents.Kind.Up, "", now, firstFrameFollows = true)

    WindowEvents.markedLine(json) shouldBe s"menger-window-event $json"

  "WindowEvents.stdoutRequested" should "be set by the variable being 1, and only then" in:
    List(Some("1"), Some("0"), Some(""), Some("true"), None).map(v =>
      WindowEvents.stdoutRequested(v)) shouldBe List(true, false, false, false, false)

  "WindowEvents with stdout requested" should "print each event as a marked line, no file" in:
    val scene = File.createTempFile("window", ".scala")
    scene.deleteOnExit()
    val captured = java.io.ByteArrayOutputStream()
    val events = WindowEvents(
      WindowEvents.pathFor(scene), toStdout = true, java.io.PrintStream(captured, true))

    events.emit(WindowEvents.Kind.Reloaded, "1 object(s)", sceneSha256 = "abc")
    events.emit(WindowEvents.Kind.FirstFrame)

    val lines = captured.toString(StandardCharsets.UTF_8).linesIterator.filter(_.nonEmpty).toList
    (lines.map(_.startsWith(WindowEvents.Marker)),
      lines.map(l => parsed(l.stripPrefix(WindowEvents.Marker))("kind").str),
      Files.exists(WindowEvents.pathFor(scene).toPath)) shouldBe
        ((List(true, true), List("reloaded", "first_frame"), false))

  it should "start each event on a line of its own, whatever the scene printed before" in:
    val captured = java.io.ByteArrayOutputStream()
    val events = WindowEvents(
      File("/no/such/scene.scala"), toStdout = true, java.io.PrintStream(captured, true))

    events.emit(WindowEvents.Kind.Up)

    captured.toString(StandardCharsets.UTF_8) should startWith("\n" + WindowEvents.Marker)

  "WindowEvents without it" should "write the file and print nothing" in:
    val scene = File.createTempFile("window", ".scala")
    scene.deleteOnExit()
    val captured = java.io.ByteArrayOutputStream()
    val events = WindowEvents(
      WindowEvents.pathFor(scene), out = java.io.PrintStream(captured, true))
    WindowEvents.pathFor(scene).deleteOnExit()

    events.emit(WindowEvents.Kind.Up, "", firstFrameFollows = true)

    val written = Files.readAllLines(WindowEvents.pathFor(scene).toPath).toArray.toList
    (captured.size, written.size, parsed(written.head.toString)("kind").str) shouldBe
      ((0, 1, "up"))

  "WindowEvents.sha256Of" should "be the hex SHA-256 of the file's bytes" in:
    val file = File.createTempFile("scene", ".scala")
    file.deleteOnExit()
    Files.write(file.toPath, "abc".getBytes(StandardCharsets.UTF_8))

    WindowEvents.sha256Of(file) shouldBe
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"

  it should "be empty for a file that cannot be read" in:
    WindowEvents.sha256Of(File("/no/such/scene.scala")) shouldBe ""

  "LiveReload.loadingSource" should "give what was loaded and the hash of the source it read" in:
    val file = sceneFile("object A")

    LiveReload.loadingSource(file)("loaded") shouldBe Some(("loaded", WindowEvents.sha256Of(file)))

  it should "give nothing when the file changed while it was loaded: the next reload has it" in:
    val file = sceneFile("object A")

    LiveReload.loadingSource(file) {
      Files.write(file.toPath, "object B".getBytes(StandardCharsets.UTF_8))
      "loaded"
    } shouldBe None

  "A window with live reload" should "say it is up and that the first frame follows" in:
    val (engine, events) = engineWithEvents()
    engine.watch(sceneFile("object A"))
    engine.stopWatching()

    val up = events().head
    (up("kind").str, up("firstFrameFollows").bool) shouldBe (("up", true))

  it should "report its first frame once, however many it draws" in:
    val (engine, events) = engineWithEvents()

    engine.drawFrame()
    engine.drawFrame()

    events().map(_("kind").str) shouldBe List("first_frame")

  it should "name the scene source a reload or a refused reload is about" in:
    val (engine, events) = engineWithEvents()

    engine.reload("hash-1")
    engine.refuseReload("hash-2")

    events().map(e => (e("kind").str, e("sceneSha256").str)) shouldBe
      List(("reloaded", "hash-1"), ("reload_failed", "hash-2"))

  it should "name the scene source of a change of kind too" in:
    val (engine, events) = engineWithEvents()

    engine.changeKind("hash-3")

    events().map(e => (e("kind").str, e("sceneSha256").str)) shouldBe
      List(("kind_changed", "hash-3"))

  private def sceneFile(source: String): File =
    val file = File.createTempFile("scene", ".scala")
    file.deleteOnExit()
    Files.write(file.toPath, source.getBytes(StandardCharsets.UTF_8))
    file

  private def engineWithEvents(): (TestEngine, () => List[Fields]) =
    val scene = File.createTempFile("window", ".scala")
    scene.deleteOnExit()
    val engine = TestEngine(scene)
    val read = () =>
      val path = WindowEvents.pathFor(scene).toPath
      path.toFile.deleteOnExit()
      if Files.exists(path) then
        Files.readAllLines(path).toArray.toList.map(l => ujson.read(l.toString).obj)
      else Nil
    (engine, read)

  private final class TestEngine(scene: File) extends BaseEngine(64) with LiveReload:
    private val eye = Vector[3](0f, 0f, 3f)
    override protected def sceneConfigurator: SceneConfigurator =
      SceneConfigurator(eye, Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f), Array.empty[Light])
    override protected def cameraState: CameraState =
      CameraState(eye, Vector[3](0f, 0f, 0f), Vector[3](0f, 1f, 0f))
    override protected def renderConfig: RenderConfig = RenderConfig.Default
    override protected def textureDir: String = "."
    override protected def eventsFor: Option[File] = Some(scene)
    override protected def showReloadNote(note: Option[String]): Unit = ()

    def watch(file: File): Unit = watchSceneFile(file)((_, _) => ())
    def stopWatching(): Unit = stopWatchingSceneFile()
    def drawFrame(): Unit = firstFrameDrawn()
    def reload(sha: String): Unit = reloaded("scene", "1 object(s)", sha)
    def refuseReload(sha: String): Unit =
      reloadFailed(scene, SceneFailure.Invalid("refused"), sha)
    def changeKind(sha: String): Unit = kindChanged(scene, toAnimated = true, sha)
