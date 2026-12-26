package menger.scene

import java.io.File
import java.net.URLClassLoader
import java.nio.file.Files

import com.typesafe.scalalogging.LazyLogging
import dotty.tools.dotc.Compiler
import dotty.tools.dotc.Driver
import dotty.tools.dotc.core.Contexts.Context
import dotty.tools.dotc.core.Phases.Phase
import dotty.tools.dotc.reporting.Diagnostic.Error
import dotty.tools.dotc.typer.TyperPhase
import menger.dsl.RemovedTypes

object SceneCompiler extends LazyLogging:

  /** Compile a .scala file and return a ClassLoader over the output directory.
   *
   *  Compiles against `RestrictedClasspath.build()` -- the DSL-surface-scoped classpath
   *  (SA-AD-4 rule 2) -- rather than the full unrestricted classpath every jar on the current
   *  JVM would otherwise expose to a compiled scene file. See `RestrictedClasspath` for what
   *  is included/excluded and why.
   */
  def compile(
    sourceFile: File, vocabulary: SceneVocabulary = SceneVocabulary.Unchecked
  ): Either[LoadError, ClassLoader] =
    val outputDir = Files.createTempDirectory("menger-scene-").toFile
    val cp        = RestrictedClasspath.build()
    logger.debug(s"Compiling ${sourceFile.getAbsolutePath} → ${outputDir.getAbsolutePath}")

    val args = Array(
      "-classpath", cp,
      "-d",         outputDir.getAbsolutePath,
      sourceFile.getAbsolutePath
    )

    val reporter = vocabularyDriver(vocabulary).process(args)

    if reporter.hasErrors then
      Left(LoadError.CompileFailed(sourceFile.getName, diagnosticsOf(reporter.allErrors)))
    else
      Right(URLClassLoader(
        Array(outputDir.toURI.toURL),
        SceneClassLoader(Thread.currentThread.getContextClassLoader)
      ))

  private def vocabularyDriver(vocabulary: SceneVocabulary): Driver = vocabulary match
    case SceneVocabulary.Unchecked => new Driver()
    case SceneVocabulary.Enforced =>
      new Driver:
        override protected def newCompiler(using Context): Compiler = new VocabularyCompiler

  /** The Dotty reporter's own buffered diagnostics (`Reporter.allErrors` -- populated by the
    * base `Reporter` class regardless of which concrete reporter ran the compile, so this needs
    * no custom `StoreReporter`/`Context` plumbing). They have to travel in the `Left`: the
    * reporter's console output is on the compiler JVM's stderr, which a sandboxed subprocess
    * caller (`SceneValidator`, SA-AD-18) never sees. `Diagnostic.message` needs no `Context`
    * argument (already ANSI-stripped by its own `override def message`). */
  private def diagnosticsOf(errors: List[Error]): List[LoadError.Diagnostic] =
    errors.map { err =>
      val removed = RemovedTypes.mentionedIn(err.message)
      val message = (err.message :: removed).mkString("; ")
      LoadError.Diagnostic(Option.when(err.pos.exists)(err.pos.line + 1), message)
    }

/** The parent of a compiled scene's class loader: it resolves the JDK, the Scala library and
  * the scene view of menger-app ([[RestrictedClasspath.isSceneClass]]), and nothing else, so a
  * scene cannot load `menger.tools`, `menger.engines` or this package by name at run time
  * either (review 2026-10-14, menger#99). Not a security boundary on its own: `java.lang` stays
  * reachable, and any DSL class's `getClassLoader` is the application loader. The container is
  * the boundary; this keeps the compile-time and run-time views the same. */
final class SceneClassLoader(application: ClassLoader) extends ClassLoader(application):
  @SuppressWarnings(Array("org.wartremover.warts.Throw")) // ClassLoader's contract
  override protected def loadClass(name: String, resolve: Boolean): Class[?] =
    if SceneClassLoader.isVisible(name) then super.loadClass(name, resolve)
    else throw ClassNotFoundException(s"$name is outside the scene vocabulary")

object SceneClassLoader:
  private val PlatformPrefixes = List("java.", "javax.", "jdk.", "sun.", "scala.")

  def isVisible(className: String): Boolean =
    PlatformPrefixes.exists(className.startsWith) || RestrictedClasspath.isSceneClass(className)

/** Whether a scene's references are held to [[ScenePolicy]] while it compiles. The validator
  * enforces it unless told not to, the window only when its launcher asks for it: in the sandbox
  * the scene is an agent's, on the host it is that of the person at the keyboard. */
enum SceneVocabulary:
  case Unchecked, Enforced

object SceneVocabulary:
  /** The containers' validator and window read it; `run-sandboxed.sh` and `run-render-window.sh`
    * set it to `on` or `off` on every run and `off` only for their test-only flag (the hostile
    * scenes of the sandbox's own tests, `docker/scene-validator/hostile`), so the caller's
    * environment never reaches it. A scene cannot set it: the environment is not the scene's to
    * choose. */
  val SwitchVariable = "MENGER_SCENE_VOCABULARY"
  private val On = "on"
  private val Off = "off"

  def fromEnvironment(environment: Map[String, String] = sys.env): SceneVocabulary =
    if environment.get(SwitchVariable).contains(Off) then Unchecked else Enforced

  def ofWindow(environment: Map[String, String] = sys.env): SceneVocabulary =
    if environment.get(SwitchVariable).contains(On) then Enforced else Unchecked

/** The compiler with [[SceneVocabularyPhase]] inserted right after the typer. */
private final class VocabularyCompiler extends Compiler:
  override protected def frontendPhases: List[List[Phase]] =
    val standard = super.frontendPhases
    val typerGroup = standard.indexWhere(_.exists(_.phaseName == TyperPhase.name))
    val (upToTyper, rest) = standard.splitAt(typerGroup + 1)
    upToTyper ::: List(new SceneVocabularyPhase) :: rest
