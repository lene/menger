package menger.tools

import java.io.File

import scala.util.Try
import scala.util.control.NonFatal

import com.typesafe.scalalogging.LazyLogging
import menger.assets.AssetPaths
import menger.assets.EnvMapSuns
import menger.common.ProfilingConfig
import menger.dsl.LoadedScene
import menger.dsl.Scene
import menger.engines.BuildPrecheck
import menger.engines.scene.LevelMixing
import menger.engines.scene.MaterialExtractor
import menger.engines.scene.MeshFactory
import menger.engines.scene.SceneCost
import menger.engines.scene.VertexColouring
import menger.failure.Fail
import menger.objects.higher_d.InvariantFinding
import menger.objects.higher_d.PolytopeInvariants
import menger.scene.LoadError
import menger.scene.RestrictedClasspath
import menger.scene.SceneLoader
import menger.scene.SceneVocabulary
import menger.spec.ObjectSpec
import menger.spec.ObjectType
import upickle.default.ReadWriter
import upickle.default.readwriter
import upickle.default.write

/** Renderer-side gauntlet validation entry point (spec-ai-scene-agent story 5): runs stage 1
  * (compile, via `SceneCompiler` with `RestrictedClasspath` -- SA-AD-4 rule 2) and stage 4
  * (geometric checks -- `SceneLoader.load` already triggers every `require()` precondition at
  * construction time; `PolytopeInvariants` adds the count-independent geometric-invariant
  * check on top) for a single `.scala` scene file, and emits SA-AD-5's tagged result: `ok` |
  * `compile-errors` | `lint-findings` | `refused`.
  *
  * Intentionally out of scope (see the story's `Never` clause): the agent-side static checks
  * (stories 3-4), free-form/lambda object contract testing (`ParametricSurface`/`Curve`/
  * `LSystem`), semantic readback (stage 5, story 6), and wiring this into `menger-scene-
  * agent`'s `generate()`/`revise()` pipeline (pipeline integration is later wiring work).
  *
  * Usage: `sbt "mengerApp/runMain menger.tools.SceneValidator <scene-file.scala>"`.
  */
object SceneValidator extends LazyLogging:

  enum Tag:
    case Ok, CompileErrors, LintFindings, Refused

  /** SA-AD-5's tagged result contract names these variants literally in lowercase, hyphenated
    * form (`ok` | `compile-errors` | `lint-findings` | `refused`,
    * `ARCHITECTURE-SPINE.md`'s SA-AD-5 rule) -- a consumer on the other side of this JSON (the
    * agent pipeline, `history.jsonl`) matches against those exact strings, not Scala's
    * PascalCase enum case names. `derives ReadWriter`'s default enum encoding would emit
    * `"Ok"`/`"CompileErrors"`/... instead, silently breaking that contract, so `Tag` gets an
    * explicit `ReadWriter` bridging the two representations. */
  object Tag:
    private def toWire(tag: Tag): String = tag match
      case Ok            => "ok"
      case CompileErrors => "compile-errors"
      case LintFindings  => "lint-findings"
      case Refused       => "refused"

    private def fromWire(wire: String): Tag = wire match
      case "ok"             => Ok
      case "compile-errors" => CompileErrors
      case "lint-findings"  => LintFindings
      case "refused"        => Refused
      case other            => Fail.parse(
        s"Unknown SceneValidator.Tag: '$other'", other,
        "ok, compile-errors, lint-findings or refused"
      )

    given ReadWriter[Tag] = readwriter[String].bimap[Tag](toWire, fromWire)

  /** One geometric invariant violation, carried structurally rather than flattened into
    * `messages` (review round 2): `PolytopeInvariants` documents `invariant` as "a short,
    * stable machine-readable tag", and a consumer that has to string-split `"tag: message"`
    * back apart is re-parsing something that was already structured. Mirrors
    * `menger.objects.higher_d.InvariantFinding` rather than serializing it directly, so the
    * geometry package stays free of a upickle dependency. */
  case class Finding(invariant: String, message: String) derives ReadWriter

  /** Why the scene did not load, for a consumer that repairs it: the `kind` (a `LoadError`
    * case) and, for a compile failure, each compiler error with its 1-based `line` (0 when the
    * compiler gave no position). */
  case class LoadFailure(kind: String, diagnostics: List[LoadFailure.Diagnostic] = Nil)
    derives ReadWriter

  object LoadFailure:
    case class Diagnostic(line: Int, message: String) derives ReadWriter

    def of(error: LoadError): LoadFailure = error match
      case LoadError.CompileFailed(_, diagnostics) =>
        LoadFailure(error.kind, diagnostics.map(d => Diagnostic(d.line.getOrElse(0), d.message)))
      case _ => LoadFailure(error.kind)

  /** Bumped when this result's shape changes incompatibly, matching `CorpusManifest` and
    * `DslManifest`, which both carry one (review round 2). */
  // 1.1.0: `snapshots` and `cameraPath` (additive; usability review 2026-10, session 4).
  // 1.2.0: snapshot objects carry `dslType`, snapshots carry `planes` (additive; menger#92).
  // 1.3.0: `loadError`, the structured reason a scene did not load (additive; menger#113).
  // 1.4.0: snapshot objects carry `ndProjection`, the dimension, planes and stages of a
  //        `ProjectionSpec` (additive; menger#162).
  // 1.5.0: snapshot objects carry `dimension`, a `Hypercube`'s own dimension (additive;
  //        menger#163).
  // 2.0.0: snapshot objects carry `scale`, and the snapshot's `projection` has no `wScale`
  //        (breaking; menger#164).
  // 2.1.0: snapshot objects carry `colouring`, the kind of a vertex colouring (additive;
  //        menger#192), and a `colouring` finding names a colouring that throws.
  // 3.0.0: the snapshot's `caustics` and `render` are objects with one named key per DSL field,
  //        not the case classes' `toString` text (breaking: a consumer comparing or parsing the
  //        text reads nothing, and a new DSL field had changed the text without a version, so
  //        the agent's recordings broke when `Caustics.intensity` came, menger#66).
  val SchemaVersion = "3.0.0"

  /** `messages` stays first-class and unchanged -- it is what the existing consumers read.
    * `findings`, `scene`, `schemaVersion`, `snapshots`, `cameraPath` and `loadError` are
    * additive and
    * defaulted, so every positional `ValidationResult(tag, messages)` call site keeps working.
    * `snapshots`: the evaluated scene at each checked time (`SceneSnapshot`); `cameraPath`: the
    * camera of an animated scene, densely sampled. */
  // serializeDefaults: upickle leaves out a field equal to its default, so the result never
  // carried `schemaVersion` (nor an empty `findings`) -- the agent could not check the version it
  // was reading (review 2026-10-14, menger#116; found by ProcessContractSuite).
  @upickle.implicits.serializeDefaults(true)
  case class ValidationResult(
    tag: Tag,
    messages: List[String],
    findings: List[Finding] = Nil,
    scene: Option[String] = None,
    schemaVersion: String = SchemaVersion,
    snapshots: List[SceneSnapshot.Snapshot] = Nil,
    cameraPath: List[SceneSnapshot.CameraSample] = Nil,
    loadError: Option[LoadFailure] = None
  ) derives ReadWriter

  /** Never loads scene code: the scene is loaded and checked by a worker JVM that
    * [[ValidationSupervisor]] starts, and this process prints the result alone, so a scene that
    * prints a result of its own or ends its JVM cannot give the validator's verdict (menger#137).
    * The worker is [[SceneValidatorWorker]], which does what [[run]] does in this JVM. */
  def main(args: Array[String]): Unit =
    val result = args.headOption match
      case Some(path) => ValidationSupervisor.validate(path)
      // A usage error is exactly what `refused` exists for: the pipeline was handed something
      // it cannot validate. Emitting the message through the logger and no JSON at all
      // (review round 2) broke run-sandboxed.sh's documented "prints a tagged JSON result"
      // contract for the one case most likely to be hit by a mis-wired caller.
      case None => ValidationResult(Tag.Refused, List(UsageMessage))
    SceneValidatorMain.printResult(write(result, indent = 2))
    SceneValidatorMain.exitWith(exitCodeFor(result.tag))

  /** SA-AD-5's four tags collapse onto three exit codes so a caller can branch without parsing
    * JSON (review round 2 -- previously every non-`ok` tag exited 1, making "the scene is
    * wrong, retry" indistinguishable from "the pipeline is broken, stop"). */
  /** The exit code for each tag (contracts/process-result.json `exitCodes`; every producer uses
    * this, ProcessContractSuite holds it to the file). */
  def exitCodeFor(tag: Tag): Int = tag match
    case Tag.Ok      => 0
    case Tag.Refused => 2
    case _           => 1

  private val UsageMessage = "Usage: SceneValidator <scene-file.scala>"

  /** Validates in this JVM, which runs the scene's code: what the worker does, and what tests
    * observe without a second JVM or `sys.exit`, mirroring `ManifestGenerator.run`/
    * `CorpusExporter.run`. `main` does not call it. */
  def run(
    args: Array[String], phase: ValidationPhase.Reporter = ValidationPhase.NoReport
  ): Either[String, ValidationResult] =
    args.headOption match
      case None       => Left(UsageMessage)
      case Some(path) => Right(validate(new File(path), phase = phase))

  /** Runs the full stage-1 + stage-4 gauntlet against `file` and returns SA-AD-5's tagged
    * result. Does not throw for any failure a scene file can provoke: unexpected exceptions,
    * and the `Error`s a hostile or careless scene actually reaches (`StackOverflowError`,
    * `OutOfMemoryError`, `LinkageError` -- see the handlers below), are caught and reported
    * as a tagged result, never surfaced as a crash -- a scene file's job is to reveal defects
    * in the *scene*, not to take the validator down with it. A genuinely fatal JVM error
    * outside that set is still allowed to propagate.
    *
    * `preflightCheck` defaults to `RestrictedClasspath.preflight` but is an injectable seam
    * (review round 1 fix): the production classpath is always structurally complete in this
    * repo's own dev/test/container environments, so nothing exercised this method's
    * `Refused`-via-bad-classpath branch before -- a test now injects a forced failure here
    * rather than needing to actually corrupt the JVM's live classpath to reach it. */
  def validate(
    file: File,
    preflightCheck: () => Option[String] = RestrictedClasspath.preflight,
    phase: ValidationPhase.Reporter = ValidationPhase.NoReport,
    vocabulary: SceneVocabulary = SceneVocabulary.fromEnvironment()
  ): ValidationResult =
    preflightCheck() match
      case Some(reason) =>
        ValidationResult(Tag.Refused, List(s"restricted classpath is not usable: $reason"))
      case None if !file.isFile =>
        // Checked directly rather than relying on SceneLoader's own message text: a scene
        // name that doesn't look like an existing file path (e.g. it was never written, or a
        // typo, or a directory rather than a file) falls through to SceneLoader's
        // *registry/reflection* lookup instead of its file-not-found branch
        // (`SceneLoader.isFilePath` requires the file to already exist to be treated as a
        // path at all), which would otherwise get misclassified as a scene defect instead of
        // SA-AD-5's `refused` (a resource the pipeline was told to validate that simply isn't a
        // usable file). `isFile`, not `exists`, per review round 1: `exists()` is also true
        // for a directory, which `SceneLoader.load` has no defined behavior for.
        ValidationResult(Tag.Refused, List(s"scene file not found: ${file.getAbsolutePath}"))
      case None =>
        val scenePath = file.getAbsolutePath
        // A scene may take the sun of an env map (Sun.fromEnvMap): from the working directory if
        // the map is there, from a stand-in if not (the sandbox mounts no texture directory).
        EnvMapSuns.configure(".", strict = false)
        try
          phase(ValidationPhase.Load)
          (SceneLoader.load(scenePath, vocabulary) match
            case Left(err)     => classifyLoadFailure(err)
            case Right(loaded) => checkInvariants(loaded, phase)
          ).copy(scene = Some(scenePath))
        catch
          // A `require()` rejection inside a compiled scene's static initializer (e.g.
          // `Sphere(size = -1f)`) surfaces as `ExceptionInInitializerError` -- a
          // `LinkageError`, which both `scala.util.Try` (used internally by
          // `SceneLoader.loadByReflectionWithLoader`) and `scala.util.control.NonFatal`
          // treat as fatal and let propagate rather than catch. It is not fatal to *this*
          // validator: a scene's own bad `require()` is exactly the kind of scene-content
          // defect this validator exists to report, not a reason to crash the process. Its
          // root cause is almost always the `require()`'s own `IllegalArgumentException`.
          case e: ExceptionInInitializerError =>
            val cause = Option(e.getCause).map(_.getMessage).getOrElse(e.getMessage)
            ValidationResult(
              Tag.LintFindings, List(s"scene construction failed: $cause"), scene = Some(scenePath)
            )
          // Review round 2: the scaladoc above promised "never throws", but only
          // `ExceptionInInitializerError` and `NonFatal` were handled. The three `Error`s
          // below are exactly the ones a hostile or merely careless scene provokes, and each
          // escaped as a bare stack trace with no tag on stdout.
          //   - StackOverflowError: infinite recursion in a scene's own `lazy val` -- the case
          //     run-sandboxed.sh's own comment anticipates. A scene defect: `lint-findings`.
          //   - OutOfMemoryError: a huge allocation under the container's `--memory` ceiling.
          //     The validator itself is small, so it is the scene's doing: `lint-findings`, so
          //     the agent repairs the scene instead of stopping (review 2026-10-14, menger#106).
          //     The scene budget below should catch it first.
          //   - LinkageError (incl. NoClassDefFoundError from a previously-failed
          //     initializer): an environment/classpath problem, never scene content:
          //     `refused`.
          case e: StackOverflowError =>
            ValidationResult(
              Tag.LintFindings,
              List(s"scene construction overflowed the stack (infinite recursion?): $e"),
              scene = Some(scenePath)
            )
          case e: OutOfMemoryError =>
            ValidationResult(
              Tag.LintFindings,
              List(s"scene exhausted the validator's memory (lower its size or detail): $e"),
              scene = Some(scenePath)
            )
          case e: LinkageError =>
            ValidationResult(
              Tag.Refused, List(s"validator classpath is broken: $e"), scene = Some(scenePath)
            )
          case NonFatal(e) =>
            logger.error(s"Unexpected failure validating $scenePath", e)
            ValidationResult(
              Tag.Refused,
              List(s"unexpected validator failure: ${e.getMessage}"),
              scene = Some(scenePath)
            )

  /** Each [[LoadError]] maps to one SA-AD-5 tag:
    *   - `CompileFailed` -- a genuine Scala/DSL syntax or type error -- `CompileErrors`.
    *   - `NotFound`, `UnknownScene` -- the resource the pipeline was told to validate simply
    *     isn't there -- a pipeline-level `Refused`, not a defect in scene content that was
    *     never even read.
    *   - `ClasspathBroken` -- a LinkageError while loading is the environment's, never the
    *     scene's -- `Refused`.
    *   - Everything else (no top-level object, no `scene`/`scene(Float)` member, a
    *     `require()` rejecting the scene's construction parameters) -- a scene-content defect
    *     the loader itself caught -- `LintFindings`, matching the I/O matrix's
    *     "compile-errors or lint-findings" allowance for `require()` rejections. */
  private def classifyLoadFailure(err: LoadError): ValidationResult =
    val tag = err match
      case _: LoadError.CompileFailed => Tag.CompileErrors
      case _: (LoadError.NotFound | LoadError.UnknownScene | LoadError.ClasspathBroken) =>
        Tag.Refused
      case _: (LoadError.NoSceneObject | LoadError.ConstructionFailed | LoadError.StackOverflow |
               LoadError.Malformed) => Tag.LintFindings
    ValidationResult(tag, List(err.message), loadError = Some(LoadFailure.of(err)))

  /** Evenly spaced times, both ends included, at which an animated scene with a duration is
    * checked. Checking only the ends missed a sponge whose level peaks mid-animation: an
    * edge-rendered level 3 at t = 10.5 of 12 s (usability review 2026-10, session 4, F94). */
  private[tools] val AnimationSampleCount = 25

  private[tools] def sampleTimes(duration: Option[Float]): List[Float] = duration match
    case Some(d) if d > 0f =>
      List.tabulate(AnimationSampleCount)(i => d * i / (AnimationSampleCount - 1))
    case _ => List(0f)

  /** An animated scene is checked across its time range: a scene that changes with t (e.g. a
    * sponge whose level rises) can be invalid at any frame, not only at t = 0. */
  private[tools] def checkInvariants(
    loaded: LoadedScene, phase: ValidationPhase.Reporter = ValidationPhase.NoReport
  ): ValidationResult =
    // Each sampled scene is mapped to its specs once, for all the checks and its snapshot: a
    // ParametricSurface is tessellated by it, and it was, per check and per sample (menger#142).
    val evaluated: List[(Float, Either[InvariantFinding, SceneParts])] = loaded match
      case LoadedScene.Static(s) => List(0f -> Right(SceneParts(s)))
      case animated @ LoadedScene.Animated(f) =>
        sampleTimes(animated.duration).map { t =>
          phase(ValidationPhase.Load)
          t -> Try(SceneParts(f(t))).toEither.left.map { e =>
            val cause = Option(e.getCause).getOrElse(e)
            InvariantFinding("scene-evaluation", s"scene($t) threw: ${cause.getMessage}")
          }
        }
    // An over-budget scene is not checked further: the other checks build its geometry.
    val checked: List[(List[InvariantFinding], Option[SceneParts])] = evaluated.map {
      case (_, Left(failure)) => (List(failure), None)
      case (_, Right(parts))  =>
        phase(ValidationPhase.Cost)
        val overBudget = costFindings(parts)
        if overBudget.nonEmpty then (overBudget, None)
        else
          phase(ValidationPhase.Geometry)
          val geometry = geometricFindings(parts) ++ parametricSurfaceFindings(parts)
          phase(ValidationPhase.Build)
          val build = buildFindings(parts) ++ assetPathFindings(parts) ++ opaqueOnlyFindings(parts)
          (geometry ++ build, Some(parts))
    }
    phase(ValidationPhase.Build)
    val findings =
      (checked.flatMap(_._1) ++ colouringFindingsOf(checked.flatMap(_._2))).distinct
    // Each snapshot and each camera sample enters the phase again, so each gets the limit: they
    // are as many as the sampled times, and the camera path evaluates the scene at up to 401.
    val snapshots = evaluated.flatMap {
      case (t, Right(parts)) =>
        phase(ValidationPhase.Snapshot)
        SceneSnapshot.of(t, parts.scene, Some(parts.specs))
      case _ => None
    }
    val cameraPath = loaded match
      case animated @ LoadedScene.Animated(f) =>
        SceneSnapshot.cameraPath(
          f, animated.duration.getOrElse(0f), () => phase(ValidationPhase.Snapshot))
      case _ => Nil
      case _ => Nil
    val result =
      if findings.isEmpty then ValidationResult(Tag.Ok, Nil)
      else ValidationResult(
        Tag.LintFindings,
        findings.map(f => s"${f.invariant}: ${f.message}"),
        findings = findings.map(f => Finding(f.invariant, f.message))
      )
    result.copy(snapshots = snapshots, cameraPath = cameraPath)

  /** Every `SceneObject` in `scene` (flat `objects` list, or the scene-graph `root`'s leaf
    * geometry when that's what the scene uses -- `Scene` requires at least one of the two)
    * that maps to a 4D `Mesh4D` via `MeshFactory.mesh4D` gets checked; anything else (3D
    * primitives, or free-form/lambda objects out of this story's scope per the `Never`
    * clause) is silently skipped -- "when applicable", per the story's own Code Map wording.
    * 4D sponges are skipped too, before their mesh is built: the scene controls only their
    * `level` and `size` (both range-checked by the DSL), and building a sponge from level 3
    * up ran the sandbox out of heap (usability review 2026-09, F31).
    */
  private def geometricFindings(parts: SceneParts): List[InvariantFinding] =
    parts.specs
      .filterNot(spec => ObjectType.is4DSponge(spec.objectType))
      .flatMap(MeshFactory.mesh4D)
      .flatMap(mesh => PolytopeInvariants.check(mesh))

  /** Contracts for the two free-form/lambda DSL types (usability review 2026-09, T3#13) --
    * checked against the raw `SceneObject`, before `.toObjectSpec` loses `closedU`/`closedV`
    * and the `f` lambda itself into a flattened mesh. */
  private def parametricSurfaceFindings(parts: SceneParts): List[InvariantFinding] =
    parts.objects.flatMap {
      case s: menger.dsl.ParametricSurface => menger.dsl.ParametricSurfaceContracts.check(s)
      case c: menger.dsl.Curve             => menger.dsl.ParametricSurfaceContracts.check(c)
      case _                               => Nil
    }

  /** A scene's objects (flat `objects` list plus the scene-graph `root`'s leaf geometry) and
    * their specs. The specs are made once: `toObjectSpec` of a `ParametricSurface` tessellates
    * it, which the validator did for every check at every sampled time (about 100 times for one
    * maximum-size surface, menger#142). */
  private[tools] final class SceneParts(val scene: Scene):
    val objects: List[menger.dsl.SceneObject] =
      scene.objects ++ scene.root.toList.flatMap(_.allLeafGeometry)
    lazy val specs: List[ObjectSpec] = objects.map(_.toObjectSpec)

  private[tools] val CostInvariant = "scene-budget"

  private[tools] def costFindings(scene: Scene): List[InvariantFinding] =
    costFindings(SceneParts(scene))

  /** The scene-wide budget (review 2026-10-14, menger#80), at every sampled t. */
  private def costFindings(parts: SceneParts): List[InvariantFinding] =
    val scene = parts.scene
    val caustics = scene.caustics.filter(_.enabled).fold(SceneCost.CausticsLoad.None)(c =>
      SceneCost.CausticsLoad(c.photonsPerIteration.toLong, c.iterations.toLong))
    val accumulation = scene.render.fold(1)(_.accumulation)
    SceneCost.check(SceneCost.estimate(parts.specs, accumulation, caustics))
      .left.toOption.map(InvariantFinding(CostInvariant, _)).toList

  private val AssetPathInvariant = "asset-path"

  /** Flags an absolute or `..`-escaping texture/video/env-map path before the scene ever
    * reaches a renderer with a real `--texture-dir` (usability review 2026-09, T1#1). The
    * sandbox this validator runs in (SA-AD-18) deliberately mounts no texture directory at all,
    * so this can only be a lexical check: the placeholder base below never needs to be the
    * real `--texture-dir` because [[AssetPaths.resolve]]'s absolute-path and `..`-escape
    * rejections are base-independent (they never touch the filesystem); only its
    * symlink check needs a real, existing file, which never happens here since nothing is
    * mounted. */
  private def assetPathFindings(parts: SceneParts): List[InvariantFinding] =
    val scene = parts.scene
    val placeholderBaseDir = "."
    val paths = parts.specs.flatMap { spec =>
      List(
        spec.texture,
        spec.textureMaps.normalMap,
        spec.textureMaps.roughnessMap,
        spec.metallicMap,
        spec.aoMap,
        spec.heightMap,
        spec.textureSet,
        spec.videoTexture.map(_.path)
      ).flatten
    } ++ scene.envMap.toList ++ scene.envMapVideo.map(_.path).toList
    paths.distinct.flatMap { path =>
      AssetPaths.resolve(placeholderBaseDir, path) match
        case Left(reason) => List(InvariantFinding(AssetPathInvariant, reason))
        case Right(_)      => Nil
    }

  private[tools] val OpaqueOnlyInvariant = "opaque-only"

  /** A material that a type the renderer shades opaque (a Cylinder, menger#156) cannot draw as
    * written: a transparent one renders opaque, and a refractive one (IOR above the threshold
    * the caustics photons use) also gets no caustic. The material checked is the one the
    * builder uses, so a transparent `color` or an `ior` without a material counts too. */
  private[tools] def opaqueOnlyFindings(scene: Scene): List[InvariantFinding] =
    opaqueOnlyFindings(SceneParts(scene))

  private def opaqueOnlyFindings(parts: SceneParts): List[InvariantFinding] =
    parts.objects.zip(parts.specs).zipWithIndex
      .map { case ((obj, spec), index) => (obj, index, spec) }
      .filter((_, _, spec) => ObjectType.isOpaqueOnly(spec.objectType))
      .flatMap { (obj, index, spec) =>
        val material = MaterialExtractor.extract(spec)
        val problems = List(
          Option.when(material.color.a < 1f)(
            s"its alpha ${material.color.a} (transparency) is not drawn, it renders opaque"),
          Option.when(LevelMixing.isRefractive(material))(
            s"its ior ${material.ior} counts as refractive: it renders opaque and receives " +
              "no caustic")
        ).flatten
        Option.when(problems.nonEmpty)(InvariantFinding(
          OpaqueOnlyInvariant,
          s"object $index, a ${obj.getClass.getSimpleName} at ${placementOf(spec)}: " +
            s"${problems.mkString("; ")}. Give it an opaque, non-refractive material " +
            s"(alpha 1, ior ${LevelMixing.RefractiveIor} or less)"
        ))
      }

  private def placementOf(spec: ObjectSpec): String = (spec.p0, spec.p1) match
    case (Some(p0), Some(p1)) => s"p0 $p0, p1 $p1"
    case _                    => s"pos (${spec.x}, ${spec.y}, ${spec.z})"

  private[tools] val ColouringInvariant = "colouring"

  /** A colouring that throws (a component outside [0, 1] or not a number, an index past the end
    * of its argument) is found here, not when the render window builds the mesh: the colouring
    * of every coloured object is evaluated over the vertices of its mesh, built by the code the
    * renderer uses, so the error is the one it would report (menger#192). Each distinct probe
    * (`VertexColouring.probeOf`: a sponge at a low level, an object-frame colouring without its
    * view) is built once for all the sampled times; a failure of the build that is not the
    * colouring's is `buildFindings`' business. */
  private[tools] def colouringFindings(scenes: Seq[Scene]): List[InvariantFinding] =
    colouringFindingsOf(scenes.map(SceneParts(_)))

  private def colouringFindingsOf(parts: Seq[SceneParts]): List[InvariantFinding] =
    given ProfilingConfig = ProfilingConfig.disabled
    parts.flatMap(_.specs).filter(_.colouring.isDefined).map(VertexColouring.probeOf)
      .distinct.toList.flatMap { probe =>
        Try(MeshFactory.create(probe)).failed.toOption.collect {
          case VertexColouring.ColouringFailure(message) =>
            InvariantFinding(ColouringInvariant, message)
        }
      }

  private val BuildInvariant = "scene-build"

  /** A scene the renderer can't build is rejected here instead of being accepted and then
    * killing the render window (usability review 2026-09, F19) -- the same `BuildPrecheck` the
    * windows run before a live reload. */
  private[tools] def buildFindings(scene: Scene): List[InvariantFinding] =
    buildFindings(SceneParts(scene))

  private def buildFindings(parts: SceneParts): List[InvariantFinding] =
    given ProfilingConfig = ProfilingConfig.disabled
    BuildPrecheck.problems(parts.specs).map(InvariantFinding(BuildInvariant, _))

/** Isolates the three process-level side effects `ArchitectureSpec` restricts to classes
  * whose name matches `.*Main.*` (writing to stdout/stderr, calling `sys.exit`) -- same
  * convention as `ManifestGeneratorMain`/`CorpusExporterMain`. */
private object SceneValidatorMain:
  // `Predef.print`, not `println`: this is the tool's real output contract (the JSON a
  // caller like run-sandboxed.sh parses from stdout), not a debug statement -- routing it
  // through `LazyLogging`'s logger instead would risk Logback's own formatting (timestamps,
  // level prefixes) polluting the JSON payload downstream tooling expects verbatim on
  // stdout, exactly the same reasoning `write(result, indent = 2)` already applies to keep
  // the payload machine-parseable.
  def printResult(json: String): Unit =
    print(json)
    print(System.lineSeparator())

  def exitWith(code: Int): Unit =
    if code != 0 then sys.exit(code)
