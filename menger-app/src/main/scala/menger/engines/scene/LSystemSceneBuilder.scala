package menger.engines.scene

import scala.util.Try

import io.github.lene.optix.OptiXRenderer
import menger.objects.LSystemGrammar
import menger.objects.LSystemPresets
import menger.spec.ObjectSpec

/** Sealed sub-builder type — compile-time safety replacing raw String dispatch (A4, Sprint 32). */
enum SubBuilderType:
  case Curve, Sphere, Cone

  def resolve(textureDir: String): SceneBuilder =
    this match
      case Curve  => CurveSceneBuilder(textureDir)
      case Sphere => SphereSceneBuilder(textureDir)
      case Cone   => ConeSceneBuilder(textureDir)

class LSystemSceneBuilder(textureDir: String = ".") extends SceneBuilder:

  override def validate(specs: List[ObjectSpec], maxInstances: Int): Either[String, Unit] =
    if specs.isEmpty then Left("Object specs list cannot be empty")
    else if !specs.forall(_.objectType == "lsystem") then
      Left("All objects must be lsystem for LSystemSceneBuilder")
    else ProjectionSupport.rejectedByMeshlessBuilder(specs).toLeft(())

  override def buildScene(
    specs: List[ObjectSpec], renderer: OptiXRenderer, maxInstances: Int
  ): Try[Unit] = Try:
    specs.foreach { spec =>
      val generatedSpecs = generateFromSpec(spec)
      val grouped = generatedSpecs.groupBy(_.objectType)
      grouped.foreach { case (objType, objSpecs) =>
        val subType = objType.toLowerCase match
          case "curve"  => SubBuilderType.Curve
          case "sphere" => SubBuilderType.Sphere
          case "cone"   => SubBuilderType.Cone
          case _        => SubBuilderType.Curve
        val builder = resolveSubBuilder(subType)
        builder.buildScene(objSpecs, renderer, maxInstances).get
      }
    }

  private[scene] def generateFromSpec(spec: ObjectSpec): List[ObjectSpec] =
    val level = spec.level.map(_.toInt).getOrElse(LSystemSceneBuilder.DefaultLevel)
    val size = spec.size
    val angle = spec.lsystemAngle.getOrElse(LSystemSceneBuilder.DefaultAngle)
    val seed = spec.lsystemSeed.getOrElse(LSystemSceneBuilder.DefaultSeed)

    val (axiom, rules, defAngle, segLen, initWidth, decay) = LSystemSceneBuilder.grammarParts(spec)
    val grammar = LSystemSceneBuilder.grammarOf(axiom, rules, seed)
    val rewritten = grammar.rewrite(level)

    if spec.lsystemDim == 4 then
      val proj4D = spec.effectiveProjection4D
      val turtle = LSystemTurtle4D(
        rewritten,
        if spec.lsystemAngle.isDefined then angle else defAngle,
        segLen * size,
        initWidth * size,
        decay,
        seed,
        rotXW = proj4D.rotXW.value,
        rotYW = proj4D.rotYW.value,
        rotZW = proj4D.rotZW.value,
        eyeW = proj4D.eyeW,
        screenW = proj4D.screenW
      )
      turtle.generate()
    else
      val turtle = LSystemTurtle3D(
        rewritten,
        if spec.lsystemAngle.isDefined then angle else defAngle,
        segLen * size,
        initWidth * size,
        decay
      )
      turtle.generate()

  private def resolveSubBuilder(builderType: SubBuilderType): SceneBuilder =
    builderType.resolve(textureDir)

  override def isCompatible(spec1: ObjectSpec, spec2: ObjectSpec): Boolean = true

  /** One lsystem spec expands into hundreds or thousands of turtle primitives, so the
    * instance cost is the size of that expansion — not the number of input specs. Reporting
    * the input count here left `InteractiveEngine.computeEffectiveMaxInstances` blind, and
    * scenes ran into the native 64-instance cap ("Maximum instances reached"). */
  override def calculateInstanceCount(specs: List[ObjectSpec]): Long =
    specs.foldLeft(0L)((total, spec) => total + generateFromSpec(spec).size)

  // ponytail: re-runs the grammar rewrite rather than caching it. Called at most a few times
  // per scene build, alongside a buildScene that expands the same specs anyway. Memoize on
  // ObjectSpec if per-frame animated rebuilds ever show up in a profile.
  override def calculateRequiredInstances(specs: List[ObjectSpec]): Int =
    calculateInstanceCount(specs).toInt

object LSystemSceneBuilder:

  val DefaultPreset = "tree"
  val DefaultLevel = 4
  val DefaultSeed = 42L
  val DefaultAngle = 25.7f

  def grammarOf(axiom: String, rules: Map[Char, String], seed: Long): LSystemGrammar =
    LSystemGrammar(axiom, rules.view.mapValues(v => Seq((1.0, v))).toMap, seed)

  /** The length of the string the spec's L-system expands to, found without expanding it (what
    * `SceneCost` prices); 0 for a preset that does not exist, which the build reports. */
  def expandedLength(spec: ObjectSpec): Long =
    val preset = spec.lsystemPreset.getOrElse(DefaultPreset)
    if spec.lsystemCustom.isEmpty && !LSystemPresets.exists(preset) then 0L
    else
      val (axiom, rules, _, _, _, _) = grammarParts(spec)
      grammarOf(axiom, rules, spec.lsystemSeed.getOrElse(DefaultSeed))
        .predictedLength(spec.level.fold(DefaultLevel)(_.toInt))

  /** The spec's own grammar if it has one (a DSL L-system), else its preset's: the axiom, the
    * rules, and the turtle's angle, segment length, initial width and width decay. */
  private[scene] def grammarParts(
    spec: ObjectSpec
  ): (String, Map[Char, String], Float, Float, Float, Float) =
    spec.lsystemCustom match
      case Some(c) =>
        (c.axiom, c.rules, spec.lsystemAngle.getOrElse(DefaultAngle),
          c.segmentLength, c.initialWidth, c.widthDecay)
      case None =>
        val (axiom, rules, angle, segLen, width, decay, _) =
          LSystemPresets(spec.lsystemPreset.getOrElse(DefaultPreset))
        (axiom, rules, angle, segLen, width, decay)
