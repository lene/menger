package menger.engines.scene

import scala.util.Try

import io.github.lene.optix.MeshSlot
import io.github.lene.optix.OptiXRenderer
import io.github.lene.optix.TextureIndex
import menger.common.Material
import menger.common.ProfilingConfig
import menger.common.TransformUtil
import menger.common.TriangleMeshData
import menger.common.Vector
import menger.dsl.ResourceLimits
import menger.engines.scene.TriangleMeshSceneBuilder.RecursiveIASInstance
import menger.spec.ObjectSpec
import menger.spec.ObjectType

/**
 * Scene builder for multiple triangle mesh instances with optional textures.
 *
 * Creates a scene with multiple mesh instances sharing the same base geometry:
 * - Supported mesh types: cube, sponge, tesseract
 * - Each instance has position, material, and optional texture
 * - All instances must use compatible geometry (same type + parameters)
 *
 * Key characteristics:
 * - Each spec gets its own base mesh (via setTriangleMesh per instance)
 * - Compatibility validation ensures all specs are triangle mesh types
 * - Instance count = specs.length (1:1 mapping)
 * - Optional texture support per instance
 * - 3D sponges: different levels may be mixed
 * - Hypercubes must have same 4D projection parameters
 *
 * Ported from OptiXEngine.setupMultipleTriangleMeshes() (lines 299-335)
 * and isCompatibleMesh() (lines 345-363).
 */
class TriangleMeshSceneBuilder(
  textureDir: String,
  mesh4DRecorder: (Int, MeshSlot) => Unit = (_, _) => (),
  // (spec index, instance id) of a fractional 4D sponge's hole-cap instance, whose alpha an
  // animation can then update in place (TrackedMeshes, F52).
  holeCapsRecorder: (Int, InstanceId) => Unit = (_, _) => (),
  // (spec index, instance id, role) of every triangle-mesh instance, so an animation can move,
  // rotate and re-material it in place (TrackedMeshes, F52, menger#191). The role says which
  // alternative of a mixed object (LevelMixing) the instance draws.
  instanceRecorder: (Int, InstanceId, Option[TriangleMeshSceneBuilder.LevelRole]) => Unit =
    (_, _, _) => (),
  // (spec index, mesh slot, mesh) of a fractional 3D sponge's merged mesh, whose vertex alpha
  // an animation can then rewrite in place (TrackedMeshes, menger#191).
  alphaMeshRecorder: (Int, MeshSlot, TriangleMeshData) => Unit = (_, _, _) => ()
)(using profilingConfig: ProfilingConfig)
  extends SceneBuilder:

  private[scene] type LevelRole = TriangleMeshSceneBuilder.LevelRole
  private[scene] val LevelRole = TriangleMeshSceneBuilder.LevelRole

  override def validate(specs: List[ObjectSpec], maxInstances: Int): Either[String, Unit] =
    lazy val fractionalProjectionSpec =
      ProjectionSupport.rejectedFractionalLevel(specs)
    if specs.isEmpty then
      Left("Object specs list cannot be empty")
    else if !specs.forall(isTriangleMeshType) then
      Left("All objects must be triangle mesh types (cube, sponge-*, tesseract, tetrahedron, octahedron, icosahedron, dodecahedron, parametric)")
    else if specs.exists(invalidRecursiveIASLevel) then
      Left(
        s"sponge-recursive-ias requires level in [${ResourceLimits.recursiveIasMinLevel}, " +
          s"${ResourceLimits.recursiveIasMaxLevel + 1})"
      )
    else if fractionalProjectionSpec.isDefined then fractionalProjectionSpec.toLeft(())
    else
      // Check instance count (accounting for fractional levels creating 2 instances)
      val instanceCount = calculateInstanceCount(specs)
      if instanceCount > maxInstances then
        Left(s"Too many instances: $instanceCount exceeds max instances limit of $maxInstances. " +
          s"(${specs.length} specs, some with fractional levels). " +
          "Use --max-instances to increase the limit.")
      else
        // Check compatibility - all specs must be compatible with first spec
        val firstSpec = specs.head
        specs.find(!isCompatible(_, firstSpec)) match
          case Some(incompatible) =>
            Left(s"Incompatible mesh types or parameters: ${firstSpec.objectType} vs ${incompatible.objectType}. " +
              "All triangle mesh objects must be the same type with matching parameters.")
          case None =>
            Right(())

  override def buildScene(specs: List[ObjectSpec], renderer: OptiXRenderer, maxInstances: Int): Try[Unit] = Try:
    logger.debug(s"Setting up triangle mesh instances for ${specs.length} specs")
    // Edge tubes are one instance each: as in TesseractEdgeSceneBuilder, the renderer grows to
    // hold them; callers reapply lights and settings after a build.
    if specs.exists(MeshEdges3D.appliesTo) && maxInstances > renderer.maxInstances then
      InstanceCapacity.grow(renderer, maxInstances)

    // Load textures once
    val textureIndices = TextureManager.loadTextures(specs, renderer, textureDir)

    // For each spec, emit one or more (upload-plan, material-override?) pairs.
    // Fractional 4D sponges in GPU mode produce two GPU meshes (level n+1 opaque,
    // level n with alpha=1-frac). A refractive fractional sponge produces its two whole
    // levels, which the renderer mixes (LevelMixing). All other specs produce one entry.
    specs.zipWithIndex.foreach { case (spec, specIdx) =>
      val baseMaterial = MaterialExtractor.extract(spec)
      val mixer = LevelMixing.mixer(renderer)
        .filter(_ => isLeveled(spec) && LevelMixing.alternativeCount(spec) > 0)
      val allOps = drawingsOf(spec, baseMaterial, mixed = mixer.isDefined)
      // a mesh with every face clipped at an eye has no triangles: nothing to upload or instance
      val ops = allOps.filterNot(op => TriangleMeshSceneBuilder.isEmptyCpuMesh(op.plan))

      val levelInstances = ops.flatMap { op =>
        // Upload mesh and add instance; a recursive-IAS sponge uploads its own leaf meshes
        if !ObjectType.isRecursiveIASSponge(spec.objectType) then
          op.plan match
            case MeshUploadPlan.Cpu(data) =>
              val slot = renderer.addTriangleMesh(data)
              if isMergedFractionalSponge(spec, op) then alphaMeshRecorder(specIdx, slot, data)
            case MeshUploadPlan.Gpu4D(quads4D, vertsPerFace, proj) =>
              val meshIdx = renderer.setProjectedMesh(
                quads4D, vertsPerFace, uvs = null, // scalafix:ok DisableSyntax.null
                eyeW = proj.eyeW, screenW = proj.screenW,
                rotXW = proj.rotXW.value, rotYW = proj.rotYW.value, rotZW = proj.rotZW.value,
                centerX = 0f, centerY = 0f, centerZ = 0f
              )
              mesh4DRecorder(specIdx, meshIdx)

        val textureIndex =
          spec.imageTextureKey.flatMap(textureIndices.get).getOrElse(TextureIndex.NoTexture)

        val (instanceId, recursiveRoles) =
          if ObjectType.isRecursiveIASSponge(spec.objectType) then
            val transform = TransformUtil.createEulerRotationScaleTranslation(
              spec.rotX, spec.rotY, spec.rotZ, spec.size, spec.x, spec.y, spec.z
            )
            val level = spec.level.get
            val placements: List[(RecursiveIASInstance, Option[LevelRole])] =
              if mixer.isDefined then List(
                (RecursiveIASInstance.faces(level.floor.toInt + 1, op.material),
                  Some(LevelRole.Upper)),
                (RecursiveIASInstance.faces(level.floor.toInt, op.material),
                  Some(LevelRole.Lower))
              )
              else TriangleMeshSceneBuilder.recursiveIASInstances(level, op.material)
                .map((_, None))
            val placed = placements.map { (instance, role) =>
              val id = addRecursiveSponge(renderer, instance, transform, textureIndex)
              setCoverage(renderer, id, instance.coverage)
              (id, role)
            }
            placed.tail.foreach((id, _) => applyInstanceTextures(id, spec, textureIndices, renderer))
            (placed.head._1, placed.collect { case (id, Some(role)) => (id, role) })
          else (addMeshInstance(spec, op, textureIndex, renderer), Nil)
        setCoverage(renderer, instanceId, op.coverage)
        applyInstanceTextures(instanceId, spec, textureIndices, renderer)
        instanceRecorder(specIdx, instanceId, op.role)
        if op.isHoleCaps then holeCapsRecorder(specIdx, instanceId)
        val levelInfo = spec.level.map(l => f"level=$l%.2f").getOrElse("")
        val textureInfo =
          if textureIndex != TextureIndex.NoTexture then s", texture=${textureIndex.value}" else ""
        logger.debug(s"Added ${spec.objectType} instance ${instanceId.value} ($levelInfo) at position=(${spec.x}, ${spec.y}, ${spec.z})$textureInfo")
        recursiveRoles ++ op.role.map(role => (instanceId, role))
      }
      mixer.foreach(m => LevelMixing.register(
        m, spec,
        plain = levelInstances.collect { case (id, LevelRole.Plain) => id },
        lower = levelInstances.collect { case (id, LevelRole.Lower) => id },
        upper = levelInstances.collect { case (id, LevelRole.Upper) => id }
      ))
      if MeshEdges3D.appliesTo(spec) then
        val _ = MeshEdges3D.add(spec, renderer)
    }

  /** The meshes and materials a spec is drawn with: its alternatives if the renderer mixes it
    * (LevelMixing), else one mesh, or the two of a fractional projected sponge. */
  private[scene] def drawingsOf(
    spec: ObjectSpec, baseMaterial: Material, mixed: Boolean
  )(using ProfilingConfig): List[FractionalOp] =
    if mixed && LevelMixing.blendsAcrossSwitch(spec) then buildBlendedOps(spec, baseMaterial)
    else if mixed && LevelMixing.appliesTo(spec.level, baseMaterial) &&
      !ObjectType.isRecursiveIASSponge(spec.objectType) then buildTwoLevelOps(spec, baseMaterial)
    else if isFractionalProjectedSponge(spec) then buildFractionalGpuOps(spec, baseMaterial)
    else List(FractionalOp(MeshFactory.createUpload(spec), baseMaterial))

  /** The sponge as the hidden-side variants of `RecursiveSpongeDag`, each leaf variant uploaded
    * once as its own mesh, drawn as one instance. */
  private def addRecursiveSponge(
    renderer: OptiXRenderer, instance: RecursiveIASInstance, transform: Array[Float],
    textureIndex: TextureIndex
  ): InstanceId =
    val dag = RecursiveSpongeDag(instance.level)
    val leafSlots = dag.leafHiddenSides.map(hiddenSides =>
      renderer.addTriangleMesh(RecursiveSpongeDag.leafMesh(hiddenSides, instance.holeCaps))
    )
    renderer.addNestedInstance(
      dag.toNestedNodes(leafSlots), dag.root, transform, instance.material, textureIndex
    )

  private def addMeshInstance(
    spec: ObjectSpec, op: FractionalOp, textureIndex: TextureIndex, renderer: OptiXRenderer
  ): InstanceId =
    if spec.rotX == 0f && spec.rotY == 0f && spec.rotZ == 0f then
      renderer.addTriangleMeshInstance(Vector[3](spec.x, spec.y, spec.z), op.material, textureIndex)
    else
      renderer.addTriangleMeshInstance(
        TriangleMeshSceneBuilder.instanceTransform(spec), op.material, textureIndex
      )

  /** A refractive fractional sponge as its two whole levels, each in the full material; the
    * renderer shows one at a time and mixes the renders (LevelMixing). Integer 4D levels take
    * the GPU projection path, so an animation can still re-project them in place. */
  private def buildTwoLevelOps(
    spec: ObjectSpec,
    baseMaterial: Material
  )(using profilingConfig: ProfilingConfig): List[FractionalOp] =
    val level = spec.level.get
    List(
      FractionalOp(
        MeshFactory.createUpload(spec.copy(level = Some(level.floor + 1f))), baseMaterial,
        role = Some(LevelRole.Upper)
      ),
      FractionalOp(
        MeshFactory.createUpload(spec.copy(level = Some(level.floor))), baseMaterial,
        role = Some(LevelRole.Lower)
      )
    )

  /** A sponge whose material is inside the band of the refractive switch, as two drawings the
    * renderer mixes by the refractive share (LevelMixing): its plain side as it would be drawn
    * without refraction, and its refractive side, as two whole levels if the level is
    * fractional. */
  private def buildBlendedOps(
    spec: ObjectSpec,
    baseMaterial: Material
  )(using profilingConfig: ProfilingConfig): List[FractionalOp] =
    val plainMaterial = LevelMixing.plainSide(baseMaterial)
    val refractiveMaterial = LevelMixing.refractiveSide(baseMaterial)
    val plain =
      if isFractionalProjectedSponge(spec) then buildFractionalGpuOps(spec, plainMaterial)
      else List(FractionalOp(MeshFactory.createUpload(spec), plainMaterial))
    val refractive =
      if spec.level.exists(LevelMixing.isFractional) then
        buildTwoLevelOps(spec, refractiveMaterial)
      else List(FractionalOp(
        MeshFactory.createUpload(spec), refractiveMaterial, role = Some(LevelRole.Lower)))
    plain.map(_.copy(role = Some(LevelRole.Plain))) ++ refractive

  /** GPU-projected fractional 4D sponge: emit two meshes sharing the projection
    * params: level n+1 fully present, and the hole caps of level n (the centre
    * third of each face, which level n+1 leaves open) at coverage 1 - fractional,
    * so the new holes fade in. Same design as the CPU path's
    * `FractionalLevelSponge`; no face of the caps overlaps level n+1 (usability
    * review 2026-09, session 2, F35). */
  private def buildFractionalGpuOps(
    spec: ObjectSpec,
    baseMaterial: Material
  )(using profilingConfig: ProfilingConfig): List[FractionalOp] =
    val level = spec.level.get
    val coverage = TriangleMeshSceneBuilder.holeCapsCoverage(level)
    val nextLevelSpec = spec.copy(level = Some((level + 1).floor))
    val currentLevelSpec = spec.copy(level = Some(level.floor))
    logger.debug(
      s"GPU fractional split: ${spec.objectType} level=$level → " +
      s"slot[level ${(level + 1).floor}] + slot[level ${level.floor} caps coverage=$coverage]"
    )
    List(
      FractionalOp(MeshFactory.createUpload(nextLevelSpec), baseMaterial),
      FractionalOp(
        MeshFactory.createUpload(currentLevelSpec, holeCaps = true),
        baseMaterial,
        isHoleCaps = true,
        coverage = coverage
      )
    )

  private[scene] final case class FractionalOp(
    plan: MeshUploadPlan,
    material: Material,
    isHoleCaps: Boolean = false,
    coverage: Float = 1f,
    role: Option[LevelRole] = None
  )

  private def setCoverage(renderer: OptiXRenderer, id: InstanceId, coverage: Float): Unit =
    if coverage < 1f then renderer.setInstanceCoverage(id, coverage)

  override def isCompatible(spec1: ObjectSpec, spec2: ObjectSpec): Boolean =
    // TD-5 resolution (Sprint 18.1): each spec gets its own mesh + GAS via per-spec
    // setTriangleMesh + addTriangleMeshInstance, so distinct triangle-mesh types coexist
    // naturally in the IAS. Each 4D spec is projected with its own parameters too (per-mesh
    // `setProjectedMesh`/CPU projection), so their projections may differ (menger#52).
    val t1 = spec1.objectType.toLowerCase
    val t2 = spec2.objectType.toLowerCase
    (!ObjectType.isSponge(t1) || spec1.level.isDefined) &&
      (!ObjectType.isSponge(t2) || spec2.level.isDefined) &&
      (!ObjectType.is4DSponge(t1) || spec1.level.isDefined) &&
      (!ObjectType.is4DSponge(t2) || spec2.level.isDefined)

  override def calculateInstanceCount(specs: List[ObjectSpec]): Long =
    // GPU fractional path: 2 instances per fractional spec (level n + level n+1); a refractive
    // fractional 3D sponge too (its two levels, LevelMixing), counted whatever the renderer.
    // Plus one per edge tube (MeshEdges3D).
    specs.iterator.map { spec =>
      val fractionalIAS = ObjectType.isRecursiveIASSponge(spec.objectType) &&
        spec.level.exists(LevelMixing.isFractional)
      val faces =
        if fractionalIAS then TwoInstances
        else if LevelMixing.blendsAcrossSwitch(spec) then
          plainInstances(spec) + refractiveInstances(spec)
        else if isFractionalProjectedSponge(spec) then TwoInstances
        else if isLeveled(spec) &&
          LevelMixing.appliesTo(spec.level, MaterialExtractor.extract(spec)) then TwoInstances
        else OneInstance
      faces + MeshEdges3D.count(spec)
    }.sum

  // Only a scene with edge tubes asks for more instances than the engine's budget: the faces
  // fit the default (menger#132).
  override def calculateRequiredInstances(specs: List[ObjectSpec]): Int =
    if specs.exists(MeshEdges3D.appliesTo) then
      math.min(calculateInstanceCount(specs), Int.MaxValue.toLong).toInt
    else 0

  private val OneInstance = 1L
  private val TwoInstances = 2L

  // The instances `buildBlendedOps` makes: the plain side is level n+1 and the hole caps of
  // level n for a fractional projected sponge, one mesh otherwise; the refractive side is the
  // two whole levels for a fractional level, one mesh otherwise.
  private def plainInstances(spec: ObjectSpec): Long =
    if isFractionalProjectedSponge(spec) then TwoInstances else OneInstance

  private def refractiveInstances(spec: ObjectSpec): Long =
    if spec.level.exists(LevelMixing.isFractional) then TwoInstances else OneInstance

  // A sponge type whose level this builder draws (3D, 4D or recursive IAS).
  private def isLeveled(spec: ObjectSpec): Boolean =
    val t = spec.objectType.toLowerCase
    ObjectType.isSponge(t) || ObjectType.is4DSponge(t) || ObjectType.isNdSponge(t) ||
      ObjectType.isRecursiveIASSponge(t)

  private def isTriangleMeshType(spec: ObjectSpec): Boolean =
    ObjectType.isTriangleMesh(spec.objectType)

  /**
   * Check if a spec is a projected sponge (4D or nD) with fractional level.
   */
  private def isFractionalProjectedSponge(spec: ObjectSpec): Boolean =
    (ObjectType.is4DSponge(spec.objectType) || ObjectType.isNdSponge(spec.objectType)) &&
      spec.level.exists(LevelMixing.isFractional)

  /** A fractional 3D mesh sponge drawn as one mesh, level n+1 with the hole caps of level n
    * merged in at vertex alpha 1 - fractional (`FractionalLevelSponge`): not the two whole
    * levels of a refractive one. */
  private def isMergedFractionalSponge(spec: ObjectSpec, op: FractionalOp): Boolean =
    ObjectType.normalize(spec.objectType) == ObjectType.MeshSponge &&
      spec.level.exists(LevelMixing.isFractional) &&
      op.role.forall(_ == LevelRole.Plain)

  private def invalidRecursiveIASLevel(spec: ObjectSpec): Boolean =
    if !ObjectType.isRecursiveIASSponge(spec.objectType) then false
    else spec.level match
      case Some(l) =>
        l < ResourceLimits.recursiveIasMinLevel || l >= ResourceLimits.recursiveIasMaxLevel + 1
      case None => true

object TriangleMeshSceneBuilder:
  /** Which alternative of a mixed object (LevelMixing) an instance draws: its plain side, or one
    * level of its refractive side. */
  enum LevelRole:
    case Plain, Lower, Upper

  /** A CPU mesh without triangles, which no renderer should be given. */
  private[scene] def isEmptyCpuMesh(plan: MeshUploadPlan): Boolean = plan match
    case MeshUploadPlan.Cpu(data) => data.indices.isEmpty
    case _ => false

  /** The hole caps of a fractional sponge fade out as the level rises: instance coverage
    * 1 - fractional part, with the material untouched. Not alpha: a refractive material reads
    * alpha as absorption, so glass and film caps looked the same at every level (menger#56).
    * Shared by the build and by in-place animation updates (TrackedMeshes). */
  def holeCapsCoverage(level: Float): Float = 1f - (level - level.floor)

  /** One drawing of a recursive-IAS sponge: its recursion level, whether it draws the hole caps of
    * the faces instead of the faces, its material and coverage. */
  private[scene] final case class RecursiveIASInstance(
    level: Int, holeCaps: Boolean, material: Material, coverage: Float
  )

  private[scene] object RecursiveIASInstance:
    def faces(level: Int, material: Material): RecursiveIASInstance =
      RecursiveIASInstance(level = level, holeCaps = false, material = material, coverage = 1f)

    def holeCaps(level: Int, material: Material, coverage: Float): RecursiveIASInstance =
      RecursiveIASInstance(level = level, holeCaps = true, material = material, coverage = coverage)

  /** The drawings of a recursive-IAS sponge, in the order they are added. A fractional level n.f
    * adds level n+1 and level n's hole caps at coverage 1 - f, so only the new holes fade in
    * instead of the whole coarse level lying over the fine one (usability review 2026-09, F35 /
    * menger#55). Caps sit on the faces the level-n sponge shows; they show, fading, inside the
    * new tunnels. */
  def recursiveIASInstances(
    level: Float, material: Material
  ): List[RecursiveIASInstance] =
    if level == level.floor then List(RecursiveIASInstance.faces(level.toInt, material))
    else List(
      RecursiveIASInstance.faces(level.floor.toInt + 1, material),
      RecursiveIASInstance.holeCaps(level.floor.toInt, material, holeCapsCoverage(level))
    )

  /** Instance transform of a (non-recursive-IAS) triangle mesh: rotation + position; size is
    * baked into the mesh. Shared by the build and by in-place moves (TrackedMeshes). */
  def instanceTransform(spec: ObjectSpec): Array[Float] =
    TransformUtil.createEulerRotationScaleTranslation(
      spec.rotX, spec.rotY, spec.rotZ, 1f, spec.x, spec.y, spec.z
    )
