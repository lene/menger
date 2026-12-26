package menger.engines.scene

import scala.collection.mutable
import scala.util.Success
import scala.util.Try

import com.typesafe.scalalogging.LazyLogging
import io.github.lene.optix.MaterialPayload
import io.github.lene.optix.MeshSlot
import io.github.lene.optix.OptiXRenderer
import menger.common.Material
import menger.common.ProfilingConfig
import menger.common.TriangleMeshData
import menger.engines.RenderModeSelector
import menger.engines.SceneType
import menger.engines.scene.LevelMixing.MixClass
import menger.engines.scene.TriangleMeshSceneBuilder.LevelRole
import menger.objects.SpongeMesh
import menger.spec.ObjectRotation
import menger.spec.ObjectSpec
import menger.spec.ObjectType

/** A triangle-mesh scene built with its renderer handles recorded, so that an animation can
  * update it in place instead of rebuilding it every frame (usability review 2026-09, session 2,
  * F52: the preview window rebuilt a level-2.x tesseract sponge every frame, ~20 s each, and
  * skipped most frames; menger#191: the same for every mesh scene, 3D sponges included, whose
  * build was two thirds of a frame). For every level in [n, n+1) the geometry is the same, level
  * n+1 plus level n's hole caps; only the 4D projection, the caps' coverage (for a 3D sponge,
  * the caps' vertex alpha in its merged mesh, written into the vertices kept and copied into
  * the device buffer the renderer holds), the material and the pose change, and with them the
  * weights of a level mix. They are set on the instances the renderer holds, which changes no
  * mesh and no geometry acceleration structure; the top-level structure is refitted on the next
  * render. What a frame cannot take this way is rebuilt: a level that crosses an integer, a
  * material that changes how the object is laid out ([[LevelMixing.MixClass]]), and everything
  * that shapes the mesh itself.
  *
  * A fractional 3D sponge's merged mesh is kept on the CPU for as long as the state lives, the
  * whole animation: 36 B per vertex (9 floats), next to the same mesh on the device, but only
  * for the caps' vertices ([[AlphaMesh]]). Writing their new alpha uploads those vertices alone
  * and allocates nothing on the device: the positions are the same, so the acceleration
  * structure stays valid (`updateCpuTriangleMeshAttributes`). */
object TrackedMeshes extends LazyLogging:

  /** An instance of a spec and which alternative of a mixed object it draws, if any. */
  final case class Drawn(id: InstanceId, role: Option[LevelRole])

  /** The merged mesh of a fractional 3D sponge as uploaded is level n+1 first and then level n's
    * hole caps from vertex `capsStart` to its end. What is kept of it is those last vertices,
    * `caps`, so that their vertex alpha can be written again and copied to the device alone
    * (`updateAlpha`): the caps are a twentieth of the mesh, and the rest of it is not held. */
  final case class AlphaMesh(slot: MeshSlot, capsStart: Int, caps: Array[Float]):
    def capsVertexCount: Int = caps.length / VertexStride

  /** Per spec: its projected-mesh slots, all its instances, for a fractional 4D sponge its
    * hole-cap instance, and for a fractional 3D sponge its merged mesh. A spec that is no
    * tracked mesh (a sphere beside the meshes, say) has none: it is left alone, and equal in
    * the frames the state is updated across. */
  final case class State(
    specs: List[ObjectSpec],
    slotsPerSpec: Vector[Vector[MeshSlot]],
    instancesPerSpec: Vector[Vector[Drawn]],
    capsInstancePerSpec: Vector[Option[InstanceId]],
    alphaMeshesPerSpec: Vector[Vector[AlphaMesh]]
  )

  /** A mesh this tracks: a triangle mesh with one instance per drawing, built by
    * `TriangleMeshSceneBuilder` alone. The recursive-IAS sponge is nested instances; an object
    * with edges is built with its edge tubes. */
  def isTrackableMesh(spec: ObjectSpec): Boolean =
    ObjectType.isTriangleMesh(spec.objectType) &&
      !ObjectType.isRecursiveIASSponge(spec.objectType) && !spec.hasEdgeRendering

  /** Whether `build` takes the scene: a mesh at least, no edges, and beside the meshes only
    * objects some other builder takes whole (an analytical primitive, a 4D fractal), which are
    * left as they are. The scene is then built in the order `SceneGroups.buildOrder` gives. */
  def isTrackable(specs: List[ObjectSpec]): Boolean =
    specs.exists(isTrackableMesh) && specs.forall(spec =>
      isTrackableMesh(spec) ||
        !(ObjectType.isTriangleMesh(spec.objectType) || spec.hasEdgeRendering)
    ) && (RenderModeSelector.classify(specs) match
      case _: SceneType.TriangleMeshes | _: SceneType.SimpleMixed => true
      case _ => false
    )

  /** True when `next` can be reached from `prev` by `updateInPlace`: the same objects, each
    * equal or differing at most in its 4D projection, the fractional part of its level, its
    * material (within the class of `LevelMixing.mixClassOf`), its position and its 3D rotation.
    * A `ProjectionSpec` has no projected-mesh slot to update (menger#162), and neither has a
    * view whose object may reach its eye: that is a CPU mesh, which the clip at the eye makes
    * depend on the view (menger#176), so it is rebuilt. So is a coloured object, whose
    * per-vertex colours depend on the view (menger#192). */
  def canUpdateInPlace(prev: List[ObjectSpec], next: List[ObjectSpec]): Boolean =
    prev.length == next.length && prev.lazyZip(next).forall(canUpdateSpec)

  private def canUpdateSpec(a: ObjectSpec, b: ObjectSpec): Boolean =
    if isTrackableMesh(a) && isTrackableMesh(b) then
      a.isLegacyView && b.isLegacyView && geometry(a) == geometry(b) &&
        LevelMixing.mixClassOf(a) == LevelMixing.mixClassOf(b) &&
        !MeshFactory.needsCpuMesh(a) && !MeshFactory.needsCpuMesh(b)
    else a == b

  // The view and the material drop out, the scale stays: it changes the 4D mesh itself
  // (menger#65, #164).
  private def geometry(spec: ObjectSpec): ObjectSpec =
    spec.withoutView.copy(
      level = spec.level.map(levelInterval), x = 0f, y = 0f, z = 0f, rotation = ObjectRotation(),
      color = None, ior = NoIor, material = None, dispersion = NoDispersion
    )

  // What the fields of a spec's material are without one.
  private val NoIor = 1f
  private val NoDispersion = 0f

  private def pose(spec: ObjectSpec) = (spec.x, spec.y, spec.z, spec.rotation)

  // Every fractional level in [n, n+1) builds the same meshes; an integer level builds one.
  private val FractionalMarker = 0.5f
  private def levelInterval(level: Float): Float =
    if level == level.floor then level else level.floor + FractionalMarker

  /** Builds `specs` with a recording TriangleMeshSceneBuilder, after `buildFixed` has built the
    * objects that are no tracked meshes; `None` in the result when some mesh produced no
    * instance, so the scene cannot be updated in place. */
  def build(
    specs: List[ObjectSpec],
    renderer: OptiXRenderer,
    textureDir: String,
    maxInstances: SceneBuilder => Int,
    buildFixed: List[ObjectSpec] => Try[Unit] = _ => Success(())
  )(using ProfilingConfig): Try[Option[State]] =
    val meshIndices = specs.indices.filter(i => isTrackableMesh(specs(i))).toVector
    val meshes = meshIndices.map(specs).toList
    val slots = mutable.Map.empty[Int, mutable.ArrayBuffer[MeshSlot]]
    val instances = mutable.Map.empty[Int, mutable.ArrayBuffer[Drawn]]
    val caps = mutable.Map.empty[Int, InstanceId]
    val alphaMeshes = mutable.Map.empty[Int, mutable.ArrayBuffer[AlphaMesh]]
    val untrackable = mutable.Set.empty[Int]
    def record[A](into: mutable.Map[Int, mutable.ArrayBuffer[A]], local: Int, item: A): Unit =
      val _ = into.getOrElseUpdate(meshIndices(local), mutable.ArrayBuffer.empty) += item
    def recordAlphaMesh(local: Int, slot: MeshSlot, mesh: TriangleMeshData): Unit =
      capsStartOf(meshes(local), mesh) match
        case Right(start) =>
          val caps = mesh.vertices.drop(start * mesh.vertexStride)
          record(alphaMeshes, local, AlphaMesh(slot, start, caps))
        case Left(why) =>
          logger.debug(s"Frame reuse is off for this scene: ${meshes(local).objectType} " +
            s"level ${meshes(local).level.getOrElse("-")}: $why")
          untrackable += local
    val builder = TriangleMeshSceneBuilder(
      textureDir,
      mesh4DRecorder = (local, slot) => record(slots, local, slot),
      holeCapsRecorder = (local, instance) => caps(meshIndices(local)) = instance,
      instanceRecorder = (local, instance, role) => record(instances, local, Drawn(instance, role)),
      alphaMeshRecorder = recordAlphaMesh
    )
    val fixed = specs.filterNot(isTrackableMesh)
    for
      _ <- if fixed.isEmpty then Success(()) else buildFixed(fixed)
      _ <- builder.validateAndBuild(meshes, renderer, maxInstances(builder))
    yield Option.when(instances.size == meshes.size && untrackable.isEmpty)(State(
      specs,
      specs.indices.map(i => slots.get(i).fold(Vector.empty)(_.toVector)).toVector,
      specs.indices.map(i => instances.get(i).fold(Vector.empty)(_.toVector)).toVector,
      specs.indices.map(caps.get).toVector,
      specs.indices.map(i => alphaMeshes.get(i).fold(Vector.empty)(_.toVector)).toVector
    ))

  // A merged mesh is the vertices of level n+1, all of alpha 1, followed by the hole caps of
  // level n (`FractionalLevelSponge`). Level n+1's quads have 4 vertices and 2 triangles each
  // (`SpongeMesh.triangleCount`), which says where the caps start without a scan; the alpha on
  // either side of that vertex confirms it, or the mesh is not one this can update (Left, and
  // why).
  private[scene] def capsStartOf(spec: ObjectSpec, mesh: TriangleMeshData): Either[String, Int] =
    spec.level.toRight("no level").flatMap { level =>
      val start = QuadVerticesPerTriangle * SpongeMesh.triangleCount(level.floor.toInt + 1).toInt
      if mesh.vertexStride != TriangleMeshData.VertexStrideWithAlpha then
        Left(s"vertex stride ${mesh.vertexStride}, not one with alpha")
      else if start <= 0 || start >= mesh.numVertices then
        Left(s"caps start at vertex $start of ${mesh.numVertices}")
      else if alphaAt(mesh, start - 1) != 1f || alphaAt(mesh, start) != capsAlpha(level) then
        Left(s"alpha at the caps' start (vertex $start) is not where level n+1 ends")
      else Right(start)
    }

  private val QuadVerticesPerTriangle = 2  // a quad has 4 vertices and 2 triangles
  private val VertexStride = TriangleMeshData.VertexStrideWithAlpha
  private val AlphaOffset = VertexStride - 1

  private def alphaAt(mesh: TriangleMeshData, vertex: Int): Float =
    mesh.vertices(vertex * mesh.vertexStride + AlphaOffset)

  private def capsAlpha(level: Float): Float = TriangleMeshSceneBuilder.holeCapsCoverage(level)

  /** The material an instance of `role` shows for an object whose own material is `material`,
    * as `TriangleMeshSceneBuilder` gives it when it builds the object: a blended object's two
    * sides are the material capped at, and raised just above, the refractive switch. */
  private def materialOf(role: Option[LevelRole], mixClass: MixClass, material: Material) =
    (role, mixClass) match
      case (Some(LevelRole.Plain), _) => LevelMixing.plainSide(material)
      case (Some(_), MixClass.Blended) => LevelMixing.refractiveSide(material)
      case _ => material

  private def setMaterial(renderer: OptiXRenderer, drawn: Drawn, material: Material): Unit =
    val Array(r, g, b, a, ior, roughness, metallic, specular, emission, film, cauchyA, cauchyB) =
      MaterialPayload.pack(material)
    renderer.setInstanceMaterial(
      drawn.id, r, g, b, a, ior, roughness, metallic, specular, emission, film, cauchyA, cauchyB
    )

  /** Applies `next` (for which `canUpdateInPlace(state.specs, next)` holds) to the built scene:
    * the new projection on every projected mesh, the new hole-cap coverage on every caps
    * instance, the new material on every instance, the new mix of a mixed object, the new
    * position/rotation on every instance (an IAS-only refit on the next render). */
  def updateInPlace(state: State, next: List[ObjectSpec], renderer: OptiXRenderer): State =
    next.indices.foreach(i => updateSpec(state, i, next(i), renderer))
    state.copy(specs = next)

  private def updateSpec(
    state: State, i: Int, spec: ObjectSpec, renderer: OptiXRenderer
  ): Unit =
    val prev = state.specs(i)
    val instances = state.instancesPerSpec(i)
    val levelChanged = prev.level != spec.level
    val materialChanged = MaterialExtractor.extract(prev) != MaterialExtractor.extract(spec)
    if pose(prev) != pose(spec) then movePose(instances, spec, renderer)
    if prev.projection4D != spec.projection4D then
      reproject(state.slotsPerSpec(i), spec, renderer)
    if levelChanged then
      setCapsCoverage(state.capsInstancePerSpec(i), spec, renderer)
      spec.level.foreach(level =>
        state.alphaMeshesPerSpec(i).foreach(updateAlpha(_, level, renderer)))
    if materialChanged then setMaterials(instances, spec, renderer)
    if levelChanged || materialChanged then setMix(instances, spec, renderer)

  private def movePose(instances: Vector[Drawn], spec: ObjectSpec, renderer: OptiXRenderer): Unit =
    val transform = TriangleMeshSceneBuilder.instanceTransform(spec)
    instances.foreach(drawn => renderer.setInstanceTransform(drawn.id, transform))

  private def reproject(
    slots: Vector[MeshSlot], spec: ObjectSpec, renderer: OptiXRenderer
  ): Unit =
    val p = spec.effectiveProjection4D
    slots.foreach { slot =>
      renderer.updateMesh4DProjection(
        slot, eyeW = p.eyeW, screenW = p.screenW,
        rotXW = p.rotXW.value, rotYW = p.rotYW.value, rotZW = p.rotZW.value
      )
    }

  // The new alpha is written into the caps' vertices kept and only those are copied into the
  // device buffer the slot holds: the positions are unchanged, so the mesh is neither generated
  // again nor its geometry acceleration structure rebuilt, and nothing is allocated on the device.
  private def updateAlpha(mesh: AlphaMesh, level: Float, renderer: OptiXRenderer): Unit =
    val alpha = capsAlpha(level)
    Iterator.range(0, mesh.capsVertexCount).foreach(vertex =>
      mesh.caps(vertex * VertexStride + AlphaOffset) = alpha)
    renderer.updateCpuTriangleMeshAttributes(
      mesh.slot, mesh.caps, mesh.capsStart, mesh.capsVertexCount, VertexStride)

  private def setCapsCoverage(
    caps: Option[InstanceId], spec: ObjectSpec, renderer: OptiXRenderer
  ): Unit =
    for
      level <- spec.level
      instance <- caps
    do renderer.setInstanceCoverage(instance, TriangleMeshSceneBuilder.holeCapsCoverage(level))

  private def setMaterials(
    instances: Vector[Drawn], spec: ObjectSpec, renderer: OptiXRenderer
  ): Unit =
    val (material, mixClass) = (MaterialExtractor.extract(spec), LevelMixing.mixClassOf(spec))
    instances.foreach(drawn =>
      setMaterial(renderer, drawn, materialOf(drawn.role, mixClass, material)))

  // A mixed object (LevelMixing) has no caps: its new fraction and share are the renderer's mix.
  private def setMix(instances: Vector[Drawn], spec: ObjectSpec, renderer: OptiXRenderer): Unit =
    for
      mix <- LevelMixing.mixOf(spec, Nil, Nil, Nil)
      mixer <- LevelMixing.mixer(renderer)
      drawn <- instances.find(_.role.isDefined)
    do mixer.setLevelMix(drawn.id, mix.fraction, mix.share)
