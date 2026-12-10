package menger.engines.scene

import menger.cli.ObjectSpecParser
import menger.common.TriangleMeshData
import menger.objects.SpongeMesh
import menger.spec.ObjectRotation
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Usability review 2026-09, session 2 (F52): the preview window rebuilt the whole 4D sponge
  * every frame of an animation, although for every level in [n, n+1) the geometry is the same
  * (level n+1 plus level n's hole caps); only the projection and the caps' alpha change. */
class TrackedMeshesSpec extends AnyFlatSpec with Matchers:

  private def sponge(level: Float): ObjectSpec =
    ObjectSpecParser.parse(s"type=tesseract-sponge:level=$level:size=1.5:material=glass")
      .fold(e => fail(e), identity)

  private def rotated(spec: ObjectSpec, rotXW: Float): ObjectSpec =
    spec.copy(projection = Some(Projection4DSpec(rotXW = rotXW)))

  "TrackedMeshes.canUpdateInPlace" should "accept a projection-only change" in:
    TrackedMeshes.canUpdateInPlace(List(sponge(2f)), List(rotated(sponge(2f), 40f))) shouldBe true

  it should "accept a level change within the same integer interval" in:
    TrackedMeshes.canUpdateInPlace(
      List(sponge(2.3f)), List(rotated(sponge(2.7f), 40f))
    ) shouldBe true

  it should "accept a position and 3D rotation change" in:
    val base = sponge(2.3f)
    TrackedMeshes.canUpdateInPlace(
      List(base), List(base.copy(x = 1f, z = -2f, rotation = ObjectRotation(0f, 45f, 10f)))
    ) shouldBe true

  // menger#65, #164: a scale change is a different 4D mesh, not a re-projection of the same one.
  it should "reject a scale change" in:
    val flat = sponge(2f).copy(scale = Some(IndexedSeq(1f, 1f, 1f, 0.5f)))
    TrackedMeshes.canUpdateInPlace(List(sponge(2f)), List(flat)) shouldBe false

  it should "accept a view change that keeps the scale" in:
    val flat = sponge(2f).copy(scale = Some(IndexedSeq(1f, 1f, 1f, 0.5f)))
    val turned = flat.copy(projection = Some(Projection4DSpec(rotXW = 40f)))
    TrackedMeshes.canUpdateInPlace(List(flat), List(turned)) shouldBe true

  it should "reject a level change into another interval" in:
    TrackedMeshes.canUpdateInPlace(List(sponge(2.7f)), List(sponge(3.1f))) shouldBe false

  it should "reject a change between a fractional and an integer level" in:
    TrackedMeshes.canUpdateInPlace(List(sponge(2.5f)), List(sponge(3f))) shouldBe false
    TrackedMeshes.canUpdateInPlace(List(sponge(2f)), List(sponge(2.5f))) shouldBe false

  it should "reject any other change" in:
    val base = sponge(2.3f)
    TrackedMeshes.canUpdateInPlace(List(base), List(base.copy(size = 2f))) shouldBe false
    TrackedMeshes.canUpdateInPlace(List(base), List(base, base)) shouldBe false
    TrackedMeshes.canUpdateInPlace(
      List(base), List(ObjectSpecParser.parse("type=tesseract-sponge:level=2.3:size=1.5:material=chrome")
        .fold(e => fail(e), identity))
    ) shouldBe false

  // menger#191: where the caps of a merged 3D sponge start is counted, and checked against the
  // alpha of the mesh; a mesh that does not match is not tracked, and rebuilt every frame.
  private def meshSponge(level: Float): ObjectSpec = ObjectSpec("sponge", level = Some(level))
  private def mergedMesh(level: Float) = SpongeMesh(scale = 1f, level = level).toTriangleMesh

  "TrackedMeshes.capsStartOf" should "find where the hole caps of a merged sponge start" in:
    val mesh = mergedMesh(2.25f)
    val start = TrackedMeshes.capsStartOf(meshSponge(2.25f), mesh)
    start shouldBe Right(2 * SpongeMesh.triangleCount(3).toInt)
    start.foreach(v => mesh.vertices(v * mesh.vertexStride + mesh.vertexStride - 1) shouldBe 0.75f)

  it should "say why a mesh is not one it can update" in:
    val mesh = mergedMesh(2.25f)
    val moved = TriangleMeshData(mesh.vertices.clone(), mesh.indices, mesh.vertexStride)
    val start = 2 * SpongeMesh.triangleCount(3).toInt
    moved.vertices(start * moved.vertexStride + moved.vertexStride - 1) = 1f
    TrackedMeshes.capsStartOf(meshSponge(2.25f), moved).left.map(_.contains("alpha")) shouldBe
      Left(true)
    TrackedMeshes.capsStartOf(meshSponge(2.25f), mergedMesh(1.25f)).isLeft shouldBe true
    val noAlpha = SpongeMesh(scale = 1f, level = 2f).toTriangleMesh
    TrackedMeshes.capsStartOf(meshSponge(2.25f), noAlpha).isLeft shouldBe true
    TrackedMeshes.capsStartOf(ObjectSpec("sponge"), mesh) shouldBe Left("no level")

  // menger#191: measured on a quiet RTX A1000, an in-place update of the level 5 sponge (13.7M
  // triangles, two vertices of nine floats each per triangle) peaked 1950 MiB above the scene.
  "TrackedMeshes.updateBytes" should "match the measured transient of the level 5 sponge" in:
    val triangles = 13734912L
    val vertexFloats = 2L * triangles * 9
    val measuredMiB = 1950.0
    val estimatedMiB = TrackedMeshes.updateBytes(vertexFloats, triangles) / (1024.0 * 1024.0)
    estimatedMiB shouldBe measuredMiB +- (measuredMiB * 0.02)
