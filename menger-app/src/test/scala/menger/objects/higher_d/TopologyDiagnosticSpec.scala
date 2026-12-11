package menger.objects.higher_d

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** Diagnostic -- not a regression test.
  *
  * Runs MeshTopology checkers on TesseractSponge at levels 0-2, at both the 4D
  * (pre-projection) and 3D (post-projection) stages. Output goes to stdout.
  *
  * Tests are marked `ignore` so they don't run in normal CI; reactivate by
  * changing `ignore` to `it` when gathering evidence.
  */
class TopologyDiagnosticSpec extends AnyFlatSpec with Matchers:

  private def report(label: String, r: MeshTopology.TopologyReport): Unit =
    val manifold = if r.isManifold then "MANIFOLD" else "NON-MANIFOLD"
    println(s"  $label -> $manifold | faces=${r.faceCount} | hist=${r.edgeUseHistogram} | " +
      s"boundaryFaces=${r.boundaryFaces.size}")
    if r.boundaryFaces.nonEmpty then
      println(s"    first boundary face indices: ${r.boundaryFaces.take(5)}")

  "TopologyDiagnostic" should "print TesseractSponge topology at levels 0-2 (4D and 3D)" ignore:
    println("\n=== TesseractSponge ===")
    for level <- Seq(0, 1, 2) do
      println(s"--- Level $level ---")
      val faces4D = TesseractSponge(level).faces
      val mesh3D  = TesseractSpongeMesh(level = level).toTriangleMesh
      report(s"4D (${faces4D.size} faces)", MeshTopology.checkFace4D(faces4D))
      report(s"3D (${mesh3D.numTriangles} triangles)", MeshTopology.checkTriangleMesh(mesh3D))
