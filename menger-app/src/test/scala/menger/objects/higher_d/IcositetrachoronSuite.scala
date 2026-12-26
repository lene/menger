package menger.objects.higher_d

import menger.common.Vector
import org.scalatest.Inspectors.forAll
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class IcositetrachoronSuite extends AnyFlatSpec with Matchers with Polytope4DContract:

  val polytope            = Icositetrachoron()
  val polytopeLabel       = "Icositetrachoron"
  val expectedV           = 24
  val expectedE           = 96
  val expectedF           = 96
  val expectedC           = 24
  val expectedVertexNorm  = 1.0f   // circumradius = size (menger#66)
  val expectedEdgeLength  = 1.0f   // edge = circumradius = size
  val expectedCellShape   = CellShapeContract.assertOctahedron

  registerPolytopeTests()

  it should "have 8 axial vertices and 16 half vertices" in:
    val vs     = Icositetrachoron().vertices
    val axial  = vs.filter(v => v.toIndexedSeq.count(_ != 0f) == 1)
    val half   = vs.filter(v => v.toIndexedSeq.forall(_ != 0f))
    axial should have size 8
    half  should have size 16

  it should "have all axial vertex coordinates ±1 or 0" in:
    val axial = Icositetrachoron().vertices.filter(v => v.toIndexedSeq.count(_ != 0f) == 1)
    forAll(axial) { v =>
      val nonzero = v.toIndexedSeq.filter(_ != 0f)
      nonzero should have size 1
      nonzero.head.abs should be(1f +- 1e-4f)
    }

  it should "have no boundary edges (closed 4D polytope)" in:
    val tris = Icositetrachoron().faces.map(f => Face4D[3](IndexedSeq(f(0), f(1), f(2))))
    val report = MeshTopology.checkTriangle4D(tris)
    withClue(s"boundary edges: ${report.boundaryEdgeCount}, histogram: ${report.edgeUseHistogram}") {
      report.boundaryEdgeCount shouldBe 0
    }
