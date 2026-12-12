package menger.engines.scene

import io.github.lene.optix.MeshSlot
import io.github.lene.optix.NestedNode
import menger.common.TriangleMeshData
import menger.dsl.ResourceLimits
import menger.engines.scene.RecursiveSpongeDag.Node
import menger.objects.Cube
import menger.objects.HoleCaps
import menger.objects.SpongeMesh
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

// menger#210, AD-39: a recursive-IAS sponge draws the faces of the mesh sponge, no two coincident.
class RecursiveSpongeDagSuite extends AnyFlatSpec with Matchers:

  // A face as its centre, normal and edge, in units of 1e-4 so that float noise is gone.
  private final case class Face(centre: (Long, Long, Long), normal: (Long, Long, Long), edge: Long)

  // optix-jni's limit on the IAS layers of a nested instance (FlatNestedDag.MaxHeight)
  private val MaxNestedHeight = 14

  // Offsets in a row-major 4x3 transform: the scale of x, and the translation of x, y and z
  private val ScaleXOffset = 0
  private val TranslateXOffset = 3
  private val TranslateYOffset = 7
  private val TranslateZOffset = 11

  private val Precision = 10000.0
  private def lattice(value: Double): Long = Math.round(value * Precision)

  private def facesOf(mesh: TriangleMeshData, scale: Double, shift: (Double, Double, Double))
    : Seq[Face] =
    val stride = mesh.vertexStride
    (0 until mesh.numVertices / 4).map: quad =>
      val corners = (0 until 4).map(i => (quad * 4 + i) * stride)
      def mean(offset: Int) = corners.map(c => mesh.vertices(c + offset).toDouble).sum / 4
      def extent(offset: Int) =
        val values = corners.map(c => mesh.vertices(c + offset).toDouble)
        values.max - values.min
      Face(
        (lattice(scale * mean(0) + shift._1), lattice(scale * mean(1) + shift._2),
          lattice(scale * mean(2) + shift._3)),
        (Math.round(mesh.vertices(corners.head + 3)), Math.round(mesh.vertices(corners.head + 4)),
          Math.round(mesh.vertices(corners.head + 5))),
        lattice(scale * (0 to 2).map(extent).max)
      )

  /** The faces of the DAG, expanded: every path from the root a cube, its faces placed by the
    * product of the transforms on the path. */
  private def expand(
    dag: RecursiveSpongeDag, node: Int, scale: Double, shift: (Double, Double, Double),
    holeCaps: Boolean
  ): Seq[Face] =
    dag.nodes(node) match
      case Node.Leaf(hiddenSides) =>
        facesOf(RecursiveSpongeDag.leafMesh(hiddenSides, holeCaps), scale, shift)
      case Node.Inner(children) =>
        children.flatMap: child =>
          val t = child.transform
          val childScale = scale * t(ScaleXOffset)
          expand(dag, child.node, childScale,
            (shift._1 + scale * t(TranslateXOffset), shift._2 + scale * t(TranslateYOffset),
              shift._3 + scale * t(TranslateZOffset)),
            holeCaps)

  private def dagFaces(level: Int, holeCaps: Boolean = false): Seq[Face] =
    val dag = RecursiveSpongeDag(level)
    expand(dag, dag.root, 1.0, (0.0, 0.0, 0.0), holeCaps)

  private def meshSpongeMesh(level: Int): TriangleMeshData =
    SpongeMesh(menger.common.Vector.Zero[3], 1f, level.toFloat).toTriangleMesh

  private def meshSpongeFaces(level: Int): Seq[Face] =
    facesOf(meshSpongeMesh(level), 1.0, (0.0, 0.0, 0.0))

  /** The sponge of whole cubes, as `addRecursiveIASSpongeInstance` drew it. */
  private def wholeCubeFaces(level: Int): Seq[Face] =
    val cube = Cube(menger.common.Vector.Zero[3], 1f).toTriangleMesh
    val third = 1.0 / 3
    def cubes(depth: Int, scale: Double, at: (Double, Double, Double)): Seq[Face] =
      if depth == 0 then facesOf(cube, scale, at)
      else SpongeMesh.subCubes.flatMap: c =>
        cubes(depth - 1, scale * third,
          (at._1 + scale * c.x * third, at._2 + scale * c.y * third, at._3 + scale * c.z * third))
    cubes(level, 1.0, (0.0, 0.0, 0.0))

  /** Faces lying on top of another: the same centre, as the two sides of a wall. */
  private def touchingFaces(faces: Seq[Face]): Int =
    faces.groupBy(_.centre).values.map(_.size).filter(_ > 1).sum

  "RecursiveSpongeDag" should "have 1, 11, then 42 hidden-side variants per depth" in:
    RecursiveSpongeDag(5).variantsPerDepth shouldBe Vector(1, 11, 42, 42, 42, 42)

  it should "draw 72, 1056 and 18048 faces at levels 1 to 3, as many as the mesh sponge" in:
    List(1, 2, 3).map(level => RecursiveSpongeDag(level).faceCount) shouldBe
      List(72L, 1056L, 18048L)
    List(1, 2, 3).map(level => dagFaces(level).size) shouldBe List(72, 1056, 18048)

  it should "count the mesh sponge's faces at levels 4 and 5 without expanding them" in:
    List(4, 5).map(level => RecursiveSpongeDag(level).faceCount) shouldBe
      List(336384L, 6531072L)
    List(1, 2, 3, 4, 5).map(level => RecursiveSpongeDag(level).faceCount * 2) shouldBe
      List(1, 2, 3, 4, 5).map(level => SpongeMesh.triangleCount(level))

  it should "draw no face on top of another at levels 1 to 3" in:
    List(1, 2, 3).map(level => touchingFaces(dagFaces(level))) shouldBe List(0, 0, 0)

  it should "find the touching faces of the whole-cube sponge, 48, 1344 and 29952 of them" in:
    // the detector sees what AD-39 counted
    List(1, 2, 3).map(level => touchingFaces(wholeCubeFaces(level))) shouldBe
      List(48, 1344, 29952)

  it should "draw exactly the faces of the mesh sponge at levels 1 to 3" in:
    List(1, 2, 3).foreach: level =>
      withClue(s"level $level: "):
        dagFaces(level).toSet shouldBe meshSpongeFaces(level).toSet
        dagFaces(level).size shouldBe meshSpongeFaces(level).size

  it should "draw the hole caps of the mesh sponge's faces, as caps of the leaf variants" in:
    List(1, 2).foreach: level =>
      withClue(s"level $level: "):
        val caps = facesOf(HoleCaps.of(meshSpongeMesh(level)), 1.0, (0.0, 0.0, 0.0))
        dagFaces(level, holeCaps = true).toSet shouldBe caps.toSet
        dagFaces(level, holeCaps = true).size shouldBe caps.size

  it should "have the leaves first and every child before its parent" in:
    val dag = RecursiveSpongeDag(4)
    dag.nodes.zipWithIndex.foreach:
      case (Node.Inner(children), index) => children.foreach(_.node should be < index)
      case _ => ()
    dag.nodes.take(dag.leafHiddenSides.length).foreach(_ shouldBe a[Node.Leaf])
    dag.nodes.drop(dag.leafHiddenSides.length).foreach(_ shouldBe a[Node.Inner])
    dag.root shouldBe dag.nodes.length - 1

  it should "have 41 leaf meshes below level 1, the all-hidden cube having none" in:
    RecursiveSpongeDag(1).leafHiddenSides should have size 11
    RecursiveSpongeDag(2).leafHiddenSides should have size 41
    RecursiveSpongeDag(5).leafHiddenSides should have size 41

  it should "have the 20 generators under the root" in:
    RecursiveSpongeDag(3).nodes.last match
      case Node.Inner(children) => children should have size 20
      case _ => fail("root is not an inner node")

  // Level 13.5 is valid and draws level 14 beside the hole caps of level 13: 14 IAS layers
  it should "stay within the 14 layers of a nested instance up to the level of 13.5" in:
    List(ResourceLimits.recursiveIasMaxLevel, ResourceLimits.recursiveIasMaxLevel + 1)
      .foreach(checkHeight)

  private def checkHeight(level: Int): Unit =
    val dag = RecursiveSpongeDag(level)
    // IAS layers between the root and a leaf: one per level
    val heights = dag.nodes.foldLeft(Vector.empty[Int]): (done, node) =>
      done :+ (node match
        case Node.Leaf(_) => 0
        case Node.Inner(children) => 1 + children.map(child => done(child.node)).max)
    withClue(s"level $level: "):
      heights(dag.root) shouldBe level
      heights(dag.root) should be <= MaxNestedHeight
      // 41 leaves, then the root, 11 below it, and 42 for every layer under those
      dag.nodes.length shouldBe 41 + 1 + 11 + 42 * (level - 2)
      dag.faceCount should be > 0L


  it should "convert to optix-jni nodes with the leaf slots in order" in:
    val dag = RecursiveSpongeDag(2)
    val slots = dag.leafHiddenSides.indices.map(i => MeshSlot(100 + i)).toVector
    val nested = dag.toNestedNodes(slots)
    nested should have length dag.nodes.length
    nested.take(slots.length).zip(slots).foreach: (node, slot) =>
      node shouldBe NestedNode.Leaf(slot)
    nested.last match
      case NestedNode.Inner(children) =>
        children should have length 20
        children.foreach(_.transform should have length 12)
      case _ => fail("root is not an inner node")

  it should "refuse a mesh slot count that is not its leaf count" in:
    an[IllegalArgumentException] should be thrownBy
      RecursiveSpongeDag(2).toNestedNodes(Vector(MeshSlot(0)))

  "RecursiveSpongeDag.leafMesh" should "be the unit cube less the faces on its hidden sides" in:
    RecursiveSpongeDag.leafMesh(0, holeCaps = false).numVertices shouldBe 24
    RecursiveSpongeDag.leafMesh(0b000111, holeCaps = false).numVertices shouldBe 12

  it should "give a third of each face as hole caps, about the face's own centre" in:
    val cube = facesOf(RecursiveSpongeDag.leafMesh(0, holeCaps = false), 1.0, (0.0, 0.0, 0.0))
    val caps = facesOf(RecursiveSpongeDag.leafMesh(0, holeCaps = true), 1.0, (0.0, 0.0, 0.0))
    caps.map(_.edge).distinct shouldBe List(lattice(1.0 / 3))
    caps.map(cap => (cap.centre, cap.normal)).toSet shouldBe
      cube.map(face => (face.centre, face.normal)).toSet
