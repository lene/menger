package menger.engines.scene

import io.github.lene.optix.MeshSlot
import io.github.lene.optix.NestedChild
import io.github.lene.optix.NestedNode
import menger.common.TransformUtil
import menger.common.TriangleMeshData
import menger.objects.Cube
import menger.objects.Direction
import menger.objects.HoleCaps
import menger.objects.SpongeMesh

/** A recursive-IAS sponge as a DAG of hidden-side variants (menger#210, AD-39). Which faces of a
  * cube must go depends only on which of its six sides touch a neighbour, so a level is not one
  * shared node but one node per set of hidden sides that occurs in it. The sets are those of
  * `SpongeMesh`: a child hides the sides where it touches a sibling in the 20-cell pattern, and
  * every hidden side of its parent that it lies on. Drawn, the DAG is the faces of the mesh
  * sponge, with no two faces coincident.
  *
  * Nodes are leaves first, then inner nodes from the layer above the leaves up to the root, the
  * last node. A cube with all six sides hidden has no face and no node; nor has an inner node
  * whose children are all such cubes.
  *
  * @param variantsPerDepth the hidden-side sets reachable at each depth, root first (1, 11, 42,
  *   42, ...), counting the one all-hidden leaf, which has no node
  */
final case class RecursiveSpongeDag(
  nodes: Vector[RecursiveSpongeDag.Node], variantsPerDepth: Vector[Int]
):
  import RecursiveSpongeDag.Node

  val root: Int = nodes.length - 1

  /** The hidden sides of each leaf, in node order. */
  val leafHiddenSides: Vector[Int] = nodes.collect { case Node.Leaf(hiddenSides) => hiddenSides }

  /** The faces of the whole sponge, without expanding it: the faces below each node, summed. */
  lazy val faceCount: Long =
    nodes.foldLeft(Vector.empty[Long]): (counts, node) =>
      counts :+ (node match
        case Node.Leaf(hiddenSides) => RecursiveSpongeDag.visibleFaces(hiddenSides).toLong
        case Node.Inner(children) => children.map(child => counts(child.node)).sum)
    .last

  /** The nodes in optix-jni's form, a leaf's mesh being the slot uploaded for its hidden sides
    * (`leafHiddenSides`, same order). */
  def toNestedNodes(leafSlots: Vector[MeshSlot]): Array[NestedNode] =
    require(leafSlots.length == leafHiddenSides.length,
      s"${leafHiddenSides.length} leaves need a mesh slot each, got ${leafSlots.length}")
    nodes.zipWithIndex.map:
      case (Node.Leaf(_), index) => NestedNode.Leaf(leafSlots(index))
      case (Node.Inner(children), _) =>
        NestedNode.Inner(children.map(child => NestedChild(child.node, child.transform.toArray))
          .toArray)
    .toArray

object RecursiveSpongeDag:

  enum Node:
    /** A unit cube without the faces on its hidden sides, a bit set as in `SpongeMesh`. */
    case Leaf(hiddenSides: Int)
    /** The node at index `node`, placed by a row-major 4x3 `transform` in its parent's space. */
    case Inner(children: Vector[Child])

  final case class Child(node: Int, transform: Vector[Float])

  private val Sides = Direction.values.toVector
  private val AllHidden = (1 << Sides.length) - 1
  private val ChildScale = 1f / 3f

  /** The DAG of the sponge with `level` layers of 20 cubes above the leaf cube. */
  def apply(level: Int): RecursiveSpongeDag =
    require(level >= 1, s"a recursive sponge has at least one level, got $level")
    val depths = reachableHiddenSides(level)
    val leaves = depths.last.filterNot(_ == AllHidden)
    val bottomLayer = Layer(leaves.map(Node.Leaf(_)), firstIndex = 0, leaves.zipWithIndex.toMap)
    val layers = depths.init.reverse.scanLeft(bottomLayer): (below, hiddenSidesAtDepth) =>
      innerLayer(hiddenSidesAtDepth, below)
    RecursiveSpongeDag(layers.flatMap(_.nodes), depths.map(_.length))

  /** The nodes of one depth, `firstIndex` the index of the first of them in the DAG, and the
    * index of each by its hidden sides. */
  private final case class Layer(nodes: Vector[Node], firstIndex: Int, indexOf: Map[Int, Int])

  private def innerLayer(hiddenSidesAtDepth: Vector[Int], below: Layer): Layer =
    val firstIndex = below.firstIndex + below.nodes.length
    val inner = hiddenSidesAtDepth
      .map(hiddenSides => hiddenSides -> childrenOf(hiddenSides, below.indexOf))
      .filter((_, children) => children.nonEmpty)
    Layer(
      inner.map((_, children) => Node.Inner(children)),
      firstIndex,
      inner.zipWithIndex.map((entry, i) => entry._1 -> (firstIndex + i)).toMap
    )

  /** The faces of the leaf cube whose sides in `hiddenSides` are hidden, or, with `holeCaps`, the
    * caps of those faces (`HoleCaps`). */
  def leafMesh(hiddenSides: Int, holeCaps: Boolean): TriangleMeshData =
    val cube = Cube().toTriangleMeshExcluding(directionsOf(hiddenSides))
    if holeCaps then HoleCaps.of(cube) else cube

  private def visibleFaces(hiddenSides: Int): Int = Sides.length - Integer.bitCount(hiddenSides)

  private def directionsOf(hiddenSides: Int): Set[Direction] =
    Sides.filter(side => (hiddenSides & SpongeMesh.bit(side)) != 0).toSet

  /** The sets of hidden sides at each depth from the root (none hidden) to the leaves, sorted. */
  private def reachableHiddenSides(level: Int): Vector[Vector[Int]] =
    (1 to level).toVector.scanLeft(Vector(0)): (parents, _) =>
      parents.flatMap(parent => SpongeMesh.subCubes.map(SpongeMesh.childMask(_, parent)))
        .distinct.sorted

  private def childrenOf(hiddenSides: Int, indexOfBelow: Map[Int, Int]): Vector[Child] =
    SpongeMesh.subCubes.toVector.flatMap: subCube =>
      indexOfBelow.get(SpongeMesh.childMask(subCube, hiddenSides))
        .map(Child(_, generatorTransform(subCube)))

  /** The generator of one of the 20 kept sub-cubes: scale a third, move to its cell. */
  private def generatorTransform(subCube: SpongeMesh.SubCube): Vector[Float] =
    TransformUtil.createScaleTranslation(
      ChildScale, subCube.x * ChildScale, subCube.y * ChildScale, subCube.z * ChildScale
    ).toVector
