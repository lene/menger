package menger.objects.higher_d

import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** `size` is the circumradius of every regular 4D polytope (menger#66, F72b): the largest vertex
  * norm equals `size`, so polytopes of one `size` project to comparable on-screen sizes. */
class PolytopeCircumradiusSuite extends AnyFlatSpec with Matchers:

  private val polytopes: Seq[(String, Float => Mesh4D)] = Seq(
    "Pentachoron"        -> (s => Pentachoron(s)),
    "Tesseract"          -> (s => Tesseract(s)),
    "Hexadecachoron"     -> (s => Hexadecachoron(s)),
    "Icositetrachoron"   -> (s => Icositetrachoron(s)),
    "Hecatonicosachoron" -> (s => Hecatonicosachoron(s)),
    "Hexacosichoron"     -> (s => Hexacosichoron(s))
  )

  private def circumradius(mesh: Mesh4D): Double =
    mesh.vertices.map(v => math.sqrt(v.len2.toDouble)).max

  for (name, build) <- polytopes; size <- Seq(0.5f, 1f, 2.5f) do
    s"$name of size $size" should "have a circumradius equal to its size" in:
      circumradius(build(size)) should be(size.toDouble +- 1e-4 * size)

  "Pentachoron" should "be the old unit-edge-scaled pentachoron grown by sqrt(5)/2" in:
    val oldCircumradius = math.sqrt(0.8)
    circumradius(Pentachoron(1f)) / oldCircumradius should be(math.sqrt(5.0) / 2 +- 1e-5)

  "Hexadecachoron" should "have the edge length sqrt(2) times its size" in:
    val vs = Hexadecachoron(2f).vertices
    val edge = math.sqrt((vs(0) - vs(2)).len2.toDouble)
    edge should be(2 * math.sqrt(2.0) +- 1e-4)

  "Icositetrachoron" should "have its edge length equal to its size" in:
    val vs = Icositetrachoron(2f).vertices
    val shortest = vs.combinations(2).map { case Seq(a, b) => math.sqrt((a - b).len2.toDouble) }.min
    shortest should be(2.0 +- 1e-4)
