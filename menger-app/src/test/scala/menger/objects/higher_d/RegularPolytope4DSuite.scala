package menger.objects.higher_d

import menger.common.InternalException
import menger.common.ProfilingConfig
import menger.dsl
import menger.engines.scene.MeshFactory
import menger.engines.scene.TesseractEdgeSceneBuilder
import menger.spec.ObjectSpec
import menger.spec.ObjectType
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class RegularPolytope4DSuite extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  private val polytopes =RegularPolytope4D.values.toList

  "The regular 4-polytopes" should "be the projected 4D object types, the sponge aside" in:
    polytopes.map(_.objectType).toSet shouldBe
      ObjectType.PROJECTED_4D_TYPES - ObjectType.TesseractSponge

  it should "each have a DSL object that names it" in:
    val dslObjects = List(dsl.Pentachoron(), dsl.Tesseract(), dsl.Hexadecachoron(),
      dsl.Icositetrachoron(), dsl.Hecatonicosachoron(), dsl.Hexacosichoron())
    dslObjects.map(_.toObjectSpec.objectType).toSet shouldBe polytopes.map(_.objectType).toSet

  for polytope <- polytopes do
    s"The ${polytope.objectType}" should "have the edge count its mesh has" in:
      polytope.mesh(1f).edges.size shouldBe polytope.edgeCount

    it should "be built by MeshFactory at the size of its spec" in:
      MeshFactory.mesh4D(ObjectSpec(polytope.objectType, size = 2f)) shouldBe
        Some(polytope.mesh(2f))

    it should "count its faces' instance and one per edge" in:
      TesseractEdgeSceneBuilder(".").calculateInstanceCount(
        List(ObjectSpec(polytope.objectType))) shouldBe 1L + polytope.edgeCount

  "The edge estimate" should "refuse a type it has no edge count for" in:
    an[InternalException] should be thrownBy
      TesseractEdgeSceneBuilder(".").calculateInstanceCount(List(ObjectSpec("cube")))
