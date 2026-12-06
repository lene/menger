package menger.engines.scene

import menger.cli.ObjectSpecParser
import menger.common.ProfilingConfig
import menger.spec.ObjectSpec
import menger.spec.Projection4DSpec
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

class MeshFactorySpec extends AnyFlatSpec with Matchers:

  given ProfilingConfig = ProfilingConfig.disabled

  // --- 4D buffer cache (usability review 2026-09, session 2, F52) ---

  private def quads(plan: MeshUploadPlan): Array[Float] = plan match
    case MeshUploadPlan.Gpu4D(buffer, _, _) => buffer
    case other => fail(s"expected a Gpu4D plan, got $other")

  "MeshFactory's 4D buffer cache" should "reuse the buffer when only the projection differs" in:
    // An animated level or rotation rebuilt the sponge's 4D mesh every frame; level 3 took ~20 s.
    val spec = ObjectSpecParser.parse("type=tesseract-sponge:level=2:size=1.3").toOption.get
    val rotated = spec.copy(projection = Some(Projection4DSpec(rotXW = 42f)))
    quads(MeshFactory.createUpload(spec)) should be theSameInstanceAs
      quads(MeshFactory.createUpload(rotated))

  it should "not mix up level, size or hole caps" in:
    val spec = ObjectSpecParser.parse("type=tesseract-sponge:level=1:size=1.3").toOption.get
    val buffers = Seq(
      MeshFactory.createUpload(spec),
      MeshFactory.createUpload(spec.copy(level = Some(2f))),
      MeshFactory.createUpload(spec.copy(size = 1.4f)),
      MeshFactory.createUpload(spec, holeCaps = true)
    ).map(quads)
    buffers.combinations(2).foreach { pair => pair(0) should not be theSameInstanceAs(pair(1)) }

  // menger#164: the scale is part of the pre-projection buffer, so it must key the cache.
  it should "not reuse the buffer of an unscaled object for a scaled one" in:
    val plain = ObjectSpec("tesseract")
    val halfDeep = plain.copy(scale = Some(IndexedSeq(1f, 1f, 1f, 0.5f)))
    val plainBuffer = quads(MeshFactory.createUpload(plain))
    val scaledBuffer = quads(MeshFactory.createUpload(halfDeep))
    scaledBuffer should not be theSameInstanceAs(plainBuffer)
    def coordinate(buffer: Array[Float], axis: Int): Seq[Float] =
      buffer.grouped(4).map(_(axis)).toSeq
    coordinate(scaledBuffer, 3) shouldBe coordinate(plainBuffer, 3).map(_ * 0.5f)
    (0 until 3).foreach { axis =>
      coordinate(scaledBuffer, axis) shouldBe coordinate(plainBuffer, axis)
    }

  // --- a 4D view whose eye the object may reach takes the clipped CPU path (menger#176) ---

  private val eyeInsideTesseract =
    ObjectSpec(
      "tesseract", size = 2f,
      projection = Some(Projection4DSpec(eyeW = 1.2f, screenW = 0.5f))
    )

  private def cpuData(plan: MeshUploadPlan) = plan match
    case MeshUploadPlan.Cpu(data) => data
    case other => fail(s"expected a Cpu plan, got $other")

  "MeshFactory.createUpload for a view whose eye the object may reach" should
    "return a Cpu plan with a finite mesh" in:
    MeshFactory.mayReachEye(eyeInsideTesseract) shouldBe true
    val data = cpuData(MeshFactory.createUpload(eyeInsideTesseract))
    data.numTriangles should be > 0
    data.numTriangles should be < 48
    data.vertices.forall(_.isFinite) shouldBe true

  it should "return a Cpu plan with a finite mesh for the hole caps" in:
    val sponge = eyeInsideTesseract.copy(objectType = "tesseract-sponge", level = Some(1f))
    val data = cpuData(MeshFactory.createUpload(sponge, holeCaps = true))
    data.numTriangles should be > 0
    data.vertices.forall(_.isFinite) shouldBe true

  it should "not depend on the level, so a fractional level agrees with its integer neighbours" in:
    val view = Some(Projection4DSpec(eyeW = 1.3f, screenW = 0.5f))
    // the circumradius is 2 at size 2 on every level, beyond an eye at 1.3
    val sponges = Seq(0f, 1f, 1.5f, 2f).map(level =>
      ObjectSpec("tesseract-sponge", size = 2f, level = Some(level), projection = view)
    )
    sponges.map(MeshFactory.mayReachEye).distinct shouldBe Seq(true)
    sponges.map(_.copy(projection = Some(Projection4DSpec(eyeW = 3f)))).map(MeshFactory.mayReachEye)
      .distinct shouldBe Seq(false)

  it should "scale with the size" in:
    val view = Some(Projection4DSpec(eyeW = 1.3f, screenW = 0.5f))
    MeshFactory.mayReachEye(ObjectSpec("pentachoron", size = 0.5f, projection = view)) shouldBe false
    MeshFactory.mayReachEye(ObjectSpec("pentachoron", size = 4f, projection = view)) shouldBe true

  it should "keep the Gpu4D plan for the default view" in:
    MeshFactory.mayReachEye(ObjectSpec("tesseract")) shouldBe false
    MeshFactory.createUpload(ObjectSpec("tesseract")) shouldBe a[MeshUploadPlan.Gpu4D]

  it should "not be updated in place by TrackedMesh4D" in:
    val farEye = eyeInsideTesseract.copy(projection = Some(Projection4DSpec(eyeW = 3f)))
    TrackedMesh4D.canUpdateInPlace(List(eyeInsideTesseract), List(eyeInsideTesseract)) shouldBe
      false
    // the routing flips between the frames: the object reaches the eye in one of them
    TrackedMesh4D.canUpdateInPlace(List(farEye), List(eyeInsideTesseract)) shouldBe false
    TrackedMesh4D.canUpdateInPlace(
      List(farEye), List(farEye.copy(projection = Some(Projection4DSpec(rotXW = 40f))))
    ) shouldBe true

  // --- 4D types → Gpu4D plan ---

  "MeshFactory.createUpload" should "return Gpu4D plan for tesseract" in:
    val plan = MeshFactory.createUpload(ObjectSpec("tesseract"))
    plan shouldBe a[MeshUploadPlan.Gpu4D]

  it should "return Gpu4D plan for pentachoron" in:
    val plan = MeshFactory.createUpload(ObjectSpec("pentachoron"))
    plan shouldBe a[MeshUploadPlan.Gpu4D]

  it should "return Gpu4D plan for 16-cell" in:
    val plan = MeshFactory.createUpload(ObjectSpec("16-cell"))
    plan shouldBe a[MeshUploadPlan.Gpu4D]

  it should "return Gpu4D plan for 24-cell" in:
    val plan = MeshFactory.createUpload(ObjectSpec("24-cell"))
    plan shouldBe a[MeshUploadPlan.Gpu4D]

  it should "return Gpu4D plan for tesseract-sponge with level" in:
    val plan = MeshFactory.createUpload(ObjectSpec("tesseract-sponge", level = Some(1f)))
    plan shouldBe a[MeshUploadPlan.Gpu4D]

  // --- buffer contents ---

  it should "produce non-empty quad buffer for tesseract" in:
    MeshFactory.createUpload(ObjectSpec("tesseract")) match
      case MeshUploadPlan.Gpu4D(quads, vpf, _) =>
        quads.length should be > 0
        vpf should be > 0
      case other => fail(s"expected Gpu4D, got $other")

  it should "produce 384-float buffer for unit tesseract (24 faces × 4 verts × 4 components)" in:
    MeshFactory.createUpload(ObjectSpec("tesseract")) match
      case MeshUploadPlan.Gpu4D(quads, vpf, _) =>
        quads.length shouldBe 384
        vpf shouldBe 4
      case other => fail(s"expected Gpu4D, got $other")

  // --- projection params ---

  it should "use default projection when spec has none" in:
    MeshFactory.createUpload(ObjectSpec("tesseract")) match
      case MeshUploadPlan.Gpu4D(_, _, proj) => proj shouldBe Projection4DSpec.default
      case other => fail(s"expected Gpu4D, got $other")

  it should "use spec projection when provided" in:
    val customProj = Projection4DSpec(eyeW = 4.0f, screenW = 2.0f, rotXW = 15f, rotYW = 10f, rotZW = 5f)
    MeshFactory.createUpload(ObjectSpec("tesseract", projection = Some(customProj))) match
      case MeshUploadPlan.Gpu4D(_, _, proj) => proj shouldBe customProj
      case other => fail(s"expected Gpu4D, got $other")

  // --- 3D types → Cpu plan ---

  it should "return Cpu plan for cube" in:
    val plan = MeshFactory.createUpload(ObjectSpec("cube"))
    plan shouldBe a[MeshUploadPlan.Cpu]

  it should "return Cpu plan for sponge" in:
    val plan = MeshFactory.createUpload(ObjectSpec("sponge", level = Some(1f)))
    plan shouldBe a[MeshUploadPlan.Cpu]

  it should "return Cpu plan for tetrahedron" in:
    val plan = MeshFactory.createUpload(ObjectSpec("tetrahedron"))
    plan shouldBe a[MeshUploadPlan.Cpu]
