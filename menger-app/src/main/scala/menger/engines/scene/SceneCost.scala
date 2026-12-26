package menger.engines.scene

import menger.dsl.ResourceLimits
import menger.geometry.LevelMix
import menger.objects.SpongeMesh
import menger.objects.higher_d.NCube
import menger.objects.higher_d.NdSponge
import menger.spec.ObjectSpec
import menger.spec.ObjectType

/** What a scene costs as a whole, against `ResourceLimits`' scene-wide budget (review
  * 2026-10-14, menger#80). Each DSL field has its own cap, but the caps multiply: two
  * level-5 sponges each pass, together they run the renderer out of memory; fractional
  * glass objects multiply the renders per frame, and accumulation and caustics multiply each
  * render. Pure arithmetic over the object specs -- nothing is built -- so the validator can
  * reject an over-budget scene before building its meshes, and every engine can refuse one
  * before it allocates them.
  */
object SceneCost:

  /** The most expensive levelled object of a scene over the triangle budget, and the highest
    * whole level at which the scene would fit (usability review 2026-10, session 6, msa#48: a
    * rejection that names only the totals leaves the user to guess a level). */
  final case class FittingLevel(objectType: String, level: Int, sceneTriangles: Long)

  /** `edgeTubeSpongeLevel`: the highest whole level whose edge tubes a 3D sponge draws.
    * `triangleBudget`: what `triangles` is judged against (menger#179): `ResourceLimits`' fixed
    * budget unless the engine knows the free GPU memory ([[VramBudget]]). */
  final case class Estimate(triangles: Long, rendersPerFrame: Long, photonsPerFrame: Long,
    edgeTubeSpongeLevel: Int = 0, fittingLevel: Option[FittingLevel] = None,
    triangleBudget: Long = ResourceLimits.sceneMaxTriangles, proceduralElements: Long = 0L)

  /** Caustics as far as cost is concerned: photons traced per render, or none. */
  final case class CausticsLoad(photonsPerIteration: Long, iterations: Long):
    def photonsPerRender: Long = photonsPerIteration * iterations

  object CausticsLoad:
    val None: CausticsLoad = CausticsLoad(0L, 0L)

  private val TesseractDimension = 4

  /** The triangles of a `tesseract-sponge` at a whole level: its faces are the n-sponge's, which
    * a recurrence counts exactly without building a mesh (24 * 48^level over-counted them 3.2
    * times at level 3). Saturates, as the faces do. */
  def tesseractSpongeTriangles(level: Int): Long =
    saturatingTimes(
      NdSponge.faceCount(TesseractDimension, level, NdSponge.DefaultMaxCentreCoordinates),
      ResourceLimits.TrianglesPerFace)

  private val levelTriangles: Map[String, Int => Long] = Map(
    "sponge"                   -> SpongeMesh.triangleCount,
    "tesseract-sponge"         -> tesseractSpongeTriangles,
  )

  /** Triangles one object holds. A fractional level keeps both whole levels (the level mix
    * draws both; the cap fade builds level n+1 plus level n's caps), so both are counted. Objects
    * without a CPU mesh (analytical primitives, GPU-procedural 4D, instanced sponges bounded by
    * the instance table) count zero; a pre-tessellated mesh counts its own triangles. An
    * n-sponge counts exactly, without building a mesh (see [[ndSpongeTriangles]]). */
  def triangles(spec: ObjectSpec): Long = triangles(spec, ResourceLimits.sceneMaxTriangles)

  private def triangles(spec: ObjectSpec, budget: Long): Long =
    if ObjectType.isNCube(spec.objectType) then nCubeTriangles(spec)
    else meshTriangles(spec, budget)

  /** An n-cube's square faces, two triangles each (those clipped at an eye count too). */
  private def nCubeTriangles(spec: ObjectSpec): Long =
    spec.dimension.fold(0L)(n => ResourceLimits.TrianglesPerFace * NCube.faceCount(n))

  /** The triangles of an n-sponge at a whole level; no mesh is built to find out. Its faces are
    * counted exactly, by a recurrence that costs nothing. A level past `ResourceLimits`'
    * headroom, or one a build could not allocate, is not counted: it costs its bound, which is
    * over the budget. */
  private def ndSpongeTriangles(spec: ObjectSpec, level: Int, budget: Long): Long =
    val k = NdSpongeScene.maxCentreCoordinatesOf(spec)
    val n = NCubeScene.dimensionOf(spec)
    val bound = NdSponge.upperBoundFaces(n, level, k)
    val countable = ResourceLimits.ndSpongeBoundAdmits(bound, budget) &&
      NdSponge.isBuildable(n, level, k)
    if countable then
      saturatingTimes(NdSponge.faceCount(n, level, k), ResourceLimits.TrianglesPerFace)
    else
      val boundTriangles = saturatingTimes(bound, ResourceLimits.TrianglesPerFace)
      math.min(Long.MaxValue / RefusedSummands, boundTriangles)

  // a refused sponge costs about this much, kept small enough to add a few of them up
  private val RefusedSummands = 1024L

  private def saturatingTimes(a: Long, b: Long): Long =
    if a > Long.MaxValue / b then Long.MaxValue else a * b

  /** The triangles per whole level of a levelled mesh type, None for the other types. */
  private def trianglesAtLevel(spec: ObjectSpec, budget: Long): Option[Int => Long] =
    if ObjectType.isNdSponge(spec.objectType) then Some(ndSpongeTriangles(spec, _, budget))
    else levelTriangles.get(ObjectType.normalize(spec.objectType))

  // An object in the band of the refractive switch is held as its plain and its refractive side
  // (LevelMixing), each with the levels of the object.
  private val BothSides = 2L

  private def meshTriangles(spec: ObjectSpec, budget: Long): Long =
    val byLevel = for
      estimate <- trianglesAtLevel(spec, budget)
      level    <- spec.level
    yield
      val lower = level.floor.toInt
      val held =
        if level == level.floor then estimate(lower) else estimate(lower) + estimate(lower + 1)
      if LevelMixing.blendsAcrossSwitch(spec) then saturatingTimes(held, BothSides)
      else held
    byLevel.getOrElse(spec.meshData.map(_.indices.length.toLong / 3).getOrElse(0L))

  private val CoordinatesPerControlPoint = 3

  /** What an object with no triangle mesh costs to build: the symbols its L-system expands to
    * (counted, not expanded) or the control points of its curve (menger#142: both counted 0). */
  def proceduralElements(spec: ObjectSpec): Long =
    if ObjectType.normalize(spec.objectType) == "lsystem" then
      LSystemSceneBuilder.expandedLength(spec)
    else spec.curveData.fold(0L)(_.points.length.toLong / CoordinatesPerControlPoint)

  private def totalProceduralElements(specs: List[ObjectSpec]): Long =
    specs.map(proceduralElements).foldLeft(0L)((sum, n) => saturatingPlus(sum, n))

  private def saturatingPlus(a: Long, b: Long): Long =
    if a > Long.MaxValue - b then Long.MaxValue else a + b

  /** The triangles of each object of a scene. */
  private def costs(specs: List[ObjectSpec], budget: Long): List[Long] =
    specs.map(triangles(_, budget))

  /** Whole renders per displayed frame: one per level-mix world, each repeated per accumulation
    * frame. */
  def rendersPerFrame(specs: List[ObjectSpec], accumulation: Int): Long =
    val worlds = LevelMix.worldCount(
      specs.map(LevelMixing.alternativeCount).filter(_ > 0))
    worlds * math.max(1, accumulation).toLong

  def edgeTubeSpongeLevel(specs: List[ObjectSpec]): Int =
    specs.filter(MeshEdges3D.appliesTo).flatMap(_.level).map(_.ceil.toInt).maxOption.getOrElse(0)

  def fittingLevel(
    specs: List[ObjectSpec], budget: Long = ResourceLimits.sceneMaxTriangles
  ): Option[FittingLevel] = fittingLevelOf(specs, costs(specs, budget), budget)

  private def fittingLevelOf(
    specs: List[ObjectSpec], perObject: List[Long], budget: Long
  ): Option[FittingLevel] =
    val total = perObject.sum
    val levelled = for
      (spec, cost) <- specs.zip(perObject)
      perLevel     <- trianglesAtLevel(spec, budget)
      level        <- spec.level
    yield (spec, cost, perLevel, level)
    if total <= budget then None
    else
      for
        (spec, cost, perLevel, level) <- levelled.maxByOption((_, cost, _, _) => cost)
        others = total - cost
        fit <- (level.floor.toInt to 0 by -1).find(l =>
          others + perLevel(l) <= budget)
      yield FittingLevel(ObjectType.normalize(spec.objectType), fit, others + perLevel(fit))

  /** `triangleBudget`: the triangles the scene may have; the engine passes what the free GPU
    * memory takes (menger#179), the validator, which sees no GPU, the fixed default. */
  def estimate(
    specs: List[ObjectSpec], accumulation: Int, caustics: CausticsLoad,
    triangleBudget: Long = ResourceLimits.sceneMaxTriangles
  ): Estimate =
    val renders = rendersPerFrame(specs, accumulation)
    val perObject = costs(specs, triangleBudget)
    Estimate(perObject.sum, renders, caustics.photonsPerRender * renders,
      edgeTubeSpongeLevel(specs), fittingLevelOf(specs, perObject, triangleBudget), triangleBudget,
      totalProceduralElements(specs))

  /** `Left` names every budget the scene exceeds and what to lower; `Right` when it fits. */
  def check(estimate: Estimate): Either[String, Unit] =
    val problems = List(
      Option.when(estimate.triangles > estimate.triangleBudget)(
        s"${estimate.triangles} triangles in total, budget ${estimate.triangleBudget} " +
          "(lower sponge levels, or use fewer high-level objects)" +
          estimate.fittingLevel.fold("")(fit =>
            s"; the ${fit.objectType} fits at level ${fit.level} " +
              s"(${fit.sceneTriangles} triangles in total)")),
      Option.when(estimate.rendersPerFrame > ResourceLimits.sceneMaxRendersPerFrame)(
        s"${estimate.rendersPerFrame} renders per frame, budget " +
          s"${ResourceLimits.sceneMaxRendersPerFrame} (each fractional-level glass object doubles " +
          "the renders up to 16, three inside the refractive switch's IOR band; accumulation " +
          "multiplies them; lower accumulation, or use whole levels)"),
      Option.when(estimate.photonsPerFrame > ResourceLimits.sceneMaxPhotonsPerFrame)(
        s"${estimate.photonsPerFrame} caustics photons per frame, budget " +
          s"${ResourceLimits.sceneMaxPhotonsPerFrame} (lower photonsPerIteration, iterations or " +
          "accumulation)"),
      Option.when(estimate.proceduralElements > ResourceLimits.sceneMaxProceduralElements)(
        s"${estimate.proceduralElements} L-system symbols and curve control points in total, " +
          s"budget ${ResourceLimits.sceneMaxProceduralElements} (lower the L-systems' " +
          "iterations, or use fewer or shorter curves)"),
      Option.when(estimate.edgeTubeSpongeLevel > ResourceLimits.edgeTubeSpongeMaxLevel)(
        s"edge tubes on a sponge of level ${estimate.edgeTubeSpongeLevel}, at most level " +
          s"${ResourceLimits.edgeTubeSpongeMaxLevel} (one tube per edge: level 4 has 427,728; " +
          "lower the level to 3 or less, or drop edgeRadius/edgeMaterial)")
    ).flatten
    if problems.isEmpty then Right(()) else Left(s"scene over budget: ${problems.mkString("; ")}")

  /** Triangles only: what an engine can check from the specs alone, before allocating meshes. */
  def checkTriangles(
    specs: List[ObjectSpec], budget: Long = ResourceLimits.sceneMaxTriangles
  ): Either[String, Unit] =
    val perObject = costs(specs, budget)
    check(Estimate(perObject.sum, 1L, 0L,
      fittingLevel = fittingLevelOf(specs, perObject, budget), triangleBudget = budget))
