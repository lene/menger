package menger.spec

object ObjectType:

  val MeshSponge = "sponge"
  val NSponge = "n-sponge"
  val TesseractSponge = "tesseract-sponge"

  val VALID_TYPES: Set[String] = Set(
    "sphere",
    "cone",
    "cylinder",
    "plane",
    "cube",
    "parametric",
    "tetrahedron",
    "octahedron",
    "dodecahedron",
    "icosahedron",
    "sponge",
    "sponge-recursive-ias",
    "tesseract",
    "n-cube",
    NSponge,
    "pentachoron",
    "16-cell",
    "24-cell",
    "120-cell",
    "600-cell",
    TesseractSponge,
    "menger4d",
    "sierpinski4d",
    "hexadecachoron4d",
    "curve",
    "lsystem"
  )

  val CURVE_TYPES: Set[String] = Set("curve")

  val MENGER4D_TYPES: Set[String] = Set("menger4d")

  val SIERPINSKI4D_TYPES: Set[String] = Set("sierpinski4d")

  val HEXADECACHORON4D_TYPES: Set[String] = Set("hexadecachoron4d")

  val SPONGE_TYPES: Set[String] = Set(
    "sponge",
    "sponge-recursive-ias"
  )

  val PROJECTED_4D_TYPES: Set[String] = Set(
    "tesseract",
    "pentachoron",
    "16-cell",
    "24-cell",
    "120-cell",
    "600-cell",
    TesseractSponge
  )

  /** The n-cube for N = 4..8 (menger#163): a mesh seen through a `ProjectionSpec` on the CPU
    * path, never on the 4D fast paths, which is why it is not one of the projected 4D types. */
  val NCUBE_TYPES: Set[String] = Set("n-cube")

  /** The nD Menger sponge for N = 4..8 (menger#166): rule A, generalised by k. CPU path only,
    * like the n-cube; not edge-tubed. */
  val NSPONGE_TYPES: Set[String] = Set(NSponge)

  /** The types whose vertices go through a projection on the CPU, and so can take a colouring
    * of their vertices' coordinates or eye distances (menger#192). */
  val COLOURABLE_TYPES: Set[String] = PROJECTED_4D_TYPES ++ NCUBE_TYPES ++ NSPONGE_TYPES

  val ANALYTICAL_PRIMITIVE_TYPES: Set[String] = Set("sphere", "cone", "cylinder", "plane")

  /** Types optix-jni shades opaque whatever their material: transparency and refraction are
    * not drawn on them (menger#156). */
  val OPAQUE_ONLY_TYPES: Set[String] = Set("cylinder")

  val TRIANGLE_MESH_TYPES: Set[String] =
    Set("cube", "parametric", "tetrahedron", "octahedron", "dodecahedron", "icosahedron") ++
    SPONGE_TYPES ++
    PROJECTED_4D_TYPES ++
    NCUBE_TYPES ++
    NSPONGE_TYPES

  /** Type names are matched case-insensitively. */
  def normalize(objectType: String): String = objectType.toLowerCase

  def isValid(objectType: String): Boolean =
    val normalized = normalize(objectType)
    VALID_TYPES.contains(normalized)

  def isSponge(objectType: String): Boolean =
    val normalized = normalize(objectType)
    SPONGE_TYPES.contains(normalized)

  def isProjected4D(objectType: String): Boolean =
    val normalized = normalize(objectType)
    PROJECTED_4D_TYPES.contains(normalized)

  def isNCube(objectType: String): Boolean =
    NCUBE_TYPES.contains(normalize(objectType))

  def isNdSponge(objectType: String): Boolean =
    NSPONGE_TYPES.contains(normalize(objectType))

  def isColourable(objectType: String): Boolean =
    COLOURABLE_TYPES.contains(normalize(objectType))

  /** Meshes drawn with edge tubes by `TesseractEdgeSceneBuilder`: the projected 4D types and
    * the n-cube. */
  def isEdgeTubeMesh(objectType: String): Boolean =
    isProjected4D(objectType) || isNCube(objectType)

  def isSpongeOrCube(objectType: String): Boolean =
    val normalized = normalize(objectType)
    isSponge(objectType) || normalized == "cube"

  def is4DSponge(objectType: String): Boolean =
    val normalized = normalize(objectType)
    normalized == TesseractSponge ||
    MENGER4D_TYPES.contains(normalized) || SIERPINSKI4D_TYPES.contains(normalized) ||
    HEXADECACHORON4D_TYPES.contains(normalized)

  def isMenger4D(objectType: String): Boolean =
    MENGER4D_TYPES.contains(normalize(objectType))

  def isSierpinski4D(objectType: String): Boolean =
    SIERPINSKI4D_TYPES.contains(normalize(objectType))

  def isHexadecachoron4D(objectType: String): Boolean =
    HEXADECACHORON4D_TYPES.contains(normalize(objectType))

  /** The GPU-traced 4D IFS fractals, each built by its own `Instanced4DSceneBuilder`. */
  def isIFS4D(objectType: String): Boolean =
    isMenger4D(objectType) || isSierpinski4D(objectType) || isHexadecachoron4D(objectType)

  def isRecursiveIASSponge(objectType: String): Boolean =
    normalize(objectType) == "sponge-recursive-ias"

  def isCurve(objectType: String): Boolean =
    CURVE_TYPES.contains(normalize(objectType))

  def isAnalyticalPrimitive(objectType: String): Boolean =
    ANALYTICAL_PRIMITIVE_TYPES.contains(normalize(objectType))

  def isOpaqueOnly(objectType: String): Boolean =
    OPAQUE_ONLY_TYPES.contains(normalize(objectType))

  def isTriangleMesh(objectType: String): Boolean =
    TRIANGLE_MESH_TYPES.contains(normalize(objectType))

  def validTypesString: String =
    VALID_TYPES.toSeq.sorted.mkString(", ")
