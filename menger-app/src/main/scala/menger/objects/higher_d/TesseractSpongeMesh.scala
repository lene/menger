package menger.objects.higher_d

import menger.common.Vector

/** Factory for creating 4D Menger sponge meshes (tesseract-sponge).
  *
  * TesseractSponge generates a 4D sponge by recursive volume removal,
  * similar to the 3D Menger sponge approach. At each level, the tesseract
  * is divided into 3^4 = 81 sub-tesseracts, and interior cubes are removed.
  *
  * The mesh draws each face once, and only where the boundary of the sponge bends
  * (lene/menger#202): 24, 576, 19,968 and 835,584 faces at levels 0 to 3, counted exactly by
  * `NdSponge.faceCount(4, level, 1)` (`SceneCost.tesseractSpongeTriangles` doubles it).
  */
object TesseractSpongeMesh:

  /** Create a 4D sponge mesh projected to 3D space.
    *
    * @param center Center position of the projected mesh in 3D space
    * @param size Size of the sponge (unused for TesseractSponge, kept for API consistency)
    * @param level Recursion depth (0 = tesseract, 1+ = sponge)
    * @param eyeW Distance from eye to projection hyperplane in 4D (must be > screenW)
    * @param screenW Distance from origin to projection hyperplane in 4D (must be > 0)
    * @param rotXW Rotation angle in XW plane (degrees)
    * @param rotYW Rotation angle in YW plane (degrees)
    * @param rotZW Rotation angle in ZW plane (degrees)
    * @return Mesh4DProjection ready for rendering via OptiX
    */
  def apply(
      center: Vector[3] = Vector[3](0f, 0f, 0f),
      size: Float = 1.0f,
      level: Float,
      eyeW: Float = 3.0f,
      screenW: Float = 1.5f,
      rotXW: Float = 15f,
      rotYW: Float = 10f,
      rotZW: Float = 0f
  ): Mesh4DProjection =
    Mesh4DProjection(
      mesh4D = TesseractSponge(level, size),
      center = center,
      eyeW = eyeW,
      screenW = screenW,
      rotXW = rotXW,
      rotYW = rotYW,
      rotZW = rotZW
    )
