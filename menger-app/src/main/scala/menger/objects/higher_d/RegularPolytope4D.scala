package menger.objects.higher_d

/** The six regular convex 4-polytopes, by the name an `ObjectSpec` gives them: the one place that
  * says how each is built and how many edges it has, for every site that would otherwise match
  * on the name. */
enum RegularPolytope4D(val objectType: String, val edgeCount: Int, val mesh: Float => Mesh4D):
  case FiveCell extends RegularPolytope4D("pentachoron", 10, Pentachoron(_))
  case EightCell extends RegularPolytope4D("tesseract", 32, Tesseract(_))
  case SixteenCell extends RegularPolytope4D("16-cell", 24, Hexadecachoron(_))
  case TwentyFourCell extends RegularPolytope4D("24-cell", 96, Icositetrachoron(_))
  case HundredTwentyCell extends RegularPolytope4D("120-cell", 1200, Hecatonicosachoron(_))
  case SixHundredCell extends RegularPolytope4D("600-cell", 720, Hexacosichoron(_))

object RegularPolytope4D:
  private val byObjectType = values.map(p => p.objectType -> p).toMap

  def of(objectType: String): Option[RegularPolytope4D] = byObjectType.get(objectType.toLowerCase)
