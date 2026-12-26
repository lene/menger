package examples.dsl.ladder

import examples.dsl.ladder.Choreography.sizeOf
import examples.dsl.ladder.Choreography.stagesFor
import examples.dsl.ladder.Choreography.viewOf
import org.scalatest.flatspec.AnyFlatSpec
import org.scalatest.matchers.should.Matchers

/** The ladder's views are in units of the object's size (menger#66): drawn at `sizeOf(n)`, their
  * stages come out as the absolute ones the choreography computes with. A change that breaks
  * this moves the shown ladder. */
class ChoreographyViewSuite extends AnyFlatSpec with Matchers:

  private def drawn(n: Int) = viewOf(n, Nil).scaledBy(sizeOf(n)).stagePairs

  "viewOf" should "draw exactly the absolute stages for the dimensions 4 to 7" in:
    (4 to 7).foreach(n => drawn(n) shouldBe stagesFor(n))

  it should "draw the absolute stages within one ulp for the dimension 8" in:
    val (got, wanted) = (drawn(8), stagesFor(8))
    got should have size wanted.size.toLong
    got.zip(wanted).foreach { (g, w) =>
      g.eye should be(w.eye +- math.ulp(w.eye))
      g.screen should be(w.screen +- math.ulp(w.screen))
    }
