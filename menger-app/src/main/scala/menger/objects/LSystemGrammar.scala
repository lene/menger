package menger.objects

import scala.util.Random

case class LSystemGrammar(
  axiom: String,
  rules: Map[Char, Seq[(Double, String)]],
  seed: Long = 42L
):
  private val rng = Random(seed)

  def rewrite(iterations: Int): String =
    require(iterations >= 0, s"iterations must be non-negative, got $iterations")
    requireWithinMaxLength(iterations)
    (0 until iterations).foldLeft(axiom)((current, _) => rewriteOnce(current))

  /** The length of the string after `iterations` rewrites, counted per symbol without building
    * it: exact for symbols with one production each, an upper bound for a stochastic rule (the
    * most of each symbol that any of its productions has). Saturates at `Long.MaxValue`. */
  def predictedLength(iterations: Int): Long =
    countsAfter(iterations).map(_.values.foldLeft(0L)(LSystemGrammar.saturatingPlus)).last

  /** A rewrite whose string would pass [[LSystemGrammar.MaxLength]] at any step is refused
    * before the first step is built: building a step first allocated the whole oversized string
    * before the length was looked at (menger#142). */
  private def requireWithinMaxLength(iterations: Int): Unit =
    val lengths = Iterator.iterate(initialCounts)(step).map(lengthOf).take(iterations + 1)
    val tooLong = lengths.zipWithIndex.find(_._1 > LSystemGrammar.MaxLength)
    require(
      tooLong.isEmpty,
      s"L-system string exceeded maximum length of ${LSystemGrammar.MaxLength} " +
        s"(would be ${tooLong.map(_._1).getOrElse(0L)} after iteration " +
        s"${tooLong.map(_._2).getOrElse(0)}). Reduce iteration count."
    )

  private def rewriteOnce(input: String): String =
    input.flatMap { ch =>
      rules.get(ch) match
        case Some(productions) => selectProduction(productions)
        case None => ch.toString
    }

  private type Counts = Map[Char, Long]

  private def lengthOf(counts: Counts): Long =
    counts.values.foldLeft(0L)(LSystemGrammar.saturatingPlus)

  private def initialCounts: Counts = LSystemGrammar.countsOf(axiom)

  private def countsAfter(iterations: Int): Vector[Counts] =
    Iterator.iterate(initialCounts)(step).take(iterations + 1).toVector

  /** What one rewrite of a symbol adds, per symbol: its production's counts, the componentwise
    * maximum over the alternatives of a stochastic rule. */
  private val producedBy: Map[Char, Counts] = rules.view.mapValues { productions =>
    productions.map(p => LSystemGrammar.countsOf(p._2))
      .foldLeft(Map.empty[Char, Long])(LSystemGrammar.componentwiseMax)
  }.toMap

  private def step(counts: Counts): Counts =
    counts.foldLeft(Map.empty[Char, Long]) { case (next, (symbol, count)) =>
      producedBy.getOrElse(symbol, Map(symbol -> 1L)).foldLeft(next) {
        case (acc, (produced, per)) =>
          acc.updated(
            produced,
            LSystemGrammar.saturatingPlus(
              acc.getOrElse(produced, 0L), LSystemGrammar.saturatingTimes(count, per))
          )
      }
    }

  private def selectProduction(productions: Seq[(Double, String)]): String =
    productions match
      case Seq((_, singleRule)) => singleRule
      case weighted =>
        val totalWeight = weighted.map(_._1).sum
        val roll = rng.nextDouble() * totalWeight
        weighted
          .scanLeft((0.0, "")) { case ((cum, _), (w, prod)) => (cum + w, prod) }
          .drop(1)
          .find { case (cum, _) => roll < cum }
          .map(_._2)
          .getOrElse(weighted.last._2)

object LSystemGrammar:

  /** The longest string a rewrite may reach, which is also what a scene may expand its
    * L-systems and curves to in all (`ResourceLimits.sceneMaxProceduralElements`). */
  val MaxLength = 10_000_000L

  private def countsOf(text: String): Map[Char, Long] =
    text.groupMapReduce(identity)(_ => 1L)(_ + _)

  private def componentwiseMax(a: Map[Char, Long], b: Map[Char, Long]): Map[Char, Long] =
    b.foldLeft(a) { case (acc, (symbol, count)) =>
      acc.updated(symbol, math.max(acc.getOrElse(symbol, 0L), count))
    }

  private def saturatingPlus(a: Long, b: Long): Long =
    if a > Long.MaxValue - b then Long.MaxValue else a + b

  private def saturatingTimes(a: Long, b: Long): Long =
    if b != 0L && a > Long.MaxValue / b then Long.MaxValue else a * b
