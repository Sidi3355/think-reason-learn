"""The decision combiner's text: a sample's answers as lines a decision model reads.

With ``combiner="decision"``, RRF does not weigh the answers itself. It writes each
sample's answers as text, one line per rule in rule order, and asks a decision model
(Jev, Kev, or any model behind TypeSafe's System One API) one yes/no question about
that text: is the sample positive? The model's probability is the score.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Literal

from think_reason_learn.llm import YES_AT

type AnswerStyle = Literal["yes_no", "percent", "bands"]

ANSWER_STYLES: tuple[AnswerStyle, ...] = ("yes_no", "percent", "bands")

# ``style="bands"``: a probability of yes below each edge reads as the word; 0.8 and
# above reads as "yes".
_BANDS: tuple[tuple[float, str], ...] = (
    (0.2, "no"),
    (0.4, "probably no"),
    (0.6, "unsure"),
    (0.8, "probably yes"),
)


def answers_text(
    questions: Sequence[str],
    yes_probabilities: Sequence[float],
    style: AnswerStyle = "yes_no",
) -> str:
    """A sample's answers as the decision model reads them.

    One line per question, in the order given: the question, then its answer, or
    ``unknown`` where it was not answered (NaN). ``style`` sets how much of the
    answerer's probability of yes the line keeps:

    - ``"yes_no"``: ``yes`` at 0.5 or above, ``no`` below. The probability is lost.
    - ``"percent"``: the probability as a whole percent, e.g. ``83% yes``.
    - ``"bands"``: one of five words, ``no``, ``probably no``, ``unsure``,
      ``probably yes`` or ``yes``, for a probability below 0.2, 0.4, 0.6, 0.8, or
      from 0.8 up.

    For example, with ``"yes_no"`` and then ``"percent"``::

        Has the founder founded a company before? yes
        Did the founder study at a top-50 university? no

        Has the founder founded a company before? 83% yes
        Did the founder study at a top-50 university? 12% yes

    Fine-tuning a decision model on these texts, then using it as the combiner,
    needs the texts built exactly this way: use this function for both, with the
    same ``style``.

    Args:
        questions: The rules, in order.
        yes_probabilities: Each rule's probability of yes for the sample.
        style: How an answer is written: ``"yes_no"``, ``"percent"`` or
            ``"bands"``.
    """
    if style not in ANSWER_STYLES:
        raise ValueError(f"style={style!r} is not one of {list(ANSWER_STYLES)}.")
    if len(questions) != len(yes_probabilities):
        raise ValueError(
            f"{len(questions)} questions but {len(yes_probabilities)} answers."
        )
    lines = [
        f"{question.strip()} {_answer(float(probability), style)}"
        for question, probability in zip(questions, yes_probabilities, strict=True)
    ]
    return "\n".join(lines)


def _answer(p: float, style: AnswerStyle) -> str:
    """One answer, written in ``style``."""
    if math.isnan(p):
        return "unknown"
    if style == "percent":
        # Half rounds up: round() would send 0.125 to 12 and 0.135 to 14.
        return f"{math.floor(100 * min(max(p, 0.0), 1.0) + 0.5)}% yes"
    if style == "bands":
        return next((word for edge, word in _BANDS if p < edge), "yes")
    return "yes" if p >= YES_AT else "no"


def default_question(task: str, positive: str) -> str:
    """What the decision model is asked when ``combiner_question`` is not set."""
    return (
        f"{task.strip()} Given the answers to these yes/no questions about the "
        f'sample, is it "{positive}"?'
    )
