"""Colab's limit on a session's continuous run, per accelerator, and a session's age from the ledger.

The only source of a limit is the owner's statement of 2026-12-04: an L4 session is limited to 24 hours of
continuous run. Neither the colab CLI 0.8.0 (its source and its help) nor Colab's answers name a limit, so every
other accelerator's limit is unknown here and only its age is shown. The limit is no guarantee: on 2026-12-04 Colab
ended the L4 session ``qg-l4b`` after 12.56 h, for a reason nobody knows.

A session's age runs from the ledger's ``new`` event (:mod:`schu_colab.ledger`); a session schu-colab did not create
has an unknown age.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from schu_colab import ledger

#: Colab's limit on continuous run, in hours, per accelerator (the ``Hardware`` of ``colab sessions``); an
#: accelerator missing here has an unknown limit.
RUN_LIMIT_HOURS: dict[str, float] = {"L4": 24.0}
#: Where the limit comes from and what it does not promise, for help texts and warnings.
LIMIT_SOURCE = "Colab's limit on continuous run, 24 h for an L4 as observed"
NOT_GUARANTEED = "not a guarantee: Colab ended an L4 session after 12.56 h on 2026-12-04, for an unknown reason"
#: ``job start``, ``setup`` and ``new --reuse`` warn when less than this is left before the limit.
WARN_HOURS = 2.0

Say = Callable[[str], None]


def limit_hours(hardware: str) -> float | None:
    """Colab's limit on continuous run for ``hardware`` (hours), or None when it is not known."""
    return RUN_LIMIT_HOURS.get(hardware.upper())


def age_hours(start: datetime, now: datetime | None = None) -> float:
    """The hours from ``start`` (a ledger ``new`` time) to ``now``."""
    return max(0.0, ((now or ledger.utc_now()) - start).total_seconds() / 3600)


def fields(hardware: str, age: float | None) -> dict[str, Any]:
    """``age_hours``, ``limit_hours`` and ``hours_left`` (None when unknown) as JSON fields."""
    limit = limit_hours(hardware)
    left = None if limit is None or age is None else round(limit - age, 2)
    return {"age_hours": None if age is None else round(age, 3), "limit_hours": limit, "hours_left": left}


def _article(word: str) -> str:
    """``a`` or ``an`` before ``word`` read letter by letter (an L4, a T4)."""
    return "an" if word[:1].upper() in "AEFHILMNORSX" else "a"


def left_text(hours_left: float, limit: float, hardware: str) -> str:
    """The time left before the limit, in words: ``20.80 h left of 24 h``, or past it ``1.50 h past the 24 h
    observed for an L4`` (as :func:`warn_near_limit` words it)."""
    if hours_left >= 0:
        return f"{hours_left:.2f} h left of {limit:g} h"
    return f"{-hours_left:.2f} h past the {limit:g} h observed for {_article(hardware)} {hardware.upper()}"


def text(document: dict[str, Any]) -> str:
    """The age and time left of :func:`fields` (in ``document``, which has the session's ``hardware``) as words:
    ``age 3.20 h, 20.80 h left of 24 h`` (:func:`left_text`), ``age 3.20 h`` (limit unknown) or ``age unknown (not
    created by schu-colab)``."""
    if document.get("age_hours") is None:
        return "age unknown (not created by schu-colab)"
    age = f"age {document['age_hours']:.2f} h"
    if document.get("limit_hours") is None:
        return age
    return f"{age}, {left_text(document['hours_left'], document['limit_hours'], document.get('hardware') or '?')}"


def running_start(name: str) -> tuple[datetime, str] | None:
    """The start time and hardware of the run of ``name`` the ledger has as not stopped, or None."""
    run = ledger.current().get(name)
    if run is None or run.stop is not None:
        return None
    return run.start, run.hardware


def warn_near_limit(name: str, say: Say, now: datetime | None = None) -> str | None:
    """Say (and return) a warning when the session ``name`` has less than :data:`WARN_HOURS` left before its limit
    (:data:`RUN_LIMIT_HOURS`); nothing when the limit or its age is unknown. Never refuses."""
    found = running_start(name)
    if found is None:
        return None
    start, hardware = found
    limit = limit_hours(hardware)
    if limit is None:
        return None
    age = age_hours(start, now)
    left = limit - age
    if left >= WARN_HOURS:
        return None
    where = f"{left:.2f} h are left" if left > 0 else f"it is {-left:.2f} h past it"
    line = (f"warning: the session {name} ({hardware}) has run {age:.2f} h; {LIMIT_SOURCE} ({NOT_GUARANTEED}), so "
            f"{where}: Colab may end it, and every file on its machine, before this work ends")
    say(line)
    return line
