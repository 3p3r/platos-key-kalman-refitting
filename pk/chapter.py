"""Parse the controlled field guide and apply its explicit revisions."""

import re


_NAME = r"([A-Z][a-z]+)"
_FACT = re.compile(rf"The capital of {_NAME} is {_NAME}\.")
_REVISION = re.compile(rf"Revise the capital of {_NAME} from {_NAME} to {_NAME}\.")
_WITHDRAWAL = re.compile(rf"Withdraw {_NAME} as the capital of {_NAME}\.")
_HEADING = re.compile(r"#{1,6} \S.*")
_REVISIONS = "## Revisions"


def parse(text: str) -> tuple[dict[str, str], dict[str, str], list[str]]:
    """Return original facts, revised facts, and ignored prose in document order."""
    initial: dict[str, str] = {}
    final: dict[str, str] | None = None
    ignored: list[str] = []
    revised: set[str] = set()
    for number, line in enumerate(text.splitlines(), 1):
        if line == _REVISIONS:
            if final is not None:
                raise ValueError(f"line {number}: duplicate revisions heading")
            final = initial.copy()
            continue
        if not line.strip():
            continue
        if final is None:
            fact = _FACT.fullmatch(line)
            if fact:
                country, capital = fact.groups()
                if country in initial or capital in initial.values():
                    raise ValueError(f"line {number}: duplicate country or capital")
                initial[country] = capital
            elif line.lstrip().startswith(("The capital of ", "Revise ", "Withdraw ")):
                raise ValueError(f"line {number}: invalid base entry")
            elif not _HEADING.fullmatch(line):
                ignored.append(line)
            continue

        revision = _REVISION.fullmatch(line)
        withdrawal = _WITHDRAWAL.fullmatch(line)
        if revision:
            country, old_capital, new_capital = revision.groups()
        elif withdrawal:
            old_capital, country = withdrawal.groups()
            new_capital = None
        else:
            raise ValueError(f"line {number}: invalid revision entry")
        if country not in initial:
            raise ValueError(f"line {number}: unknown country {country}")
        if country in revised or final[country] != old_capital:
            raise ValueError(f"line {number}: conflicting revision for {country}")
        if new_capital is None:
            del final[country]
        else:
            if new_capital in final.values():
                raise ValueError(f"line {number}: duplicate capital {new_capital}")
            final[country] = new_capital
        revised.add(country)

    if final is None:
        raise ValueError("missing revisions heading")
    return initial, final, ignored
