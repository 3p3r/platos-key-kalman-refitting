"""Natural-recall cohorts and relation-matched PoC 1 comparisons."""

from collections import defaultdict

from .popqa import normalize, seed


def cohorts(rows, S, M):
    """Partition aligned development examples by native exact match."""
    if len(rows) != len(S) or len(rows) != len(M):
        raise ValueError("Rows and native scores must be aligned")
    labels = {
        (True, True): "both",
        (False, True): "donor",
        (True, False): "student",
        (False, False): "neither",
    }
    result = {label: [] for label in labels.values()}
    for index, (student, donor) in enumerate(zip(S, M)):
        result[labels[bool(student["correct"]), bool(donor["correct"])]].append(index)
    return result


def _group(row):
    return str(row.get("group", row["id"]))


def _order(row):
    group = _group(row)
    return seed("order", group), group


def _aliases(row):
    return {answer for alias in row["answers"] if (answer := normalize(alias))}


def _index_fit(fit_rows):
    relations = defaultdict(list)
    for index in sorted(range(len(fit_rows)), key=lambda i: _order(fit_rows[i])):
        row = fit_rows[index]
        answers = _aliases(row)
        if answers:
            relations[row["relation"]].append((index, _group(row), answers))
    return relations


def _wrong(relation_fit, groups, answers):
    return next(
        (index for index, group, aliases in relation_fit
         if group not in groups and aliases.isdisjoint(answers)),
        None,
    )


def wrong_fit(rows, fit_rows):
    """Return a relation-matched fit index with no matching normalized alias."""
    relations = _index_fit(fit_rows)
    return [
        _wrong(relations[row["relation"]], {_group(row)}, _aliases(row))
        for row in rows
    ]


def swap_pairs(rows, S, M, fit_rows):
    """Return disjoint both-correct swaps with a third, wrong-answer fit donor."""
    both = sorted(cohorts(rows, S, M)["both"], key=lambda i: _order(rows[i]))
    relations = _index_fit(fit_rows)
    aliases = {index: _aliases(rows[index]) for index in both}
    pairs = []
    used = set()
    for position, donor in enumerate(both):
        donor_row = rows[donor]
        donor_group = _group(donor_row)
        if donor_group in used or not aliases[donor]:
            continue
        relation = donor_row["relation"]
        for offset in range(1, len(both)):
            carrier = both[(position + offset) % len(both)]
            carrier_row = rows[carrier]
            carrier_group = _group(carrier_row)
            if (carrier_group == donor_group or carrier_group in used
                    or carrier_row["relation"] != relation or not aliases[carrier]
                    or not aliases[donor].isdisjoint(aliases[carrier])):
                continue
            groups = {donor_group, carrier_group}
            wrong = _wrong(relations[relation], groups, aliases[donor] | aliases[carrier])
            if wrong is not None:
                pairs.append((donor, carrier, wrong))
                used.update(groups)
            break
    return pairs


def accuracy(scores, native, donor):
    """Summarize exact-match rates and paired rescue and breakage counts."""
    if len(scores) != len(native) or len(scores) != len(donor):
        raise ValueError("Patched and native scores must be aligned")
    scores = [float(value) for value in scores]
    native = [float(value) for value in native]
    donor = [float(value) for value in donor]
    if any(value not in (0, 1) for value in native + donor):
        raise ValueError("Native student and donor scores must be binary")
    if any(not 0 <= value <= 1 for value in scores):
        raise ValueError("Patched scores must be between zero and one")

    n = len(scores)
    native_correct = int(sum(native))
    donor_only = sum(m == 1 and s == 0 for s, m in zip(native, donor))
    return {
        "n": n,
        "accuracy": sum(scores) / n if n else None,
        "native_accuracy": native_correct / n if n else None,
        "donor_accuracy": sum(donor) / n if n else None,
        "donor_only_rescues": sum(score for score, s, m in zip(scores, native, donor) if s == 0 and m == 1),
        "donor_only_n": donor_only,
        "all_rescues": sum(score for score, s in zip(scores, native) if s == 0),
        "all_rescues_n": n - native_correct,
        "correct_broken": sum(1 - score for score, s in zip(scores, native) if s == 1),
        "correct_broken_n": native_correct,
        "net": (sum(scores) - native_correct) / n if n else None,
    }
