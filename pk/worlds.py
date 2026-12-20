"""Deterministic synthetic badge assignments and prompts."""

import logging
from itertools import islice

import numpy as np

from .popqa import normalize, seed

SYLLABLES = "ba de fi go hu ka le mi no pa ri su ta ve zi lu co na se yo".split()
TEMPLATES = (
    "{name} has a {color} badge and a {shape} symbol.",
    "The badge for {name} is {color} and the symbol is {shape}.",
    "{name} wears a {color} badge with a {shape} symbol.",
    "For {name}, the badge is {color} and the symbol is {shape}.",
    "{name}'s badge color is {color} and the symbol is {shape}.",
)
SPLITS = {"fit": 1024, "cal": 256, "dev": 256, "test": 512, "fusion": 512}
EDIT_SPLITS = {"edit_dev": 100, "edit_test": 100, "untouched": 512}
DEMO_NAMES = {"veloria", "meridia", "dorelia", "remoria"}
DEMOS = (
    "Veloria has a red badge and a circle symbol.\n"
    "Meridia has a blue badge and a square symbol.\n"
    "Record for Veloria\nBadge color: red\n"
    "Dorelia has a red badge and a square symbol.\n"
    "Remoria has a blue badge and a circle symbol.\n"
    "Record for Remoria\nBadge color: blue\n"
)


def prompt(row, world, view=1, demo=False):
    if not 1 <= view <= 5:
        raise ValueError(f"Unknown synthetic view {view}")
    if world not in ("A", "B", "N", "I"):
        raise ValueError(f"Unknown world {world}")
    if world in ("N", "I"):
        colors = (row["neutral"], row["neutral"])
    else:
        colors = ("red", "blue") if row["red"] == (world == "A") else ("blue", "red")
    shapes = ("circle", "square") if row["circle"] != (world == "I") else ("square", "circle")
    template = TEMPLATES[view - 1]
    lines = [
        template.format(name=name, color=color, shape=shape)
        for name, color, shape in zip((row["name"], row["other"]), colors, shapes)
    ]
    if not row["first"]:
        lines.reverse()
    prefix = DEMOS if demo else ""
    stem = prefix + "\n".join(lines) + "\nRecord for "
    return stem + row["name"], (len(stem), len(stem) + len(row["name"]))


def task(row, world, task):
    if world not in ("A", "B", "N", "I"):
        raise ValueError(f"Unknown world {world}")
    red = row["red"] != (world == "B")
    if task == "direct":
        return "\nBadge color:", ["red", "blue"], int(not red)
    if task == "reword":
        return "\nWhat color is this person's badge?\nAnswer:", ["red", "blue"], int(not red)
    if task == "shape":
        circle = row["circle"] != (world == "I")
        return "\nSymbol:", ["circle", "square"], int(not circle)
    if task == "code":
        a = row["code"]
        b = "7" if a == "3" else "3"
        return f"\nRed means {a}. Blue means {b}. Output the code for this badge.\nCode:", [a, b], int(not red)
    raise ValueError(f"Unknown task {task}")


def _names(width, stage, prefix=""):
    base = len(SYLLABLES)
    order = np.random.Generator(np.random.PCG64(seed(stage))).permutation(base**width)
    for index in order:
        syllables = []
        for _ in range(width):
            index, digit = divmod(index, base)
            syllables.append(SYLLABLES[digit])
        yield (prefix + "".join(reversed(syllables))).capitalize()


def _tokenize(tokenizer, text):
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    return len(encoded["input_ids"]), encoded["offset_mapping"]


def _overlaps(offsets, start, end):
    return tuple(
        i for i, (left, right) in enumerate(offsets)
        if left < end and right > start and left < right
    )


def _mention(offsets, text, name):
    start = text.index(name)
    return _overlaps(offsets, start, start + len(name))


def _signature(name, tokenizers):
    row = dict(name=name, other="Veloria", first=True, red=True, circle=True, neutral="gray")
    counts = []
    for view in range(1, 6):
        text, span = prompt(row, "N", view)
        for tokenizer in tokenizers:
            _, offsets = _tokenize(tokenizer, text)
            counts.extend((len(_mention(offsets, text, name)), len(_overlaps(offsets, *span))))
    return tuple(counts)


def _compatible(row, tokenizers):
    for view in range(1, 6):
        neutral, span = prompt(row, "N", view)
        for tokenizer in tokenizers:
            length, offsets = _tokenize(tokenizer, neutral)
            positions = _overlaps(offsets, *span)
            own = _mention(offsets, neutral, row["name"])
            partner = _mention(offsets, neutral, row["other"])
            if length > 256 or not positions or not own or len(own) != len(partner):
                return False
            for world in ("A", "B", "I"):
                text, other_span = prompt(row, world, view)
                other_length, other_offsets = _tokenize(tokenizer, text)
                if other_length != length or _overlaps(other_offsets, *other_span) != positions:
                    return False
    return True


def _candidates(names, tokenizers, offset, excluded):
    waiting = {}
    accepted = 0
    for name in names:
        if normalize(name) in excluded:
            continue
        signature = _signature(name, tokenizers)
        other = waiting.pop(signature, None)
        if other is None:
            waiting[signature] = name
            continue
        group = str(offset + accepted)
        random = np.random.Generator(np.random.PCG64(seed("worlds-assignment", group)))
        swap, first, red, circle, code = random.integers(0, 2, size=5)
        if swap:
            name, other = other, name
        row = {
            "id": group, "name": name, "other": other, "first": bool(first),
            "red": bool(red), "circle": bool(circle), "code": ("3", "7")[code],
        }
        for neutral in ("gray", "green", "white"):
            row["neutral"] = neutral
            if _compatible(row, tokenizers):
                accepted += 1
                yield row
                break


def _stream(tokenizers, excluded, edit):
    excluded = DEMO_NAMES.union(excluded)
    if edit:
        yield from _candidates(_names(4, "edit-dev"), tokenizers, sum(SPLITS.values()), excluded)
        return
    count = 0
    for row in _candidates(_names(3, "worlds"), tokenizers, 0, excluded):
        count += 1
        yield row
    logging.getLogger(__name__).info("Synthetic name pool exhausted; switching to prefixed four-syllable names")
    yield from _candidates(_names(4, "worlds-fallback", "X"), tokenizers, count, excluded)


def pairs(split, tokenizers, n=None, *, excluded=()):
    """Yield a prefix of a fixed split, with the same IDs across prefix lengths."""
    edit = split in EDIT_SPLITS
    partitions = EDIT_SPLITS if edit else SPLITS
    if split not in partitions:
        raise ValueError(f"Unknown synthetic split {split}")
    limit = partitions[split] if n is None else n
    if not 0 <= limit <= partitions[split]:
        raise ValueError(f"Invalid count {limit} for {split}")
    if limit == 0:
        return
    previous = 0
    for partition, size in partitions.items():
        if partition == split:
            break
        previous += size
    stream = _stream(tuple(tokenizers), excluded, edit)
    yield from _take(islice(stream, previous, None), limit, split)


def _take(stream, limit, split):
    count = 0
    for row in islice(stream, limit):
        count += 1
        yield row
    if count < limit:
        raise ValueError(f"Exhausted compatible names for synthetic split {split}")


def make_splits(tokenizers, excluded):
    """Build all splits in one traversal of each name pool."""
    tokenizers = tuple(tokenizers)
    result = {}
    for partitions, edit in ((SPLITS, False), (EDIT_SPLITS, True)):
        stream = _stream(tokenizers, excluded, edit)
        for split, size in partitions.items():
            result[split] = list(_take(stream, size, split))
    return result
