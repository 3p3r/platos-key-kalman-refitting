"""Render the pilot's patch-localization comparison."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


METHOD_LABELS = (
    ("native", "Neutral text"),
    ("subject7", "Subject · block 7"),
    ("subject22", "Subject · block 22"),
    ("badge", "Two “badge” tokens"),
    ("context", "Rows except colors"),
    ("colors", "Two color tokens"),
    ("natural16", "Color change · 16 PCs"),
    ("complement", "Color change · remainder"),
    ("evidence", "Whole evidence"),
    ("readout22", "After question · block 22"),
    ("text", "True text"),
)


def render(result, path):
    """Save the localization comparison as a 160-dpi image."""
    methods = result["profile"]["methods"]
    rows = range(len(METHOD_LABELS))
    ink = "#172536"
    muted = "#43536A"

    figure = Figure(figsize=(7.6, 5.7), facecolor="white")
    FigureCanvasAgg(figure)
    axes = figure.add_axes((0.29, 0.19, 0.66, 0.65))

    figure.text(0.04, 0.95, "Where patches recover the answer", fontsize=19,
                fontweight="bold", color=ink, va="top")
    for row in rows:
        if row % 2 == 0:
            axes.axhspan(row - 0.5, row + 0.5, color="#F3F6F9", zorder=0)

    axes.scatter(
        [methods[key]["binary_correct"] for key, _ in METHOD_LABELS],
        [row - 0.15 for row in rows],
        color="#006DAA", s=42, marker="o", label="Forced choice",
        zorder=3, clip_on=False,
    )
    axes.scatter(
        [methods[key]["first_token_correct"] for key, _ in METHOD_LABELS],
        [row + 0.15 for row in rows],
        color="#B64C00", s=39, marker="D", label="Unrestricted first token",
        zorder=3, clip_on=False,
    )
    figure.legend(loc="upper left", bbox_to_anchor=(0.04, 0.90), borderaxespad=0,
                  frameon=False, ncol=2, fontsize=10, labelcolor=ink)

    axes.set_xlim(0, 64)
    axes.set_ylim(len(METHOD_LABELS) - 0.5, -0.5)
    axes.set_xticks((0, 16, 32, 48, 64))
    axes.set_yticks(rows, [label for _, label in METHOD_LABELS])
    axes.set_xlabel("Correct assignments out of 64", fontsize=11, color=ink,
                    labelpad=9)
    axes.tick_params(axis="both", length=0, pad=8, labelsize=10, colors=muted)
    axes.grid(axis="x", color="#D6DEE8", linewidth=0.8)
    for spine in axes.spines.values():
        spine.set_visible(False)

    figure.text(0.04, 0.055,
                "Pilot with 32 pairs and two assignments per pair. Unmarked patches use block 7.",
                fontsize=9.5, color=muted, va="bottom")
    figure.savefig(path, dpi=160)
