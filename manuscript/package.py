"""Refresh the LaTeX editing archive with the standard library."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


SOURCE_FILES = (
    "acl-paper.tex",
    "acl.sty",
    "acl_natbib.bst",
    "algorithm.sty",
    "algorithmic.sty",
    "build.sh",
    "disclosure.tex",
    "fancyhdr.sty",
    "icml-review.tex",
    "icml2027.bst",
    "icml2027.sty",
    "named.tex",
    "pairs.pdf",
    "paper.tex",
    "references.bib",
    "review.tex",
)

FOLLOWUP_SHARED_FILES = (
    "subpaper.tex",
    "followup.bib",
    "references.bib",
    "acl.sty",
    "acl_natbib.bst",
    "build-followups.sh",
)

EDITING_INSTRUCTIONS = """When Perfect Recall Lies
How an Irrelevant Name Triggers a Knowledge Edit
Draft for author review, 19 December 2026

This archive includes the author's name. Keep it out of anonymous submissions.
Edit paper.tex, disclosure.tex and references.bib. The figure is pairs.pdf.
Prepare the named preprint from named.tex and confirm the byline in acl-paper.tex.
Prepare the anonymous ACL-style draft from review.tex or the anonymous ICML-style
draft from icml-review.tex. Use BibTeX for references and check anonymity before
sharing a review PDF. With Tectonic installed, run sh build.sh to compile all three.

Style files are copied unchanged from the ACL and ICML 2027 distributions.
https://github.com/acl-org/acl-style-files/tree/d5adc823ff0f80f98c80405ca0ab66c68e684409
https://icml.cc/media/icml-2027/styles/icml2027.zip

Confirm the byline, affiliation, contact details, evidence, references, AI
disclosure and current venue rules before submission. The analysis code and
evidence are separate from this TeX package.
"""

FOLLOWUP_EDITING_INSTRUCTIONS = """ACL-style drafts for author review

This archive includes the author's name in subpaper.tex. Keep it out of
anonymous submissions and share only the checked review PDF for anonymous review.
Edit {study}-title.tex, {study}-body.tex, {study}-disclosure.tex and the included
bibliographies. The figure is {study}-plot.pdf.

Prepare the named preprint from {study}-named.tex. Confirm the byline in
subpaper.tex and verify affiliation and contact details before sharing.
Prepare the anonymous draft from {study}-review.tex. Inspect the review PDF,
including its metadata, for identifying details before sharing or submitting it.
Use BibTeX for references. With Tectonic installed, run the following command
to build both versions from this archive.

    sh build-followups.sh {study}

Confirm evidence, references, AI disclosure and current venue rules before
submission. The analysis code and evidence are separate from this TeX package.
"""


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("study", nargs="?", choices=("signal", "book"))
    study = parser.parse_args().study

    if study is None:
        archive_name = "sources.zip"
        source_files = SOURCE_FILES
        instructions = EDITING_INSTRUCTIONS
    else:
        archive_name = f"{study}-sources.zip"
        source_files = FOLLOWUP_SHARED_FILES + (
            f"{study}-named.tex",
            f"{study}-review.tex",
            f"{study}-body.tex",
            f"{study}-disclosure.tex",
            f"{study}-title.tex",
            f"{study}-plot.pdf",
        )
        instructions = FOLLOWUP_EDITING_INSTRUCTIONS.format(study=study)

    manuscript_dir = Path(__file__).resolve().parent
    destination = manuscript_dir / archive_name
    with TemporaryDirectory(dir=manuscript_dir) as temporary_dir:
        archive_path = Path(temporary_dir) / destination.name
        with ZipFile(archive_path, "w", compression=ZIP_DEFLATED) as archive:
            for filename in source_files:
                archive.write(manuscript_dir / filename, arcname=filename)
            archive.writestr("EDITING.txt", instructions)
        archive_path.replace(destination)


if __name__ == "__main__":
    main()
