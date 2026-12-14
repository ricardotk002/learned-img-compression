"""Rebuild the print figures using the completed measurements available on disk."""

import argparse
import fcntl
import os
import tempfile
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

from balle2018.runtime import ROOT, configure_cache, output_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", help="Output folder (default: variable_rate/results/figures)")
    args = parser.parse_args()
    os.chdir(ROOT)
    configure_cache("variable")
    from variable_rate.figures import diagrams, images, replications, results, training
    from variable_rate.figures.style import Book

    output = output_path(args.output, "variable", "results/figures")
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".build.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=output) as tmp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        folder = Path(tmp)
        book = Book(folder)
        diagrams.render(book)
        training.render(book)
        results.render(book)
        images.render(book)
        results.extra(book)
        replications.render(book)
        book.close()
        files = sorted(p for p in folder.rglob("*") if p.is_file())
        archive = folder / "report-figures.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as z:
            for path in files:
                z.write(path, path.relative_to(folder))
        for path in [*files, archive]:
            target = output / path.relative_to(folder)
            target.parent.mkdir(exist_ok=True)
            path.replace(target)
        print(f"Exported {len(book.pages)} figures to {output}")


if __name__ == "__main__":
    main()
