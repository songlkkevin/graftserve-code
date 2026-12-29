"""Join per-model CSVs by column name. The first valid pair codec can differ by model."""
import csv
import sys
from pathlib import Path


def combine(output, sources):
    temporary = output.with_suffix(".tmp")
    expected = []
    with temporary.open("w", newline="") as stream:
        for i, path in enumerate(sources):
            with path.open(newline="") as source:
                rows = csv.DictReader(source)
                fields = rows.fieldnames
                if not fields or len(set(fields)) != len(fields):
                    raise ValueError(f"Missing or duplicate columns in {path}")
                if not i:
                    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
                    writer.writeheader()
                if set(fields) != set(writer.fieldnames):
                    raise ValueError(f"Inconsistent columns in {path}")
                for row in rows:
                    writer.writerow(row)
                    expected.append(row)
    with temporary.open(newline="") as check:
        actual = list(csv.DictReader(check))
    if not expected or expected != actual:
        raise ValueError(f"Merge verification failed for {output}")
    temporary.replace(output)


if __name__ == "__main__":
    combine(Path(sys.argv[1]), [Path(x) for x in sys.argv[2:]])
