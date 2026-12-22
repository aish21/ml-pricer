"""Write the API's OpenAPI schema as stable JSON: ``python -m app.openapi_export <path>``."""

import json
import sys
from pathlib import Path

from app.backend import app


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: python -m app.openapi_export <path>", file=sys.stderr)
        return 2
    text = json.dumps(app.openapi(), indent=2, sort_keys=True) + "\n"
    Path(argv[1]).write_text(text, encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
