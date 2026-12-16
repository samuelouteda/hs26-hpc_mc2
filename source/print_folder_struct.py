#!/usr/bin/env python3

import argparse
import sys
from pathlib import Path

HELP_TEXT = r"""
How to use it
Open Windows Command Prompt or PowerShell in the directory where you saved print_folder_struct.py.

Example A — truncate paths at subfolder

python print_folder_struct.py "S:\repo\backend\src\main\java\imagecardtool\image" "\imagecardtool"

The output is saved to:
S:\repo\backend\src\main\java\imagecardtool\image\folder_contents.txt

The file will contain entries like:
\imagecardtool\image
\imagecardtool\image\api
\imagecardtool\image\api\ImageApi.java
\imagecardtool\image\api\ImageSetHeaderApi.java
\imagecardtool\image\controller

Example B — list full absolute paths

Omit the optional second argument:

python print_folder_struct.py "S:\UAB\Intercanvis\Erasmus Suiza\Materias\IP34\Code\repo\code-1\backend\src\main\java\ch\fhnw\imagecardtool\image"

Example C — choose a different output filename

python print_folder_struct.py "S:\path\to\image" "\backend" -o structure.txt

This creates structure.txt inside the starting folder instead.

Example D — Print hidden folders and files

By default, files and folders whose names start with a dot (.) are excluded.
Use -a or --all to include them.

python print_folder_struct.py "S:\repo\backend" -a

Include hidden entries while truncating paths:

python print_folder_struct.py "S:\repo\backend\src" "\backend" --all

Usage:
    python print_folder_struct.py help
    python print_folder_struct.py FOLDER [BASE_FOLDER] [-o OUTPUT] [-a]
"""

def format_path(path: Path, base_folder: str | None) -> str:
    """Format a path, optionally truncating it at a folder name."""

    if base_folder is None:
        return str(path)

    target = base_folder.strip("\\/")
    parts = path.parts

    for index, part in enumerate(parts):
        if part.casefold() == target.casefold():
            return "\\" + "\\".join(parts[index:])

    raise ValueError(
        f"Folder '{target}' was not found in path '{path}'"
    )


def main() -> None:
    # Handle custom help before parsing normal arguments.
    if len(sys.argv) == 2 and sys.argv[1].casefold() == "help":
        print(HELP_TEXT.strip())
        return

    parser = argparse.ArgumentParser(
        description="Recursively list files and folders into a text file."
    )

    parser.add_argument(
        "folder",
        type=Path,
        help="Starting folder to scan"
    )
    parser.add_argument(
        "base_folder",
        nargs="?",
        default=None,
        help="Optional folder name at which to truncate paths"
    )
    parser.add_argument(
        "-o",
        "--output",
        default="folder_contents.txt",
        help="Output filename (default: folder_contents.txt)"
    )
    parser.add_argument(
        "-a",
        "--all",
        action="store_true",
        help="Include hidden files and folders starting with a dot"
    )

    args = parser.parse_args()

    root = args.folder.resolve()

    if not root.is_dir():
        parser.error(f"Not a valid directory: {root}")

    output_file = (root / args.output).resolve()

    paths = [root]

    for path in root.rglob("*"):
        if not args.all:
            # Exclude hidden entries and everything inside hidden folders.
            relative_parts = path.relative_to(root).parts

            if any(part.startswith(".") for part in relative_parts):
                continue

        paths.append(path)

    paths.sort(key=lambda p: str(p).casefold())

    lines = []

    try:
        for path in paths:
            if path == output_file.resolve():
                continue

            lines.append(format_path(path, args.base_folder))

    except ValueError as error:
        parser.error(str(error))

    output_file.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print(f"Listed {len(lines)} paths.")
    print(f"Output written to: {output_file}")


if __name__ == "__main__":
    main()