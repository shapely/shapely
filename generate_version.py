#!/usr/bin/env python3
"""Generate git-based version.

init_version/git_version based on NumPy.
"""

import os
from textwrap import dedent


def init_version():
    """Get static version from pyproject.toml."""
    init = os.path.join(os.path.dirname(__file__), "pyproject.toml")
    with open(init) as fid:
        data = fid.readlines()

    version_line = next(line for line in data if line.startswith("version ="))

    version = version_line.strip().split(" = ")[1]
    version = version.replace('"', "").replace("'", "")

    return version


def git_version(version):
    """Get git-based version information if available."""
    # Append last commit date and hash to dev version information,
    # if available

    import os.path
    import subprocess

    git_hash = None
    dirty = False
    try:
        p = subprocess.Popen(
            ["git", "describe", "--tags", "--dirty", "--always", "--long"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=os.path.dirname(__file__),
        )
    except FileNotFoundError:
        pass
    else:
        out, _ = p.communicate()
        if p.returncode == 0:
            if "-" in out.decode("utf-8"):
                description = out.decode("utf-8").strip()
                if description.endswith("-dirty"):
                    description = description[: -len("-dirty")]
                    dirty = True
                try:
                    _, n_commits, git_hash = description.split("-")
                except ValueError:
                    pass

    # Only attach git tag to development versions
    if "dev" in version and git_hash is not None:
        version += f"+{n_commits}.{git_hash[:7]}{'.dirty' if dirty else ''}"

    return version, git_hash


def write_version_info(path) -> None:
    """Write version Python file."""
    version, git_hash = git_version(init_version())

    content = dedent(
        f'''\
        """Module to show version information for the installed package."""

        __version__ = "{version}"
        __git_version__ = "{git_hash}"
        '''
    )
    if os.environ.get("MESON_DIST_ROOT"):
        path = os.path.join(os.environ.get("MESON_DIST_ROOT"), path)
    with open(path, "w", encoding="utf-8") as file:
        file.write(content)


def main() -> None:
    """CLI entry point."""
    from argparse import ArgumentParser

    parser = ArgumentParser()
    parser.add_argument(
        "--outfile",
        help="Path to write version info to",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        help="Whether to print out the version",
    )
    args = parser.parse_args()

    if args.outfile:
        if not args.outfile.endswith(".py"):
            raise ValueError(
                f"Output file must be a Python file. "
                f"Got: {args.outfile} as filename instead"
            )

        write_version_info(args.outfile)

    if args.print:
        version, _ = git_version(init_version())
        print(version)


if __name__ == "__main__":
    main()
