"""Release checks that tests/python cannot make (standard library only).

    release_check.py version --cmake-config build/MagicQConfigVersion.cmake [--tag v0.1.0]
        Print the version CMake wrote into the package version file. With --tag, fail unless
        the tag is exactly v<MAJOR>.<MINOR>.<PATCH> of that version.

    release_check.py dists DIR [--version X.Y.Z] [--platform KEY ...] [--summary FILE]
        All distributions in DIR carry one project name and one version, in file names and
        metadata, and contain no manuscript or cluster files. With --platform the wheels are
        release builds: each must belong to one of the given platforms, every given platform
        needs a wheel, and Linux wheels must install on glibc 2.17.

    release_check.py site DIR
        The built documentation site contains static web content only.

What a wheel contains at run time (version, py.typed, stubs) is tested by tests/python.
"""

from __future__ import annotations

import argparse
import email.parser
import re
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

SEMVER_TAG = re.compile(r"^v(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$")
WHEEL_NAME = re.compile(
    r"^(?P<name>[^-]+)-(?P<version>[^-]+)(-\d[^-]*)?-(?P<python>[^-]+)-[^-]+-(?P<platform>[^-]+)\.whl$"
)
PLATFORMS = {
    # glibc <= 2.17: manylinux1/2010/2014 or manylinux_2_5 ... manylinux_2_17.
    "linux-x86_64": re.compile(r"^manylinux(1|2010|2014|_2_([5-9]|1[0-7]))_x86_64$"),
    "macos-arm64": re.compile(r"^macosx_\d+_\d+_(arm64|universal2)$"),
    "windows-amd64": re.compile(r"^win_amd64$"),
}
FORBIDDEN = re.compile(
    r"(^|/)(\.git|\.github|paper|manuscript|hpc)/|\.(tex|bib|bbl|sbatch|pdf)$|(^|/)latexmkrc$"
)
SITE_SUFFIXES = {
    ".html", ".css", ".js", ".map", ".json", ".txt", ".inv", ".svg", ".png", ".jpg",
    ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2", ".ttf", ".eot",
}


def fail(message: str) -> None:
    raise SystemExit(f"error: {message}")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def metadata(text: str) -> tuple[str, str]:
    message = email.parser.Parser().parsestr(text, headersonly=True)
    return message.get("Name", ""), message.get("Version", "")


def cmd_version(args: argparse.Namespace) -> None:
    text = Path(args.cmake_config).read_text(encoding="utf-8")
    match = re.search(r'set\(PACKAGE_VERSION "([^"]+)"\)', text)
    if not match or not SEMVER_TAG.match(f"v{match.group(1)}"):
        fail(f"no MAJOR.MINOR.PATCH PACKAGE_VERSION in {args.cmake_config}")
    version = match.group(1)
    if args.tag is not None and not SEMVER_TAG.match(args.tag):
        fail(f"tag {args.tag!r} is not vMAJOR.MINOR.PATCH (the historical v0 tag is never released)")
    if args.tag is not None and args.tag != f"v{version}":
        fail(f"tag {args.tag} does not match the CMake project version {version}")
    print(version)


def read_wheel(path: Path) -> tuple[list[str], tuple[str, str], re.Match]:
    match = WHEEL_NAME.match(path.name) or fail(f"{path.name}: not a wheel file name")
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        meta = [n for n in names if re.fullmatch(r"[^/]+\.dist-info/METADATA", n)]
        if len(meta) != 1:
            fail(f"{path.name}: expected one .dist-info/METADATA")
        return names, metadata(wheel.read(meta[0]).decode("utf-8")), match


def read_sdist(path: Path) -> tuple[list[str], tuple[str, str], str]:
    with tarfile.open(path) as sdist:
        names = sdist.getnames()
        root = PurePosixPath(names[0]).parts[0]
        pkg_info = sdist.extractfile(f"{root}/PKG-INFO") or fail(f"{path.name}: no PKG-INFO")
        return names, metadata(pkg_info.read().decode("utf-8")), root


def cmd_dists(args: argparse.Namespace) -> None:
    root = Path(args.dir)
    names, versions, rows = set(), set(), {key: set() for key in args.platform}
    files = sorted(root.glob("*.whl")) + sorted(root.glob("*.tar.gz"))
    if not files:
        fail(f"no distributions in {root}")
    sdists = []
    for path in files:
        if path.suffix == ".whl":
            members, (name, version), match = read_wheel(path)
            names |= {normalize(name), normalize(match["name"])}
            versions |= {version, match["version"]}
            if args.platform:
                tags = match["platform"].split(".")
                keys = [k for k in args.platform if any(PLATFORMS[k].match(t) for t in tags)]
                if not keys:
                    fail(f"{path.name}: platform tags {tags} are none of {args.platform}")
                rows[keys[0]].add(match["python"])
        else:
            members, (name, version), top = read_sdist(path)
            if top != path.name[: -len(".tar.gz")]:
                fail(f"{path.name}: top-level directory {top} does not match the file name")
            names.add(normalize(name))
            versions |= {version, top.rpartition("-")[2]}
            sdists.append(path.name)
        leaked = [m for m in members if FORBIDDEN.search(m)]
        if leaked:
            fail(f"{path.name}: forbidden members {leaked[:5]}")
    if len(names) != 1 or len(versions) != 1:
        fail(f"distributions disagree: names {sorted(names)}, versions {sorted(versions)}")
    if args.version and versions != {args.version}:
        fail(f"distributions carry version {versions.pop()}, expected {args.version}")
    missing = [key for key, pythons in rows.items() if not pythons]
    if missing:
        fail(f"no wheel for required platforms {missing}")
    lines = [f"Distributions of {name} {versions.pop()}: {', '.join(sdists) or 'no sdist'}"]
    if rows:
        lines += ["", "| Wheel platform | CPython |", "| --- | --- |"]
        for key, pythons in rows.items():
            lines.append(f"| {key} | {', '.join(sorted(pythons, key=lambda t: (len(t), t)))} |")
    summary = "\n".join(lines) + "\n"
    print(summary, end="")
    if args.summary:
        Path(args.summary).write_text(summary, encoding="utf-8")


def cmd_site(args: argparse.Namespace) -> None:
    root = Path(args.dir)
    if not (root / "index.html").is_file():
        fail(f"{root} has no index.html")
    files = [p for p in root.rglob("*") if not p.is_dir()]
    for path in files:
        relative = path.relative_to(root).as_posix()
        if path.is_symlink() or FORBIDDEN.search(relative):
            fail(f"site contains {relative}")
        if path.suffix.lower() not in SITE_SUFFIXES and path.name != ".buildinfo":
            fail(f"site contains a non-web file: {relative}")
    print(f"site {root}: {len(files)} static files")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("version")
    p.add_argument("--cmake-config", required=True)
    p.add_argument("--tag")
    p.set_defaults(run=cmd_version)
    p = sub.add_parser("dists")
    p.add_argument("dir")
    p.add_argument("--version")
    p.add_argument("--platform", action="append", default=[], choices=sorted(PLATFORMS))
    p.add_argument("--summary")
    p.set_defaults(run=cmd_dists)
    p = sub.add_parser("site")
    p.add_argument("dir")
    p.set_defaults(run=cmd_site)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    sys.exit(main())
