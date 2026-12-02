"""Copy the juliac bundle into the Python package, for a platform wheel.

    python tools/prepare_bundle.py ../build/bundle

copies the bundle's files to ``src/pomdp_solvers/_bundle``, lists its symbolic links in
``_bundle/symlinks.txt`` instead (wheels cannot hold links; the package recreates them on first
use), and writes the wheel's platform tag to ``_bundle/platform_tag.txt`` for ``hatch_build.py``:
manylinux for the newest glibc symbol version any library needs, macosx for the newest minimum
macOS version, win_amd64 or win_arm64.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "pomdp_solvers"


def copy_bundle(source: Path, dest: Path) -> list[Path]:
    if dest.exists():
        shutil.rmtree(dest)
    files, links = [], []
    for root, dirs, names in os.walk(source):
        rel = Path(root).relative_to(source)
        (dest / rel).mkdir(parents=True, exist_ok=True)
        for name in names + [d for d in dirs if (Path(root) / d).is_symlink()]:
            path = Path(root) / name
            if path.is_symlink():
                links.append(f"{(rel / name).as_posix()}\t{os.readlink(path)}")
            else:
                shutil.copy2(path, dest / rel / name)
                files.append(dest / rel / name)
    (dest / "symlinks.txt").write_text("".join(line + "\n" for line in sorted(links)))
    return files


def machine() -> str:
    m = platform.machine().lower()
    return {"amd64": "x86_64", "arm64": "aarch64" if sys.platform.startswith("linux") else "arm64"}.get(m, m)


def glibc_needs(f: Path) -> list[tuple[int, int]]:
    """The glibc versions a library's version-needs section asks for (readelf -V)."""
    out = subprocess.run(["readelf", "-V", "--wide", str(f)], capture_output=True, text=True).stdout
    needs = out.split("Version needs section", 1)[-1] if "Version needs section" in out else ""
    found = [(int(a), int(b)) for a, b in re.findall(r"Name: GLIBC_(\d+)\.(\d+)", needs)]
    if "GLIBC_ABI_DT_RELR" in needs:  # packed relocations: glibc 2.36
        found.append((2, 36))
    return found


def linux_tag(files: list[Path]) -> str:
    newest, culprit = (2, 17), None
    for f in files:
        if f.read_bytes()[:4] != b"\x7fELF":
            continue
        for v in glibc_needs(f):
            if v > newest:
                newest, culprit = v, f.name
    if culprit:
        print(f"glibc {newest[0]}.{newest[1]} needed by {culprit}")
    return f"manylinux_{newest[0]}_{newest[1]}_{machine()}"


def macos_tag(files: list[Path]) -> str:
    newest = (10, 9)
    for f in files:
        out = subprocess.run(["otool", "-l", str(f)], capture_output=True, text=True).stdout
        for command in out.split("Load command")[1:]:  # only the commands naming the minimum macOS
            if "LC_BUILD_VERSION" in command:
                v = re.search(r"minos (\d+)\.(\d+)", command)
            elif "LC_VERSION_MIN_MACOSX" in command:
                v = re.search(r"\bversion (\d+)\.(\d+)", command)
            else:
                continue
            if v:
                newest = max(newest, (int(v[1]), int(v[2])))
    major, minor = newest
    if major >= 11:
        minor = 0
    return f"macosx_{major}_{minor}_{machine()}"


def main(source: str) -> None:
    dest = PACKAGE / "_bundle"
    files = copy_bundle(Path(source).resolve(), dest)
    if sys.platform.startswith("linux"):
        tag = linux_tag(files)
    elif sys.platform == "darwin":
        tag = macos_tag([f for f in files if f.suffix == ".dylib"])
    elif sys.platform == "win32":
        tag = "win_arm64" if machine() in ("arm64", "aarch64") else "win_amd64"
    else:
        raise SystemExit(f"unsupported platform {sys.platform}")
    (dest / "platform_tag.txt").write_text(tag + "\n")
    print(f"{len(files)} files to {dest}, platform tag {tag}")


if __name__ == "__main__":
    main(*sys.argv[1:])
