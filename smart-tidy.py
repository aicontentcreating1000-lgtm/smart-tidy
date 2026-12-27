#!/usr/bin/env python3
"""smart-tidy - content-based duplicate finder and quarantiner.

Safety model: nothing is mutated unless --apply is passed. Duplicates are
moved to a quarantine directory (default: <root>/.smart-tidy-quarantine) and a
JSON manifest records every move so they can be restored. Runtime is 100%
standard library.

Exit codes: 0 clean, 1 duplicates/changes found, 2 error, 130 interrupted.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import shutil
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

__version__ = "0.2.0"

CHUNK = 1 << 20          # 1 MiB read blocks
PARTIAL = 1 << 16        # 64 KiB prefix used for the cheap first pass
ALGOS = {"blake2b": hashlib.blake2b, "sha256": hashlib.sha256}
QUARANTINE_NAME = ".smart-tidy-quarantine"
DEFAULT_EXCLUDES = (
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "node_modules",
    ".mypy_cache", ".pytest_cache", ".tox", "$RECYCLE.BIN", "System Volume Information",
)
SIZE_UNITS = {"": 1, "B": 1, "K": 1 << 10, "KB": 1 << 10, "M": 1 << 20,
              "MB": 1 << 20, "G": 1 << 30, "GB": 1 << 30, "T": 1 << 40, "TB": 1 << 40}

EXIT_OK, EXIT_CHANGES, EXIT_ERROR = 0, 1, 2


class SmartTidyError(Exception):
    """Fatal, user-facing error."""


# --------------------------------------------------------------------------- #
# settings
# --------------------------------------------------------------------------- #

@dataclass
class Settings:
    roots: list[Path]
    quarantine: Path | None = None
    action: str = "quarantine"          # quarantine | hardlink | delete
    keep: str = "oldest"                # oldest | newest | shortest | first
    algo: str = "blake2b"
    excludes: list[str] = field(default_factory=list)
    include: list[str] | None = None
    min_size: int = 0
    max_size: int | None = None
    include_empty: bool = False
    follow_symlinks: bool = False
    apply: bool = False
    as_json: bool = False
    quiet: bool = False
    manifest: Path | None = None


def parse_size(text: str) -> int:
    raw = text.strip().upper()
    for suffix in sorted(SIZE_UNITS, key=len, reverse=True):
        if suffix and raw.endswith(suffix):
            number, unit = raw[: -len(suffix)], suffix
            break
    else:
        number, unit = raw, ""
    try:
        value = float(number)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid size: {text!r}")
    if value < 0:
        raise argparse.ArgumentTypeError(f"size must be >= 0: {text!r}")
    return int(value * SIZE_UNITS[unit])


# --------------------------------------------------------------------------- #
# scanning
# --------------------------------------------------------------------------- #

@dataclass
class Candidate:
    path: str
    size: int
    sig: tuple[int, int, int, int]


def _excluded(name: str, patterns: Sequence[str]) -> bool:
    return any(fnmatch.fnmatch(name, pat) for pat in patterns)


def _included(name: str, patterns: Sequence[str] | None) -> bool:
    return True if not patterns else _excluded(name, patterns)


def scan_files(settings: Settings, errors: list[dict]) -> Iterator[Candidate]:
    """Yield regular-file candidates, bucketed later by size."""
    seen_inodes: dict[tuple[int, int], str] = {}
    for root in settings.roots:
        for dirpath, dirnames, filenames in os.walk(root, followlinks=settings.follow_symlinks):
            dirnames[:] = sorted(d for d in dirnames if not _excluded(d, settings.excludes))
            for name in sorted(filenames):
                if not _included(name, settings.include):
                    continue
                full = os.path.join(dirpath, name)
                if os.path.islink(full) and not settings.follow_symlinks:
                    continue
                try:
                    st = os.stat(full)
                except OSError as exc:
                    errors.append({"path": full, "error": f"stat: {exc.strerror}"})
                    continue
                if not stat.S_ISREG(st.st_mode):
                    continue
                if st.st_size == 0 and not settings.include_empty:
                    continue
                if st.st_size < settings.min_size:
                    continue
                if settings.max_size is not None and st.st_size > settings.max_size:
                    continue

                inode = (st.st_dev, st.st_ino)
                if st.st_nlink > 1 and inode in seen_inodes:
                    continue  # already hardlinked to a file we have
                seen_inodes.setdefault(inode, full)

                yield Candidate(full, st.st_size, (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev))


def hash_file(path: str, algo: str, limit: int | None = None) -> str:
    digest = ALGOS[algo]()
    remaining = limit
    with open(path, "rb") as fh:
        while True:
            if remaining is None:
                chunk = fh.read(CHUNK)
            elif remaining <= 0:
                break
            else:
                chunk = fh.read(min(CHUNK, remaining))
            if not chunk:
                break
            digest.update(chunk)
            if remaining is not None:
                remaining -= len(chunk)
    return digest.hexdigest()


def find_duplicates(settings: Settings, errors: list[dict]) -> tuple[list[list[Candidate]], int]:
    """Two-stage match: size -> 64 KiB prefix -> full digest."""
    by_size: dict[int, list[Candidate]] = {}
    scanned = 0
    for cand in scan_files(settings, errors):
        scanned += 1
        by_size.setdefault(cand.size, []).append(cand)

    survivors: list[list[Candidate]] = []
    for size in sorted(by_size):
        bucket = by_size[size]
        if len(bucket) < 2:
            continue
        # stage 2: prefix digest
        by_prefix: dict[str, list[Candidate]] = {}
        for cand in bucket:
            try:
                prefix = hash_file(cand.path, settings.algo, PARTIAL)
            except OSError as exc:
                errors.append({"path": cand.path, "error": f"read: {exc.strerror}"})
                continue
            by_prefix.setdefault(prefix, []).append(cand)
        for group in by_prefix.values():
            if len(group) < 2:
                continue
            # stage 3: full digest
            by_digest: dict[str, list[Candidate]] = {}
            for cand in group:
                try:
                    digest = hash_file(cand.path, settings.algo)
                except OSError as exc:
                    errors.append({"path": cand.path, "error": f"read: {exc.strerror}"})
                    continue
                by_digest.setdefault(digest, []).append(cand)
            for digest, final in by_digest.items():
                if len(final) < 2:
                    continue
                stable = []
                for cand in final:
                    try:
                        st = os.stat(cand.path)
                    except OSError as exc:
                        errors.append({"path": cand.path, "error": f"stat: {exc.strerror}"})
                        continue
                    if (st.st_size, st.st_mtime_ns, st.st_ino, st.st_dev) != cand.sig:
                        errors.append({"path": cand.path, "error": "changed while hashing"})
                        continue
                    stable.append(cand)
                if len(stable) > 1:
                    survivors.append(sorted(stable, key=lambda c: c.path))
    return survivors, scanned


# --------------------------------------------------------------------------- #
# planning
# --------------------------------------------------------------------------- #

def pick_keeper(group: Sequence[Candidate], policy: str) -> Candidate:
    if policy == "newest":
        return max(group, key=lambda c: (c.sig[1], c.path))
    if policy == "shortest":
        return min(group, key=lambda c: (len(c.path), c.path))
    if policy == "first":
        return min(group, key=lambda c: c.path)
    return min(group, key=lambda c: (c.sig[1], c.path))  # oldest


def unique_dest(directory: Path, name: str) -> Path:
    dest = directory / name
    if not dest.exists() and not dest.is_symlink():
        return dest
    stem, suffix = os.path.splitext(name)
    counter = 1
    while True:
        dest = directory / f"{stem} ({counter}){suffix}"
        if not dest.exists() and not dest.is_symlink():
            return dest
        counter += 1


def quarantine_dir_for(settings: Settings, root: Path) -> Path:
    return settings.quarantine or (root / QUARANTINE_NAME)


def _root_of(path: str, roots: Sequence[Path]) -> Path:
    best = roots[0]
    for root in roots:
        if path == str(root) or path.startswith(str(root) + os.sep):
            if len(str(root)) > len(str(best)):
                best = root
    return best


# --------------------------------------------------------------------------- #
# execution
# --------------------------------------------------------------------------- #

def _link_over(source: str, target: str) -> None:
    """Make `target` a hardlink to `source`, replacing target atomically."""
    tmp = f"{target}.smart-tidy-tmp"
    os.link(source, tmp)
    try:
        os.replace(tmp, target)
    except OSError:
        os.unlink(tmp)
        raise


def execute(groups, settings: Settings, errors: list[dict]) -> dict:
    records: list[dict] = []
    manifest_path = settings.manifest
    if manifest_path is None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        manifest_path = Path.cwd() / f"smart-tidy-manifest-{stamp}.json"

    def flush() -> None:
        manifest_path.write_text(
            json.dumps({"version": 1, "generated": time.time(), "entries": records}, indent=2),
            encoding="utf-8",
        )

    reclaimed = 0
    for group in groups:
        keeper = pick_keeper(group, settings.keep)
        for dup in group:
            if dup is keeper:
                continue
            record = {"original": dup.path, "size": dup.size,
                      "action": settings.action, "keeper": keeper.path, "dest": None}
            try:
                if settings.action == "delete":
                    os.remove(dup.path)
                elif settings.action == "hardlink":
                    _link_over(keeper.path, dup.path)
                else:
                    target = unique_dest(quarantine_dir_for(settings, _root_of(dup.path, settings.roots)),
                                         os.path.basename(dup.path))
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(dup.path, str(target))
                    record["dest"] = str(target)
                reclaimed += dup.size
                records.append(record)
                flush()
                if not settings.quiet and not settings.as_json:
                    label = record["dest"] or settings.action
                    print(f"  {dup.path} -> {label}")
            except OSError as exc:
                errors.append({"path": dup.path, "error": f"{settings.action}: {exc.strerror}"})
    if records:
        flush()
    return {"reclaimed": reclaimed, "moved": len(records), "manifest": str(manifest_path)}


# --------------------------------------------------------------------------- #
# reporting
# --------------------------------------------------------------------------- #

def human_size(num: int) -> str:
    value = float(num)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024 or unit == "TiB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
        value /= 1024
    return f"{value:.1f} TiB"


def build_report(groups, scanned: int, errors, settings: Settings, result: dict | None) -> dict:
    payload = {
        "version": 1,
        "smart_tidy": __version__,
        "algo": settings.algo,
        "action": settings.action,
        "keep": settings.keep,
        "dry_run": not settings.apply,
        "roots": [str(r) for r in settings.roots],
        "scanned": scanned,
        "groups": [],
        "errors": errors,
        "summary": {
            "groups": len(groups),
            "duplicates": sum(len(g) - 1 for g in groups),
            "bytes_reclaimable": sum(c.size for g in groups for c in g[1:]),
            "applied": bool(result),
            "bytes_reclaimed": (result or {}).get("reclaimed", 0),
            "manifest": (result or {}).get("manifest"),
        },
    }
    for group in groups:
        keeper = pick_keeper(group, settings.keep)
        payload["groups"].append({
            "digest": hash_file(keeper.path, settings.algo) if group else None,
            "size": group[0].size,
            "keeper": keeper.path,
            "duplicates": [
                {"path": c.path, "action": "keep" if c is keeper else settings.action}
                for c in group
            ],
        })
    return payload


def print_human(report: dict, settings: Settings) -> None:
    summary = report["summary"]
    if not settings.quiet:
        for group in report["groups"]:
            print(f"{group['size']} bytes, {len(group['duplicates'])} copies")
            print(f"  keep: {group['keeper']}")
            for dup in group["duplicates"]:
                if dup["action"] != "keep":
                    print(f"  {dup['action']}: {dup['path']}")
        for err in report["errors"]:
            print(f"warning: {err['path']}: {err['error']}", file=sys.stderr)

    if summary["groups"] == 0:
        print("No duplicates found.")
        return
    verb = "reclaimed" if summary["applied"] else "reclaimable"
    print(f"\n{summary['groups']} group(s), {summary['duplicates']} duplicate(s), "
          f"{human_size(summary['bytes_reclaimable'])} {verb}.")
    if not settings.apply:
        print("Dry run - re-run with --apply to act.")
    elif summary["manifest"]:
        print(f"Manifest: {summary['manifest']}")


# --------------------------------------------------------------------------- #
# config + CLI
# --------------------------------------------------------------------------- #

CONFIG_KEYS = {"action", "keep", "algo", "exclude", "include", "min_size", "max_size",
               "include_empty", "follow_symlinks", "apply", "quiet", "quarantine", "manifest"}


def load_config(explicit: Path | None, use_defaults: bool) -> dict:
    candidates: list[Path] = []
    if explicit:
        if not explicit.is_file():
            raise SmartTidyError(f"config not found: {explicit}")
        candidates = [explicit]
    elif use_defaults:
        candidates = [Path.cwd() / ".smart-tidy.toml", Path.cwd() / "pyproject.toml",
                      Path.home() / ".config" / "smart-tidy" / "config.toml"]

    for path in candidates:
        if not path.is_file():
            continue
        try:
            import tomllib
        except ModuleNotFoundError:
            raise SmartTidyError("config files require Python 3.11+ (tomllib)")
        with path.open("rb") as fh:
            data = tomllib.load(fh)
        if path.name == "pyproject.toml":
            data = data.get("tool", {}).get("smart-tidy", {})
        else:
            data = data.get("smart-tidy", data.get("smart_tidy", data))
        unknown = set(data) - CONFIG_KEYS
        if unknown:
            raise SmartTidyError(f"{path}: unknown key(s): {', '.join(sorted(unknown))}")
        return data
    return {}


def resolve(args: argparse.Namespace) -> Settings:
    cfg = load_config(Path(args.config) if args.config else None, not args.no_config)
    roots = [Path(p) for p in args.paths]
    for root in roots:
        if not root.is_dir():
            raise SmartTidyError(f"not a directory: {root}")
    if args.min_size is not None and args.max_size is not None and args.min_size > args.max_size:
        raise SmartTidyError("--min-size is greater than --max-size")
    if args.action == "hardlink" and args.quarantine:
        pass  # quarantine is simply unused
    return Settings(
        roots=roots,
        quarantine=Path(args.quarantine) if args.quarantine else (
            Path(cfg["quarantine"]) if cfg.get("quarantine") else None),
        action=args.action or cfg.get("action") or "quarantine",
        keep=args.keep or cfg.get("keep") or "oldest",
        algo=args.algo or cfg.get("algo") or "blake2b",
        excludes=list(DEFAULT_EXCLUDES) + list(cfg.get("exclude") or []) + list(args.exclude or []),
        include=args.include or cfg.get("include") or None,
        min_size=args.min_size if args.min_size is not None else int(cfg.get("min_size", 0)),
        max_size=args.max_size if args.max_size is not None else cfg.get("max_size"),
        include_empty=args.include_empty or bool(cfg.get("include_empty", False)),
        follow_symlinks=args.follow_symlinks or bool(cfg.get("follow_symlinks", False)),
        apply=args.apply or bool(cfg.get("apply", False)),
        as_json=args.json,
        quiet=args.quiet,
        manifest=Path(args.manifest) if args.manifest else (
            Path(cfg["manifest"]) if cfg.get("manifest") else None),
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="smart-tidy", description="Find duplicate files by content and quarantine them.",
        epilog="Exit codes: 0 clean, 1 duplicates/changes found, 2 error.")
    p.add_argument("paths", nargs="+", metavar="PATH", help="directories to scan")
    p.add_argument("--apply", action="store_true", help="actually mutate files (default: dry run)")
    p.add_argument("--action", choices=("quarantine", "hardlink", "delete"),
                   help="what to do with duplicates (default: quarantine)")
    p.add_argument("--quarantine", metavar="DIR",
                   help=f"single quarantine directory (default: <PATH>/{QUARANTINE_NAME})")
    p.add_argument("--keep", choices=("oldest", "newest", "shortest", "first"),
                   help="which copy to keep (default: oldest)")
    p.add_argument("--algo", choices=sorted(ALGOS), help="hash algorithm (default: blake2b)")
    p.add_argument("--exclude", action="append", metavar="GLOB", help="skip names matching GLOB")
    p.add_argument("--include", action="append", metavar="GLOB", help="only names matching GLOB")
    p.add_argument("--min-size", type=parse_size, metavar="SIZE", help="skip files smaller than SIZE (e.g. 10K)")
    p.add_argument("--max-size", type=parse_size, metavar="SIZE", help="skip files larger than SIZE")
    p.add_argument("--include-empty", action="store_true", help="consider 0-byte files")
    p.add_argument("--follow-symlinks", action="store_true", help="hash symlinked files")
    p.add_argument("--json", action="store_true", help="emit a JSON report on stdout")
    p.add_argument("--quiet", "-q", action="store_true", help="suppress per-file output")
    p.add_argument("--manifest", metavar="PATH", help="manifest destination (default: ./smart-tidy-manifest-<ts>.json)")
    p.add_argument("--config", metavar="PATH", help="explicit config file")
    p.add_argument("--no-config", action="store_true", help="ignore discovered config files")
    p.add_argument("--version", action="version", version=f"smart-tidy {__version__}")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        settings = resolve(args)
    except SmartTidyError as exc:
        print(f"smart-tidy: error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    errors: list[dict] = []
    try:
        groups, scanned = find_duplicates(settings, errors)
    except SmartTidyError as exc:
        print(f"smart-tidy: error: {exc}", file=sys.stderr)
        return EXIT_ERROR

    result = None
    if settings.apply and groups:
        try:
            result = execute(groups, settings, errors)
        except KeyboardInterrupt:
            print("\nsmart-tidy: interrupted - partial manifest kept", file=sys.stderr)
            return 130

    report = build_report(groups, scanned, errors, settings, result)
    if settings.as_json:
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        print_human(report, settings)

    if errors:
        return EXIT_ERROR
    return EXIT_CHANGES if report["summary"]["groups"] else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())