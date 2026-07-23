#!/usr/bin/env python3
"""
Unified benchmark downloader for DREAMPlace.

Auto-downloadable suites (verified working URLs):
  ispd2005  - ISPD 2005 placement contest (Bookshelf, adaptec/bigblue)
  ispd2015  - ISPD 2015 placement contest (LEF/DEF, mgc_*)
  ispd2019  - ISPD 2019 placement contest (LEF/DEF, ispd19_test1..10)

Manual suites (no public tarball; inject a local archive with
--local-archive, and see the matching .md description file under
benchmarks/ for where to obtain the data):
  iccad2014 - ICCAD 2014 CAD contest, incremental timing-driven placement
              circuits: b19, leon2, leon3mp, mgc_edit_dist,
              mgc_matrix_mult, netcard, vga_lcd
  dac2012   - DAC 2012 routability-driven placement contest (superblue*)

Usage:
  python benchmarks/download_benchmarks.py --all
  python benchmarks/download_benchmarks.py --suite ispd2005 ispd2019
  python benchmarks/download_benchmarks.py --list
  python benchmarks/download_benchmarks.py --suite iccad2014 \
      --local-archive iccad2014=/path/to/iccad2014.tar.xz
  python benchmarks/download_benchmarks.py --all --force
"""

import argparse
import os
import sys
import tarfile
import time
import urllib.request
from typing import Dict, List, Optional

BENCH_DIR = os.path.dirname(os.path.abspath(__file__))
USER_AGENT = "DREAMPlace-benchmark-downloader/1.0"


# --- Suite registry ---
# marker: path (relative to BENCH_DIR) used to decide whether the suite is
#         already extracted. If it exists, the suite is skipped unless --force.
SUITES: Dict[str, Dict] = {
    "ispd2005": {
        "auto": True,
        "urls": ["https://www.cerc.utexas.edu/~zixuan/ispd2005dp.tar.xz"],
        "extract_into": BENCH_DIR,  # tarball root contains ispd2005/
        "marker": "ispd2005/adaptec1/adaptec1.aux",
        "circuits": [
            "adaptec1", "adaptec2", "adaptec3", "adaptec4",
            "bigblue1", "bigblue2", "bigblue3", "bigblue4",
        ],
        "note": "ISPD 2005 placement contest (Bookshelf format).",
    },
    "ispd2015": {
        "auto": True,
        "urls": ["https://www.cerc.utexas.edu/~zixuan/ispd2015dp.tar.xz"],
        "extract_into": BENCH_DIR,  # tarball root contains ispd2015/
        "marker": "ispd2015/mgc_des_perf_1/floorplan.def",
        "circuits": [
            "mgc_des_perf_1", "mgc_des_perf_a", "mgc_des_perf_b",
            "mgc_edit_dist_a", "mgc_fft_1", "mgc_fft_2", "mgc_fft_a",
            "mgc_fft_b", "mgc_matrix_mult_1", "mgc_matrix_mult_2",
            "mgc_matrix_mult_a", "mgc_matrix_mult_b", "mgc_matrix_mult_c",
            "mgc_pci_bridge32_a", "mgc_pci_bridge32_b", "mgc_superblue11_a",
            "mgc_superblue12", "mgc_superblue14", "mgc_superblue16_a",
            "mgc_superblue19",
        ],
        "note": "ISPD 2015 placement contest (LEF/DEF format).",
    },
    "ispd2019": {
        "auto": True,
        "urls": [
            f"http://www.ispd.cc/contests/19/benchmarks/ispd19_test{i}.tgz"
            for i in range(1, 11)
        ],
        "extract_into": os.path.join(BENCH_DIR, "ispd2019"),
        "marker": "ispd2019/ispd19_test1/ispd19_test1.input.def",
        "circuits": [f"ispd19_test{i}" for i in range(1, 11)],
        "note": "ISPD 2019 placement contest (LEF/DEF format).",
    },
    "iccad2014": {
        "auto": False,
        "doc": "iccad2014.md",
        "extract_into": BENCH_DIR,  # archive expected to contain iccad2014/
        "marker": "iccad2014/b19/b19.def",
        "circuits": [
            "b19", "leon2", "leon3mp", "mgc_edit_dist",
            "mgc_matrix_mult", "netcard", "vga_lcd",
        ],
        "note": "ICCAD 2014 CAD contest, incremental timing-driven placement.",
    },
    "dac2012": {
        "auto": False,
        "doc": "dac2012.md",
        "extract_into": BENCH_DIR,  # archive expected to contain dac2012/
        "marker": "dac2012/superblue11/superblue11.aux",
        "circuits": [
            f"superblue{n}" for n in
            (1, 2, 3, 5, 6, 7, 9, 11, 12, 14, 16, 18, 19)
        ],
        "note": "DAC 2012 routability-driven placement contest (superblue*).",
    },
}


def _human(n: int) -> str:
    f = float(n)
    for unit in ("B", "KB", "MB", "GB"):
        if f < 1024:
            return f"{f:.1f} {unit}"
        f /= 1024
    return f"{f:.1f} TB"


def _download(url: str, dest: str, retries: int = 3) -> None:
    """Download `url` to `dest` with a simple progress indicator."""
    tmp = dest + ".part"
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = int(resp.headers.get("Content-Length", 0))
                done = 0
                chunk = 1 << 16
                t0 = time.time()
                with open(tmp, "wb") as f:
                    while True:
                        buf = resp.read(chunk)
                        if not buf:
                            break
                        f.write(buf)
                        done += len(buf)
                        if total:
                            pct = done * 100 / total
                            sys.stdout.write(
                                f"\r  {url.rsplit('/', 1)[-1]}: "
                                f"{_human(done)}/{_human(total)} "
                                f"({pct:5.1f}%) "
                                f"@ {_human(int(done / max(1, time.time() - t0)))}/s   "
                            )
                        else:
                            sys.stdout.write(
                                f"\r  {url.rsplit('/', 1)[-1]}: {_human(done)}   "
                            )
                        sys.stdout.flush()
            sys.stdout.write("\n")
            os.replace(tmp, dest)
            return
        except Exception as e:
            if tmp and os.path.exists(tmp):
                os.remove(tmp)
            if attempt == retries:
                raise
            print(f"  retry {attempt}/{retries} after error: {e}")
            time.sleep(2 * attempt)


def _extract(path: str, dest_dir: str) -> None:
    """Extract a (possibly compressed) tarball using stdlib tarfile."""
    os.makedirs(dest_dir, exist_ok=True)
    with tarfile.open(path, "r:*") as tar:
        tar.extractall(dest_dir)


def _marker_present(suite: Dict) -> bool:
    return os.path.exists(os.path.join(BENCH_DIR, suite["marker"]))


def download_auto_suite(name: str, force: bool = False) -> bool:
    suite = SUITES[name]
    if _marker_present(suite) and not force:
        print(f"[{name}] already present, skipping (use --force to redo).")
        return True

    print(f"[{name}] {suite['note']}")
    extract_into = suite["extract_into"]
    for url in suite["urls"]:
        fname = url.rsplit("/", 1)[-1]
        dest = os.path.join(BENCH_DIR, fname)
        print(f"[{name}] downloading {url}")
        _download(url, dest)
        print(f"[{name}] extracting {fname} -> {os.path.relpath(extract_into, BENCH_DIR) or '.'}")
        _extract(dest, extract_into)
        os.remove(dest)
    ok = _marker_present(suite)
    print(f"[{name}] {'OK' if ok else 'WARNING: marker not found after extraction'}")
    return ok


def extract_local_suite(name: str, archive: str, force: bool = False) -> bool:
    suite = SUITES[name]
    if _marker_present(suite) and not force:
        print(f"[{name}] already present, skipping (use --force to redo).")
        return True
    if not os.path.isfile(archive):
        print(f"[{name}] ERROR: local archive not found: {archive}")
        return False
    print(f"[{name}] {suite['note']}")
    print(f"[{name}] extracting {archive} -> "
          f"{os.path.relpath(suite['extract_into'], BENCH_DIR) or '.'}")
    _extract(archive, suite["extract_into"])
    ok = _marker_present(suite)
    print(f"[{name}] {'OK' if ok else 'WARNING: marker not found after extraction'}")
    return ok


def manual_hint(name: str) -> None:
    suite = SUITES[name]
    doc = os.path.join(BENCH_DIR, suite["doc"])
    print(f"[{name}] {suite['note']}")
    print(f"[{name}] No public auto-download URL. Expected circuits: "
          f"{', '.join(suite['circuits'])}")
    print(f"[{name}] See benchmarks/{suite['doc']} for where to obtain the data.")
    if os.path.exists(doc):
        with open(doc) as f:
            print("    " + f.read().strip().replace("\n", "\n    "))
    print(f"[{name}] Once you have an archive, run:")
    print(f"    python benchmarks/download_benchmarks.py "
          f"--suite {name} --local-archive {name}=/path/to/{name}.tar.xz")


def cmd_list() -> int:
    print(f"{'suite':<10} {'mode':<8} {'state':<10} circuits")
    print("-" * 70)
    for name, suite in SUITES.items():
        state = "present" if _marker_present(suite) else "missing"
        mode = "auto" if suite["auto"] else "manual"
        print(f"{name:<10} {mode:<8} {state:<10} "
              f"{len(suite['circuits'])} circuits")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download DREAMPlace benchmark suites.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Available suites: " + ", ".join(SUITES.keys()),
    )
    parser.add_argument("--suite", nargs="+", choices=list(SUITES.keys()),
                        help="Which suite(s) to fetch.")
    parser.add_argument("--all", action="store_true",
                        help="Fetch all auto-downloadable suites.")
    parser.add_argument("--list", action="store_true",
                        help="List suites and their local state, then exit.")
    parser.add_argument("--force", action="store_true",
                        help="Re-download/extract even if marker already present.")
    parser.add_argument("--local-archive", action="append", default=[],
                        metavar="SUITE=PATH",
                        help="Inject a locally-obtained archive for a manual "
                             "suite (e.g. iccad2014=/path/a.tar.xz). "
                             "Repeatable.")
    args = parser.parse_args(argv)

    if args.list:
        return cmd_list()

    if not args.suite and not args.all and not args.local_archive:
        parser.error("no action requested (use --all, --suite, --list, "
                     "or --local-archive)")

    local_archives: Dict[str, str] = {}
    for item in args.local_archive:
        if "=" not in item:
            parser.error(f"--local-archive must be SUITE=PATH, got: {item}")
        sname, spath = item.split("=", 1)
        if sname not in SUITES:
            parser.error(f"unknown suite in --local-archive: {sname}")
        local_archives[sname.strip()] = spath.strip()

    suites = args.suite or []
    if args.all:
        suites = [n for n, s in SUITES.items() if s["auto"]]

    rc = 0
    for name in suites:
        suite = SUITES[name]
        if name in local_archives:
            ok = extract_local_suite(name, local_archives[name], args.force)
        elif suite["auto"]:
            ok = download_auto_suite(name, args.force)
        else:
            manual_hint(name)
            ok = False
            rc = 1
        if not ok and suite["auto"]:
            rc = 1

    # Inject local archives for suites not already handled via --suite.
    for name, path in local_archives.items():
        if name in suites:
            continue
        if not extract_local_suite(name, path, args.force):
            rc = 1

    return rc


if __name__ == "__main__":
    sys.exit(main())
