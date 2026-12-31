"""Versioned manifest and first-use downloader for the KIOS dashboard assets.

python -m backend.kios_sim.assets verify [--dir DIR]
python -m backend.kios_sim.assets fetch
python -m backend.kios_sim.assets make-manifest --version v1 [--dir DIR]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sqlite3
import tempfile
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlparse

import requests

from backend.kios_sim import schema as S

MANIFEST_PATH = S.PROJECT_ROOT / "config" / "kios_assets" / "manifest.json"
MANIFEST_SCHEMA = 1
SUPPORTED_VERSION = "v1"
REPOSITORY = "kesava-CG/DroneGuard---AI"
KNOWN = {S.DB_NAME: True, S.VIDEO_NAME: True, S.EVAL_DB_NAME: False}
CHUNK = 1 << 16
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
# Camera file names such as DJI_<14 digits> reveal the recording time.
RECORDING_ID = re.compile(r"DJI_\d{8,}|\d{14}_\d{4}", re.I)
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}
SIM_TABLES = {"meta", "provenance", "tracks", "observations", "zones", "grants", "assignments", "auth_checks",
              "stays", "events", "evidence", "sim_telemetry"}
EVAL_TABLES = {"gt_boxes", "gt_matches", "gt_tracks", "metrics", "audit", "event_comparison"}
MODIFICATIONS = ("Source JPEG frames were reconstructed and re-encoded as an H.264 MP4. The dashboard overlays "
                 "saved YOLO person and car detections, ByteTrack predicted IDs, confidence values, and movement "
                 "trails from the included prediction database. Playback assumes 24 FPS; the original capture "
                 "frame rate is unknown. Security events and telemetry are simulated.")

_LOCK = threading.Lock()
_VERIFIED: dict[tuple, bool] = {}


class AssetError(RuntimeError):
    """An asset or the manifest cannot be used."""


class IncompatibleAssetError(AssetError):
    """The asset belongs to a version this code does not support."""


class GatedError(AssetError):
    """The KIOS demo is closed while privacy approval or publication is outstanding."""


class _Retryable(AssetError):
    pass


@dataclass(frozen=True)
class Asset:
    filename: str
    version: str
    url: str
    size_bytes: int
    sha256: str
    required: bool


@dataclass
class Manifest:
    version: str
    release: dict
    compatibility: dict
    provenance: dict
    assets: list[Asset]

    @property
    def downloadable(self) -> bool:
        return self.release.get("status") == "published" and self.release.get("privacy_review") == "approved"


@dataclass
class Resolved:
    folder: Path
    source: str  # "local", "cache"
    available: set[str] = field(default_factory=set)
    downloaded: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def release_url(tag: str, filename: str, repo: str = REPOSITORY) -> str:
    return f"https://github.com/{repo}/releases/download/{tag}/{filename}"


def _need(cond, msg):
    if not cond:
        raise AssetError(f"Invalid asset manifest: {msg}")


def _url_ok(url: str) -> bool:
    u = urlparse(url)
    return bool(u.hostname) and (u.scheme == "https" or (u.scheme == "http" and u.hostname in LOOPBACK))


def load_manifest(path: Path = MANIFEST_PATH) -> Manifest:
    try:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AssetError(f"Cannot read asset manifest {Path(path).name}: {exc}") from exc
    _need(isinstance(raw, dict), "root must be an object")
    if raw.get("manifest_schema") != MANIFEST_SCHEMA:
        raise IncompatibleAssetError(f"Manifest schema {raw.get('manifest_schema')!r} is not supported "
                                     f"(expected {MANIFEST_SCHEMA}).")
    version = raw.get("asset_version")
    if version != SUPPORTED_VERSION:
        raise IncompatibleAssetError(f"Asset version {version!r} is incompatible with this application "
                                     f"(expected {SUPPORTED_VERSION!r}).")
    for k in ("release", "compatibility", "provenance"):
        _need(isinstance(raw.get(k), dict) and raw[k], f"'{k}' is missing")
    for k in ("sequence_id", "prediction_sha256", "fixtures_sha256", "policy_version", "frames"):
        _need(k in raw["compatibility"], f"compatibility.{k} is missing")
    _need(not RECORDING_ID.search(json.dumps(raw)), "contains an original recording identifier")
    _need(isinstance(raw.get("assets"), list), "'assets' must be a list")
    assets = []
    for a in raw["assets"]:
        _need(isinstance(a, dict), "asset entry must be an object")
        name = a.get("filename")
        _need(name in KNOWN, f"unexpected filename {name!r}")
        _need(all(x.filename != name for x in assets), f"duplicate {name}")
        if a.get("version") != version:
            raise IncompatibleAssetError(f"{name} has version {a.get('version')!r}, expected {version!r}.")
        _need(isinstance(a.get("url"), str) and _url_ok(a["url"]), f"{name}: url must be https")
        _need(isinstance(a.get("size_bytes"), int) and a["size_bytes"] > 0, f"{name}: bad size_bytes")
        _need(isinstance(a.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", a["sha256"]), f"{name}: bad sha256")
        _need(a.get("required") is KNOWN[name], f"{name}: required must be {KNOWN[name]}")
        _need(isinstance(a.get("provenance"), str) and a["provenance"], f"{name}: provenance is missing")
        assets.append(Asset(name, version, a["url"], a["size_bytes"], a["sha256"], a["required"]))
    missing = [n for n, req in KNOWN.items() if req and all(a.filename != n for a in assets)]
    _need(not missing, f"required assets not listed: {', '.join(missing)}")
    return Manifest(version, raw["release"], raw["compatibility"], raw["provenance"], assets)


# ------------------------------------------------------------------ validation
def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro&immutable=1", uri=True)


def check_content(name: str, path: Path, compat: dict) -> None:
    """Confirm that a checksum-verified file has the structure and lineage the app expects."""
    try:
        if name == S.VIDEO_NAME:
            from backend.kios_sim.media import inspect_mp4
            m = inspect_mp4(path)
            if m["frames"] != compat["frames"] or m["codec"] != "avc1":
                raise IncompatibleAssetError(f"{name}: expected {compat['frames']} H.264 frames, "
                                             f"found {m['frames']} ({m['codec']}).")
            return
        with closing(_ro(path)) as con:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            want = SIM_TABLES if name == S.DB_NAME else EVAL_TABLES
            if want - tables:
                raise IncompatibleAssetError(f"{name}: missing tables {', '.join(sorted(want - tables))}.")
            if name == S.DB_NAME:
                meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
                if RECORDING_ID.search(str(meta.get("sequence_id"))):
                    raise IncompatibleAssetError(f"{name}: contains an original recording identifier.")
                bad = [k for k in ("sequence_id", "prediction_sha256", "fixtures_sha256", "policy_version", "frames")
                       if meta.get(k) != compat[k]]
                if bad:
                    raise IncompatibleAssetError(f"{name}: incompatible {', '.join(bad)}.")
    except AssetError:
        raise
    except Exception as exc:
        raise IncompatibleAssetError(f"{name}: unreadable content ({type(exc).__name__}).") from exc


def problem(asset: Asset, path: Path, compat: dict) -> str | None:
    """Return why a file on disk is unusable, or None when it is valid."""
    path = Path(path)
    if not path.is_file():
        return "missing"
    st = path.stat()
    if st.st_size != asset.size_bytes:
        return f"size {st.st_size} bytes, expected {asset.size_bytes}"
    key = (str(path.resolve()), st.st_size, st.st_mtime_ns, asset.sha256, S.canonical(compat))
    if key in _VERIFIED:
        return None
    if S.sha256_file(path) != asset.sha256:
        return "SHA-256 mismatch"
    try:
        check_content(asset.filename, path, compat)
    except AssetError as exc:
        return str(exc)
    _VERIFIED[key] = True
    return None


# -------------------------------------------------------------------- download
def _attempt(asset: Asset, url: str, tmp: Path, compat: dict, timeout, deadline: float) -> None:
    h, got = hashlib.sha256(), 0
    try:
        with requests.get(url, stream=True, timeout=timeout, headers={"Accept-Encoding": "identity"}) as r:
            if r.status_code in RETRY_STATUS:
                raise _Retryable(f"server returned HTTP {r.status_code}")
            if r.status_code == 404:
                raise AssetError("not found on the server (HTTP 404); the release may not be published")
            if r.status_code != 200:
                raise AssetError(f"server returned HTTP {r.status_code}")
            if not _url_ok(r.url):
                raise AssetError("redirected to an insecure URL")
            length = r.headers.get("Content-Length")
            if length and length.isdigit() and int(length) != asset.size_bytes:
                raise AssetError(f"server reports {length} bytes, expected {asset.size_bytes}")
            with tmp.open("wb") as f:
                for chunk in r.iter_content(CHUNK):
                    got += len(chunk)
                    if got > asset.size_bytes:
                        raise AssetError(f"download exceeds the expected {asset.size_bytes} bytes")
                    if time.monotonic() > deadline:
                        raise _Retryable("download took too long")
                    h.update(chunk)
                    f.write(chunk)
                f.flush()
                os.fsync(f.fileno())
    except requests.Timeout as exc:
        raise _Retryable("connection timed out") from exc
    except requests.RequestException as exc:
        raise _Retryable(f"network error ({type(exc).__name__}) after {got} of {asset.size_bytes} bytes") from exc
    if got != asset.size_bytes:
        raise _Retryable(f"incomplete download ({got} of {asset.size_bytes} bytes)")
    if h.hexdigest() != asset.sha256:
        raise _Retryable("SHA-256 checksum mismatch")
    check_content(asset.filename, tmp, compat)


def download(asset: Asset, folder: Path, compat: dict, url: str | None = None, retries: int = 3,
             timeout=(10, 30), max_seconds: float = 300, backoff: float = 1.0) -> Path:
    url = url or asset.url
    if not _url_ok(url):
        raise AssetError(f"Cannot download {asset.filename}: URL must use https.")
    target = Path(folder) / asset.filename
    last = None
    for i in range(retries):
        fd, name = tempfile.mkstemp(prefix=f".{asset.filename}.", suffix=".part", dir=folder)
        os.close(fd)
        tmp = Path(name)
        try:
            _attempt(asset, url, tmp, compat, timeout, time.monotonic() + max_seconds)
            os.replace(tmp, target)
            return target
        except _Retryable as exc:
            last = exc
            if i + 1 < retries:
                time.sleep(backoff * 2 ** i)
        except AssetError as exc:
            raise type(exc)(f"Cannot download {asset.filename}: {exc}") from exc
        except OSError as exc:
            # Another process may have installed the same file first.
            if problem(asset, target, compat) is None:
                return target
            raise AssetError(f"Cannot save {asset.filename} in the asset directory: {exc.strerror or exc}") from exc
        finally:
            tmp.unlink(missing_ok=True)
    raise AssetError(f"Cannot download {asset.filename} after {retries} attempts: {last}.")


# ------------------------------------------------------------------ resolution
def cache_dir(version: str = SUPPORTED_VERSION) -> Path:
    custom = os.environ.get("KIOS_SIM_ASSETS", "").strip()
    folder = Path(custom).expanduser() if custom else Path(tempfile.gettempdir()) / "droneguard" / "kios_sim" / version
    folder = folder.resolve()
    if folder == S.PROJECT_ROOT or S.PROJECT_ROOT in folder.parents:
        raise AssetError("KIOS_SIM_ASSETS must point to a directory outside the project repository.")
    return folder


def _mirror() -> str | None:
    """Loopback-only mirror for deployment testing."""
    base = os.environ.get("KIOS_SIM_ASSET_MIRROR", "").strip()
    if not base:
        return None
    if urlparse(base).hostname not in LOOPBACK or not _url_ok(base):
        raise AssetError("KIOS_SIM_ASSET_MIRROR accepts only a loopback address.")
    return base.rstrip("/")


def require_released(manifest: Manifest) -> None:
    """Fail closed unless privacy approval and publication are both recorded."""
    if not manifest.downloadable:
        raise GatedError(f"Release {manifest.release.get('tag')} has not been published "
                         f"(privacy review: {manifest.release.get('privacy_review')}).")


def fetch(manifest: Manifest, folder: Path | None = None, **kw) -> Resolved:
    require_released(manifest)
    folder = Path(folder) if folder else cache_dir(manifest.version)
    mirror = _mirror()
    res = Resolved(folder, "cache")
    with _LOCK:
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise AssetError(f"Cannot create the asset directory: {exc.strerror or exc}") from exc
        for a in sorted(manifest.assets, key=lambda a: not a.required):
            why = problem(a, folder / a.filename, manifest.compatibility)
            if why is None:
                res.available.add(a.filename)
                continue
            try:
                download(a, folder, manifest.compatibility, f"{mirror}/{a.filename}" if mirror else None, **kw)
                res.available.add(a.filename)
                res.downloaded.append(a.filename)
            except AssetError as exc:
                if a.required:
                    raise
                res.warnings.append(str(exc))
    return res


def use_local(manifest: Manifest, folder: Path) -> Resolved:
    res = Resolved(Path(folder), "local")
    for a in manifest.assets:
        why = problem(a, res.folder / a.filename, manifest.compatibility)
        if why is None:
            res.available.add(a.filename)
        elif a.required:
            raise IncompatibleAssetError(f"Local {a.filename} does not match manifest {manifest.version} ({why}). "
                                         "Regenerate the manifest or set KIOS_SIM_MODE=deploy.")
        elif why != "missing":
            res.warnings.append(f"Local {a.filename} ignored ({why}).")
    return res


def access(manifest: Manifest) -> str:
    """Return public for a published release, bundled for approved packaged assets, or closed."""
    if manifest.downloadable:
        return "public"
    if (manifest.release.get("status") == "approved_for_submission"
            and manifest.release.get("privacy_review") == "approved"):
        return "bundled"
    from backend.release_gate import local_preview
    return "preview" if local_preview("kios") else "closed"


def resolve(manifest_path: Path | None = None, local: Path | None = None) -> Resolved:
    """Pick verified assets: explicit cache, then a matching local build, then the release download."""
    manifest = load_manifest(manifest_path or MANIFEST_PATH)
    local = Path(local or S.OUTPUT_DIR)
    state = access(manifest)
    if state in ("preview", "bundled"):
        return use_local(manifest, local)
    require_released(manifest)
    mode = os.environ.get("KIOS_SIM_MODE", "auto").strip().lower() or "auto"
    if mode not in ("auto", "local", "deploy"):
        raise AssetError(f"Unknown KIOS_SIM_MODE {mode!r}; use auto, local or deploy.")
    if mode == "local":
        return use_local(manifest, local)
    if mode == "auto" and not os.environ.get("KIOS_SIM_ASSETS", "").strip() and (Path(local) / S.DB_NAME).is_file():
        return use_local(manifest, local)
    return fetch(manifest)


# -------------------------------------------------------------------- manifest
def make_manifest(folder: Path, version: str = SUPPORTED_VERSION) -> dict:
    folder = Path(folder)
    with closing(_ro(folder / S.DB_NAME)) as con:
        meta = {k: json.loads(v) for k, v in con.execute("SELECT key, value FROM meta")}
    if RECORDING_ID.search(str(meta.get("sequence_id"))):
        raise AssetError("Refusing to write a manifest for a database with an original recording identifier.")
    tag = f"kios-sim-{version}"
    notes = {
        S.DB_NAME: "Model predictions (YOLO11n + ByteTrack) on KIOS footage, with fictional zones, fixtures, "
                   "simulated telemetry and simulated events. Contains no ground truth.",
        S.VIDEO_NAME: "Real KIOS footage re-encoded as H.264 without overlays.",
        S.EVAL_DB_NAME: "Converted KIOS ground-truth annotations and evaluation metrics. Evaluation only.",
    }
    att = S.ATTRIBUTION
    return {
        "manifest_schema": MANIFEST_SCHEMA,
        "asset_version": version,
        "release": {"repository": REPOSITORY, "tag": tag, "status": "unpublished", "privacy_review": "pending"},
        "compatibility": {k: meta[k] for k in ("sequence_id", "prediction_sha256", "fixtures_sha256",
                                               "policy_version", "frames")},
        "provenance": {"title": att["title"], "creators": att["creators"], "publisher": att["publisher"],
                       "doi": att["doi"], "source_url": att["url"], "license": att["license"],
                       "license_url": att["license_url"], "citation": att["citation"],
                       "source_archive": "40m-random-walking.zip", "source_clip": S.SEQUENCE_ID,
                       "modifications": MODIFICATIONS,
                       "disclaimer": "Provided as-is under CC BY 4.0. The creators do not endorse this project."},
        "assets": [{"filename": n, "version": version, "url": release_url(tag, n),
                    "size_bytes": (folder / n).stat().st_size, "sha256": S.sha256_file(folder / n),
                    "required": req, "provenance": notes[n]}
                   for n, req in KNOWN.items() if req or (folder / n).is_file()],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("verify", "fetch", "make-manifest"))
    ap.add_argument("--dir", type=Path, default=S.OUTPUT_DIR)
    ap.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    ap.add_argument("--version", default=SUPPORTED_VERSION)
    args = ap.parse_args(argv)
    try:
        if args.command == "make-manifest":
            args.manifest.parent.mkdir(parents=True, exist_ok=True)
            args.manifest.write_text(json.dumps(make_manifest(args.dir, args.version), indent=2) + "\n",
                                     encoding="utf-8", newline="\n")
            print(f"Wrote {args.manifest}")
        elif args.command == "fetch":
            r = fetch(load_manifest(args.manifest))
            print(json.dumps({"folder": str(r.folder), "available": sorted(r.available),
                              "downloaded": r.downloaded, "warnings": r.warnings}, indent=2))
        else:
            m = load_manifest(args.manifest)
            bad = 0
            for a in m.assets:
                why = problem(a, args.dir / a.filename, m.compatibility)
                bad += bool(why) and (a.required or why != "missing")
                print(f"{a.filename}: {why or 'ok'}")
            return 1 if bad else 0
    except AssetError as exc:
        print(f"error: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
