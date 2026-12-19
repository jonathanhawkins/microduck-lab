"""Figurobot FR-R1 — a 0.62 m, 1.36 kg, 27-joint humanoid. The SMALL one.

    uv run fetch-robot figurobot     # MJCF + URDF + 30 meshes + the licence

[Figurobot](https://github.com/Figurobot/figurobot_description) publishes a
URDF, a MuJoCo MJCF and, in `robots/FR-R1/README.md`, the numbers a trainer
needs and a stranger's model usually withholds: the joint order, the joint
limits, a default standing pose, per-joint kp / kd / armature / friction, and
for every motor BOTH its maximum torque and its no-load speed. Those last two
are the endpoints of a DC motor's speed-torque line, which is the lesson
`robots/asimov_motor` cost the Asimov work a whole session to learn: a torque
limit with no speed term is a robot that is unlimited once it is moving.

**There is no shipped policy**, so unlike Asimov 1 there is no observation
layout to mirror and no "run THEIR policy in OUR env" check available. The
observation this repo trains on is ours (`robots/figurobot_walk.OBS_*`), and it
is built ONLY from what the robot can sense — the IMU the MJCF declares and the
joint encoders — so nothing here needs re-plumbing to be deployable in shape.

**Licence: Apache-2.0**, the same as this repo. Vendoring would be legal; it is
still FETCHED, because that is the convention every other stranger's body here
follows (`AGENTS.md`: "a new robot is fetched, never vendored, at a pinned
sha"), and a 34 MB mesh set in git is a cost every clone pays forever. The
LICENSE travels into the cache and `fetch` prints it.

**The meshes are Git LFS objects.** A plain `raw.githubusercontent.com` read
of an `.STL` at the pinned sha returns the 130-byte LFS POINTER, which MuJoCo
then fails to parse as a mesh three layers down. So the bytes come from
`media.githubusercontent.com` and each is checked against the sha256 the
pointer itself publishes (`oid sha256:`), pinned below. That is a STRONGER
check than Asimov's listing-time git blob sha1: the expected hashes live in
this file, so neither a moved branch nor a captive portal nor a compromised
listing can change what is accepted.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[3]       # microduck_local/

#: `feat(FR-R1): add URDF, MJCF, meshes and documentation` + the bilingual
#: README pass (2026-12, HEAD when this body was added). The README at this
#: sha is the source of every gain, limit and default in `figurobot_walk`.
REPO = "Figurobot/figurobot_description"
FIGUROBOT_SHA = "396383ba58f9a6c4532922c023bce26d6a616b64"

BODY_ID = "figurobot"
MODEL = "FR-R1"
RAW_BASE = f"https://raw.githubusercontent.com/{REPO}/{FIGUROBOT_SHA}"
LFS_BASE = f"https://media.githubusercontent.com/media/{REPO}/{FIGUROBOT_SHA}"

CACHE_DIR = Path(os.environ.get("MICRODUCK_FIGUROBOT_DIR")
                 or _ROOT / ".cache" / "figurobot")
DOWNLOAD_TIMEOUT_S = 120.0

ROBOT_XML_REL = f"robots/{MODEL}/mjcf/{MODEL}.xml"
URDF_REL = f"robots/{MODEL}/urdf/{MODEL}.urdf"
README_REL = f"robots/{MODEL}/README.md"
LICENCE_REL = "LICENSE"

#: Every file, `{path in the repo (and the cache): (sha256, size)}`. The text
#: files' hashes are of their bytes at the pinned sha; the meshes' are the
#: `oid sha256:` their LFS pointers publish at that sha. Read off a clone, not
#: typed: regenerate from one if the sha moves, never edit a line by hand.
PINNED: dict[str, tuple[str, int]] = {
    "LICENSE": ("c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4", 11357),
    "robots/FR-R1/README.md": ("c94204afc72f2e4d6dd4dae26d6ad56f7738a73443a6f1a5060fe444a56bba2f", 18193),
    "robots/FR-R1/mjcf/FR-R1.xml": ("29611eb34ebe0fce90ced5a581e77c7747d02b191d6cf7125c8cba4696df5cc0", 27866),
    "robots/FR-R1/urdf/FR-R1.urdf": ("ff0aae7eeb57c7eac77617d51baf3eaff4ddeb60b7cc3ce841d5a22c393b937d", 32431),
    "robots/FR-R1/meshes/base_link.STL": ("082ce100c9018faa781497bcc0244c5bcb6f5ed9b06dbc9070aea95664ddf879", 2267784),
    "robots/FR-R1/meshes/chest_pitch_link.STL": ("6f85914790b782919a52a4ccecf61ebb419c9fc2045bc4f9f0fe470fd91484ed", 2932184),
    "robots/FR-R1/meshes/chest_roll_link.STL": ("00d6bad6bec1383d7833ecaa9dfb62eacbb7412970433960d05a915460cde9d9", 749634),
    "robots/FR-R1/meshes/head_pitch_link.STL": ("cd8faebfe34cc4fdfe5b6c0edee549e5dff2467fd0f11501100514720ddea305", 2722784),
    "robots/FR-R1/meshes/head_yaw_link.STL": ("8ed237f0eade016e6f434652d6738a3667ebda4a0fbd65e53f78265327be173a", 958984),
    "robots/FR-R1/meshes/l_ankle_pitch_link.STL": ("32488b0069e15b167c6602886b07bb6d4b3a9e919d67f2e95e83c420bc3fc590", 131484),
    "robots/FR-R1/meshes/l_ankle_roll_link.STL": ("4fd7e3498c8281093a5ca15ceb541ed2fc19770a132598d08bf94f0888bc757e", 1094284),
    "robots/FR-R1/meshes/l_elbow_pitch_link.STL": ("ac85146d322171b9a1bdb51eb248ea809259f78f61fea5d44c7c1200b32956fd", 1699584),
    "robots/FR-R1/meshes/l_hip_pitch_link.STL": ("679c9b1864116cddb7d9e9209bd64e11a1caeffbb53d0da628f79e3196867f30", 232384),
    "robots/FR-R1/meshes/l_hip_roll_link.STL": ("b94fc1557f4e36728981fce03802e0b33ad28cbb9dec71c9cc1122ebe4c1f047", 2374984),
    "robots/FR-R1/meshes/l_hip_yaw_link.STL": ("2fdead6d5f45e42b10d29cdb622756b6866dcb96ca55e8a49a7aea11b7e1b0c9", 339184),
    "robots/FR-R1/meshes/l_knee_pitch_link.STL": ("f2c4a6a6d1b83390ee6d09ff9fe42d438e216412879e4ca682353e6de1fdf138", 2064084),
    "robots/FR-R1/meshes/l_shoulder_pitch_link.STL": ("1db7cf5c738a7359228f7b9af3f4bd51ff1ed34bbfa2e85b68552d5dcc3b6e70", 433484),
    "robots/FR-R1/meshes/l_shoulder_roll_link.STL": ("a5e5f2484a1699ce9fce3816d50080700e1a4b6dac71a49488dd6e4fd1659d38", 2100534),
    "robots/FR-R1/meshes/l_sole_hull.STL": ("32ded5b910e8ce2e3f41f8b1b7b33b8fd431e0dd39d41f92c9d00db451d63323", 4684),
    "robots/FR-R1/meshes/l_upper_arm_yaw_link.STL": ("71665e9e29d8ad3ba7dd563b3244320c641c17f5512c954de84b704ff816f93c", 660884),
    "robots/FR-R1/meshes/l_wrist_roll_link.STL": ("2623f23111e370dffa2464bb04e526a6cbb15599e5162b26deb16dd763a6ac50", 956684),
    "robots/FR-R1/meshes/r_ankle_pitch_link.STL": ("7ff23449c8cd97ccf41fee23d13b479e0b60d7de8ef8c390069a1c8f58f37cfd", 131484),
    "robots/FR-R1/meshes/r_ankle_roll_link.STL": ("d17cc2e62f1512aec5b9973567f2e3a1f6c0b5b1d967047f3d8ee618e8f08146", 1098784),
    "robots/FR-R1/meshes/r_elbow_pitch_link.STL": ("c2a97e036169267e2fcf81d62e530a67ace6d6b3bce67ce630a47403eaa81892", 1699584),
    "robots/FR-R1/meshes/r_hip_pitch_link.STL": ("017f403bf1c50cdf26ce0d2e940ca6ee1eb4888fae0ab2c4e2d294f422d51cc9", 232384),
    "robots/FR-R1/meshes/r_hip_roll_link.STL": ("5e638731f5c9c26c1415abf1a499402422ff816e2eb2a0db4f768a0120953253", 2358284),
    "robots/FR-R1/meshes/r_hip_yaw_link.STL": ("9a53cbb2b09b41b713e922fe27b3c406a292d52a2bb1ada37aa879849f48acf9", 339184),
    "robots/FR-R1/meshes/r_knee_pitch_link.STL": ("a0cf0a04535b2c57844f115a2c3c4fe1e7f807d0bf29aea7aa3a99bedb0a75ce", 2064084),
    "robots/FR-R1/meshes/r_shoulder_pitch_link.STL": ("4db9f782f64381e98e796eb3fc2626af18aed97f4ef8b81b672285ba52aa22b9", 432634),
    "robots/FR-R1/meshes/r_shoulder_roll_link.STL": ("b1af2dd2a6bc2e1288bda8c81d77899449020a9e0efeb9ebd61db031280b5074", 2100534),
    "robots/FR-R1/meshes/r_sole_hull.STL": ("c914c34abe967d80125048cd9d3048098d2c7e18dbaf4889d2666f5a7b9c54eb", 4684),
    "robots/FR-R1/meshes/r_upper_arm_yaw_link.STL": ("338ee100a124a874d748ab9fc58cb3585e564a5b13cd21bbbd59c3a70e9a5b95", 656984),
    "robots/FR-R1/meshes/r_wrist_roll_link.STL": ("a8e7213c05683663290ef19c3874894aaacfea275fa41eb9f1fe5d789638f6b0", 957584),
    "robots/FR-R1/meshes/waist_yaw_link.STL": ("30e9c1acfe4e08531019d4c3d7a20c9fd759233c0b6b6e0e453a6dd6f1196a06", 252584),
}


def _is_lfs(rel: str) -> bool:
    """`.gitattributes` at the pinned sha puts every *.STL in LFS."""
    return rel.lower().endswith(".stl")


# --------------------------------------------------------------- the paths

def cache_dir() -> Path:
    return CACHE_DIR


def manifest_path(dest: Path | None = None) -> Path:
    return (dest or CACHE_DIR) / "body.json"


def xml_path(dest: Path | None = None) -> Path:
    return (dest or CACHE_DIR) / ROBOT_XML_REL


def urdf_path(dest: Path | None = None) -> Path:
    """Downloaded and unused here — MuJoCo reads the MJCF, which the vendor
    generated FROM this URDF (the MJCF's own header comment says so)."""
    return (dest or CACHE_DIR) / URDF_REL


def read_manifest(dest: Path | None = None) -> dict[str, Any] | None:
    p = manifest_path(dest)
    if not p.is_file():
        return None
    try:
        man = json.loads(p.read_text())
    except (OSError, ValueError):
        return None
    return man if isinstance(man, dict) else None


def ready(dest: Path | None = None) -> bool:
    """Presence against the manifest, not a re-hash — asked on every
    registry build (`robots/asimov.ready`'s reason)."""
    man = read_manifest(dest)
    if not man or man.get("sha") != FIGUROBOT_SHA:
        return False
    d = dest or CACHE_DIR
    return all((d / rel).is_file() for rel in PINNED)


def setup_hint() -> str:
    return f"uv run fetch-robot {BODY_ID}"


def require_figurobot(dest: Path | None = None) -> Path:
    if not ready(dest):
        raise RuntimeError(
            f"Figurobot {MODEL}'s model is not downloaded — run "
            f"`{setup_hint()}` (~34 MB from {REPO} at {FIGUROBOT_SHA[:12]})")
    return dest or CACHE_DIR


# ----------------------------------------------------------- the download

def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _get(url: str) -> bytes:
    """One HTTP GET — the seam the tests replace."""
    req = urllib.request.Request(
        url, headers={"User-Agent": "microduck-local/fetch-robot"})
    with urllib.request.urlopen(req, timeout=DOWNLOAD_TIMEOUT_S) as r:
        return r.read()


def url_for(rel: str) -> str:
    return f"{LFS_BASE if _is_lfs(rel) else RAW_BASE}/{rel}"


def verify(rel: str, data: bytes) -> None:
    """Refuse anything that is not the pinned bytes — and name the commonest
    wrong answer, an LFS pointer, rather than reporting a bare hash."""
    want, size = PINNED[rel]
    got = _sha256_bytes(data)
    if got == want and len(data) == size:
        return
    if data.startswith(b"version https://git-lfs"):
        raise RuntimeError(
            f"{rel}: got the Git LFS POINTER, not the mesh — it was read from "
            "a host that does not resolve LFS (raw.githubusercontent.com); "
            "media.githubusercontent.com does")
    raise RuntimeError(
        f"{rel} from {REPO} {FIGUROBOT_SHA[:12]} hashes {got[:12]} "
        f"({len(data)} B), pinned {want[:12]} ({size} B) — refusing it")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(tmp, path)


def licence_lines(dest: Path | None = None) -> tuple[str, ...]:
    p = (dest or CACHE_DIR) / LICENCE_REL
    if not p.is_file():
        return ()
    for line in p.read_text(errors="replace").splitlines():
        if line.strip():
            return (f"{LICENCE_REL}: {line.strip()}",)
    return ()


def fetch(dest: Path | None = None) -> Path:
    """Download every pinned file, verify it, atomically put it in place.

    Idempotent: a file already present with the pinned sha256 costs nothing.
    """
    d = dest or CACHE_DIR
    fresh = nbytes = 0
    for rel, (want, _size) in sorted(PINNED.items()):
        out = d / rel
        if out.is_file() and _sha256(out) == want:
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(f".{out.name}.{os.getpid()}.part")
        print(f"[figurobot] {rel}")
        try:
            data = _get(url_for(rel))
            verify(rel, data)
            tmp.write_bytes(data)
            os.replace(tmp, out)
        finally:
            tmp.unlink(missing_ok=True)
        fresh += 1
        nbytes += len(data)
    _write_json(manifest_path(dest), {
        "id": BODY_ID, "repo": REPO, "sha": FIGUROBOT_SHA, "model": MODEL,
        "files": sorted([rel, sha] for rel, (sha, _n) in PINNED.items()),
        "robot_xml": ROBOT_XML_REL, "urdf": URDF_REL,
        "licences": list(licence_lines(dest)),
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    print(f"[figurobot] {fresh} file(s) downloaded ({nbytes / 1e6:.1f} MB), "
          f"{len(PINNED) - fresh} already verified — {d}")
    for line in licence_lines(dest):
        print(f"[figurobot] {line}")
    return d


# --------------------------------------------------------------- the body

def joint_groups(names) -> tuple[str, ...]:
    """One 🎬-panel label PER JOINT, derived from the `l_`/`r_` names; an
    unrecognised joint raises rather than mislabelling a slider."""
    out: list[str] = []
    for n in names:
        side = "left" if n.startswith("l_") else "right" if n.startswith("r_") else ""
        if any(k in n for k in ("hip", "knee", "ankle")):
            part = "leg"
        elif any(k in n for k in ("shoulder", "elbow", "wrist", "upper_arm")):
            part = "arm"
        elif "waist" in n or "chest" in n:
            side, part = "", "torso"
        elif "head" in n:
            side, part = "", "head"
        else:
            raise RuntimeError(
                f"{BODY_ID}: no panel group for joint {n!r} — a revision of "
                f"{REPO} added a limb this does not know")
        out.append(f"{side} {part}".strip())
    return tuple(out)


class _LazyFigurobot:
    """`FIGUROBOT` without compiling anything at import — `_LazyAsimov`'s
    pattern, and for the same reason: `fetch-robot` with no arguments asks an
    unfetched body `ready()`."""

    __slots__ = ("id", "title", "noun", "kind", "default_task")

    def __init__(self) -> None:
        self.id = BODY_ID
        self.title = "Figurobot FR-R1"
        self.noun = "Figurobot"
        self.kind = "legged"
        self.default_task = "getup"

    def ready(self) -> bool:
        return ready()

    def fetch(self) -> Path:
        return fetch()

    def setup_hint(self) -> str:
        return setup_hint()

    def _resolve(self):
        if not ready():
            raise FileNotFoundError(
                f"Figurobot is not fetched — run `{setup_hint()}`")
        from . import figurobot_walk
        return figurobot_walk.spec()

    def __getattr__(self, item):
        if item.startswith("__"):
            raise AttributeError(item)
        return getattr(self._resolve(), item)

    def __repr__(self) -> str:
        return f"LazyBody(id={BODY_ID!r}, {'fetched' if ready() else 'not fetched'})"


FIGUROBOT = _LazyFigurobot()
