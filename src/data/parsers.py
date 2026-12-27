"""Filename parsers for every dataset. Conventions were verified by listing all files.

- SOCOFing: ``<subject>__<M|F>_<Left|Right>_<thumb|index|middle|ring|little>_finger[_<CR|Obl|Zcut>].BMP``
  (all 55,270 files match); real prints in ``Real/``, altered in ``Altered/Altered-{Easy,Medium,Hard}/``.
- FVC2000 / FVC2002 / FVC2004 DBx_B: ``<finger>_<impression>.tif``, fingers 101-110, impressions 1-8.
  FVC2002/2004 are the test set; FVC2000 is extra training data.
- NIST SD 302 b + d: see Sd302Parser (main training data).
- Neurotechnology CrossMatch / UareU: see NeurotechParser (extra training data).
"""
import re
from abc import ABC, abstractmethod
from pathlib import Path

import pandas as pd


class FingerprintParser(ABC):
    """Turns a raw dataset folder into one row per image (``path`` relative to raw_root)."""

    pattern: re.Pattern

    def __init__(self, raw_root: str | Path):
        self.raw_root = Path(raw_root)

    @classmethod
    def match(cls, name: str) -> re.Match:
        m = cls.pattern.match(name)
        if m is None:
            raise ValueError(f"Not a {cls.__name__} filename: {name}")
        return m

    @classmethod
    @abstractmethod
    def parse_filename(cls, name: str) -> dict: ...

    @abstractmethod
    def scan(self) -> pd.DataFrame: ...

    def rel(self, p: Path) -> str:
        return p.relative_to(self.raw_root).as_posix()


class SocofingParser(FingerprintParser):
    pattern = re.compile(
        r"^(?P<subject>\d+)__(?P<gender>[MF])_(?P<hand>Left|Right)_"
        r"(?P<finger>thumb|index|middle|ring|little)_finger(?:_(?P<alteration>CR|Obl|Zcut))?\.BMP$"
    )
    level_dirs = {
        "Real": "Real",
        "Easy": "Altered/Altered-Easy",
        "Medium": "Altered/Altered-Medium",
        "Hard": "Altered/Altered-Hard",
    }

    @classmethod
    def parse_filename(cls, name: str) -> dict:
        m = cls.match(name)
        return {
            "subject_num": int(m["subject"]),
            "gender": m["gender"],
            "hand": m["hand"],
            "finger": m["finger"],
            "alteration": m["alteration"] or "none",
        }

    def scan(self) -> pd.DataFrame:
        """Columns: path, subject, gender, hand, finger, level, alteration, finger_id."""
        base = self.raw_root / "socofing" / "SOCOFing"
        rows = []
        for level, sub in self.level_dirs.items():
            for p in sorted((base / sub).glob("*.BMP")):
                info = self.parse_filename(p.name)
                if (level == "Real") != (info["alteration"] == "none"):
                    raise ValueError(f"Alteration/folder mismatch: {p}")
                subject = f"SC_{info['subject_num']:03d}"
                rows.append({
                    "path": self.rel(p),
                    "subject": subject,
                    "gender": info["gender"],
                    "hand": info["hand"],
                    "finger": info["finger"],
                    "level": level,
                    "alteration": info["alteration"],
                    "finger_id": f"{subject}_{info['hand']}_{info['finger']}",
                })
        return pd.DataFrame(rows)


class FvcParser(FingerprintParser):
    pattern = re.compile(r"^(?P<finger>\d{3})_(?P<impression>\d+)\.tif$")

    def __init__(self, raw_root, years=(2000, 2002, 2004), dbs=(1, 2, 3)):
        super().__init__(raw_root)
        self.years, self.dbs = years, dbs

    @classmethod
    def parse_filename(cls, name: str) -> dict:
        m = cls.match(name)
        return {"finger": int(m["finger"]), "impression": int(m["impression"])}

    def scan(self) -> pd.DataFrame:
        """Columns: path, db, finger, impression, finger_id."""
        rows = []
        for year in self.years:
            for db in self.dbs:
                db_name = f"FVC{year}_DB{db}"
                for p in sorted((self.raw_root / f"fvc{year}" / f"DB{db}_B").glob("*.tif")):
                    info = self.parse_filename(p.name)
                    rows.append({"path": self.rel(p), "db": db_name, **info,
                                 "finger_id": f"{db_name}_{info['finger']}"})
        return pd.DataFrame(rows)



class Sd302Parser(FingerprintParser):
    """NIST SD 302 single-finger images (verified on the released 302b + 302d archives).

    Filenames ``<subject:8d>_<device>_<ppi>_<capture>_<fgp:02d>.png`` under
    ``images/auxiliary/flat/<device>/<ppi>/plain/png/`` (302d) and ``images/baseline/<device>/<ppi>/<folder>/png/`` (302b). Finger positions 01-10 are
    right thumb..little, left thumb..little. Each finger was captured once per device, so repeat
    impressions come from different devices (plain, rolled and slap-segmented prints).
    Whole four-finger slaps (folder ``slap``, codes 13-15) are excluded; ``slap-segmented`` holds the
    single fingers cut from them.
    """

    pattern = re.compile(r"^(?P<subject>\d{8})_(?P<device>[A-Z])_(?P<ppi>\d+)_(?P<capture>[a-z]+)_(?P<fgp>\d{2})\.png$")
    folders = ("plain", "roll", "slap-segmented")

    def __init__(self, raw_root, ppi: int = 500):
        super().__init__(raw_root)
        self.ppi = ppi

    @classmethod
    def parse_filename(cls, name: str) -> dict:
        m = cls.match(name)
        return {"subject_num": int(m["subject"]), "device": m["device"], "ppi": int(m["ppi"]),
                "capture": m["capture"], "fgp": int(m["fgp"])}

    def scan(self) -> pd.DataFrame:
        """Columns: path, subject, device, capture, finger (FGP 1-10), finger_id."""
        rows = []
        for folder in self.folders:
            for p in sorted((self.raw_root / "sd302" / "images").glob(f"**/{self.ppi}/{folder}/png/*.png")):
                info = self.parse_filename(p.name)
                if not 1 <= info["fgp"] <= 10:
                    continue
                subject = f"SD_{info['subject_num']:08d}"
                rows.append({"path": self.rel(p), "subject": subject, "device": info["device"],
                             "capture": folder, "finger": info["fgp"],
                             "finger_id": f"{subject}_{info['fgp']:02d}"})
        return pd.DataFrame(rows)


class NeurotechParser(FingerprintParser):
    """Neurotechnology CrossMatch / UareU sample DBs (readme.txt): ``<person>_<finger>_<scan>.tif``.

    The same person ids appear in both databases; we treat them as the same people on two scanners,
    so a person is one subject across both and ``finger_id`` ignores the scanner (cross-scanner pairs
    of the same finger are genuine).
    """

    pattern = re.compile(r"^(?P<person>\d{3})_(?P<finger>\d+)_(?P<scan>\d+)\.tif$")
    dbs = {"CrossMatch": "CrossMatch_Sample_DB", "UareU": "UareU_sample_DB"}

    @classmethod
    def parse_filename(cls, name: str) -> dict:
        m = cls.match(name)
        return {"person": int(m["person"]), "finger": int(m["finger"]), "scan": int(m["scan"])}

    def scan(self) -> pd.DataFrame:
        """Columns: path, db (scanner), subject, finger, scan, finger_id."""
        rows = []
        for db, folder in self.dbs.items():
            for p in sorted((self.raw_root / "neurotech" / folder).glob("*.tif")):
                info = self.parse_filename(p.name)
                subject = f"NT_{info['person']:03d}"
                rows.append({"path": self.rel(p), "db": db, "subject": subject,
                             "finger": info["finger"], "scan": info["scan"],
                             "finger_id": f"{subject}_{info['finger']}"})
        return pd.DataFrame(rows)
