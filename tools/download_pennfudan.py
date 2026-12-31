"""Download the Penn-Fudan pedestrian dataset (same data as Tutorial 8) into data/PennFudanPed.

Run:  python tools/download_pennfudan.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://www.cis.upenn.edu/~jshi/ped_html/PennFudanPed.zip"
DATA = Path(__file__).resolve().parents[1] / "data"

if __name__ == "__main__":
    if (DATA / "PennFudanPed" / "PNGImages").exists():
        sys.exit("data/PennFudanPed already exists")
    print("downloading", URL)
    with urllib.request.urlopen(URL) as r:
        zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA)
    print("done:", len(list((DATA / "PennFudanPed" / "PNGImages").glob("*.png"))), "images")
