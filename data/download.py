"""Télécharger le miroir de ModelNet10 après vérification des conditions d’usage."""
from pathlib import Path
import urllib.request
import zipfile
import shutil

URL = "https://huggingface.co/datasets/flybrid/BIM-CLIP-ModelNet/resolve/main/ModelNet10.zip"


def download(path):
    path = Path(path)
    if path.exists():
        if not zipfile.is_zipfile(path):
            raise ValueError(f"Archive invalide à vérifier manuellement : {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(path.parent).free < 5_000_000_000:
        raise OSError("Prévoir 5 Go libres.")
    tmp = path.with_suffix(".zip.part")
    print("Téléchargement du miroir de ModelNet10 (~3,46 Go)…")
    with urllib.request.urlopen(URL, timeout=120) as source, tmp.open("wb") as dest:
        shutil.copyfileobj(source, dest, length=1024*1024)
    if not zipfile.is_zipfile(tmp):
        raise ValueError("Archive incomplète ou miroir indisponible. Fournir un ZIP local.")
    tmp.replace(path)
    return path

if __name__ == "__main__":
    print(download(Path(__file__).resolve().parent / "raw/ModelNet10.zip"))
