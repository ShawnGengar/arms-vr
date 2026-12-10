#!/usr/bin/env python3
"""Create the redistributable Windows x64 portable folder & ZIP for arms-vr (without proprietary game assets)."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import stat
import sys
import zipfile


FORBIDDEN_EXTENSIONS = {
    ".nsp", ".xci", ".nca", ".nso", ".nro", ".elf",
    ".tik", ".cert", ".keys",
    ".szs", ".bars", ".bfsar", ".bfstm", ".bntx", ".sarc",
    ".log", ".ppm", ".pdb",
}
FORBIDDEN_FILENAMES = {
    "prod.keys", "title.keys", "arms_vr.ini", "vk_pipeline.bin",
}

LEGGIMI_TEXT = """================================================================================
  ARMS VR (Nintendo Switch v5.4.1) - Porting PC Desktop 16:9 & OpenXR VR
================================================================================

CONTENUTO DELLA CARTELLA
------------------------
  * arms_vr.exe         -> Doppio clic qui per aprire il Launcher grafico e giocare.
  * recomplauncher.json -> Manifesto di integrazione per RecompLauncher.
  * extracted\\          -> Cartella DOVE INSERIRE I FILE DI GIOCO ORIGINALI ESTRATTI.
  * tools\\              -> Script di supporto (extract_update_romfs.py per estrarre
                           correttamente la RomFS dell'update v5.4.1).
  * arms_vr.ini         -> Creato automaticamente al salvataggio delle impostazioni.
  * cache\\              -> Cache pipeline Vulkan creata automaticamente al primo avvio.

COME CONFIGURARE I FILE DI GIOCO (PRIMO AVVIO)
----------------------------------------------
Per motivi di copyright questa build NON include i file originali del gioco.
Devi utilizzare la tua copia legittima di ARMS (gioco base + update v5.4.1,
Title ID 01009B500007C000, World/Region-Free) in uno di questi due modi:

  1) ESTRAZIONE AUTOMATICA DA NSP (CONSIGLIATO):
     - Copia i file NON estratti (ARMS Base .nsp, ARMS Update v5.4.1 .nsp e
       prod.keys) dentro la cartella `extracted\\` (oppure avvia direttamente
       `arms_vr.exe` e selezionali quando richiesto dal Launcher).
     - Se `prod.keys` e' gia' presente in `%USERPROFILE%\\.switch\\prod.keys`
       viene rilevato automaticamente.
     - Il Launcher estrae automaticamente ExeFS e RomFS patchata (BKTR) senza
       alcun programma esterno!

  2) FILE GIA' ESTRATTI:
     Copia i file nella cartella `extracted\\` rispettando questa struttura:

     extracted\\
       exefs\\
         main   (oppure main.elf)
         sdk    (oppure sdk.elf)
       romfs\\
         (tutti i file e le sottocartelle della RomFS con update v5.4.1 applicato)

I salvataggi locali verranno creati automaticamente in `extracted\\save\\`.

REQUISITI
---------
  * Windows 10 / Windows 11 64-bit
  * Scheda video compatibile Vulkan 1.3 con driver aggiornati
  * Per la modalita' VR: visore PCVR / Quest con runtime OpenXR attivo
    (Meta Quest Link, Air Link, Virtual Desktop VDXR o SteamVR)

AVVIO
-----
  * Doppio clic su `arms_vr.exe` per aprire il Launcher (Desktop 16:9 o VR).
  * Da riga di comando:
      arms_vr.exe                   (apre il Launcher)
      arms_vr.exe --no-launcher     (avvio diretto Desktop 16:9)
      arms_vr.exe --vr --no-launcher (avvio diretto VR OpenXR)
"""

EXEFS_README = """Inserisci qui i file ELF estratti dall'ExeFS di ARMS (update v5.4.1 applicato):

  - main.elf
  - sdk.elf
"""

ROMFS_README = """Inserisci qui l'intero contenuto della RomFS di ARMS (base + update v5.4.1 applicato).

Esempio di file attesi in questa cartella:
  - GameConfigSetting.xml (o sottocartelle Model\\, Layout\\, Sound\\, ecc.)
"""


def audit_no_proprietary_files(dist_dir: Path) -> None:
    for root, _, files in os.walk(dist_dir):
        for fname in files:
            p = Path(root) / fname
            low_name = fname.lower()
            if p.suffix.lower() in FORBIDDEN_EXTENSIONS or low_name in FORBIDDEN_FILENAMES:
                raise RuntimeError(f"Safety audit failed: forbidden file found in dist: {p}")


def _remove_tree(path: Path) -> None:
    def _handle_ro(func, p, _exc_info):
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
        func(p)

    if path.exists():
        shutil.rmtree(path, onerror=_handle_ro)


def package_release(repo_root: Path, build_dir: Path, out_dir: Path, zip_path: Path | None) -> None:
    exe_src = build_dir / "arms_vr.exe"
    extract_script = repo_root / "src" / "tools" / "extract_update_romfs.py"
    manifest_src = repo_root / "recomplauncher.json"

    for req in (exe_src, extract_script, manifest_src):
        if not req.is_file():
            raise FileNotFoundError(f"Required artifact missing: {req}")

    _remove_tree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Main self-contained executable and RecompLauncher manifest at the top of the release
    shutil.copy2(exe_src, out_dir / "arms_vr.exe")
    shutil.copy2(manifest_src, out_dir / "recomplauncher.json")

    # Helper tool for BKTR RomFS extraction
    tools_dir = out_dir / "tools"
    tools_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(extract_script, tools_dir / "extract_update_romfs.py")

    # Empty game-file drop folders with clear instructions
    exefs_dir = out_dir / "extracted" / "exefs"
    romfs_dir = out_dir / "extracted" / "romfs"
    exefs_dir.mkdir(parents=True, exist_ok=True)
    romfs_dir.mkdir(parents=True, exist_ok=True)
    (exefs_dir / "INSERISCI_QUI_MAIN_E_SDK_ELF.txt").write_text(EXEFS_README, encoding="utf-8")
    (romfs_dir / "INSERISCI_QUI_LA_ROMFS.txt").write_text(ROMFS_README, encoding="utf-8")

    # Top-level README
    (out_dir / "LEGGIMI.txt").write_text(LEGGIMI_TEXT, encoding="utf-8")

    # Verify zero proprietary files entered the package
    audit_no_proprietary_files(out_dir)

    if zip_path is not None:
        if zip_path.exists():
            zip_path.unlink()
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for root, _, files in os.walk(out_dir):
                for fname in sorted(files):
                    full = Path(root) / fname
                    arcname = Path(out_dir.name) / full.relative_to(out_dir)
                    zf.write(full, arcname.as_posix())
        print(f"Created ZIP: {zip_path} ({zip_path.stat().st_size / (1024 * 1024):.2f} MB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Package portable Windows x64 release of arms-vr.")
    parser.add_argument("--build-dir", default="build-play", help="CMake build directory containing arms_vr.exe")
    parser.add_argument("--out-root", default="dist", help="Output directory for portable folder and ZIP")
    parser.add_argument("--version", default="v1.0.0", help="Release version tag (used in folder/ZIP name)")
    parser.add_argument("--no-zip", action="store_true", help="Skip creating the .zip archive")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    build_dir = (repo_root / args.build_dir).resolve() if not Path(args.build_dir).is_absolute() else Path(args.build_dir)
    out_root = (repo_root / args.out_root).resolve() if not Path(args.out_root).is_absolute() else Path(args.out_root)

    folder_name = f"arms-vr-{args.version}-Windows-x64"
    out_dir = out_root / folder_name
    zip_path = None if args.no_zip else (out_root / f"{folder_name}.zip")

    package_release(repo_root, build_dir, out_dir, zip_path)
    print(f"Portable release folder ready: {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
