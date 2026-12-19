# ARMS VR — Static Recompilation for PC (Desktop 16:9 & OpenXR VR)

<a href="https://recomplauncher.com"><picture><source media="(prefers-color-scheme: dark)" srcset="https://recomplauncher.com/assets/press/launcher/badge-light.svg"><img alt="Get it on RecompLauncher" src="https://recomplauncher.com/assets/press/launcher/badge-dark.svg" height="48"></picture></a>

A native Windows x64 PC port of **ARMS** (Nintendo Switch, v5.4.1) built via **ARM64 → x86_64 static recompilation**, an **NVN → Vulkan 1.3** graphics shim, a **Maxwell → SPIR-V** shader translator, and native **OpenXR 6DOF VR** support with motion controllers.

> **Legal notice:** This repository and its downloadable releases **do not** include any original game files, NSP/XCI dumps, decryption keys, NSO/ELF binaries, recompiled game code, or copyrighted assets. You must supply the files extracted from your own legitimate copy of ARMS (base game + update v5.4.1).

---

## Features

- **Dual Play Modes:**
  - **Desktop 16:9:** Windowed, borderless, or exclusive fullscreen on PC — no VR headset or OpenXR runtime required.
  - **VR (OpenXR 6DOF):** Stereo 90 Hz rendering (tested on Meta Quest 3 via Link / Air Link / Virtual Desktop) with first-person 6DOF combat camera, automatic 2D cinema screen in menus and pause, motion-controller punching, and dedicated VR FXAA + sharpening.
- **Built-in Launcher & RecompLauncher Support:**
  - Multi-language, DPI-aware Win32 launcher with Auto system detection and selector for all 13 ARMS languages (`en-US`, `ja`, `it`, `fr`, `fr-CA`, `de`, `es`, `es-419`, `nl`, `ru`, `ko`, `zh-CN`, `zh-TW`), plus display, audio, controller prompts, and VR settings (persisted to `arms_vr.ini`).
  - Ships with `recomplauncher.json` for Easy Setup, settings management, save backups, and direct Desktop/VR launch from [RecompLauncher](https://recomplauncher.com).
- **Self-Contained Executable:** Statically linked Windows x64 binary — no external runtime DLLs required beyond Vulkan 1.3 GPU drivers.

---

## Quick Start (Prebuilt Release)

1. Download the latest `arms-vr-v*-Windows-x64.zip` archive from [**Releases**](../../releases) (or install via [RecompLauncher](https://recomplauncher.com)).
2. Extract the archive to a folder of your choice.
3. Provide your own legitimate copy of **ARMS (World / Region-Free, Title ID `01009B500007C000`, base + update v5.4.1)** in either of two ways:
   - **Automatic extraction (easiest):** double-click **`arms_vr.exe`**, click Play, and select your unextracted **Base `.nsp`**, **Update v5.4.1 `.nsp`**, and **`prod.keys`** (or drop them into `extracted/` beforehand — `prod.keys` is also auto-detected in `%USERPROFILE%\.switch\prod.keys`). The launcher automatically decrypts and extracts both ExeFS (NSO) and the BKTR-patched RomFS natively, with no external tools required.
   - **Already extracted folder:** copy your extracted `exefs/` (`main` or `main.elf`, `sdk` or `sdk.elf`, `main.npdm`) and `romfs/` into `extracted/`:

```text
arms-vr/
├── arms_vr.exe
├── recomplauncher.json
└── extracted/
    ├── exefs/
    │   ├── main          (or main.elf)
    │   ├── sdk           (or sdk.elf)
    │   └── main.npdm
    └── romfs/
        └── (full RomFS with update v5.4.1 applied)
```

4. Double-click **`arms_vr.exe`** to open the launcher and start in **Desktop** or **VR** mode.

---

## System Requirements

- **OS:** Windows 10 / Windows 11 (64-bit)
- **GPU:** Vulkan 1.3 capable graphics card with up-to-date drivers
- **VR (optional):** PCVR / Quest headset with an active **OpenXR** runtime (Meta Quest Link, Air Link, Virtual Desktop VDXR, or SteamVR)

---

## Building from Source

### Prerequisites
- Windows x64 with **CMake ≥ 3.25**, **Ninja**, **Clang / llvm-mingw (UCRT x86_64)** or **MSVC** (C++20)
- **Python 3.10+** (for the static recompiler in `src/tools/recomp/recomp.py`)
- Your extracted ARMS v5.4.1 files in `extracted/` (`extracted/exefs/main.elf`, `extracted/exefs/sdk.elf`, `extracted/romfs/`)

### 1. Statically recompile `main.elf`

```powershell
python -I src/tools/recomp/recomp.py extracted/exefs/main.elf src/recomp/generated --max-funcs 100000 --address-taken --all-fde
```

### 2. Build Release (`-O1` recommended for gameplay)

```powershell
cmake -S src -B build-play -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DARMSVR_RECOMP_OPT=-O1 -DARMSVR_WITH_OPENXR=ON
cmake --build build-play
ctest --test-dir build-play --output-on-failure
```

### 3. Package a Portable Release (without game files)

```powershell
python src/tools/package_release.py --build-dir build-play --version v1.2.0
```

The portable folder and ZIP archive are created under `dist/` after an automated safety audit verifies that no proprietary game files are included.

---

## Repository Structure

- `src/core/` — ARM64 guest CPU state (`GuestContext`) and flat guest address space (`GuestMemory`).
- `src/runtime/` — ELF loader, HLE thunk table, dispatcher, `nn::*` services (`os`, `fs`, `hid`, `audio`, `oe`, `mem`, etc.), desktop input, and host settings.
- `src/gfx/` — NVN shim (477 procs) on Vulkan 1.3 (`vk/`), Maxwell block-linear texture de-swizzling, and Maxwell → SPIR-V shader translator (`shader/`).
- `src/vr/` — Stereo camera/frustum math, motion-controller conversion, 6DOF gameplay hooks, and OpenXR backend.
- `src/app/` — Main entry point (`main.cpp`) and Win32 launcher (`launcher.cpp`).
- `src/tools/` — Static recompiler (`recomp/`), BKTR RomFS extractor (`extract_update_romfs.py`), and release packager (`package_release.py`).
- `src/tests/` — CTest suite (`vr_math_test`, `runtime_test`, `os_sync_test`, `gfx_test`).
- `docs/` — Architecture notes (`architecture.md`) and engine map (`engine_map.md`).
- `recomplauncher.json` — RecompLauncher integration manifest.
