# ARMS VR — Static Recompilation for PC (Desktop 16:9 & OpenXR VR)

<a href="https://recomplauncher.com"><picture><source media="(prefers-color-scheme: dark)" srcset="https://recomplauncher.com/assets/press/launcher/badge-light.svg"><img alt="Get it on RecompLauncher" src="https://recomplauncher.com/assets/press/launcher/badge-dark.svg" height="48"></picture></a>

Porting PC (Windows x64) di **ARMS** (Nintendo Switch, v5.4.1) realizzato tramite **ricompilazione statica ARM64 → x86_64**, shim **NVN → Vulkan 1.3**, traduttore shader **Maxwell → SPIR-V** e supporto nativo **OpenXR VR 6DOF** con controller di movimento.

> **Nota legale:** questo repository e le release scaricabili **non contengono** file di gioco originali, NSP, chiavi, NSO/ELF, codice ricompilato o asset protetti da copyright. Per giocare è necessario utilizzare i file estratti dalla propria copia legittima di ARMS (base + update v5.4.1).

---

## Caratteristiche principali

- **Doppia modalità di gioco:**
  - **Desktop 16:9:** finestra o schermo intero su PC senza bisogno di visore né runtime OpenXR.
  - **VR (OpenXR 6DOF):** rendering stereo 90 Hz (es. Meta Quest 3 via Link/Air Link/Virtual Desktop), visuale in prima persona 6DOF durante i match con passaggio automatico a schermo Cinema 2D nei menu e in pausa, controllo dei pugni con controller VR di movimento, FXAA e sharpening dedicati.
- **Launcher grafico integrato:** interfaccia Win32 DPI-aware per gestire grafica, audio, comandi e impostazioni VR (salvate in `arms_vr.ini`).
- **Eseguibile autonomo:** collegato staticamente, richiede solo Windows 10/11 64-bit e driver GPU compatibili con Vulkan 1.3.

---

## Download e Avvio Rapido (Build Precompilata)

1. Scarica lo ZIP più recente dalla sezione [**Releases**](../../releases).
2. Estrai l'archivio in una cartella a tua scelta.
3. Estrai la tua copia legittima di **ARMS (base + update v5.4.1)** e copia i file nella cartella `extracted\` mantenendo questa struttura:

```text
arms-vr/
├── arms_vr.exe
├── LEGGIMI.txt
└── extracted/
    ├── exefs/
    │   ├── main.elf
    │   └── sdk.elf
    └── romfs/
        └── (file della RomFS con update v5.4.1 applicato)
```

4. Fai doppio clic su **`arms_vr.exe`** per aprire il Launcher e avviare il gioco in modalità **Desktop** o **VR**.

> **Nota sull'estrazione dell'update v5.4.1:** `hactool` 1.4.0 può decifrare in modo errato le regioni BKTR della RomFS dell'update. Nella cartella `tools/` (e in `src/tools/extract_update_romfs.py`) è incluso uno script Python (`pycryptodome`) per estrarre correttamente la RomFS combinata base + update:
> ```powershell
> python src/tools/extract_update_romfs.py ~/.switch/prod.keys base.nca <base_titlekey_dec> update.nca <update_titlekey_dec> extracted/romfs
> ```

---

## Requisiti di sistema

- **OS:** Windows 10 / Windows 11 (64-bit)
- **GPU:** Scheda video compatibile con **Vulkan 1.3** e driver aggiornati
- **VR (opzionale):** Visore PCVR / Quest con runtime **OpenXR** attivo (Meta Quest Link, SteamVR, Virtual Desktop VDXR)

---

## Compilazione da sorgente

### Prerequisiti
- Windows x64 con **CMake ≥ 3.25**, **Ninja**, **Clang/llvm-mingw (UCRT x86_64)** o **MSVC** (C++20)
- **Python 3.10+** (per il ricompilatore statico `src/tools/recomp/recomp.py`)
- I tuoi file estratti di ARMS v5.4.1 in `extracted/` (`extracted/exefs/main.elf`, `extracted/exefs/sdk.elf`, `extracted/romfs/`)

### 1. Ricompilazione statica di `main.elf`

```powershell
python -I src/tools/recomp/recomp.py extracted/exefs/main.elf src/recomp/generated --max-funcs 100000 --address-taken --all-fde
```

### 2. Build Release (`-O1` consigliato per giocare)

```powershell
cmake -S src -B build-play -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++ -DARMSVR_RECOMP_OPT=-O1 -DARMSVR_WITH_OPENXR=ON
cmake --build build-play
ctest --test-dir build-play --output-on-failure
```

### 3. Creazione pacchetto portabile (senza file di gioco)

```powershell
python src/tools/package_release.py --build-dir build-play --version v1.0.0
```

Il pacchetto portabile e lo ZIP verranno generati in `dist/` dopo un audit automatico che verifica l'assenza di qualsiasi file proprietario del gioco.

---

## Struttura del repository

- `src/core/` — stato CPU guest ARM64 (`GuestContext`) e spazio di indirizzamento piatto (`GuestMemory`).
- `src/runtime/` — loader ELF, tabella thunk HLE, dispatcher, servizi `nn::*` (`os`, `fs`, `hid`, `audio`, `oe`, `mem`, ecc.), input desktop e impostazioni host.
- `src/gfx/` — shim NVN (477 proc) su Vulkan 1.3 (`vk/`), de-swizzling block-linear Maxwell e traduttore shader Maxwell → SPIR-V (`shader/`).
- `src/vr/` — matematica camera/frustum stereo, conversione movimento controller, hook 6DOF e backend OpenXR.
- `src/app/` — eseguibile principale (`main.cpp`) e launcher Win32 (`launcher.cpp`).
- `src/tools/` — ricompilatore statico (`recomp/`), estrattore RomFS BKTR (`extract_update_romfs.py`), script di packaging (`package_release.py`).
- `src/tests/` — suite CTest (`vr_math_test`, `runtime_test`, `os_sync_test`, `gfx_test`).
- `docs/` — documentazione architetturale (`architecture.md`) e mappa del motore (`engine_map.md`).
