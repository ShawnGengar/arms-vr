# arms-vr — architettura del porting (Windows x64 + OpenXR)

Documento di progetto. Gli indirizzi e le strutture del gioco sono in [`engine_map.md`](engine_map.md); qui ci sono le scelte, il perché e lo stato del codice in `src/`.
Indirizzi "Ghidra" = progetto `ARMS_1214` (image base `0x100000`); a runtime `guest = 0x0800'0000 + (ghidra − 0x100000)` (`from_ghidra()` in `runtime/loader.h`).

Uso personale su una copia legittima del gioco: il repository non contiene e non deve contenere codice o asset del gioco. Il codice ricompilato (`src/recomp/generated/`)
deriva da `main.elf` e resta locale come `extracted/`.

---

## 1. Panoramica

```
            ┌────────────────────────── arms_vr.exe ──────────────────────────┐
            │  app/main.cpp: carica main.elf, registra HLE e hook, avvia nnMain │
            └───────────────┬───────────────────────────┬─────────────────────┘
   codice del gioco         │                           │   dati per frame
 ┌──────────────────────────▼───────────┐   ┌───────────▼────────────────────────┐
 │ recomp/  main.elf AArch64 → C++      │   │ vr/  OpenXR: posa testa/controller  │
 │ (GuestFn per funzione, tabella)      │◄──┤ game_hooks: override di funzioni del│
 └──────────┬───────────────────────────┘   │ gioco (camera, InputSource)         │
            │ BL/BLR verso import o target  └───────────┬────────────────────────┘
 ┌──────────▼───────────────────────────┐               │
 │ runtime/  Dispatcher → override /    │◄──────────────┘
 │ thunk HLE / funzione ricompilata     │
 │ HLE: nn::os nn::fs nn::hid … (SDK)   │
 └──────────┬───────────────────────────┘
 ┌──────────▼───────────────────────────┐
 │ gfx/nvn  shim delle 477 funzioni nvn │──► Vulkan 1.3 ──► swapchain desktop / swapchain OpenXR
 └──────────────────────────────────────┘
 core/  GuestContext (registri AArch64) + GuestMemory (spazio di indirizzi guest piatto, 64 GiB riservati)
```

| Modulo | Cartella | Stato nello scheletro |
|---|---|---|
| Core | `src/core` | Completo per ora: contesto CPU, memoria guest (`VirtualAlloc` reserve/commit), log |
| Recomp | `src/recomp` | Interfaccia (`GuestFn`, `RecompEntry`) + tabella vuota; il ricompilatore va scritto (§2.2) |
| Runtime | `src/runtime` | Loader ELF funzionante (164.636 RELATIVE + 3.066 rilocazioni simboliche), thunk HLE, dispatcher, stub `nn::os`/`nn::fs`/`nn::hid` |
| nvn shim | `src/gfx/nvn` | Tabella generata delle 477 proc, `nvnBootstrapLoader`/`nvnDeviceGetProcAddress`, controllo versione API; backend Vulkan da scrivere (§3) |
| VR | `src/vr` | Matematica testata (vista per occhio, frustum asimmetrico = formula del gioco), conversione movimento, hook camera/input, runtime nullo + OpenXR (istanza/sistema) |
| App/test | `src/app`, `src/tests` | `arms_vr.exe` carica il gioco e si ferma prima di eseguire; 2 test CTest |

**Flusso di un frame (obiettivo):** `XrRuntime::poll` (xrWaitFrame/BeginFrame, pose occhi e controller) → il gioco aggiorna input (`InputSource_update` → hook inietta il campione VR)
→ camera (`CameraController_update` → `CameraSnapshot_setViewAndProjection`, hook con vista/frustum dell'occhio) → rendering nvn tradotto in Vulkan, due occhi (§4.2)
→ `GfxWindow_present` (`00a70000`) → copia/composizione nelle swapchain OpenXR e xrEndFrame.

---

## 2. Recomp / Runtime

### 2.1 Cosa si ricompila e cosa si emula
- **`main` si ricompila** (13,4 MB di `.text`, ~65.700 funzioni in Ghidra).
- **`sdk` e `subsdk0` non si ricompilano: si sostituiscono a livello di import (HLE).** `sdk` è il codice di sistema Nintendo (nn::*, libc/libc++) che parla col kernel Horizon via SVC;
  emularlo sotto forma di servizi host al confine degli import è molto più semplice e veloce che ricompilarlo ed emulare il kernel. `main` importa **698 nomi distinti** (3.066 rilocazioni):
  C/libc 138, `nn::audio` 87, `nn::os` ~80, `nn::hid` 54, `nn::socket` 30, `nn::util` 30, `nn::ldn` 25, `nn::account` 24, … , più `nvnBootstrapLoader`. Lista completa: `docs/decomp/imports.txt`
  (rigenerabile con `src/tools/gen_imports.py`). Con gli stub attuali **672 nomi restano senza implementazione** (loggati una volta e restituiscono 0).
- `rtld` non serve: il loader (`runtime/loader.cpp`) fa il suo lavoro (segmenti, `R_AARCH64_RELATIVE`, binding GOT → thunk).
- **Niente eccezioni C++ né `setjmp/longjmp`**: nessun import di `__cxa_throw`, `_Unwind*`, `setjmp`. Il codice ricompilato può essere C++ "piatto" senza gestione di unwinding.
- Avvio: il loader trova gli export `nninitStartup` (`0x74e03c`) e `nnMain` (`0x74e040`); `app/main.cpp` li chiama in quest'ordine su uno stack guest da 1 MiB.

### 2.2 Il ricompilatore (`src/tools/recomp/`, MVP funzionante)
Strumento offline in Python (solo libreria standard): `elf.py` (segmenti, export, `.init_array`, FDE di `.eh_frame`), `a64.py` (decoder A64 strutturato + generatore C++),
`recomp.py` (driver), `difftest.py` (test differenziale contro Unicorn). Output in `src/recomp/generated/` (derivato dal gioco: resta locale, fuori da git), raccolto da CMake con un glob.

**Stato:**
- Funzioni: 64.283 FDE + 663 stub PLT. Radici: `nninitStartup`, i **1.070 costruttori statici** di `.init_array`, `nnMain` e, con `--address-taken`, i **40.138 puntatori a codice presenti nei dati**
  (vtable, callback; 40.136 sono inizi di funzione).
- **Fetta completa:** `python -I src/tools/recomp/recomp.py extracted/exefs/main.elf src/recomp/generated --max-funcs 100000 --address-taken` → **64.658 funzioni su 64.948, 3.358.985 istruzioni,
  335 MB di C++ in 84 blocchi da 800 funzioni** (15 s di generazione). Una sola codifica non tradotta: `e7ffdefe`, che è un dato dentro una funzione.
- Coperto: interi, load/store in tutte le modalità, esclusivi/acquire-release, barriere, MRS/MSR, FP scalare (anche conversioni a virgola fissa) e **Advanced SIMD (NEON)** vettoriale e scalare:
  three-same, three-different, two-reg misc, across lanes, copy (DUP/INS/UMOV/SMOV), per elemento, immediate modificati, shift per immediate, permutazioni, EXT, TBL e load/store di strutture (LD1-4/ST1-4).
  Mancano: LSE (atomici v8.1), coppie esclusive, FCVTN/FCVTL, SUQADD/USQADD, alcuni saturati (`sqshl` registro).
  Semantica NaN come da Arm ARM (FPCR.DN = 0); FPCR (arrotondamento, flush-to-zero) è ignorato.
- **Verifica** (`difftest.py`, contro Unicorn, istruzione per istruzione con stato casuale: registri, flag, vettori, 64 KiB di memoria): 11.958 istruzioni distinte della fetta piccola e **7.724 opcode SIMD distinti
  della fetta completa con 7 semi diversi: 0 differenze**. Errori iniettati di proposito vengono rilevati (zip/uzp, FMUL→FADD, frecpe/frsqrte, ext, bsl/bit).
  Il gioco usa soprattutto FMLA/FMUL/FADD/FSUB, ORR/BSL/BIC, SCVTF/UCVTF, confronti FP, load/store a lane, ZIP, XTN: gli helper non usati dal gioco (max/min, shift per registro, FRINT, LD1 multiplo…) esistono ma non sono coperti dal test.
  Il test ha già trovato e fatto correggere due casi limite (FRECPS/FRSQRTS: primo operando negato prima dei NaN, dimezzamento nell'operazione fusa).
  Esclusi dal test: salti, istruzioni di sistema, esclusivi, load PC-relative (verificati solo per costruzione).
- **Build:** blocchi da 800 funzioni (~4 MB) in una libreria statica separata, `armsvr_recomp`, che dipende solo da `recomp/rt*.h` e `core/guest.h`: modificare `src/runtime/` ricostruisce 6 passi in ~2 s senza
  toccare nessun blocco. Costo misurato su 8 core: **`-O0` ~3,7 s per blocco (tutta la fetta in ~30 s, 379 MB di libreria)**, `-O1` ~41 s per blocco (~8 min, oggetti 2,6× più piccoli ma più veloci in esecuzione).
  Predefinito `-O0`; `-DARMSVR_RECOMP_OPT=-O1` per giocare.
- **Esecuzione:** `arms_vr.exe` carica il gioco, esegue `nninitStartup` e **tutti i 1.070 costruttori statici**, entra in `nnMain` e si ferma sul primo import non implementato
  (`nn::time::IsInitialized`). Gli arresti sono eccezioni `GuestStop` con pc/lr; con `--keep-going` gli import mancanti vengono solo registrati (ricognizione).
- **HLE aggiunto in questo ciclo:** libc (mem*/str*/math/`__cxa_guard_*`/errno), famiglia printf con `va_list` AAPCS64, slot TLS, `nn::mem`, `nn::err`, `nn::ldn::MakeIpv4Address`, heap di `nn::os`.
  **Import dati** (21 oggetti: tabelle seno/coseno, costanti, oggetti C++ ABI) risolti copiando i valori veri da `sdk.elf`; `stdin/stdout/stderr` come celle `FILE*`.

Regole di traduzione (implementate così):

1. **Confini delle funzioni:** dalla sezione `.eh_frame` (2 MB, una FDE per funzione: fonte esatta) incrociata con l'export di Ghidra (`/functions`). I salti dentro funzione diventano `goto`.
2. **Decodifica A64:** solo il sottoinsieme usato dal compilatore Nintendo (ARMv8.0: interi, load/store, branch, FP/NEON, `LDXR/STXR`, `LDAR/STLR`, `DMB`; niente LSE).
   Un decoder proprio a tabelle è preferibile per controllare l'output; in alternativa un disassembler BSD/MIT come base.
3. **Codegen (una funzione C++ per funzione guest):** `void f_<addr>(GuestContext& c, GuestMemory& m)`.
   - Registri in `c.x[]`/`c.v[]` (il compilatore C++ li tiene nei registri host dentro la funzione); flag NZCV calcolati solo se letti (liveness nel blocco).
   - Memoria: `m.read<T>/write<T>` = base host + indirizzo (nessun controllo nel percorso caldo; le pagine non mappate fanno crash con indirizzo noto).
   - `BL` a funzione nota → chiamata C++ diretta; `BL` a import → la cella GOT contiene un thunk: `dispatcher.call()`; `BLR/BR` → `dispatcher.call()` (override > thunk HLE > ricompilato,
     indirizzo sconosciuto = abort con LR, mai indovinare); `RET` → `return`; tail call `B` → chiamata + `return`; tabelle di salto (`ADR`+`LDR`+`BR`) risolte offline.
   - `ADRP/ADD` → costanti già rilocate con base `0x0800'0000` (stessa base del loader).
   - Atomici: `LDXR` salva indirizzo/valore nel monitor del contesto, `STXR` = compare-exchange host su quel valore; `DMB` → `std::atomic_thread_fence`.
   - FP/NEON: helper con intrinseci SSE4.1/AVX2; rispettare `FPCR` (round-to-nearest, flush-to-zero) almeno per i casi usati.
   - TLS: `TPIDRRO_EL0` punta all'area del thread creata dall'HLE di `nn::os` (gli `MRS` diventano letture del contesto).
4. **Dimensione:** la fetta attuale produce ~7 MB di C++ in shard da 400 funzioni (compilazione `-O1` in pochi secondi); il gioco intero sarà ~50x: stessa struttura, build parallela.
5. **Verifica:** test differenziale per istruzione contro Unicorn (`difftest.py`, vedi sopra). Il passo successivo è il confronto per funzione intera (sequenze con salti).
6. **Arresti puliti:** import non implementato, istruzione non supportata, `svc`/`brk`, indirizzo senza codice → eccezione `GuestStop` con pc/lr; accessi a memoria guest non mappata → gestore
   di eccezioni vettoriale che stampa l'indirizzo guest e l'ultimo pc noto. `c.pc` viene aggiornato a ogni etichetta e prima di ogni chiamata.

### 2.3 Servizi HLE (`src/runtime`)
- **Meccanismo:** ogni nome importato ottiene un thunk (indirizzo finto da `0xF'0000'0000`, mai mappato) scritto nella cella GOT. Le funzioni HLE hanno la stessa firma delle funzioni ricompilate
  e leggono gli argomenti da `X0..X7`/`V0..V7` (AAPCS64), quindi non servono i prototipi C delle API Nintendo.
- **`nn::os`:** tick di sistema (19,2 MHz) e sleep reali; mutex no-op (`shortcut:` finché non ci sono thread). Prossimi: `CreateThread`/`StartThread` → `std::thread` con `GuestContext` e stack guest propri, eventi, condvar, TLS.
- **`nn::fs`:** RomFS in sola lettura su `extracted/romfs` (`MountRom`, `OpenFile`, `ReadFile` ×2, `GetFileSize`, `CloseFile`). I percorsi del gioco sono validati (`resolve_rom_path`: niente `..`,
  niente percorsi assoluti o altri mount). Prossimi: dati di salvataggio in una cartella utente.
- **`nn::hid`:** un Joy-Con doppio su Npad n.1 con stick e sensori neutri; il movimento VR non passa da qui (§4.3).
- **Ordine di lavoro:** il log degli import non implementati durante l'avvio è la lista delle priorità. Online (`nn::socket`, `nifm`, `account`, `friends`, `ldn`, NEX in `subsdk0`) → stub "offline".
  Audio (`nn::audio`, 87 import) → renderer audio su WASAPI/XAudio2 in un modulo successivo.

---

## 3. Grafica: nvn shim su **Vulkan** (scelta) invece di DirectX 12

**Scelta: Vulkan 1.3**, con `VK_KHR_buffer_device_address`, descriptor indexing, timeline semaphore, dynamic rendering ed extended dynamic state.

Motivi:
1. **Il modello di NVN è quasi quello di Vulkan.** Memory pool forniti dall'app ↔ `VkDeviceMemory`; command buffer con memoria comandi/controllo dell'app ↔ `VkCommandBuffer`;
   `NVNsync`/queue fence ↔ fence/timeline semaphore; pool di texture/sampler indicizzati da handle interi ↔ descriptor indexing; **indirizzi GPU** (il gioco lega gli uniform buffer con
   `nvnBufferGetAddress` + indirizzo, vedi `PrimitiveRenderer_setViewProj` e `ParamBlock_updateUniform`) ↔ buffer device address. In D3D12 gli stessi concetti esistono, ma gli indirizzi GPU
   arbitrari e lo stato dinamico NVN richiedono più traduzione (root signature, PSO completi).
2. **Shader.** Il gioco contiene shader **già compilati per la GPU Tegra X1 (Maxwell, SM 5.3)** dentro i programmi NVN (es. `System/PrimitiveRenderer/primitive_drawer_nvn_shader.bin` nel romfs).
   Vanno decompilati dall'ISA Maxwell a un IR e riemessi. Il percorso più maturo e documentato è Maxwell → IR → **SPIR-V**, il formato nativo di Vulkan. Con D3D12 servirebbe un passaggio in più
   (SPIR-V → HLSL → DXIL con SPIRV-Cross + DXC) che perde semantica (handle bindless, layout).
   Piano: traduzione offline di tutti i programmi trovati nel romfs (cache su disco), traduzione al volo come ripiego.
   Il traduttore si scrive in proprio; i progetti di emulazione esistenti servono come riferimento di conoscenza, con attenzione alle licenze (MIT riusabile, GPL no).
3. **OpenXR** supporta Vulkan (`XR_KHR_vulkan_enable2`) quanto D3D11/12 su tutti i runtime principali: nessun svantaggio, e lo stesso `VkDevice` serve gioco e swapchain XR.
4. **Strumenti:** RenderDoc per il debug; il codice resta portabile.

Costo accettato: più codice di inizializzazione e gestione della memoria rispetto a D3D12.

**Le 477 funzioni** (`docs/decomp/nvn_procs.txt` → `src/gfx/nvn/generated/nvn_procs.inc`, rigenerabile con `src/tools/gen_nvn_procs.py`):
CommandBuffer 140, Texture/TextureBuilder/TextureView 92, Sampler/SamplerBuilder 47, Device/DeviceBuilder 29, MultisampleState 23, Queue/QueueBuilder 24, BlendState 15,
DepthStencilState 13, Window/WindowBuilder 16, MemoryPool/Builder 17, Buffer/Builder 17, PolygonState 9, ColorState 7, Program 5, VertexAttrib/StreamState 10, Sync 4, Event 6, ChannelMaskState 3.

- **Già nello shim:** `nvnBootstrapLoader` e `nvnDeviceGetProcAddress` restituiscono un thunk stabile per ognuno dei 477 nomi (nomi sconosciuti → 0 e log); `nvnDeviceInitialize` riporta
  successo (`shortcut:` senza device); `nvnDeviceGetInteger` dà API major `0x35` e minor `0x69` (il gioco esige `> 0x68`, `Gfx_init`).
- **Oggetti NVN:** il gioco alloca gli oggetti opachi nella propria memoria (es. `NVNdevice` 0x3000 byte, `NVNqueue` 0x2000): lo shim tiene gli oggetti Vulkan in una tabella laterale indicizzata
  dall'indirizzo guest dell'oggetto.
- **Ordine di implementazione:** guidato da `Gfx_init` (`00d6bbe0`): device/queue → `nn::vi` + window (`GfxWindow_createSwapchain`, 3 texture, formato `0x25`) → submit/present
  (`Gfx_submitAndRestartCmdBuf`, `GfxWindow_present`) → clear del frame → stati e draw → shader.
- **Profondità:** il gioco costruisce proiezioni OpenGL (z in −1..1) e una "device matrix" (`Projection +0x4C`); NVN seleziona la convenzione con `nvnDeviceSetDepthMode`/`SetWindowOriginMode`,
  che lo shim emula con viewport e clip control di Vulkan.

---

## 4. VR (OpenXR)

### 4.1 Runtime XR (`vr/xr_runtime.h`)
- `XrFrame` per frame: pose dei due occhi in spazio **LOCAL** (seduto; l'origine coincide con la camera del gioco), FOV per occhio, due controller (posa, velocità lineare e angolare), `dt`.
- `create_null_xr()`: nessun visore, `valid = false` → tutti gli hook lasciano passare i dati del gioco invariati (gioco piatto).
- `create_openxr()` (opzione CMake `ARMSVR_WITH_OPENXR`): oggi crea istanza e sistema HMD e legge la configurazione stereo. **La sessione richiede il binding grafico Vulkan** (`XR_KHR_vulkan_enable2`),
  quindi arriva insieme al backend Vulkan; poi `xrWaitFrame`/`xrLocateViews`/`xrLocateSpace` riempiono `XrFrame`.

### 4.2 Camera e stereo (`vr/xr_math.*`, `vr/game_hooks.*`)
Convenzioni uguali tra gioco e OpenXR (destrorso, +Y in alto, camera verso −Z): nessuna conversione di assi per la camera.
- **Vista per occhio:** `eye_view_matrix(game_view, eye_pose, world_scale)` = inversa di (camera→mondo del gioco × posa dell'occhio, con la traslazione in metri × unità di gioco per metro).
- **Frustum asimmetrico:** `perspective_from_fov(XrFovf)` esprime il frustum dell'occhio con i parametri della `PerspectiveProjection` del gioco:
  `fovy = 2·atan((tanU − tanD)/2)`, `aspect = (tanR − tanL)/(tanU − tanD)`, `offX = (tanR + tanL)/(2(tanR − tanL))`, `offY = (tanU + tanD)/(2(tanU − tanD))`.
  `perspective_matrix()` replica `PerspectiveProjection_makeMatrix` (`00a5ed68`); il test `vr_math_test` verifica che coincida con il frustum calcolato direttamente dalle tangenti.
- **Hook (uno dei due, scelto da `VrBridge::camera_hook`):**
  1. `CameraSnapshot_setViewAndProjection` (`00acdde4`, predefinito): sostituisce la vista con quella dell'occhio (copia in un buffer guest di appoggio, non tocca la `LookAtCamera` del gioco)
     e scrive i parametri dell'occhio nella `PerspectiveProjection` della camera (solo se la vtable è quella di Perspective; marca sporche le matrici). Così anche frustum, culling e i reciproci di profondità del
     motore sono coerenti.
  2. `SceneRenderer_setViewMatrices` (`00a7af3c`): sostituisce proiezione 4×4 e camera→mondo appena prima del rendering.
- **Due occhi per frame (da fare):** il renderer ha già un array di viste (`sceneRenderer+0x238`, stride `0xA80`) e `SceneRenderer_renderView(…, viewIndex)`: prima strada, renderizzare la scena
  due volte con `bridge.eye = 0/1` e due render target (uno per occhio della swapchain XR). Multiview (`VK_KHR_multiview`) richiederebbe modifiche agli shader tradotti: dopo.
- **Comfort:** la camera di ARMS è in terza persona e si muove da sola. Il primo prototipo usa la camera del gioco come origine della testa; da valutare una camera "abitacolo" stabile o in prima
  persona (parametri `PlayerCamera`) se la terza persona dà nausea.

### 4.3 Controller → logica nativa del gioco (`vr/motion.*`, hook `InputSource_update`)
- Dopo l'update del gioco, per l'`InputSource` del giocatore (`InputSource_getByIndex(player_index)`, cache) l'hook chiama la funzione del gioco **`InputSource_injectPadAndMotion` (`00c45fb4`)**
  con un `PadState` (0xA0 byte) e un `MotionSample` (0xA8 byte): uno stato pad completo e un campione di movimento per mano, nel formato dello storico che il gioco legge (`+0x15C`).
- `MotionConverter` produce le letture di un Joy-Con dalla fisica del controller: accelerometro = forza specifica in assi del dispositivo, in g (`Rᵀ·(a/g + su)`: +1 g verso l'alto da fermo);
  giroscopio = `Rᵀ·ω` in rotazioni/s; angolo = integrale; matrice direzione = assi del dispositivo. L'accelerazione si ricava dalla differenza delle velocità OpenXR tra due frame.
- Il gioco controlla la postura prima di accettare i comandi di movimento (`MotionCalib_isHeldStill`: |accel| ≈ 1 g ±0,25 per 20 frame; `MotionCalib_isOrientationStable`): con i controller
  fermi la conversione produce esattamente 1 g, quindi la calibrazione può passare.
- Alternativa a basso livello (non usata): scrivere dati Switch grezzi in `InputMgr_update` (`00a36eec`); in quel caso valgono le permutazioni di assi di `HandMotionPad_update`.

### 4.4 Da misurare a runtime prima di giocare
1. Assi: `kXrToGame` in `vr/motion.cpp` è l'identità (`shortcut:`); va ricavata osservando nello storico i valori che il gioco si aspetta (o confrontando con un Joy-Con vero).
2. Unità di `angle`/`ang_vel` (rotazioni vs radianti) e segno del vettore gravità.
3. Bit dei pulsanti in `PadState.buttons` (noto solo L|R = `0x6000`).
4. `world_scale` (unità di gioco per metro) e quale indice di `InputSource` è il giocatore 1.
5. Che `view+0x30` di `SceneRenderer` sia la sola proiezione (non proiezione×vista).

---

## 5. Build

Toolchain portabile già scaricata in `Tools/toolchain/` (CMake 4.5.1, Ninja 1.13.2, llvm-mingw 20261117 / clang 23), niente da installare nel sistema:
```powershell
$t = "$PWD\Tools\toolchain"
$env:PATH = "$t\cmake-4.5.1-windows-x86_64\bin;$t;$t\llvm-mingw-20261117-ucrt-x86_64\bin;$env:PATH"
cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=clang++
cmake --build build
ctest --test-dir build --output-on-failure
build\arms_vr.exe extracted
```
- Opzione `-DARMSVR_WITH_OPENXR=ON`: richiede l'OpenXR SDK (`find_package(OpenXR CONFIG)`). Il file `vr/xr_openxr.cpp` è verificato solo a livello di sintassi contro gli header ufficiali 1.1.65.
- Con Visual Studio + Vulkan SDK il progetto è lo stesso (MSVC è supportato da `CMakeLists.txt`); per il backend Vulkan servirà `find_package(Vulkan)`.
- Generatori: `python -I src/tools/gen_nvn_procs.py docs/decomp/nvn_procs.txt src/gfx/nvn/generated/nvn_procs.inc`
  e `python -I src/tools/gen_imports.py extracted/exefs/main.elf docs/decomp/imports.txt`.

## 6. Tappe
1. Ricompilatore: prime funzioni (`nninitStartup`) collegate ed eseguite con verifica differenziale.
2. Avvio fino alle prime chiamate nvn; implementazione HLE guidata dal log degli import mancanti (thread `nn::os` per primi).
3. Device Vulkan + finestra desktop: primo frame "clear" con `GfxWindow_present`.
4. Traduzione shader Maxwell → SPIR-V, stati e draw: primo frame del gioco in piatto.
5. Sessione OpenXR, rendering per occhio, hook camera attivo; input VR con misure del §4.4.
6. Audio, salvataggi, rifinitura (comfort, prestazioni).

## 7. Rischi principali
- **Traduzione degli shader Maxwell**: il lavoro più grande e meno documentato.
- **Correttezza della ricompilazione** (flag, NEON, atomici, salti indiretti): mitigata dal test differenziale.
- **Semantica NVN**: API non pubblica; si usa solo conoscenza da reverse engineering pubblico e dal binario stesso, mai materiale sotto NDA.
- **Thread e tempi** del gioco (60 fps fissi) contro i 90+ Hz dei visori: il gioco potrebbe dover girare a 60 Hz con reprojection del runtime XR.
