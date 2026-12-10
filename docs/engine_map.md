# ARMS — mappa del motore (main.elf, update v5.4.1)

Fonte: `extracted/exefs/main.elf` aperto in Ghidra 12.1.4, analisi automatica, nessuna modifica al progetto.
Image base Ghidra `0x00100000` (indirizzo Ghidra = offset NSO + 0x100000). Decompilati grezzi in `docs/decomp/`.

**Legenda:** *[V]* = letto nel decompilato; *[D]* = dedotto, da verificare. Nessun simbolo del motore è presente (binario strippato):
restano solo gli import `nn::*` (dynsym) e le stringhe. **Le funzioni e le celle certe sono state rinominate nel progetto Ghidra `ARMS_1214`**
(74 funzioni + 477 celle nvn, elenco in §5 e in `docs/decomp/renames.json`); i nomi `FUN_*` rimasti sono funzioni non ancora identificate.
Le modifiche sono nel programma aperto: vanno salvate in Ghidra (Ctrl+S) per restare nel progetto.

## 0. Fatti che condizionano il porting

- **Niente RTTI C++ per le classi del motore [V].** Gli unici nomi mangled sono di `nn::nex`. Il motore usa un suo sistema di tipi:
  controlli tipo `(**(code**)*obj)(obj, TAG)` con un tag di classe statico (init con `__cxa_guard_acquire`). Le classi si
  riconoscono da stringhe di nome (`"CameraMgr"`, `"CameraController"`) salvate negli oggetti singleton, non da typeinfo.
- **nvn senza simboli [V].** Esiste un solo import grafico, `nvnBootstrapLoader` (PLT `00dda830`). Tutte le chiamate nvn passano da
  una tabella di ~477 puntatori a funzione riempita a runtime (§3.1). Per la ricompilazione serve quindi un'implementazione di nvn
  (o un suo layer su D3D/Vulkan) dietro `nvnDeviceGetProcAddress`, non patch per singolo simbolo.
- **Doppio indirizzo per ogni import [V].** Ogni `nn::*` compare due volte: stub PLT `0x00dd8xxx–0x00ddaxxx` (quello chiamato dal
  codice) ed entry esterna `0x0186axxx`.
- Nessun xref diretto alla funzione di polling input (`FUN_00a36eec`): viene chiamata via vtable [D].

## 1. Input — nn::hid

### 1.1 Import (stub PLT)
| Funzione | PLT | Chiamata da |
|---|---|---|
| `nn::hid::InitializeNpad` | `00dd9af0` | `FUN_00a36ba0` @ `00a36c7c` |
| `nn::hid::SetSupportedNpadIdType` | `00dd9b00` | `FUN_00a36ba0` @ `00a36c9c` |
| `nn::hid::SetSupportedNpadStyleSet` | `00dd8590` | `FUN_00a36ba0` (arg `0x1f` = tutti gli stili) |
| `nn::hid::GetNpadStyleSet` | `00dd9b10` | `FUN_00a36eec` @ `00a36f44` |
| `nn::hid::GetNpadStates` (5 overload: FullKey, Handheld, JoyDual, JoyLeft, JoyRight) | `00dd9b20` `..30` `..40` `..50` `..60` | `FUN_00a36eec` @ `00a36f80/94/a8/bc/d0` |
| `nn::hid::GetSixAxisSensorHandles` | `00dd9b70` | `FUN_00a36eec` @ `00a37024` |
| `nn::hid::StartSixAxisSensor` | `00dd9b90` | `FUN_00a36eec` @ `00a37080` |
| **`nn::hid::GetSixAxisSensorStates`** | **`00dd9bb0`** | **`FUN_00a36eec` @ `00a37114`** (unico chiamante) |
| `nn::hid::GetVibrationDeviceHandles` / `InitializeVibrationDevice` / `SendVibrationValue` | `00dd9b80` / `00dd9ba0` / `00dd9c10` | `FUN_00a36eec` (le prime due) |
| `nn::hid::SetGyroscopeZeroDriftMode` | `00dda090` | `FUN_00c468a4` @ `00c469a8` |
| `SetNpadJoyAssignmentModeSingle/Dual`, `SetNpadJoyHoldType`, `MergeSingleJoyAsDualJoy`, `SwapNpadAssignment` | `00dd9bd0…00dd9bf0` | non tracciati |
| Debug: Keyboard/Mouse/DebugPad | `00dda700…00dda740` | non tracciati |
| Vibrazione (VibrationPlayer/Mixer/Node/Target/Writer) | `00dda0a0…00dda220` | non tracciati |

Un solo punto di lettura del giroscopio in tutto il binario: `FUN_00a36eec` → il punto di intercettazione per i controller VR è uno solo.

### 1.2 `FUN_00a36ba0` — init del gestore input *(chiamata da `FUN_00a5c658` @ `00a5c734`)* [V]
Imposta i campi, crea un thread di vibrazione (`"VibrationThread"`), chiama `InitializeNpad`, `SetSupportedNpadIdType(ids, 9)`
con 9 id letti da `DAT_012738fc` (0x24 byte), azzera 9 slot da `0xe98` byte, `SetSupportedNpadStyleSet(0x1f)`.

### 1.3 `FUN_00a36eec(InputMgr*)` — polling per frame [V]
Per ogni id `0..mgr->maxId` (9 iterazioni: id 0–7 = Npad No.1–8, indice 8 = Handheld `0x20`):
1. `GetNpadStyleSet` → sceglie lo stato in base ai bit di stile (bit0 FullKey, bit1 Handheld, bit2 JoyDual, bit3 JoyLeft, bit4 JoyRight)
   e legge 16 stati (`GetNpadStates(buf, 0x10, &id)`); salva l'indice di stile in `mgr->style[id]` (5 = nessun controller).
2. Se lo stile è cambiato: `GetSixAxisSensorHandles` (max 2), `GetVibrationDeviceHandles` (max 2), `StartSixAxisSensor` e `InitializeVibrationDevice` per ogni handle.
3. Per ogni handle sixaxis: `GetSixAxisSensorStates(&slot->sixaxis[h][0], 16, &slot->sixHandle[h])`.

### 1.4 Struct ricostruite (C++)
```cpp
// [V] offset e stride; [D] i nomi dei campi.
struct NpadSlot {                       // sizeof = 0xE98, 9 slot a InputMgr+0x58
    uint8_t  npadState[16][0x28];       // +0x000 ring da 16 stati; tipo = NpadFullKey/Handheld/JoyDual/Left/RightState (tutti 0x28)
    int32_t  sixAxisCount;              // +0x280 numero handle sixaxis (0..2)
    int32_t  vibrationCount;            // +0x284
    nn::hid::SixAxisSensorHandle sixHandle[2];   // +0x288  (4 byte ciascuno)
    nn::hid::SixAxisSensorState  sixAxis[2][16]; // +0x290  stride 0x600 per handle, 0x60 per stato
    nn::hid::VibrationDeviceHandle vibHandle[2]; // +0xE90
};
struct InputMgr {                       // [D] nome; creato prima di FUN_00a36ba0
    /* +0x00 */ void*    vtbl;          // (puVar+0x10) vtable
    /* +0x18 */ int      state;         // impostato a 0 e poi 0xD
    /* +0x20 */ long     owner;         // param_2 di FUN_00a36ba0
    /* +0x28 */ uint32_t maxNpadIndex;  // = 8
    /* +0x30 */ uint32_t style[9];      // 0 FullKey,1 Handheld,2 JoyDual,3 JoyLeft,4 JoyRight,5 nessuno
    /* +0x58 */ NpadSlot slot[9];
    /* …     */ /* thread "VibrationThread" a +0x83B0 (param_1+0x1076*8), mixer/code vibrazione dopo */
};
// SixAxisSensorState (layout SDK noto, coerente con stride 0x60):
//   int64 deltaTime; int64 samplingNumber; float3 acceleration; float3 angularVelocity;
//   float3 angle; float direction[9]; uint32 attributes;
```
**Per il porting VR:** riempire `slot[i].sixAxis[h][*]` (acceleration, angularVelocity, direction) e `npadState[*]` (stick, pulsanti)
da OpenXR invece di chiamare nn::hid. Il gioco legge fino a 16 campioni passati: vanno prodotti tutti (anche replicati) con
`samplingNumber` crescente.

### 1.5 Consumo dei dati sixaxis — `HandMotionPad_update` (`FUN_00d6a828`) [V]
Il giroscopio/accelerometro arriva al gameplay attraverso **un oggetto per mano**, `HandMotionPad` (nome mio; `sizeof = 0x4B8`,
ctor `00d6a7d4`, vtable `0165cb08`). `InputSystem_createComponents` (`00c468a4`) ne crea due per ogni giocatore (argomento mano `1` poi `0`)
come figli del "PlayerPad" (oggetto `0x1A8` byte, ctor `00d69298`), insieme a un oggetto `0xC38` (`00c4529c`).
`InputSystem_createComponents` imposta anche `SetGyroscopeZeroDriftMode(…, 2)` su tutti gli handle sixaxis dei 9 slot.

Ogni frame `HandMotionPad_update`:
1. legge dal PlayerPad: indice slot Npad (`+0x198`, se >8 → 0) e stile corrente (`+0x19d`, 5 = nessun controller);
2. cerca l'`InputMgr` nel registro dei componenti (§1.6) e legge `slot->sixAxisCount` (se 0 esce);
3. sceglie l'handle: se lo stile è JoyDual (count == 2) usa `handle = flag_mano ^ 1`, altrimenti 0;
4. calcola quanti campioni nuovi ci sono dal `samplingNumber` (`+0x4A8` ultimo visto, differenza clampata a 0..16 → `+0x4B0`);
5. copia **16 campioni** da `slot->sixAxis[handle][k]` in un anello locale da `0x48` byte/campione, **permutando gli assi** (Y↔Z) e
   **invertendo i segni** in modo diverso per lo stile JoyRight (stile 4) rispetto agli altri;
6. marca `+0x4B5` se i campioni coincidono con tre vettori costanti di default (controller fermo/non valido).

```cpp
struct HandMotionPad {                 // sizeof 0x4B8
    /* +0x000 */ void**    vtbl;       // [0]isKindOf [1]classTag [2]dtor [3]deletingDtor [4]update=0xd6a828 [7..] 0xd6ada0 0xd6aec4 0xd6af90 0xd6b444
    /* +0x018 */ int       kind;       // = 3 (tipo componente)
    /* +0x020 */ PlayerPad* owner;     // +0x198 slot npad, +0x19D stile
    /* +0x028 */ struct { float v[18]; } sample[16];   // 0x48 ciascuno; v[0..2] = accelerazione con assi permutati/segni
                                       //   (non JoyRight: (-ax, az, ay); JoyRight: (ax, az, -ay)); v[3..17] stesso schema [D]
    /* +0x4A8 */ uint64_t  lastSamplingNumber;
    /* +0x4B0 */ int       newSamples; // 0..16
    /* +0x4B4 */ uint8_t   hand;       // 1 per il primo creato (mano sinistra?) [D]
    /* +0x4B5 */ uint8_t   idle;       // campioni = default
    /* +0x4B6 */ uint8_t   flagB;
    /* +0x4B7 */ uint8_t   cachedStyle;// 5 = nessuno
};
// SixAxisSensorState: +0x00 deltaTime, +0x08 samplingNumber, +0x10 accel[3], +0x1C angularVelocity[3], +0x28 angle[3],
//                     +0x34 direction[9], +0x58 attributes (stride 0x60)
```
**Impatto VR:** il punto più semplice e sicuro è scrivere i dati XR **dentro `InputMgr_update`** (dopo il polling hid, o al suo posto):
tutti i consumatori (HandMotionPad e il resto) vedono i dati già nel formato Switch. Va rispettata la conversione di assi di §1.5
(la applica il gioco, non il porting) e l'anello di 16 campioni con `samplingNumber` crescente.

### 1.5b `InputSource` — storico del movimento per giocatore [V]
`InputSource_ctor` (`00c4529c(this, tipo, indiceGiocatore, owner)`, `sizeof 0xC38`, vtable `01627028`; 5 istanze create da `InputSystem_createComponents`)
e `InputSource_update` (`00c455ac`, vtable slot 8). Il campo `+0xBE4` è il modo: nome da `FUN_00c46100(tipo+1)` = `cNone, cNormal, cDbgOrigin, cDbg, cDbgMix, cDbgNoInput`.
In modo `cNormal` l'update legge i due `HandMotionPad` del giocatore (sinistra/destra) e riempie uno **storico di 16 campioni × 0xA8 byte** a `+0x15C`,
scartando i vettori con NaN/Inf (sostituiti da costanti di default) e saltando i giocatori con `idle` (`+0x4B5`) su una delle mani:
```
+0x150 int minCount          +0x154 int count[2]   (nuovi campioni per mano, 0..16)
+0x15C  + k*0xA8 + hand*0x0C : float3 accel          +0x1D4 + k*0xA8 + hand*0x0C : float3 angularVelocity
+0x1EC  + k*0xA8 + hand*0x0C : float3 angle          +0x174 + k*0xA8 + hand*0x30 : float3x3 direction (3 righe da 16 byte)
+0x10   PadState (0xA0 byte: +0x10 maschera pulsanti, +0xA0/+0xA4 stick sinistro, +0xA8/+0xAC stick destro)
```
Il sistema input globale è `*PTR_DAT_0168b078`: array di `InputSource*` a `+0x340` (numero a `+0x338`), 5 gruppi da `0x10` byte.
- `InputSource_injectPadAndMotion` (`00c45fb4(this, PadState*, MotionSample*)`): copia uno stato pad completo (0x90+0x10 byte) e **un campione** di movimento
  (accel, velocità angolare, angoli, matrice direzione) nello storico con `count = 1`. **È il punto di iniezione più pulito per controller VR**: un solo campione per frame per mano, nello stesso formato.
- `InputSource_mergeDebugSources` (`00c48110`): in modo `cDbgMix` somma gli stick (con clamp a ±1) e fa l'OR dei pulsanti degli `InputSource` selezionati dalla maschera `+0xC38`;
  poi chiama `FUN_00c462f0` (aggiorna il PadState con fronti di salita/discesa).

**Riconoscimento del lancio del pugno: ancora NON trovato — e le stringhe indicate non portano al giocatore.**
`mCountPunchTrig`, `mCountPunchWait`, `mPunchStartFr`, `mPunchDoubleFr`, `mMachingunPunchTrig` sono definiti in `FUN_002de900`, `FUN_001a3bac`, `FUN_002dcd7c`, `FUN_0019a1d4`
(costruiti da `FUN_002dccb0` e `FUN_0019a108`): sono **parametri dell'IA dei boss/nemici** (gruppo `Eny_BossHeadCmn`, con `mLifeMax1..3`, `mHeadScale`, `mDieSlowRatio`, `mLaser*`, `mSpider*`).
Sono timer in frame dei nemici, non il riconoscimento del gesto del giocatore. In ARMS il lancio si chiama **"Shoot"** (`onShootPunch` `011d27da/011d35b5`, `PunchShootPosPredictor` `011e1a91`,
`mQuickShoot*`, `ERobotPunchState::PreShoot` `011d4131`): sono nomi di eventi/parametri (IA, mira assistita), non il lettore del sensore.

Quello che invece è stato trovato seguendo i dati:
- **API pubblica dell'input** (`*PTR_DAT_0168b078`): `InputSource_getByIndex` (`00cb6874`, 95 chiamate da ~27 funzioni, soprattutto `0x3ed8f0–0x3f4094`),
  `InputSource_getMain` (`00cb68b8`, sorgente "pilot" `sys+0x380`). `FUN_003ee520` (18 chiamate) scorre i 9 slot cercando quale pad ha premuto **L+R** (`(pulsanti & 0x6000) == 0x6000`).
- **Classe di accesso al movimento** (vtable in `.data` attorno a `01598498`; lo slot `+0xE0` restituisce l'`InputSource`): `PadMotion_getAccelPtr(hand, k)` (`003f32d4`, `&history[k].accel[hand]`),
  `PadMotion_getAccelPtrChecked` (`003f3250`, con controllo di validità, altrimenti vettore di default), `PadMotion_getAngVelPtr` (`003f30a8`), e gli accessori della matrice direzione (`003f3100` …).
  Sono referenziati solo dalla vtable → il lettore reale del movimento è un metodo virtuale chiamato dal gameplay, non rintracciabile con gli xref diretti.
- **`MotionCalib`** (ctor `003efa48`, anelli da 300 float, snapshot dell'ultimo campione a `+0x9AC`): `MotionCalib_updateSnapshot` (`003efaec`, chiamato da `FUN_003f1de8` ogni frame) copia il campione più recente di entrambe le mani e calcola il flag
  "movimento attivo" (`+0x9A8`, deadzone stick `DAT_01237d78`); `MotionCalib_isHeldStill` (`003f00b4`: |‖accel‖−1| <= 0,25 su entrambe le mani, contatore 20 frame a `+0xA70`);
  `MotionCalib_isOrientationStable` (`003f02a8`: differenza di orientamento tra le mani su 30 frame); `MotionCalib_computeReferenceRotation` (`003efd00`: quaternione da asse-angolo tra le matrici direzione).
  È la **calibrazione/postura dei Joy-Con**, non il gesto di lancio. `FUN_003f1de8` è l'update della classe che la possiede (gestisce il "tipo di controllo" a `+0x118`, bitmask `0x71`).
- `FUN_00cb6da8`: aggiorna per ogni `InputSource` un contatore di inattività (stick <= 0,5 e ‖accel‖ vicino a 1 g).
**Come proseguire (non fatto):** cercare nel gameplay i punti che chiamano i metodi virtuali della vtable `~01598498` (offset `+0xE8`/`+0x108`) e confrontano ‖accel‖ con una soglia di "spinta";
oppure un breakpoint a runtime su `InputSource+0x15C` durante un lancio.

### 1.6 Registro dei componenti [V]
`Component_findByType(registry, typeId)` (`00a5c760`) scorre una lista intrusiva (sentinella a `registry+0x170`, offset del nodo a `+0x184`)
e restituisce il componente con `+0x18 == typeId`. L'`InputMgr` ha tipo **`0xD`**; esistono anche i tipi `0xB` (componente pad: copia la
maschera pulsanti in `+0x114` e gli stick float in `+0x120..+0x12C`, `FUN_00d68cbc`) e `0xE` (non identificato). Il registro globale
è `*PTR_DAT_01677d10`. Alcuni chiamanti usano la lista inline invece della funzione (ricerca con isKindOf).

## 2. Telecamera

Il motore ha camera, controller e proiezioni con parametri editabili (nomi come stringhe di debug UI).

### 2.1 Indirizzi
| Cosa | Indirizzo | Note |
|---|---|---|
| Stringa `"CameraMgr"` / `"CameraController"` / `"CameraControllerBase"` | `011c0901` / `011c080b` / `011c081c` | sezione `.rodata` |
| Singleton **CameraMgr**: getter | `FUN_0010bdd0` | costruisce lo static a `PTR_DAT_0166c678`, nome a `+0x50` [V] |
| CameraMgr: factory | `FUN_00637d7c` | alloca con `FUN_0010900c`; `+0x250` = heap [V] |
| Singleton **CameraController**: getter | `FUN_00107514` (static `0166c388`) | nome a `+0x50` [V] |
| CameraController: factory | `FUN_0010ab0c` | **sizeof = 0x7B0**, `+0x250` = heap [V] |
| Nome classe (virtuale `getClassName`) | `FUN_00106f04` | restituisce `"CameraController"` [V] |
| Info camera di debug (posizione/attention/up/proiezione) | `FUN_00abc3a0(cam, flags)` | stampa `"Position ( %f, %f, %f )\nAttention …\nUp Vector …"` e `"Near:%f Far:%f\nAspect:%f Fovy:%f Offset:%f %f"` |
| Parametri proiezione (editor): Near / Far / Fovy / Aspect / ProjectionMode | `FUN_00afcecc` | default Near `0.1f` (`0x3dcccccd`), Far `1000.0f` (`0x447a0000`), Aspect `1.0f` |
| Parametri camera giocatore (`mCameraFovy`, `mCameraPosOffsetXZ`, …) | `FUN_006424d4` | stringa `mCameraFovy` a `011f2485` |
| Tipi di proiezione (stringhe) | `0121d453` Pespective · `0121d468` Frustum · `0121d47a` Ortho · `0121d48a` Direct | usati in `FUN_00abc3a0` |
| Costanti shader | `cWorldViewMatrix[0]` `0121f6ed`, `cWorldViewProjectionMatrix[0]` `0121f701`, `cTanFovyHalf` `01220244` | usate in `FUN_00ade424` (case 0: slot 1 = WorldView, slot 0 = WorldViewProjection) |
| Modalità camera (testo) | `011c1186` / `011ce78f` | Fixed, PlayerFix_LookAtCenter/Rival/Punch, PunchFix_LookAtPunch, Path_… |
| Tipi di camera | `AnimationCamera`, `PlayerIntroCamera`, `ReplayCamera`, `MenuCamera`, `TutorialCamera`, `PlayerCamera(Volley/Matoate)` | stringhe a `011c070a…011c0891` |

### 2.2 Struct (ricostruite da `FUN_00abc3a0`) [D]
```cpp
struct RenderCamera {            // param_1 di FUN_00abc3a0 (sottoclasse con puntatore a +0x1F0)
    /* +0x70 */ LookAt*  lookAt;       // posizione/attention/up; se null usa il default globale PTR_DAT_016889b8
    /* +0x78 */ Object*  projSource;   // se null usa il default PTR_DAT_016889c0
    /* +0x82 */ uint8_t  flagsA;       // bit3: usa lookAt di +0x1F0
    /* +0x84 */ uint8_t  flagsB;       // bit1: usa la proiezione di +0x1F0
    /* +0x1F0 */ CameraImpl* impl;
};
struct CameraImpl {
    /* +0x0C8 */ float   lookAtDistance;   // usato per l'attention = pos − dir*dist
    /* +0x100 */ Object* projection;       // classe di proiezione (isKindOf → Perspective/Frustum/Ortho/Direct)
    /* +0x3A0 */ uint32_t eyeCount;        // <2 = mono; >=2 abilita il secondo set a +0x218
    /* +0x3A8 */ ProjSet* proj;            // ProjSet[0]=occhio sinistro/mono; ProjSet[1] a +0x218 (0x43 qword)
};
```
Il fatto che `ProjSet` esista in due copie (`+0x218`) suggerisce che il motore abbia già una path a più viste (schermo diviso 2 giocatori) [D]:
è il candidato naturale per istanziare le due viste stereo.

### 2.3 Matrice di vista e proiezione — risultati
**Vista (view) [V].** Oggetto base `LookAtCamera` (ctor `LookAtCamera_ctor` `00a5cd38(this, pos*, at*, up*)`, vtable `016109c8`):
```cpp
struct LookAtCamera {                  // costruttore azzera la matrice con 0x30 byte di identità (PTR_DAT_0166c038)
    /* +0x00 */ void**  vtbl;          // [0]isKindOf [1]classTag [2]… [4]=makeViewMatrix (0xa5ce2c)
    /* +0x08 */ float   view[3][4];    // matrice 3x4 per righe (mondo→vista), 0x30 byte
    /* +0x38 */ float3  pos;
    /* +0x44 */ float3  at;            // target
    /* +0x50 */ float3  up;            // normalizzato nel ctor
};
```
- `LookAtCamera_makeViewMatrix` (`00a5ce2c`, vtable slot 4): lookAt classico → z = norm(pos−at), x = norm(up×z), y = z×x, traslazione = −R·pos;
  scrive 12 float in `out[3][4]`. **Non scrive nulla se pos == at.**
- `LookAtCamera_getPos` (`00a5ca44`): ricava la posizione dalla matrice, `−Rᵀ·t`. `LookAtCamera_getUp` (`00a5cacc`) = riga 1 (`+0x18`),
  `LookAtCamera_getZAxis` (`00a5caa4`) = riga 2 (`+0x28`). `Camera_drawDebugInfo` calcola `attention = pos − z·dist`.
- Chiamanti di `LookAtCamera_ctor` (18): tra gli altri `FUN_00aa3a24` (proiettore/luce, matematica inline), `_INIT_860` (statici a `00a92828…`),
  `FUN_00ac5490`, `FUN_00adaa58`, `FUN_00ad0f34`, `FUN_00adbc04`, `FUN_00afc15c`, `FUN_00d8c638`, `FUN_00b9b1e8/b410`.

**Proiezione [V per i campi, D per i nomi].** `PerspectiveProjection` (nome mio):
`PerspectiveProjection_ctor` `00a5ebf0(near, far, fovy, aspect, this)`, `PerspectiveProjection_set` `00a5ecc4(near, far, fovy, aspect, this)`,
`PerspectiveProjection_setFovy` `00a5eb94(fovy, this)`. Memorizzano `+0x98 near`, `+0x9C far`, `+0xA0 fovy (rad)`, `+0xA4 sin(fovy/2)`,
`+0xA8 cos(fovy/2)`, `+0xAC tan(fovy/2)`, `+0xB0 aspect`, `+0xB4/+0xB8 offset x/y` (stringa debug `Near/Far/Aspect/Fovy/Offset`), `+0x08` dirty flag.
Default dell'editor parametri (`FUN_00afcecc`): near 0.1, far 1000.0, aspect 1.0.

**Chi li imposta: `Camera_update` (`00abcd48`, 510 righe)** [V]. Per ogni frame, su `impl = this->+0x1F0` (`CameraImpl`):
parametri di gioco (gradi, a `impl+0xE8` near, `+0xEC` far, `+0xF0` fovy, `+0xF4/+0xF8` offset, `+0xFC` aspect [D]) → copiati nella proiezione
**incorporata a `impl+0x108`** con `fovy_rad = impl[+0xF0] * 0.0174533` (costante `01237cf0`); poi `impl+0x100` punta alla proiezione attiva.
Applica anche lo shake (`+0xA0..+0xB4`, `+0x3C0`) e gestisce l'input stick della camera (`FUN_00aa45bc`, che legge la maschera pulsanti/stick di §1.6).
**Per il VR:** sovrascrivere `fovy`/`aspect`/offset per occhio qui, e la matrice di `makeViewMatrix` con la posa dell'HMD.

**Uniform shader [V].** I nomi `cViewMtx[0]`, `cProjMtx[0]`, `cProjViewMtx[0]`, `cViewProjMtx[0]`, `cProjInverse[0]` sono registrati in
`ShaderParamBlock_define` (`00ade424`, solo layout dei blocchi: `FUN_00a83580` crea il blocco, `FUN_00a83734(blocco, indice, nome)` aggiunge un parametro).
Il blocco con `cProjMtx`/`cViewMtx` contiene anche `cCenterPos/cAspect/cScale/cColor` → è un blocco particelle/billboard, **non** la camera principale.

### 2.4 Matrice di proiezione 4×4 e percorso fino alla GPU [V salvo dove indicato]

**Costruzione della proiezione — `PerspectiveProjection_makeMatrix` (`00a5ed68`, vtable `01610c98` slot 11, offset `+0x58`).** Scrive 16 float
(riga per riga, convenzione OpenGL con z in −1..1): con `n=near`, `f=far`, `h = 2·n·tan(fovy/2)`, `w = h·aspect`, `l = w·offX − w/2`, `r = w·offX + w/2`,
`b = h·offY − h/2`, `t = h·offY + h/2`:
```
[ 2n/(r-l)   0          (r+l)/(r-l)   0        ]
[ 0          2n/(t-b)   (t+b)/(t-b)   0        ]
[ 0          0         -(f+n)/(f-n)  -2fn/(f-n)]
[ 0          0         -1             0        ]
```
**`offX`/`offY` (`+0xB4/+0xB8`) spostano il frustum come frazione di larghezza/altezza → il motore supporta già frustum asimmetrici**: l'FOV per occhio
di OpenXR si può esprimere con `fovy`, `aspect` e questi due offset (oppure sovrascrivendo direttamente la matrice). Getter virtuali:
`getNear` `00a5ed34`, `getFar` `00a5ed3c`, `getFovy` `00a5ed44`, `getAspect` `00a5ed4c`, `getOffset` `00a5ed54`.

**Classe base `Projection`** (campi comuni a Perspective/Frustum/Ortho/Direct):
```cpp
struct Projection {
    /* +0x00 */ void**  vtbl;           // slot 11 (+0x58) = makeMatrix(this, float out[16]); slot 12 (+0x60) = makeDeviceMatrix(this, dst, src, float)
    /* +0x08 */ uint8_t dirtyMatrix;    // 1 → ricalcolare +0x0C
    /* +0x09 */ uint8_t dirtyDevice;    // 1 → ricalcolare +0x4C
    /* +0x0C */ float   mtx[16];        // proiezione
    /* +0x4C */ float   deviceMtx[16];  // proiezione adattata al device (profondità), arg float a +0x8C
    /* +0x8C */ float   deviceParam;
    /* +0x98 */ float near, far, fovy, sinHalf, cosHalf, tanHalf, aspect, offX, offY;   // Perspective: +0x98..+0xB8 (v. §2.3)
};
```
`Projection_getMatrix` (`00a5e668`) e `Projection_getDeviceMatrix` (`00a5e6e0`) ricostruiscono se sporche e restituiscono il puntatore;
`Projection_project` (`00a5e76c`) applica la matrice a un punto con divisione per w. Chiamanti di `getMatrix`: ~50 (camera, ombre, luci, UI);
di `getDeviceMatrix`: 10 (`FUN_00a4386c` = `ViewCtx_setProjection`, renderer di testo/UI, effetti).

**Due percorsi verso il renderer:**
1. **Primitive/UI.** `ViewCtx` (ctor `00a437cc`, vtable `01687ee0`): `+0x08` matrice mondo*, `+0x10` vista*, `+0x18` proiezione device*, `+0x20` bersaglio.
   `ViewCtx_applyViewProj` (`00a438a4`) → metodo virtuale `+0x10` del singleton `PrimitiveRenderer` (`PrimitiveRenderer_getInstance` `00a70968`, 0x7C8 byte,
   vtable `016117c8`) = `PrimitiveRenderer_setViewProj` (`00a718e4`): lega il programma, calcola **vista×proiezione** (3×4 × 4×4) e scrive 0x40 byte in un
   uniform buffer ad anello, `nvnCommandBufferBindUniformBuffer(cb, 0, 0, addr+off, 0x40)`. `FUN_00a6d050` e `FUN_00b8f528` creano i layer 2D (proiezione ortografica da un rettangolo, near 0.1 far 1000).
2. **Scena 3D.** `SceneRenderer_setViewMatrices` (`00a7af3c`) riceve `(near, far, sceneRenderer, viewIndex, float proj[16], float view[12])` e scrive nella vista
   `views[viewIndex]` (`sceneRenderer+0x240`, stride **0xA80**, numero a `+0x238`, indice oltre il numero → elemento 0):
   `+0x30 proj[16]`, `+0x70 view[3][4]`, `+0xA0 near`, `+0xA4 far`, `+0x1C4/+0x1C8` reciproci derivati dalla proiezione, **`+0x1CC` = inversa della vista** (matrice 3×4 camera→mondo, `FUN_001ab5b8`).
   `SceneRenderer_renderView` (`00a7cf0c(this, cmd, viewIndex, p4)`) disegna la vista: per ogni passata (`+0x228` passate × `0x2C` byte) chiama `FUN_00a7be6c`/`FUN_00a7c54c`,
   che caricano nei parametri shader **un blocco da 16 dword = `view.+0x30` (4×4)** e **uno da 12 dword = `view.+0x1CC` (3×4)** con `ParamBlock_updateUniform` (`00a82268`) →
   `nvnCommandBufferUpdateUniformBuffer(cb, buffer globale, size, offset = handle del blocco, dwords·4, dati)`.
   I chiamanti di `setViewMatrices` sono `FUN_0021b440` (541 righe) e `FUN_00b3d1d8`: passano `(P+0x110 near, P+0x114 far, …, P+0x90 proj, P+0x30 view)` con `P = *(viewParam+0x18)`
   (snapshot della camera: vista 3×4 a `+0x30`, proiezione 4×4 a `+0x90`).
   `Camera_fitTopDownOrthoToBounds` (`002133d0`, usata da `FUN_00212bbc`, `00214a50`, `00215d1c`) **non** è il ponte della camera principale: costruisce una camera ortografica dall'alto centrata su un volume (AABB: `far = altezza+1`, `near = 0`) — builder per ombre/mappe.

**Punto di intervento per il VR (stereo).** Il renderer ha già un array di viste indicizzato (`viewIndex`), e tutte le matrici passano da `SceneRenderer_setViewMatrices`:
la strada più semplice è **chiamare la scena due volte (o due viste) sostituendo `proj`/`view` in quella funzione** con quelle di OpenXR (view = inversa della posa occhio, già 3×4),
ricordando che serve anche l'inversa `+0x1CC` (la funzione la calcola da `view`) e i reciproci a `+0x1C4/8`. L'upload GPU resta in `ParamBlock_updateUniform`.

**Ponte Camera → renderer (chiuso).** `CameraController` (sizeof `0x7B0`, ctor `CameraController_ctor` `00107e28`) contiene: `+0x438` una `LookAtCamera` (0x60 byte), `+0x440` una `Projection` (0xC0 byte),
`+0x47C` un **`CameraSnapshot`**. Ogni frame `CameraController_update` (`001080c0`): gestisce il cambio di camera (`+0x464` indice pendente, virtuale `+0x210`), calcola la posa
(`FUN_0023e998(mgr, indice, lookAt, projection, comportamento)` — è la funzione che chiama `PerspectiveProjection_setFovy`; non rinominata, comportamento non verificato) e poi:
```
CameraSnapshot_setViewAndProjection(snapshot = this+0x47C, view = camera->lookAt+0x08 (3x4), projection)   // 00acdde4
    copia view in snapshot+0x00, inversa (camera→mondo) in snapshot+0x30 (FUN_001ab5b8)
    -> CameraSnapshot_setProjection(snapshot, projection)                                                  // 00aceb00: getNear/Far/Fovy/Aspect/Offset + Projection_getMatrix
        -> CameraSnapshot_setProjectionParams(near, far, fovy, aspect, snapshot, projMtx*, offset*)        // 00ace474 (usa tanf)
```
`CameraSnapshot` (`CameraSnapshot_reset` `00acdc9c` lo azzera): `+0x00 view[3][4]`, `+0x30 camWorld[3][4]` (inversa), `+0x90 proj[16]`, `+0xE8 fovy`, `+0x110 near`, `+0x114 far`
(near/far possono essere scalati dal codice a `+0x110/+0x114`), più 6 vettori e un AABB a `+0x1A4…+0x230` (frustum).
Poi `FUN_0021b440`/`FUN_00b3d1d8` chiamano `SceneRenderer_setViewMatrices(snapshot+0x110, snapshot+0x114, renderer, viewIdx, snapshot+0x90, snapshot+0x30)`:
quindi nella vista dello `SceneRenderer`: **`+0x30` = proiezione 4×4**, **`+0x70` = matrice camera→mondo**, **`+0x1CC` = sua inversa = matrice di vista (world→view)** (correzione rispetto a §2.4: non è
"l'inversa della vista"), che le passate di `SceneRenderer_renderView` caricano come blocco da 12 dword (view) e 16 dword (proiezione).

**Punti di aggancio per il VR, in ordine di semplicità:**
1. `CameraSnapshot_setViewAndProjection` (`00acdde4`): sostituire `view` e `projection` (o chiamarla due volte, una per occhio, prima di `setViewMatrices`) con posa e FOV OpenXR; la proiezione si può dare come
   `Projection` con `near/far/fovy/aspect/offX/offY` calcolati dall'FOV asimmetrico.
2. `SceneRenderer_setViewMatrices` (`00a7af3c`): sostituzione diretta di `proj[16]` e della matrice camera→mondo (la funzione ricalcola la vista).
Compatibilità: il motore usa `near/far` e i reciproci derivati (`+0x1C4/+0x1C8`) per ricostruire la profondità: vanno coerenti con la nuova proiezione.

**Ancora da fare:** verificare a runtime i segni/ordine delle matrici (3×4 per righe, z verso −), decodificare `FUN_0023e998` (calcolo della posa dalla modalità di camera) e `FUN_001ab5b8` (inversa affine: la chiamata in `00acdde4` non mostra la sorgente).

### 2.5 Nomi delle classi a runtime (`Lp::`)
Il motore si chiama **`Lp`**: registra i moduli con stringhe `Lp::Sys::…` (es. `Lp::Sys::DbgCameraMgr`, `Lp::Sys::SysGfxLayerMgr`, `Lp::Net::EnlTask`, `Lp::Sys::EffectMgr`).
Sono solo 31 stringhe, elencate in `docs/decomp/lp_classes.txt`; `FUN_00c3ee5c` (1774 righe) è l'init di sistema che le crea.

## 3. Grafica — nvn

### 3.1 Tabella funzioni
`FUN_009dd5bc(device, getProcAddress)` (964 righe) risolve **477** nomi nvn con `nvnDeviceGetProcAddress` e scrive ogni puntatore in un globale.
Estratto completo nome → globale in `docs/decomp/nvn_procs.txt`. Il globale `PTR_DAT_016xxxxx` è un puntatore alla cella dove vive il puntatore a
funzione (doppia indirezione). Esempi:

| nvn | cella | Punti d'uso (funzioni) |
|---|---|---|
| `nvnDeviceInitialize` | `016868a8` | `FUN_00d6bbe0` |
| `nvnQueueInitialize` | `016869e8` | `FUN_00d6bbe0` @ `00d6c000` |
| `nvnCommandBufferInitialize` | `01687228` | `FUN_00d6bbe0`, `FUN_00a800bc` @ `00a80104`, `FUN_00a80278` |
| `nvnCommandBufferBeginRecording` / `EndRecording` | `01687290` / `01687298` | `FUN_00a78888`, `FUN_00d6c72c`, `FUN_00a800bc`, `FUN_00a801c0`, `FUN_00a803bc` |
| `nvnQueueSubmitCommands` | `01686a00` | `FUN_00a78888`, `FUN_00d6ca9c`, `FUN_00a80684` |
| `nvnQueueFlush` | `01686a08` | `FUN_00d6ca9c`, `FUN_00a80684` |
| `nvnQueueFenceSync` / `nvnSyncWait` | `01687658` / `01687660` | `FUN_00d6ca9c` / `FUN_00a70058`, `FUN_00d6cc54` |
| `nvnWindowBuilderSetNativeWindow` / `SetTextures` / `nvnWindowInitialize` | `01686a38` / `01686a40` / `01686a60` | `FUN_00a70124` |
| **`nvnQueueAcquireTexture`** | `01686a20` | `FUN_00a70124` |
| **`nvnQueuePresentTexture`** | `01686a18` | **`FUN_00a70000`** |
| **`nvnWindowAcquireTexture`** | `01686a78` | `FUN_00a70000` |
| `nvnCommandBufferSetViewport` | `016873f8` | `FUN_00a60b70`, `FUN_00a60e2c`, `FUN_00aa7024` (×2) |
| `nvnCommandBufferSetRenderTargets` | `01687528` | `FUN_00a7539c`, `FUN_00a6ff9c`, `FUN_00a80dfc`, `FUN_00aa7024` (×2) + altri |
| `nvnCommandBufferBindProgram` | `016872f0` | `FUN_00d3c458`, `FUN_00a718e4`, `FUN_00d6edd4`, `FUN_00a84240` |
| `nvnCommandBufferDrawElements` | `0166f940` | 191 siti, tra cui `FUN_00adb8c4`, `FUN_00a7b854`, `FUN_00d9ba44`, `FUN_00d9bbdc`, `FUN_00a7be6c` |

### 3.2 Funzioni principali (decompilate in `docs/decomp/`)
- **`FUN_00d6bbe0(GfxCtx*, Heap*, Size2*)` — init grafico** [V]: `nv::SetGraphicsAllocator`/`InitializeGraphics`; `nn::vi::Initialize`,
  `OpenDefaultDisplay` → `ctx+0x1A8`, `CreateLayer` → `ctx+0x1B0`, `SetLayerScalingMode(2)`, `GetDisplayVsyncEvent` → `ctx+0x1E0`;
  `nvnBootstrapLoader("nvnDeviceInitialize"/"nvnDeviceGetProcAddress")`; riempie la tabella (`FUN_009dd5bc`); costruisce il builder
  (flag a `ctx+0xBE/0xBF` = debug/validation), inizializza il device (0x3000 byte) e controlla la versione API: **major `0x35`, minor `> 0x68`**
  (`GetInteger` 0 e 1). Crea il wrapper device (0x208 byte, globale `PTR_DAT_0166f858`), la queue (0x2000 byte → `ctx+0x198`) e il window
  wrapper (0x60 byte → `ctx+0x130`, `+0x40` = native window da `nn::vi::GetNativeWindow`). Chiamata da `FUN_00c3e4a8` @ `00c3e748`.
- **`FUN_00a70124(Window*, Heap*)` — crea la swapchain** [V]: fino a **3** texture (`min(count@+0x49, 3)`), formato `0x25`, dimensioni = float a
  `+0x08/+0x0C` (castate a int); `WindowBuilderSetNativeWindow` + `SetTextures` + `WindowInitialize` + `QueueAcquireTexture`.
- **`FUN_00a70000(Window*)` — present** [V]: `nvnQueuePresentTexture(*(dev+0x38), win+0x10, win+0x20)` poi
  `nvnWindowAcquireTexture(win+0x10, win+0x18, &win+0x20)`.
- **`FUN_00a70058(Window*)`** [V]: `nvnSyncWait(win+0x18, ~0 /*timeout infinito*/)`.
- **`FUN_00a78888` / `FUN_00d6ca9c` / `FUN_00a80684` — submit** [V]: `EndRecording` → `QueueSubmitCommands(queue,1,&cmdHandle)` → `QueueFlush` → `BeginRecording`,
  sotto mutex `dev+0x118`.
- **`FUN_00a800bc(CmdBufWrap*)` — crea e avvia un command buffer** [V]: `CommandBufferInitialize(cb, device=*(PTR_DAT_01670880)+0x38)`,
  callback out-of-memory `PTR_FUN_01688630`, `AddCommandMemory` / `AddControlMemory`, poi `BeginRecording`.

```cpp
struct GfxDevice  { /* +0x30 */ NVNdevice* dev; /* +0x38 */ NVNqueue* queue; /* +0x118 */ Mutex lock; };   // *PTR_DAT_0166f858 [D]
struct GfxWindow  { /* +0x08 */ float width, height; /* +0x10 */ NVNwindow* win; /* +0x18 */ NVNsync* sync;
                    /* +0x20 */ int texIndex; /* +0x40 */ void* nativeWindow; /* +0x49 */ uint8_t numTextures; };  // alloc 0x60 [D]
struct CmdBufWrap { /* +0x14C */ int flag; /* +0x150 */ NVNcommandBuffer* cb; };                                    // [D]
```

## 4. Passi successivi (non fatti)
1. **Riconoscimento del pugno** (non trovato, §1.5b). Le stringhe `mCountPunch*`/`mPunchStartFr` sono parametri dei boss, non il lettore del giocatore. Strade: (a) trovare i chiamanti virtuali della vtable
   `~01598498` (accessori `PadMotion_*`); (b) breakpoint a runtime su `InputSource+0x15C`; (c) scansione completa (~3,5 h) solo se serve.
2. Decodificare `FUN_0023e998` (posa della camera dalla modalità) e confermare i segni delle matrici a runtime.
3. Mappare gli indici dei parametri shader di `ShaderParamBlock_define` alle viste (entry 10 = 4×4, entry 1 = 3×4 nelle passate di `SceneRenderer_renderView`).
4. Individuare dove il gioco sceglie 1 vs 2 viste (`CameraImpl+0x3A0`, `sceneRenderer+0x238`) per riusarlo come stereo.
5. Loop principale: chi chiama `InputMgr_update` (vtable) e `GfxWindow_present`.

## 5. Rinomi applicati in Ghidra (progetto `ARMS_1214`)
Elenco completo con indirizzi e vecchi nomi: `docs/decomp/renames.json` (74 funzioni + 477 celle). Le celle nvn sono rinominate `pp_<nomeNvn>`
(`pp_` = puntatore alla cella che contiene il puntatore a funzione: il decompilatore ora mostra `(**(code **)pp_nvnQueuePresentTexture)(…)`).

| Indirizzo | Nome | Indirizzo | Nome |
|---|---|---|---|
| `00a36ba0` | `InputMgr_ctor` | `00a5ca44` | `LookAtCamera_getPos` |
| `00a36dbc` | `InputMgr_dtor` | `00a5cacc` | `LookAtCamera_getUp` |
| `00a36e70` | `InputMgr_deletingDtor` | `00a5caa4` | `LookAtCamera_getZAxis` |
| `00a36eec` | `InputMgr_update` | `00a5ce2c` | `LookAtCamera_makeViewMatrix` |
| `00a37338` | `InputMgr_isKindOf` | `00a5eb94` | `PerspectiveProjection_setFovy` |
| `00a37404` | `InputMgr_getClassTag` | `00a5ebf0` | `PerspectiveProjection_ctor` |
| `00a5c658` | `InputMgr_createAndRegister` | `00a5ecc4` | `PerspectiveProjection_set` |
| `00a5c760` | `Component_findByType` | `00abc3a0` | `Camera_drawDebugInfo` |
| `00c468a4` | `InputSystem_createComponents` | `00abcd48` | `Camera_update` |
| `00d6a7d4` | `HandMotionPad_ctor` | `00637d7c` | `CameraMgr_create` |
| `00d6a828` | `HandMotionPad_update` | `0010ab0c` | `CameraController_create` |
| `00106f04` | `CameraController_getClassName` | `00ade424` | `ShaderParamBlock_define` |
| `00d6bbe0` | `Gfx_init` | `009dd5bc` | `nvn_loadProcs` |
| `00a70124` | `GfxWindow_createSwapchain` | `00a70000` | `GfxWindow_present` |
| `00a70058` | `GfxWindow_waitSync` | `00a78888` | `Gfx_submitAndRestartCmdBuf` |
| `00d6ca9c` | `Gfx_queueSubmitAndFence` | `00a800bc` | `CmdBufWrap_initAndBegin` |
| `00a80684` | `Gfx_queueSubmitAndFlush` | `00a5ed68` | `PerspectiveProjection_makeMatrix` |
| `00a5ed34` | `PerspectiveProjection_getNear` | `00a5ed3c` | `PerspectiveProjection_getFar` |
| `00a5ed44` | `PerspectiveProjection_getFovy` | `00a5ed4c` | `PerspectiveProjection_getAspect` |
| `00a5ed54` | `PerspectiveProjection_getOffset` | `00a5e668` | `Projection_getMatrix` |
| `00a5e6e0` | `Projection_getDeviceMatrix` | `00a5e76c` | `Projection_project` |
| `00a437cc` | `ViewCtx_ctor` | `00a43860` | `ViewCtx_setViewMatrix` |
| `00a4386c` | `ViewCtx_setProjection` | `00a43894` | `ViewCtx_setWorldMatrix` |
| `00a438a4` | `ViewCtx_applyViewProj` | `00a70968` | `PrimitiveRenderer_getInstance` |
| `00a718e4` | `PrimitiveRenderer_setViewProj` | `00a7af3c` | `SceneRenderer_setViewMatrices` |
| `00a7cf0c` | `SceneRenderer_renderView` | `00a82268` | `ParamBlock_updateUniform` |
| `00c4529c` | `InputSource_ctor` | `00c455ac` | `InputSource_update` |
| `00c45fb4` | `InputSource_injectPadAndMotion` | `00c48110` | `InputSource_mergeDebugSources` |
| `00acdde4` | `CameraSnapshot_setViewAndProjection` | `00aceb00` | `CameraSnapshot_setProjection` |
| `00ace474` | `CameraSnapshot_setProjectionParams` | `00acdc9c` | `CameraSnapshot_reset` |
| `001080c0` | `CameraController_update` | `00107e28` | `CameraController_ctor` |
| `002133d0` | `Camera_fitTopDownOrthoToBounds` | `00cb6874` | `InputSource_getByIndex` |
| `00cb68b8` | `InputSource_getMain` | `003efa48` | `MotionCalib_ctor` |
| `003efaec` | `MotionCalib_updateSnapshot` | `003f00b4` | `MotionCalib_isHeldStill` |
| `003f02a8` | `MotionCalib_isOrientationStable` | `003efd00` | `MotionCalib_computeReferenceRotation` |
| `003f32d4` | `PadMotion_getAccelPtr` | `003f3250` | `PadMotion_getAccelPtrChecked` |
| `003f30a8` | `PadMotion_getAngVelPtr` | | |

Nomi di classe (`InputMgr`, `HandMotionPad`, `LookAtCamera`, `PerspectiveProjection`, `Component`) sono miei: il binario non ne contiene.
`ShaderParamBlock_define`, `Camera_update` e `Gfx_queueSubmitAndFlush` sono i rinomi meno solidi (la funzione fa più cose di quelle nel nome).
