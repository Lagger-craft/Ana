# Feature: ana-react — reacciones de escritorio estilo iNiR + waifu emocional

Ana hoy solo reacciona cuando la invocan; iNiR reacciona sola (mascot,
avisos, hook). Esta feature da a Ana un watcher de eventos de escritorio
que mueve la waifu (mood + líneas) y, opcionalmente, un turno LLM.

## Specs

### S1 — petición original (verbatim)

> Amigo se puede hacer algo como lo que hace la shell de inir, que tnego
> instalada. Tiene la capacidad de interactuar o reaccionar sobre lo que
> estoy haciendo. Es viable para este proyecto y tambien si se puede
> agregar alguna waifu. Busca opciones que encajen con el proyecot y
> agregalo.

Decisiones del usuario (ask_user_question, ambas "recomendado"):
- Reacción: "Daemon de eventos en Ana" — watcher propio de Ana (notificaciones
  D-Bus, batería), reacciones en la waifu vía FIFO y, opcional, un turno LLM
  con `ana react`. Sin depender de iNiR.
- Waifu: "Ampliar la waifu actual" — emociones/estados al overlay existente:
  poses, mood y líneas idle reactivas. Sin assets nuevos.

### S2 — protocolo del overlay: evento `mood`

- Nuevo evento JSON: `{"type": "mood", "mood": "<nombre>"}` aceptado por
  stdin y por el FIFO del overlay, con moods conocidos:
  `neutral`, `happy`, `curious`, `alert`, `sleepy`.
- `ana.waifu.parse_mood(line) -> str | None` devuelve el mood solo para
  eventos `mood` válidos; cualquier otra línea (incluidos `state`, `say`,
  `quit`, JSON inválido) devuelve `None` sin lanzar.
- `parse_event` conserva EXACTAMENTE su contrato actual `(state, subtitle)`
  para `state`/`say`/`quit` (los tests existentes no cambian de significado).
- Resolución de pose: nueva `ana.waifu.resolve_mood_asset(mood)` prueba
  `<mood>.{png,webp,gif}` en el directorio de la waifu y devuelve `Path|None`
  (mismo orden de sufijos que `waifu_file`); no se agregan assets al repo.
- El overlay muestra el asset del mood SOLO en estado `idle`; mientras
  `talk`/`blink` manda el asset del estado (la boca al hablar no se tapa).
  Sin asset de mood, el overlay queda con el arte actual (cambio visual
  solo en el label).
- `read_events_forever(apply=...)` pasa el mood a `apply` como tercer
  argumento `mood: str | None` (None = sin cambio): `apply(state, subtitle,
  mood)`. Ventana GTK: `subtitle.add_css_class(f"mood-{mood}")` con un
  CssProvider que define `mood-happy` (#b8bb26), `mood-curious` (#83a598),
  `mood-alert` (#fb4934), `mood-sleepy` (#928374) y `mood-neutral` (sin
  clase/color por defecto). Lo visual es smoke manual (GTK fuera de la suite).

### S3 — `ana/mood.py`: catálogo, líneas y quiet hours (puro, sin I/O)

- `MOODS = ("neutral", "happy", "curious", "alert", "sleepy")`.
- `base_mood(hour: int) -> str`: 0-5 → `sleepy`, 6-11 → `curious`,
  12-17 → `happy`, 18-21 → `neutral`, 22-23 → `sleepy`.
- Event kinds: `notification`, `battery_low`, `battery_ac`, `command_done`,
  `generic`. `pick_reaction(kind, hour=None) -> tuple[str, str]` devuelve
  `(mood, linea)` con mood conocido y línea en español, sin emoji, sin
  markdown, sin salto de línea; variantes por kind (>= 2 c/u) elegidas al
  azar; `battery_low` usa la línea con `{pct}` sin formato (lo formatea el
  caller) — para el caller sin pct se provee `battery_low_line(pct)`.
- `pick_mood(hour=None) -> str` = `base_mood` con jitter: 20% de las veces
  sube un paso en la escala `sleepy < neutral < happy < curious` (test con
  `random` semillado/monkeypatcheado).
- `parse_quiet(spec: str) -> tuple[int, int]`: `"22:00-08:00"` → `(22, 8)`,
  24h, soporta cruce de medianoche; `""` → `(0, 0)` (sin quiet); formato
  inválido levanta `ValueError`.
- `quiet_now(now_hour: int, quiet: tuple[int, int]) -> bool`; `(0,0)` es
  siempre False.
- `mood.py` NO importa `waifu`, `cli` ni toca el FIFO: es lógica pura.

### S4 — config `[react]`

- Nueva tabla opcional en `~/.config/ana/config.toml`:
  ```toml
  [react]
  enabled = true
  quiet_hours = ""            # "22:00-08:00"; "" = sin silencio
  min_interval_seconds = 20   # debounce entre reacciones
  llm = false                 # turnos LLM por evento (opt-in, privacidad)
  fallback_notify = true      # notify-send cuando no hay overlay
  ```
- `load_config` valida: tipos (`bool`/`str`/`int`), `quiet_hours` vía
  `mood.parse_quiet` (formato inválido → `ConfigError`), y rechaza keys
  desconocidas dentro de `[react]` con mensaje accionable (patrón de
  `[screen]`). `Config` lleva `react: ReactConfig` con defaults.
- La plantilla de `ana init` (CONFIG_TEMPLATE) incluye el bloque `[react]`
  comentado con sus defaults.

### S5 — `ana/react.py`: reactor + fuentes de eventos

- `Reactor` con seams inyectables (`send`, `notify_fallback`, `now`,
  `sources`, `llm_reply`): quiet hours suprime la reacción (mood tampoco se
  envía); debounce `min_interval_seconds` entre reacciones con línea;
  `force=True` (CLI) salta debounce.
- `fifo_listening() -> bool`: intenta abrir el FIFO en `O_WRONLY|O_NONBLOCK`
  (True si hay lector; ENOENT/ENXIO → False). Sin lector y
  `fallback_notify` → `notify-send -a Ana <linea>`.
- Fuentes:
  - `NotificationSource`: subprocess `gdbus monitor --session --dest
    org.freedesktop.Notifications`; parsea `Notify` para app name + summary;
    IGNORA notificaciones con app `Ana` (anti-bucle con el fallback) y las
    que `quiet_hours` suprima en el momento de llegada.
  - `BatterySource`: poll de `/sys/class/power_supply/*` cada 30 s (seam
    `sysfs_root`): transición a enchufado → `battery_ac`; capacidad ≤ 15 y
    sin AC → `battery_low` con pct.
  - `MoodTicker`: cada `idle_mood_minutes` (default 15, env
    `ANA_REACT_IDLE_MINUTES`) envía SOLO `{"type":"mood"}` con
    `mood.pick_mood()` (sin línea, sin debounce).
- `run_watch(cfg_path)` corre hasta SIGINT/SIGTERM; fuentes en threads con
  un `queue` hacia el loop principal; cada reacción:
  1. `kind, detail = event`; si quiet → sale;
  2. `(mood, line) = mood.pick_reaction(kind, hour)` (con `{pct}` cuando
     aplica);
  3. si `cfg.react.llm` → `llm_reply(cfg, descripcion_del_evento)` (turno
     único, sin tools, con `ProviderClient.stream_turn`; la respuesta es la
     línea) — el texto de notificaciones NUNCA sale si `llm=false`;
  4. `waifu_send({"type":"mood",...})` + `waifu_send({"type":"say",...})`
     o fallback `notify-send`.
- `ana react` (one-shot, siempre `force=True`): con `--event <kind>` usa
  `pick_reaction`; con texto libre manda `generic` con ese texto (sanitizado
  por `waifu_send`); `--llm` genera la línea con el modelo; imprime qué hizo
  (`(waifu: mood=curious)` / `(aviso de escritorio: ...)`).

### S6 — CLI y docs

- `ana react [texto...] [--event KIND] [--llm] [--no-fallback]` y
  `ana watch` como comandos posicionales nuevos (choices + nargs para el
  texto). `ana watch` con `react.enabled = false` imprime
  `(react deshabilitado en la config)` y sale con código 0.
- `--help` de `ana` describe ambos comandos.
- README: sección "Reacciones (ana watch)" con ejemplo de config, ejemplo
  de `ana react` desde un hook de shell (p. ej. junto a `inir hook`) y nota
  de privacidad (`llm=false` por defecto: nada sale de la máquina).

### S7 — verificación

- Suite completa en verde (`pytest`), tests nuevos por spec (RED→GREEN).
- Smoke E2E manual: `ana watch` en background + `notify-send -a OtraApp "hola"`
  → línea/mood en el FIFO (o `notify-send -a Ana` de fallback sin overlay);
  `ana react "prueba"` idem; notificación propia de Ana NO genera reacción.

- L7 (requisito nuevo del usuario, verbatim): "Una duda y esta nueva
  integracion tiene en cuenta el modo fullscreen de los juegos? ya que
  gran parte de las notificaciones no se muestran y lo mas probable que
  estas no se vean, que esta bien. Pero no se vera a la waifu, que eso si
  se debe de ver. Solo que no debe de poder interactuar, asi evito que
  perjudique en mitad de partida." Decisiones (ask_user_question):
  detección = "Cualquier fullscreen" (sin lista de apps); supresión =
  "Solo sin avisos de escritorio" (la línea SÍ va al subtítulo);
  waifu = "Encima del juego, mismo monitor" (re-anclaje en runtime).
- L8 (evidencia): sesión actual = Umbriel (XDG_CURRENT_DESKTOP=umbriel,
  no KWin); `umbriel windows --json` expone por ventana `fullscreen`,
  `output`, `visible`, `focused` (verificado en vivo: Fortnite fullscreen
  en DP-1). gtk4-layer-shell gir: `set_monitor` sobre ventana mapeada la
  remapea → re-anclaje en runtime soportado. Spec nueva: S8, task T8.

### S8 — modo fullscreen (amenda S5; decisiones L7)

- Detección: **cualquier ventana fullscreen** (sin lista de apps),
  vía `umbriel windows --json`: hay fullscreen si alguna ventana
  `visible` tiene `fullscreen: true` (prioridad la `focused`); `output`
  = el conector de esa ventana. Si `umbriel` no existe o falla → sin
  detección y comportamiento actual (fail closed, igual que screen.py).
- `FullscreenSource` (poll, intervalo por defecto 2s, edge-triggered):
  emite `{"kind":"fullscreen","active":bool,"output":conector|None}`
  SOLO en cambios de estado. `query_fullscreen()` → `(bool, output|None)`
  para el one-shot (consulta fresca en proceso aparte).
- Supresión: con fullscreen activo el Reactor NO usa el fallback
  `notify-send` (status `noop` si no hay overlay); la línea SÍ va al
  FIFO (`mood` + `say`) si hay overlay escuchando. `ana react` consulta
  `query_fullscreen()` en vivo. Todo lo demás (quiet, debounce, mood
  ticker) sigue igual.
- Overlay: nuevo evento `{"type":"monitor","monitor":"<conector>"}`
  con `""` = restaurar la selección inicial (regla avoid-DP-1);
  `parse_monitor(line) -> str|None` en waifu.py (contrato tipo
  `parse_mood`; estado/say/quit sin cambios). El overlay aplica con
  `Gtk4LayerShell.set_monitor` en runtime (gir lo permite) y no hace
  nada si el conector ya es el actual.
- run_watch: el evento fullscreen → (a) actualiza el estado compartido
  del proceso, (b) reenvía el evento `monitor` al overlay (conector al
  entrar, `""` al salir) con el seam `send` inyectable.
- Tests: `parse_monitor` (conector, restore, garbage, sin romper
  parse_event); `FullscreenSource.poll` (cambio, sin cambio, umbriel
  falla → sin eventos); Reactor con fullscreen (sin notify, línea al
  FIFO; sin overlay → noop); run_watch reenvía monitor; CLI one-shot
  con fullscreen mockeado.
- README: nota del modo fullscreen (detección solo bajo Umbriel;
  otras sesiones quedan como hoy).

## Tasks

| ID | Spec | Route | Commit |
|---|---|---|---|
| T1 | S2 | writer W1: `ana/waifu.py`, `ana/overlay.py`, `tests/test_waifu.py`, `tests/test_overlay_lib.py` | 3ea4e16 |
| T2 | S3 | writer W2: `ana/mood.py` (nuevo), `tests/test_mood.py` (nuevo) | 2fcea9b |
| T3 | S4 | inline: `ana/config.py`, `tests/test_config.py` | d9ba8fc |
| T4 | S5 | inline: `ana/react.py` (nuevo), `tests/test_react.py` (nuevo) | 81d621d |
| T5 | S6 | inline: `ana/cli.py`, `tests/test_cli.py` | 3cd79d8 |
| T6 | S6 | inline: `README.md` | 3cd79d8 |
| T7 | S7 | inline: suite + smoke E2E + commits en `feat/ana-react` | 70727a1 (doc) |
| T8 | S8 | writer: `ana/react.py`, `ana/waifu.py`, `ana/overlay.py`, `README.md`, `tests/test_react.py`, `tests/test_waifu.py`, `tests/test_overlay_lib.py` | 295852a |

## Log

- L1 (verbatim): "Amigo se puede hacer algo como lo que hace la shell de inir,
  que tnego instalada. Tiene la capacidad de interactuar o reaccionar sobre lo
  que estoy haciendo. Es viable para este proyecto y tambien si se puede
  agregar alguna waifu. Busca opciones que encajen con el proyecot y agregalo."
- L2 (decisión del usuario, ask_user_question): enfoque = "Daemon de eventos en
  Ana"; waifu = "Ampliar la waifu actual (emociones/estados, poses, mood y
  líneas idle reactivas, sin assets nuevos)".
- L3 (exploración): iNiR reacciona vía `qs ipc call` → `inir <familia> <fn>`
  (mascot/appearWithLine, mascotMood, ai run, hook, connections); Ana no tiene
  daemon ni loop de eventos — solo turnos invocados. Fase 4 del roadmap
  ("emotion tags") queda cubierta por S2.
- L4 (implementación, desviación técnica de S5): `gdbus monitor` solo imprime
  señales y NUNCA ve el method call `Notify` (verificado en vivo), así que la
  fuente de notificaciones usa `dbus-monitor` con match rule
  `type='method_call',interface='org.freedesktop.Notifications',member='Notify'`.
  El resto del spec se implementó tal cual.
- L5 (progreso, sesión pausada por reinicio del usuario): T1-T6 COMPLETADOS
  y verificados — W1 (mood protocol, 61 tests), W2 (ana/mood.py, 75 tests),
  T3 config [react] (RED 12 → GREEN 40), T4 ana/react.py (RED 4 → GREEN 35),
  T5 CLI (RED 9 → GREEN 71), T6 README §Desktop reactions. Suite completa:
  **568 passed**. Smoke en vivo: `ana react "prueba E2E de reacción"` →
  `(aviso de escritorio: prueba E2E de reacción)` rc=0 (sin overlay, fallback
  notify-send OK). PENDIENTE al reanudar: (a) smoke de `ana watch` con
  notify-send ajeno → reacción + anti-bucle (el intento quedó incompleto:
  se vio el notify de OtraApp pero el grep de app "Ana" dio 0 — reintentar);
  (b) T7: commits en `feat/ana-react` (árbol SIN commitear, 5 slices:
  waifu → mood → config → react → cli+README, más docs(odd)); (c) assess
  RDD al cierre. Trabajos en background (ana watch, dbus-monitor) ya
  detenidos.
- L6 (smoke E2E de `ana watch` + fix): el primer smoke destapó un defecto
  del `NotifyParser`: el registro se emitía recién con el SIGUIENTE header,
  así que la última notificación antes de un período tranquilo nunca
  reaccionaba (la reacción a "Título smoke 2" llegó ~80s después, con el
  siguiente trigger). Fix: emisión al llegar el `int32` final de la
  firma de Notify (con header/flush como red de seguridad) + 2 tests de
  regresión (`TestNotifyParserEagerEmit`). Smoke final en vivo: trigger
  18:33:08 → notificación de Ana ≤3s; a los 25s (debounce vencido) sigue
  en 1 → anti-bucle confirmado (filtro de app "ana" en run_watch).
  Resultado: T7 smoke (a) COMPLETADO; quedan commits y assess RDD.
- L9 (cierre review RDD): lineage `review-e7113e2e00f2d4ee` **APROBADA**
  (consent del usuario binding 6f24257d, tier high, 4 lentes, budget 200).
  El reviewer `hy4-flash` causó 2 admisiones rechazadas por payloads mal
  formateados (faltaban evidence_class/causal_disposition y
  id/lens/location/severity/claim) → cada STATUS reofreció el slot y el
  run nuevo entró. Hallazgo bloqueante **R4-1** (CRITICAL: LLM síncrono
  en el loop del watch) → corrección **cdf6ac2** (`_llm_line` con
  `llm_timeout` en hilo daemon + worker de reacciones en run_watch;
  4 tests nuevos, suite **613 passed**) → validador dirigido admitió →
  approved → acknowledge (authority burned, entrega = política repo
  normal). R4-2 (fullscreen suprimía el FIFO) quedó **refutado**.
  13 advisory findings no bloqueantes quedan como follow-ups: minutos
  descartados en quiet_hours (R2-1/R3-4), orden noop-vs-llm (R2-2),
  R2-3 = falso positivo (fullscreen hace `continue`, no llega a
  pick_reaction), flags globales --llm/--no-fallback (R2-4), estado
  estático del log (R2-5), stdin post-quit (R3-1), primer dir sysfs para
  capacity (R3-2), quotes escapadas en el parser (R3-3), nargs absorbe
  flags (R3-5), apply_monitor sin try en enumeración (R4-3).
