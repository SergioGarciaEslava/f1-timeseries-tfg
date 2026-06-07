# Diseño: vídeo demo del TFG con Remotion (`Demotfg/`)

Fecha: 2026-06-07

## Objetivo

Vídeo demo como **anexo de la memoria**: recorrido completo y narrado del sistema de
detección de anomalías en telemetría F1, mostrando el pipeline y el dashboard real.
Duración objetivo ~3:30, salida 1080p 16:9.

## Decisiones cerradas (brainstorming)

- **Propósito**: anexo de la memoria (completo, narrado).
- **Enfoque visual**: capturas/grabaciones reales de la app montadas en Remotion, más
  escenas nativas animadas para lo que no tiene pantalla (título, problema, pipeline, cierre).
- **Material**: hay que generarlo. El diseño define qué capturar; el usuario captura.
- **Narración**: voz en off generada con **ElevenLabs vía web**. El agente entrega el
  guion + ajustes; el usuario genera y descarga un mp3 por sección.
- **Duración**: ~3-4 min.
- **Formato**: 1920×1080, 30 fps.
- **Transiciones entre escenas**: cortes secos (sin `@remotion/transitions`, sin fundidos).

## Storyboard

| # | Escena | Tipo | Dur aprox | Contenido |
|---|--------|------|-----------|-----------|
| 1 | Título | Nativo | 0:12 | Tarjeta "Detección de anomalías en telemetría F1" + subtítulo TFG, fondo animado |
| 2 | Problema y objetivo | Nativo | 0:20 | Target `y_delta_d_1s`, anomalía por residual; texto animado |
| 3 | Pipeline (8 fases) | Nativo (diagrama) | 0:35 | Flujo extracción→dataset base→selección TSFEL→dataset final→baseline+Optuna→evaluación→detección→SHAP, encadenado |
| 4 | Dashboard: vuelta + circuito | Captura | 0:30 | Seleccionar vuelta en sidebar, mapa del circuito con anomalías, zoom al punto |
| 5 | Telemetría y predicción | Captura | 0:35 | speed/throttle/brake, `y_true` vs `y_hat`, residual/anomaly_score, umbral |
| 6 | Métricas de modelos | Captura | 0:28 | Tabla MAE/RMSE/R², selección de modelo, Optuna best params |
| 7 | Explicabilidad SHAP | Captura | 0:30 | SHAP global (ranking de features) + SHAP local de la anomalía |
| 8 | Cierre | Nativo | 0:15 | Conclusión + reproducibilidad/artefactos; tarjeta final |

La duración por escena es **orientativa**: la real la marca la duración del mp3 de voz de
cada sección (ver "Temporización").

## Arquitectura técnica

Proyecto existente: `Demotfg/` (scaffold Remotion 4.0.473 + React 19 + `@remotion/tailwind-v4`).

### Composición

- Una composición raíz `DemoTFG` registrada en `src/Root.tsx`, 1920×1080, 30 fps.
- `durationInFrames` **calculado**, no fijo, mediante `calculateMetadata`.

### Temporización dirigida por el audio

- `calculateMetadata` recorre el array de escenas, lee la duración real de cada mp3 de voz
  con Mediabunny (`getAudioDurationInSeconds`, ver `rules/get-audio-duration.md`) y calcula
  el `durationInFrames` de cada escena = `ceil(audioDur * fps) + paddingFrames`, y el total
  como la suma.
- Las escenas nativas sin audio aún disponible usan una duración por defecto declarada en el
  array (fallback) hasta que exista su mp3.
- Resultado: el vídeo dura exactamente lo que dura la locución; ningún audio queda cortado.

### Timeline declarativa

- `src/scenes.ts` exporta `scenes: SceneSpec[]` con
  `{ id, Component, audio?: string, fallbackSeconds: number, paddingFrames: number }`.
- El componente raíz mapea cada escena a un `<Sequence from durationInFrames>` que contiene
  el componente de escena y, si hay audio, un `<Audio src={staticFile(audio)}>`
  (de `@remotion/media`).
- Los `from` se derivan acumulando las duraciones calculadas. Añadir/quitar/reordenar
  escenas = editar este array.

### Componentes

- `src/scenes/` — un componente por escena (`01-Titulo.tsx` … `08-Cierre.tsx`).
- `src/components/`:
  - `Fondo.tsx` — gradiente oscuro estilo "Race Engineering HUD" con movimiento sutil
    (animado con `useCurrentFrame`/`interpolate`, nunca CSS).
  - `TarjetaTexto.tsx` / títulos animados (fade + slide con `spring`/`interpolate`).
  - `CapturaShot.tsx` — reutilizable para escenas 4-7: recibe imagen/clip, título, rótulo
    inferior, y opcionalmente `focus` (zona a resaltar) y parámetros Ken Burns
    (scale/translate animados). Resaltado = rectángulo/halo animado sobre la zona clave.
  - `LowerThird.tsx` — rótulo inferior por escena.
  - `PipelineDiagram.tsx` — diagrama de 8 fases que aparecen encadenadas.
- Paleta tomada de `frontend/src/styles/tokens.css` (`--bg #0B0D12`, `--accent #FF1801`,
  series telemetría, severidades) para coherencia con el dashboard.
- Tipografía con `@remotion/google-fonts` (sans tipo Inter/Archivo).

### Reglas Remotion (de la skill)

- Animaciones **solo** con `useCurrentFrame()`, `interpolate()`, `spring()`, `Easing`.
- **Prohibido**: CSS transitions/animations y clases de animación de Tailwind (no renderizan).
- Assets en `public/`, referenciados con `staticFile()`.
- `<Audio>`/`<Video>` desde `@remotion/media`.

### Dependencias nuevas

- `@remotion/media` (Audio/Video).
- `@remotion/google-fonts`.
- Mediabunny para duración de audio (según la regla de Remotion).
- NO se añade `@remotion/transitions` (cortes secos).

## Assets y nomenclatura

- `public/audio/01-intro.mp3`, `02-problema.mp3`, `03-pipeline.mp3`, `04-circuito.mp3`,
  `05-telemetria.mp3`, `06-metricas.mp3`, `07-shap.mp3`, `08-cierre.mp3`.
- `public/captures/04-circuito.png`, `05-telemetria.png`, `06-metricas.png`, `07-shap.png`
  (PNG a ≥2× de resolución para que el zoom no pixele; clip mp4 solo si una interacción lo
  requiere).

## Flujo de trabajo del usuario

1. El agente entrega `Demotfg/GUION.md`: texto exacto de locución (ES) por escena + ajustes
   ElevenLabs recomendados (voz, modelo `eleven_multilingual_v2`, stability/similarity/speed).
2. El usuario genera cada sección en ElevenLabs web, descarga el mp3 y lo guarda con el
   nombre acordado en `public/audio/`.
3. El agente entrega una **lista de tomas** para las capturas (qué vuelta, qué panel, a qué
   resolución). El usuario captura y guarda los PNG/clip en `public/captures/`.
4. El montaje se construye con **placeholders** (cajas grises rotuladas) desde el principio,
   previsualizable en `remotion studio`; al caer cada mp3/PNG sustituye a su placeholder sin
   tocar el montaje.

## Estrategia de placeholders

- `CapturaShot` y `<Audio>` detectan ausencia del asset (o reciben flag) y muestran un bloque
  gris rotulado con el id de escena y la toma esperada. Permite render/preview completos antes
  de tener material real.

## Comandos

- Preview: `cd Demotfg && npx remotion studio`
- Comprobación de un frame: `npx remotion still DemoTFG --scale=0.25 --frame=30`
- Render final: `npx remotion render DemoTFG out/demo.mp4`

## Fuera de alcance

- Subtítulos en pantalla (solo voz en off).
- Música de fondo (puede añadirse luego como una pista `<Audio>` adicional con volumen bajo).
- Generación automática de TTS (la hace el usuario en la web de ElevenLabs).

## Criterios de éxito

- El vídeo se previsualiza y renderiza sin errores con placeholders, antes de tener material.
- Al colocar los 8 mp3 y las 4 capturas, el vídeo se sincroniza solo a la locución.
- Recorre las 8 escenas del storyboard con la estética del dashboard.
- Salida 1080p 16:9, cortes secos, sin CSS transitions.
