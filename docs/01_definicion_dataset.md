# Definicion del dataset

## Unidad de analisis

Cada fila representa una muestra temporal de telemetria dentro de una vuelta (1 Hz).

## Identificadores

- `Year`: temporada
- `GP`: gran premio
- `Driver`: piloto
- `LapNumber`: numero de vuelta en sesion
- `LapUID`: identificador unico (`Year_GP_Driver_lap_X`)
- `SampleInLap`: indice temporal dentro de vuelta

## Target

- `y_delta_d_1s` = `Distance(t+1s) - Distance(t)`

## Bloques de features

1. Telemetria base
- `Speed`, `Throttle`, `RPM`, `Brake`, `DRS`, `nGear`, `X`, `Y`, `Distance`

2. Condiciones de vuelta/contexto
- `Compound`, `TyreLife`, `FreshTyre`, `Team`, `Stint`
- meteorologia (`AirTemp`, `TrackTemp`, `Humidity`, `Pressure`, ...)

3. Features fisicas
- `Acceleration`
- `AngleChange`

4. Features rolling (ventana fija)
- medias, desviaciones, minimos, maximos en senales continuas
- media rolling para senales discretas

5. Features TSFEL
- extraidas por vuelta y alineadas por ventana deslizante
- filtradas por limpieza + correlacion + mutual information

## Regla de limpieza de vueltas

Se consideran vueltas limpias cuando:

- `IsAccurate == True`
- sin `PitInTime` ni `PitOutTime`
- no eliminadas
- `TrackStatus == "1"`
