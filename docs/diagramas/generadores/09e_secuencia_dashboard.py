"""Secuencia del dashboard: el frontend solo carga y renderiza, nunca recalcula.

Lifelines: Usuario analista (actor) - Dashboard (React) - Artefactos JSON.
Prueba visual de RN-003 (sin recalculo en cliente).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path('/home/sergio/TFG/f1-timeseries-tfg/.claude/skills/diagramas-tfg-drawio/lib')))
from drawio_tfg import Diagram, BLUE, YELLOW

TOP, BOTTOM = 40, 580
d = Diagram('Secuencia dashboard', page_w=1140, page_h=640)

USR, DASH, JSON = 120, 500, 920
d.actor_lifeline('Usuario analista', USR, TOP, BOTTOM)
d.lifeline('Dashboard (React)', DASH, *BLUE, TOP, BOTTOM, hw=160)
d.lifeline('Artefactos JSON', JSON, *YELLOW, TOP, BOTTOM, hw=150)

# activacion del Dashboard durante toda la interaccion
d.activation(DASH, 120, 545, *BLUE)
# activaciones breves de los Artefactos JSON (cada carga)
for y0, y1 in ((165, 205), (250, 290), (425, 465)):
    d.activation(JSON, y0, y1, *YELLOW)

d.message(USR + 22, DASH - 6, 120, 'abrir dashboard')
d.message(DASH + 6, JSON - 6, 165, 'cargar global_state.json')
d.message(JSON - 6, DASH + 6, 205, 'estado global (metricas, umbrales)', ret=True)
d.message(DASH + 6, JSON - 6, 250, 'cargar laps_index.json')
d.message(JSON - 6, DASH + 6, 290, 'indice de vueltas anomalas', ret=True)
d.message(DASH - 6, USR + 22, 335, 'lista de vueltas anomalas', ret=True)
d.message(USR + 22, DASH - 6, 385, 'seleccionar vuelta')
d.message(DASH + 6, JSON - 6, 425, 'cargar lap_{LapUID}.json')
d.message(JSON - 6, DASH + 6, 465, 'telemetria, referencia, predicciones, scores y SHAP local', ret=True)
d.message(DASH - 6, USR + 22, 515, 'render: circuito, severidad, telemetria, referencia, metricas y SHAP', ret=True)

out = '/home/sergio/TFG/f1-timeseries-tfg/docs/diagramas/drawio/09e_secuencia_dashboard.drawio'
print(d.emit(out))
