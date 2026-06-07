"""Secuencia del pipeline offline (eje unico: Orquestador). 16 mensajes.

Lifelines: Operador del pipeline (actor) - Orquestador del pipeline -
FastF1 - Almacenamiento de artefactos. Los pasos 4,6,8,9,10,12,13 son
auto-mensajes (procesamiento interno de cada fase).
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from _seq_helpers import self_msg
sys.path.insert(0, str(pathlib.Path('/home/sergio/TFG/f1-timeseries-tfg/.claude/skills/diagramas-tfg-drawio/lib')))
from drawio_tfg import Diagram, YELLOW, GREEN, GRAY, BLUE

TOP, BOTTOM = 40, 880
d = Diagram('Secuencia pipeline', page_w=1200, page_h=940)

OP, ORQ, FF, ALM = 110, 360, 770, 1050
d.actor_lifeline('Operador del pipeline', OP, TOP, BOTTOM)
d.lifeline('Orquestador del pipeline', ORQ, *YELLOW, TOP, BOTTOM, hw=180)
d.lifeline('FastF1', FF, *GRAY, TOP, BOTTOM)
d.lifeline('Almacenamiento de artefactos', ALM, *GREEN, TOP, BOTTOM, hw=190)

# activacion principal del Orquestador
d.activation(ORQ, 120, 815, *YELLOW)
# activacion breve de FastF1 (descarga)
d.activation(FF, 162, 205, *GRAY)
# activaciones breves del Almacenamiento (cada persistencia/exportacion)
for y in (290, 380, 560, 695, 735):
    d.activation(ALM, y, y + 22, *GREEN)

# mensajes
d.message(OP + 22, ORQ - 6, 120, 'ejecutarPipeline()')
d.message(ORQ + 6, FF - 6, 165, 'descargarSesiones()')
d.message(FF - 6, ORQ + 6, 200, 'telemetria y metadatos', ret=True)
self_msg(d, ORQ, 230, 'remuestrear 1 Hz y filtrar vueltas limpias')
d.message(ORQ + 6, ALM - 6, 290, 'persistir dataset base')
self_msg(d, ORQ, 320, 'ingenieria y seleccion de caracteristicas')
d.message(ORQ + 6, ALM - 6, 380, 'persistir dataset final')
self_msg(d, ORQ, 410, 'entrenar y comparar modelos (CV)')
self_msg(d, ORQ, 455, 'optimizar hiperparametros (Optuna)')
self_msg(d, ORQ, 500, 'seleccionar modelo activo')
d.message(ORQ + 6, ALM - 6, 560, 'persistir modelo activo y metricas')
self_msg(d, ORQ, 590, 'detectar anomalias (residuo, umbrales, severidad)')
self_msg(d, ORQ, 635, 'generar SHAP global y local')
d.message(ORQ + 6, ALM - 6, 695, 'persistir anomalias y explicabilidad')
d.message(ORQ + 6, ALM - 6, 735, 'exportar artefactos del dashboard (JSON)')
d.message(ORQ - 6, OP + 22, 790, 'resumen de ejecucion (sesiones cargadas/omitidas)', ret=True)

out = '/home/sergio/TFG/f1-timeseries-tfg/docs/diagramas/drawio/09d_secuencia_pipeline.drawio'
print(d.emit(out))
