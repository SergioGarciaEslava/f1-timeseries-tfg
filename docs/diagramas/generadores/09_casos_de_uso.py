"""Diagrama de casos de uso (UML) del sistema de deteccion de anomalias F1.

Estilo TFG (Javier Santos): minimalista, ovalos pastel, actores umlActor,
frontera del sistema como caja punteada. Asociaciones = linea sin flecha;
estereotipos <<include>>/<<extend>> = linea punteada con flecha abierta y label.
"""
import sys, pathlib, html
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / '.claude' / 'skills' / 'diagramas-tfg-drawio' / 'lib'))
# la lib vive en la skill; ruta robusta
_SKILL = pathlib.Path('/home/sergio/TFG/f1-timeseries-tfg/.claude/skills/diagramas-tfg-drawio/lib')
sys.path.insert(0, str(_SKILL))
from drawio_tfg import Diagram, RED, BLUE, GRAY, TEXT

OW, OH = 230, 62          # ovalo caso de uso
PALE_RED = '#FBE4E3'
PALE_BLUE = '#E7F0FB'

d = Diagram('Casos de uso', page_w=1660, page_h=1180)


def oval(value, cx, cy, fill, stroke, w=OW, h=OH):
    s = (f'ellipse;whiteSpace=wrap;html=1;fillColor={fill};strokeColor={stroke};strokeWidth=2;'
         f'shadow=1;fontFamily=Helvetica;fontSize=12;fontStyle=1;fontColor={TEXT};')
    return d.cell(value, s, cx - w // 2, cy - h // 2, w, h)


def actor(label, cx, cy, h=70):
    s = (f'shape=umlActor;html=1;verticalLabelPosition=bottom;verticalAlign=top;outlineConnect=0;'
         f'fillColor=#FFFFFF;strokeColor={BLUE[1]};strokeWidth=2;fontFamily=Helvetica;fontSize=13;'
         f'fontStyle=1;fontColor={TEXT};')
    return d.cell(label, s, cx - 18, cy - h // 2, 36, h)


def assoc(a, b, exit=None, entry=None, points=None):
    s = (f'edgeStyle=orthogonalEdgeStyle;rounded=1;html=1;endArrow=none;startArrow=none;'
         f'strokeColor={GRAY[1]};strokeWidth=1.8;')
    if exit:  s += f'exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;'
    if entry: s += f'entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;'
    pts = ''
    if points:
        pts = '<Array as="points">' + ''.join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in points) + '</Array>'
    d.cells.append(
        f'<mxCell id="{d._id("a")}" style="{s}" edge="1" parent="1" source="{a}" target="{b}">'
        f'<mxGeometry relative="1" as="geometry">{pts}</mxGeometry></mxCell>')


def stereo(a, b, label, exit=None, entry=None):
    s = (f'edgeStyle=none;html=1;endArrow=open;endFill=0;dashed=1;dashPattern=8 6;'
         f'strokeColor=#5A6473;strokeWidth=1.8;fontFamily=Helvetica;fontSize=11;fontColor=#5A6473;'
         f'labelBackgroundColor=#FBFBFB;')
    if exit:  s += f'exitX={exit[0]};exitY={exit[1]};exitDx=0;exitDy=0;'
    if entry: s += f'entryX={entry[0]};entryY={entry[1]};entryDx=0;entryDy=0;'
    d.cells.append(
        f'<mxCell id="{d._id("s")}" value="{html.escape(label)}" style="{s}" edge="1" parent="1" '
        f'source="{a}" target="{b}"><mxGeometry relative="1" as="geometry"/></mxCell>')


# ---------- frontera del sistema ----------
BX, BY, BW, BH = 300, 20, 1150, 1140
d.cell('Sistema de deteccion de anomalias en telemetria F1',
       f'rounded=1;arcSize=2;dashed=1;dashPattern=10 6;fillColor=#FBFBFB;strokeColor=#9AA0A6;strokeWidth=2;'
       f'verticalAlign=top;align=center;spacingTop=12;fontFamily=Helvetica;fontSize=16;fontStyle=1;fontColor={TEXT};',
       BX, BY, BW, BH)

# ---------- actores (fuera de la frontera) ----------
op = actor('Operador del pipeline', 120, 420)
an = actor('Usuario analista', 120, 880)
ff = actor('FastF1\n(sistema externo)', 1560, 95)

# ---------- ovalos pipeline (columna izquierda) ----------
PCX = 520
pys = [90, 185, 280, 375, 470, 565, 660, 755]
cu = {}
pipeline = [
    ('CU-001', 'Extraer telemetria'),
    ('CU-002', 'Construir datasets'),
    ('CU-003', 'Entrenar y comparar modelos'),
    ('CU-004', 'Optimizar hiperparametros'),
    ('CU-005', 'Seleccionar y persistir el modelo activo'),
    ('CU-006', 'Detectar anomalias'),
    ('CU-007', 'Generar explicabilidad SHAP'),
    ('CU-008', 'Exportar artefactos para el dashboard'),
]
for (code, name), cy in zip(pipeline, pys):
    cu[code] = oval(f'{code}\n{name}', PCX, cy, PALE_RED, RED[1])

# CU-009 extiende CU-001 (a la derecha de CU-001)
cu['CU-009'] = oval('CU-009\nEjecutar en modo de prueba reducido', 920, 185, PALE_RED, RED[1])

# ---------- ovalos dashboard ----------
cu['CU-010'] = oval('CU-010\nExplorar y comparar anomalias', 540, 905, PALE_BLUE, BLUE[1], w=250)
SCX = 1080
subs = [
    ('Ver circuito y severidad', 600),
    ('Inspeccionar telemetria', 720),
    ('Comparar con referencia', 840),
    ('Consultar metricas', 960),
    ('Consultar explicabilidad', 1080),
]
sub_ids = []
for name, cy in subs:
    sub_ids.append(oval(name, SCX, cy, PALE_BLUE, BLUE[1], w=240, h=56))

# ---------- asociaciones actor-CU ----------
for code in ['CU-001', 'CU-002', 'CU-003', 'CU-004', 'CU-005', 'CU-006', 'CU-007', 'CU-008']:
    assoc(op, cu[code], exit=(1, 0.5), entry=(0, 0.5))
assoc(an, cu['CU-010'], exit=(1, 0.5), entry=(0, 0.5))
# FastF1 (secundario) con CU-001
assoc(cu['CU-001'], ff, exit=(1, 0.5), entry=(0, 0.5))

# ---------- estereotipos ----------
stereo(cu['CU-009'], cu['CU-001'], '«extend»', exit=(0, 0.5), entry=(1, 0.5))
for sid in sub_ids:
    stereo(cu['CU-010'], sid, '«include»', exit=(1, 0.5), entry=(0, 0.5))

out = '/home/sergio/TFG/f1-timeseries-tfg/docs/diagramas/drawio/09_casos_de_uso.drawio'
print(d.emit(out))
