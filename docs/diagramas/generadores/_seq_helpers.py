"""Helpers compartidos de secuencia para los diagramas del TFG.

Anaden a la lib de la skill: auto-mensaje (loop sobre la propia lifeline) y
una activacion breve. Se importan desde los generadores 09d/09e/09f.
"""
import pathlib, sys, html
_SKILL = pathlib.Path('/home/sergio/TFG/f1-timeseries-tfg/.claude/skills/diagramas-tfg-drawio/lib')
sys.path.insert(0, str(_SKILL))
from drawio_tfg import Diagram  # noqa: E402


def self_msg(d, xc, y, label, w=46, h=26):
    """Auto-mensaje: loop solido a la derecha de la lifeline + label a su derecha."""
    st = ('endArrow=block;html=1;rounded=0;strokeColor=#1F1F1F;strokeWidth=1.6;')
    pts = f'<Array as="points"><mxPoint x="{xc + w}" y="{y}"/><mxPoint x="{xc + w}" y="{y + h}"/></Array>'
    d.cells.append(
        f'<mxCell id="{d._id("sm")}" style="{st}" edge="1" parent="1">'
        f'<mxGeometry relative="1" as="geometry">'
        f'<mxPoint x="{xc + 6}" y="{y}" as="sourcePoint"/>'
        f'<mxPoint x="{xc + 8}" y="{y + h}" as="targetPoint"/>{pts}</mxGeometry></mxCell>')
    d.cell(label,
           'text;html=1;strokeColor=none;fillColor=none;align=left;verticalAlign=middle;'
           'fontFamily=Helvetica;fontSize=11;fontColor=#1F1F1F;',
           xc + w + 10, y - 4, 280, h + 8)
