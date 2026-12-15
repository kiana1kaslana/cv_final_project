"""Add provenance to existing generated chart workbooks without changing chart values."""
import io
import posixpath
import sys
import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET
from openpyxl import load_workbook
from openpyxl.styles import Font
from openpyxl.utils.cell import range_boundaries,get_column_letter

target=Path(sys.argv[1]);prefix=sys.argv[2]
sources=[
 'Official SyntheWorld full-dataset pixel counts from data/syntheworld/audit.json. Divide each class count by valid pixels in its split; ignore label 255 is excluded.',
 f'Measured {prefix} synthetic-validation class Dice from analysis/{prefix}_results.json. Best validation-Dice checkpoint per variant; no official Kaggle score.'
]
if prefix=='v2':
    sources=sources[:1]
elif prefix=='full':
    sources.append('Measured full-validation macro Dice at every epoch from runs/full_*/epochs.jsonl. Vertical axis may be zoomed and is explicitly labelled on the slide.')
with zipfile.ZipFile(target) as z:parts={n:z.read(n) for n in z.namelist()}
for i,source in enumerate(sources,1):
    matches=[n for n in parts if n.endswith(f'/charts/_rels/chart{i}.xml.rels')]
    if len(matches)!=1:raise RuntimeError('Expected unique chart relationship file')
    relname=matches[0]
    relations=ET.fromstring(parts[relname]);found=[]
    for relation in relations:
        name=relation.attrib.get('Target','')
        if name.endswith('.xlsx'):
            found.append(posixpath.normpath(posixpath.join(posixpath.dirname(posixpath.dirname(relname)),name)).lstrip('/'))
    if len(found)!=1:raise RuntimeError('Expected one existing workbook per chart')
    filename=found[0];book=load_workbook(io.BytesIO(parts[filename]));sheet=book.active
    before=[[c.value for c in row] for row in sheet]
    for row in sheet:
        for cell in row:cell.font=Font(name='Microsoft YaHei',size=11,bold=cell.row==1)
    row=sheet.max_row+2;sheet.cell(row,1,'Source');sheet.cell(row,2,source)
    for cell in sheet[row]:cell.font=Font(name='Microsoft YaHei',size=10)
    for col in ['A','B','C','D','E']:sheet.column_dimensions[col].width=28
    after=[[sheet.cell(r+1,c+1).value for c in range(len(v))] for r,v in enumerate(before)]
    assert before==after
    buf=io.BytesIO();book.save(buf);parts[filename]=buf.getvalue()
    # Refresh caches from the saved worksheet's exact decimal representation.
    # XLSX serialization can change the final binary-float digit without changing a displayed value.
    with zipfile.ZipFile(io.BytesIO(parts[filename])) as package:
        sx=ET.fromstring(package.read('xl/worksheets/sheet1.xml'))
    sn={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
    numeric={c.attrib['r']:c.find('s:v',sn).text for c in sx.findall('.//s:c',sn)
             if c.find('s:v',sn) is not None and c.attrib.get('t','n')=='n'}
    chartname=relname.replace('/_rels/','/').removesuffix('.rels')
    cx=ET.fromstring(parts[chartname]);cn={'c':'http://schemas.openxmlformats.org/drawingml/2006/chart'}
    for ref in cx.findall('.//c:numRef',cn):
        formula=ref.find('c:f',cn).text
        cellrange=formula.rsplit('!',1)[1].replace('$','')
        x1,y1,x2,y2=range_boundaries(cellrange)
        cells=[f'{get_column_letter(c)}{r}' for r in range(y1,y2+1) for c in range(x1,x2+1)]
        for point in ref.findall('c:numCache/c:pt',cn):
            cell=cells[int(point.attrib['idx'])];value=point.find('c:v',cn)
            assert abs(float(value.text)-float(numeric[cell]))<1e-12
            value.text=numeric[cell]
    ET.register_namespace('c',cn['c'])
    ET.register_namespace('a','http://schemas.openxmlformats.org/drawingml/2006/main')
    ET.register_namespace('r','http://schemas.openxmlformats.org/officeDocument/2006/relationships')
    parts[chartname]=ET.tostring(cx,encoding='utf-8',xml_declaration=True)
temporary=target.with_suffix('.sources.pptx')
with zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as z:
    for name,data in parts.items():z.writestr(name,data)
temporary.replace(target)
print(f'Added source notes to {len(sources)} existing chart workbooks')
