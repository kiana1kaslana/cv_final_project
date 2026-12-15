"""Refinement comparison on the same visual proxies. No data from the test split."""
from probe_v4 import stats,B as P
from score_val_roofs import *
from segmentation.outline import *
from segmentation.roof_gate import roof_regions
from segmentation.utils import file_hash
import argparse
OUT=Path('analysis/improvement_v6')
def run(check):
    rows=json.loads((P/'points.json').read_text())
    tags=[''.join(t) for t in json.loads((P/'tree_point_labels.json').read_text())]
    grid=[(s,d) for s in [0,26,35,45] for d in [0,.5,1]]
    roofs=[(.9,0)]+[(low,radius) for low in [.4,.6,.75,.85] for radius in [3,7,12]]
    if check:
        frozen=json.loads((OUT/'outline_selection.json').read_text())['settings']
        grid=[grid[0],tuple(frozen['tree'])]
        roofs=[roofs[0],tuple(frozen['roof'])]
    td={k:[] for k in grid}
    rd={k:[] for k in roofs}
    for i in range(100):
        A=(i%4==0)==check
        R=fold(i)==('check' if check else 'dev')
        if not A and not R: continue
        rgb=np.asarray(Image.open('.v3/val_only/'+FILENAMES[i]).convert('RGB'))
        base=get(i,0)
        score=.5*(base[1]+get(i,1)[1])
        core=roof_regions(score,.9,.99,100,.25)
        if R:
            truth=target(i,core.shape)
            for k in rd:
                m=refine_roof(score,core,*k)
                rd[k].append([int((truth&m).sum()),int(m.sum()),int(truth.sum())])
        if A:
            for k in td:
                t=canopy_outline(rgb,base[3],64,*k)&~core&(base.argmax(0)!=2)
                for j in range(4):
                    if tags[j][i]=='x':continue
                    c=rows[100*j+i]
                    td[k].append((t[c['y'],c['x']],int(tags[j][i])))
    trees=[]
    for k in td:
        arr=np.asarray(td[k])
        trees.append(dict(gate=k,**stats(arr[:,0]==1,arr[:,1]==1)))
    buildings=[]
    for k in rd:
        a=np.sum(rd[k],0)
        buildings.append(dict(gate=k,dice=dice(a),counts=a.tolist()))
    def winner(cands):
        return cands[-1]['gate'] if check else max(cands,key=lambda z:z['dice'])['gate']
    settings=dict(tree=winner(trees),roof=winner(buildings))
    write_json(OUT/('outline_check.json' if check else 'outline_selection.json'),dict(settings=settings,trees=trees,buildings=buildings,
        caution='Exploratory reuse of previously inspected VAL proxies. Not a new blind evaluation.',
        sources={f:file_hash(f) for f in ['choose_outline.py','segmentation/outline.py']}))
    print(settings,[(r['gate'],round(r['dice'],4)) for r in trees],[(r['gate'],round(r['dice'],4)) for r in buildings])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--check',action='store_true')
    run(p.parse_args().check)
