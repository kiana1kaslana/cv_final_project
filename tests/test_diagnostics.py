import csv
import json
import numpy as np
import pytest
import torch
from PIL import Image
from analyze_validation import diagnose
from segmentation.model import build_model
from segmentation.utils import file_hash


def test_validation_diagnostics_and_identity_guard(tmp_path):
    root=tmp_path/'data';(root/'manifests').mkdir(parents=True)
    Image.fromarray(np.full((32,32,3),128,dtype=np.uint8)).save(root/'image.png')
    mask=np.zeros((32,32),dtype=np.uint8);mask[:,16:]=1;mask[0]=255
    Image.fromarray(mask).save(root/'mask.png')
    manifest=root/'manifests/validation.csv'
    with manifest.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(['id','split','image','mask'])
        writer.writerow(['fixture','val','image.png','mask.png'])
    config={'size':32,'batch_size':1,'model':{'width':8,'pretrained':False,'context':False,'boundary':False}}
    checkpoint=tmp_path/'model.pt'
    torch.save({'model':build_model(config['model']).state_dict(),'config':config,
                'initialization':'random_from_scratch','manifest_hashes':{'validation':file_hash(manifest)}},checkpoint)
    result=diagnose(checkpoint,root,tmp_path/'diagnostics',device='cpu',workers=0)
    assert np.asarray(result['confusion_matrix']).sum()==31*32
    diagnostic=json.loads((tmp_path/'diagnostics/diagnostics.json').read_text())
    assert [p['selection'] for p in diagnostic['selected_panels']]==['fixed_first','worst_macro_dice','worst_pixel_accuracy']
    assert diagnostic['official_kaggle_score'] is False
    manifest.write_text(manifest.read_text()+'\n')
    with pytest.raises(ValueError,match='manifest mismatch'):
        diagnose(checkpoint,root,tmp_path/'rejected',device='cpu',workers=0)
