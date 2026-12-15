import csv
import json
import numpy as np
import pytest
from PIL import Image
from submission_reference import make_submission
from audit_official_predictions import main as audit_main, sha256


def test_reference_csv_has_known_order_and_no_null_empty_class(tmp_path):
    prediction = tmp_path/'predictions'
    prediction.mkdir()
    Image.fromarray(np.array([[1,0,0],[1,0,1]],dtype=np.uint8)).save(prediction/'mask.png')
    (prediction/'prediction_manifest.json').write_text(json.dumps({'files':[
        {'input':'example.png','mask':'mask.png','shape':[2,3]}]}))
    output = tmp_path/'submission.csv'
    info = make_submission(prediction,output,'C')
    with output.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert rows[1] == {'id':'example_1','class':'1','predicted':'1 1 4 1 6 1'}
    assert rows[2]['predicted'] == rows[3]['predicted'] == ' '
    assert info['images']==1 and info['rows']==4 and info['empty_class_rows']==2


def test_auditor_checks_reference_order_and_frozen_inputs(tmp_path,monkeypatch):
    images=tmp_path/'inputs';images.mkdir()
    predictions=tmp_path/'predictions';predictions.mkdir()
    image_path=images/'example.png'
    Image.new('RGB',(3,2),'gray').save(image_path)
    mask=np.array([[1,0,2],[1,3,1]],dtype=np.uint8)
    Image.fromarray(mask).save(predictions/'mask.png')
    (predictions/'prediction_manifest.json').write_text(json.dumps({'files':[
        {'input':'example.png','mask':'mask.png','shape':[2,3]}]}))
    csv_path=tmp_path/'submission.csv'
    make_submission(predictions,csv_path,'C')
    plan=tmp_path/'plan.json'
    plan.write_text(json.dumps({'rle_order':'C','source_sha256':{},
        'inputs':[{'file':'example.png','sha256':sha256(image_path)}]}))
    output=tmp_path/'audit.json'
    monkeypatch.setattr('sys.argv',['audit','--images',str(images),'--predictions',str(predictions),
        '--csv',str(csv_path),'--plan',str(plan),'--output',str(output)])
    audit_main()
    result=json.loads(output.read_text())
    assert result['passed'] and result['rle_order']=='C' and result['rows']==4
    Image.new('RGB',(3,2),'white').save(image_path)
    with pytest.raises(ValueError,match='inputs changed'):
        audit_main()
