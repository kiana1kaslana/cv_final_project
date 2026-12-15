import hashlib
import pytest
import prepare_server_metadata as module


def test_metadata_uses_authenticated_manifest_and_reuses_files(tmp_path, monkeypatch):
    files = {name: (name + ' content').encode() for name in ('README.md','class_map.json','pairs.csv')}
    manifest = ''.join(hashlib.sha256(data).hexdigest()+'  '+name+'\n' for name,data in files.items()).encode()
    files['SHA256SUMS'] = manifest
    monkeypatch.setattr(module,'TRUSTED_SUMS',hashlib.sha256(manifest).hexdigest())
    calls=[]

    class Response:
        def __init__(self,data): self.data=data
        def __enter__(self): return self
        def __exit__(self,*args): pass
        def raise_for_status(self): pass
        def iter_content(self,size): yield self.data

    def get(url,**kwargs):
        calls.append(url)
        return Response(files[url.rsplit('/',1)[-1]])
    monkeypatch.setattr(module.requests,'get',get)
    module.metadata(tmp_path)
    assert len(calls)==4
    module.metadata(tmp_path)
    assert len(calls)==4
    assert (tmp_path/'pairs.csv').read_bytes()==files['pairs.csv']
    (tmp_path/'pairs.csv').write_text('corrupted')
    files['pairs.csv']=b'bad replacement'
    with pytest.raises(ValueError,match='SHA256 mismatch'):
        module.metadata(tmp_path)
    assert (tmp_path/'pairs.csv').read_text()=='corrupted'
