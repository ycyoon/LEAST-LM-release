"""Restore all split record payloads, then verify the current source manifest."""
from pathlib import Path,PurePosixPath
import hashlib,json,os,tempfile
ROOT=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def safe(relative):
    p=PurePosixPath(relative)
    assert not p.is_absolute() and '..' not in p.parts
    return ROOT.joinpath(*p.parts)

def main():
    restored=[]
    for entry in json.loads((ROOT/'ARCHIVES.json').read_text()):
        mp=safe(entry);manifest=json.loads(mp.read_text());folder=mp.parent
        assert PurePosixPath(manifest['output']).name==manifest['output']
        target=folder/manifest['output']
        for part in manifest['parts']:
            assert PurePosixPath(part['file']).name==part['file']
            p=folder/part['file'];assert p.stat().st_size==part['bytes'] and sha(p)==part['sha256'],str(p)
        if target.exists():
            assert target.stat().st_size==manifest['bytes'] and sha(target)==manifest['sha256'],'Existing archive differs; it was not overwritten'
        else:
            temp=None
            try:
                with tempfile.NamedTemporaryFile(dir=folder,prefix=target.name+'.',suffix='.tmp',delete=False) as out:
                    temp=Path(out.name)
                    for part in manifest['parts']:
                        with (folder/part['file']).open('rb') as inp:
                            for b in iter(lambda:inp.read(1024*1024),b''):out.write(b)
                assert temp.stat().st_size==manifest['bytes'] and sha(temp)==manifest['sha256']
                os.link(temp,target)
            finally:
                if temp is not None:temp.unlink(missing_ok=True)
        restored.append(str(target.relative_to(ROOT)))
    source=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for name,h in source.items():assert sha(safe(name))==h,name
    print(json.dumps(dict(passed=True,restored_archives=restored,source_files_verified=len(source)),indent=2))

if __name__=='__main__':main()
