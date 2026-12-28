"""Validate only the isolated guest's installed files against the expected installer payload."""
import hashlib,os,sys,json,ctypes,importlib.metadata as md,subprocess as sp,zipfile
from pathlib import Path
if sys.flags.optimize:
 raise RuntimeError('Assertions must be enabled for installed verification')
root=Path(sys.executable).parents[1]
input=Path(__file__).parent
def sha(f):
 with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def inspect():
 expected=json.loads((input/'candidate.json').read_bytes())
 observed={f.relative_to(root).as_posix():sha(f) for f in root.rglob('*') if f.is_file()}
 for name in ('unins000.exe','unins000.dat'):
    del observed[name]
 assert len(observed)==expected['count'] and len(observed)>1000
 digest=hashlib.sha256(''.join(n+'\0'+observed[n]+'\n' for n in sorted(observed)).encode()).hexdigest()
 assert digest==expected['inventory']
 import certifi
 assert Path(os.environ['SSL_CERT_FILE']).resolve()==Path(certifi.where()).resolve()
 assert Path(certifi.where()).resolve().is_relative_to(root)
 assert all(Path(p).resolve().is_relative_to(root) for p in sys.path if p)
 assert json.loads((root/'sorta-install.json').read_bytes())['version']=='0.7.0'
 assert sys.version_info[:2]==(3,13)
 assert not any(n.lower().endswith(('lfw_subset.npy','tom_hanks_54745.png','insightface/data/images/t1.jpg')) or 'buffalo_l' in n.lower() or 'opencv_videoio_ffmpeg' in n.lower() or Path(n).name.lower().startswith(('libx264','libx265','x264','x265')) for n in observed)
 assert observed['NOTICE']==observed['lib/sorta-0.7.0.dist-info/licenses/NOTICE']
 assert len([x for x in md.distributions(path=[str(root/'lib')]) if x.metadata['Name'].lower().startswith('opencv')])==1
 assert md.version('sorta')=='0.7.0'
 import av,cv2,pillow_heif
 assert av.__version__=='18.0.0' and md.version('pillow-heif')=='1.9.0'
 assert not cv2.videoio_registry.hasBackend(cv2.CAP_FFMPEG)
 assert not {'libx265','libx264'}&av.codecs_available
 assert '1.23.7' in str(pillow_heif.libheif_info()) and '1.1.3' in str(pillow_heif.libheif_info())
 assert not pillow_heif.libheif_info()['HEIF']
 from PIL import Image
 pillow_heif.register_heif_opener()
 f=input/'synthetic-exif.heic'
 h=sha(f)
 with Image.open(f) as im:
    im.load()
    assert im.width>0 and im.height>0
    im.thumbnail((48,48))
    assert max(im.size)<=48
 assert sha(f)==h
 from sorta.exif import exiftool_binary
 from sorta.portable_preview import render_preview
 import io
 assert Path(exiftool_binary()).samefile(root/'exiftool/exiftool.exe')
 for name in ('synthetic-exif.heic','synthetic-matrix.heic'):
    photo=input/name
    before=sha(photo)
    payload,width,height=render_preview(photo,'photo','balanced')
    assert (width,height)==(360,640) and sha(photo)==before
    with Image.open(io.BytesIO(payload)) as decoded:
        assert decoded.getpixel((180,50))[0]>200
        assert decoded.getpixel((180,590))[1]>200
        assert not decoded.getexif()
 get=ctypes.windll.kernel32.GetModuleHandleW
 get.restype=ctypes.c_void_p
 for name in ('av.libs/avutil*.dll','heif-*.dll','libde265-*.dll'):
    native,=(root/'lib').glob(name)
    handle=get(native.name)
    assert handle
    buf=ctypes.create_unicode_buffer(32768)
    assert ctypes.windll.kernel32.GetModuleFileNameW(ctypes.c_void_p(handle),buf,len(buf))
    assert Path(buf.value).samefile(native)
    if name.startswith('av.libs'):
        version=ctypes.CDLL(str(native)).av_version_info
        version.restype=ctypes.c_char_p
        assert version()==b'8.1.4'
 assert not get('x265.dll')
if __name__=='__main__':
 if sys.argv[1]=='inspect':inspect()
 elif sys.argv[1]=='exchange':
    base=Path.cwd()/'integration'
    orig=json.loads((base/'originals.json').read_bytes())
    assert all(sha(base/k)==v for k,v in orig.items())
    with zipfile.ZipFile(base/'ref.zip') as z:
        cid=json.loads(z.read('manifest.json'))['collection_id']
        records=[json.loads(line) for line in z.read('media.jsonl').splitlines()]
        assert [r['record_id'] for r in records]==['r2','r1']
        assert records[1]['original_gps']['point']=={'latitude':47.37,'longitude':8.54}
    with zipfile.ZipFile(base/'portable.zip') as z:
        assert len(z.read('media.jsonl').splitlines())==2
    plan=base/'plan.json'
    steps=[
        dict(Action='import',Path=str(base/'ref.zip'),ExpectedDecision='AcceptNew',
             ExpectedRecordIds=['r2','r1'],ExpectedCount=2,ExpectedMapCount=1),
        dict(Action='filter',Filter='WithGps',ExpectedCount=1,VisibleIds=['r1']),
        dict(Action='filter',Filter='NoGps',ExpectedCount=1,VisibleIds=['r2']),
        dict(Action='filter',Filter='All',ExpectedCount=2),
        dict(Action='import',Path=str(base/'ref.zip'),ExpectedDecision='Noop',
             ExpectedRecordIds=['r2','r1'],ExpectedCount=2),
    ]
    plan.write_text(json.dumps(dict(SyntheticRoot=str(base),Steps=steps)))
    geo=input/'GeoStack-0.5.6-windows-x64.zip'
    folder=Path.cwd()/'consumer'
    assert sha(geo)=='d60721a19eb20c20d514042b7a984a8661103030c7fd9ec1c87f2e8fa2acf41e'
    with zipfile.ZipFile(geo) as z:z.extractall(folder)
    app=folder/'GeoStack/GeoStack.exe'
    profile=folder/'profile'
    profile.mkdir()
    sp.run([app,'--data',profile,'--verify-collections',plan],cwd=app.parent,timeout=160,check=True)
    assert json.loads((profile/'collection-verification.json').read_bytes())['Status']=='PASS'
    plan.write_text(json.dumps(dict(SyntheticRoot=str(base),Steps=[dict(Action='source',CollectionId=cid,ExpectedCount=2,ExpectedRecordIds=['r2','r1'])]+steps[1:])))
    (profile/'collection-verification.json').unlink()
    sp.run([app,'--data',profile,'--verify-collections',plan],cwd=app.parent,timeout=160,check=True)
    assert json.loads((profile/'collection-verification.json').read_bytes())['Status']=='PASS'
    assert all(sha(base/k)==v for k,v in orig.items())
 else:raise ValueError('Unexpected phase')
