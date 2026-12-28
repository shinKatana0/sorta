import sys,os,json,zipfile,hashlib
from pathlib import Path
from sorta.db import connect
import sorta.exchange as e
from sorta.imaging import _extract_filmstrip, _extract_video_frame
from PIL import Image
r=Path.cwd()/"integration"
assert Path(e.__file__).resolve().is_relative_to(Path(sys.executable).resolve().parents[1])
import av
clip=Path.cwd()/'synthetic.avi'
with av.open(str(clip),'w') as video:
 stream=video.add_stream('mjpeg',rate=12)
 stream.width=320
 stream.height=240
 stream.pix_fmt='yuvj420p'
 for i in range(48):
    frame=av.VideoFrame.from_image(Image.new('RGB',(320,240),(i*5,100,150)))
    video.mux(stream.encode(frame))
 video.mux(stream.encode())
original=hashlib.sha256(clip.read_bytes()).hexdigest()
assert _extract_video_frame(clip) is not None
assert len(_extract_filmstrip(clip,4))==4
assert hashlib.sha256(clip.read_bytes()).hexdigest()==original
r.mkdir(parents=True)
db=r/'test.sqlite3'
c=connect(db)
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
orig={}
for i in [1,2,3]:
 f=r/f'Synthetic {i}.png'
 Image.new('RGB',(300,200),(30*i,110,170)).save(f)
 orig[f]=sha(f)
 c.execute('INSERT INTO files(id,path,size,mtime,ext,media_type,hash,hash_algo,indexed_at,gps_lat,gps_lon) VALUES(?,?,?,?,?,?,?,?,?,?,?)',(i,str(f),f.stat().st_size,f.stat().st_mtime,'png','photo',orig[f],'sha256','2026-01-01T00:00:00+00:00',47.37 if i==1 else None,8.54 if i==1 else None))
c.commit()
tokens=e.tokens_for(c,[1,2])
sel=[dict(row_id=str(i),token=tokens[i]) for i in (2,1)]
ref=r/'ref.zip'
result=e.export_selection(db,sel,ref,'Synthetic')
def records(path):
 with zipfile.ZipFile(path) as z:return list(map(json.loads,z.read('media.jsonl').splitlines()))
assert [a['record_id'] for a in records(ref)]==['r2','r1']
portable=r/'portable.zip'
v1=e.export_selection(db,sel,portable,'Synthetic',profile='previews')
assert v1['preview_count']==2
assert str(r).encode() not in json.dumps(records(portable)).replace('\\\\','\\').encode()
for i in range(2):
 large=r/f'rev{i+2}.gscollection'
 res=e.export_selection(db,sel,large,'Synthetic',v1['collection_id'],profile='large')
 print(res['revision'],res['cache_hits'],res['preview_count'])
 assert res['preview_count']==2 and res['revision']==i+2
 if i:assert res['cache_hits']==2
assert all(sha(k)==v for k,v in orig.items())
c.close()
(r/"originals.json").write_text(json.dumps({k.name:v for k,v in orig.items()}))
import subprocess as sp,sys,socket,time,urllib.request,hashlib,os
from pathlib import Path
p=Path.cwd()
py=Path(sys.executable)
with socket.socket() as s:
 s.bind(('127.0.0.1',0));port=s.getsockname()[1]
with open(os.devnull,'wb') as log:
 proc=sp.Popen([py,'-B','-m','sorta.cli','ui','--port',str(port)],cwd=p,stdout=log,stderr=log,env=dict(os.environ,HF_HUB_OFFLINE='1'))
 try:
  for _ in range(100):
   if proc.poll()!=None:raise RuntimeError(proc.returncode)
   try:
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open('http://127.0.0.1:'+str(port)+'/',timeout=5) as resp:
     b=resp.read(4000000)
     assert resp.status==200 and b'sorta' in b.lower()
     print('PASS',resp.status,len(b),hashlib.sha256(b).hexdigest())
     break
   except OSError:time.sleep(1)
  else:raise RuntimeError('UI timeout')
 finally:
  if proc.poll()==None:proc.terminate()
  proc.wait(30)
