"""Draws the 12 clips of fresh12.json from rows.json and fetches their points. As it was run on 2026-12-25."""
import json,random,time,shutil,urllib.request,urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
rows=json.load(open("rows.json")); seen={r["k"].split("/")[0] for r in json.load(open("selected24.json"))}|{p.name for p in Path("../deform360_prepared_1pct/processed").iterdir()}
line=set("001 002 003 005 067 068 069 071 072 073 074 077 078 079 080 081 123 160 161 174 181 042".split())
notthin=set("029 030 032 055 060 065 105 112 119 129 136 142 158 169 172 176 178 184 098 133 012 015".split())
def cat(k):
    i=k[:3]; o=k.split("/")[0]
    if i in line: return "line"
    if (o.endswith("-cloth") and i not in notthin) or i in ("022","075","106"): return "sheet"
    return None if o.endswith("-cloth") else "volume"
random.seed(20261225); out=[]; used=set()
for c in ("line","sheet","volume"):
    for G in (1,2):
        pool=[r for r in rows if r["static"]<.05 and r["jump"]<30 and 60<=r["n"]<=260 and r["pcd"]>=10 and r["G"]==G and cat(r["k"])==c and r["k"].split("/")[0] not in seen]
        random.shuffle(pool); n=0
        for r in pool:
            o=r["k"].split("/")[0]
            if n<2 and o not in used: used.add(o); out.append(dict(r,cat=c)); n+=1
        print(c,G,"pool",len(pool),"objects",len({r["k"].split("/")[0] for r in pool}),"taken",n)
for r in out: print(r["cat"],"hands",r["G"],r["k"],r["n"],"frames reach %.0f mm pcd %.0f MB"%(r["reach"],r["pcd"]))
tot=sum(r["pcd"] for r in out); print("total MB",round(tot)); assert tot<1000
json.dump(out,open("fresh12.json","w"),indent=1)
rev="e92deaf7e437e7e51ad464706ae647f522a279d9"; S={f["path"]:f["size"] for f in json.load(open("files.json"))}
url=lambda w:f"https://huggingface.co/datasets/brownu/deform360_processed/resolve/{rev}/{w}"
def rng(w,a,n):
    for k in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url(w),headers={"User-Agent":"python","Range":f"bytes={a}-{a+n-1}"}),timeout=60) as r:
                assert r.status==206; return r.read()
        except (urllib.error.HTTPError,OSError): time.sleep(2*2**k)
    raise OSError(w)
def get(r):
    w=f"processed/{r['k']}/pcd_clean.tar"; p=Path("files")/w
    if not (p.exists() and p.stat().st_size==S[w]):
        for k in range(6):
            try:
                t=p.with_suffix(".part")
                with urllib.request.urlopen(urllib.request.Request(url(w),headers={"User-Agent":"python"}),timeout=120) as h, open(t,"wb") as o: shutil.copyfileobj(h,o,1<<20)
                if t.stat().st_size!=S[w]: raise OSError("size")
                t.rename(p); break
            except (urllib.error.HTTPError,OSError): time.sleep(3*2**k)
    # one camera's clock, read out of the large camera archive without fetching the videos
    ts=p.parent/"aligned_timestamps.txt"
    if not ts.exists():
        c=f"processed/{r['k']}/cameras.tar"; a=0
        for _ in range(40):
            h=rng(c,a,512); name=h[:100].split(b"\0")[0].decode(); size=int(h[124:136].split(b"\0")[0].strip() or b"0",8)
            if name.endswith("aligned_timestamps.txt"): ts.write_bytes(rng(c,a+512,size)); break
            a+=512+(size+511)//512*512
    return r["k"],p.exists(),ts.exists()
with ThreadPoolExecutor(4) as ex:
    for x in ex.map(get,out): print(x)
