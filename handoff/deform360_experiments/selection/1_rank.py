"""How much the grippers move in every episode, from metadata.json and robot.npy alone: writes rows.json. As it was run on 2026-12-25."""
import io,json,pickle,collections,re
from pathlib import Path
import numpy as np
class U(pickle.Unpickler):
    ok={("numpy","ndarray"),("numpy","dtype"),("numpy.core.multiarray","_reconstruct"),("numpy._core.multiarray","_reconstruct"),("numpy.core.multiarray","scalar"),("numpy._core.multiarray","scalar"),("numpy.core.numeric","_frombuffer"),("numpy._core.numeric","_frombuffer")}
    def find_class(self,m,n):
        if (m,n) not in self.ok: raise pickle.UnpicklingError(f"blocked {m}.{n}")
        return super().find_class(m,n)
def load(p):
    f=io.BytesIO(p.read_bytes()); v=np.lib.format.read_magic(f); (np.lib.format.read_array_header_1_0 if v==(1,0) else np.lib.format.read_array_header_2_0)(f); return U(f).load().item()
base=Path.home()/"data/deformable-baselines/deform360_index"; size=collections.defaultdict(dict)
for f in json.load(open(base/"files.json")):
    q=f["path"].split("/"); size["/".join(q[1:3])]["/".join(q[3:])]=f["size"]
ours={"/".join(p.parts[-3:-1]) for p in (Path.home()/"data/deformable-baselines/deform360_prepared_1pct/processed").glob("*/episode_*/metadata.json")}
rows=[];err=collections.Counter()
for m in sorted((base/"files/processed").glob("*/episode_*/metadata.json")):
    k="/".join(m.parts[-3:-1])
    try:
        d=json.loads(m.read_text()); n=load(m.parent/"robot/robot.npy")
        T=np.asarray(n["T_worlds"] if "T_worlds" in n else n["T_world"],float); T=T.reshape(len(T),-1,4,4)
        o=np.asarray(n["openings"] if "openings" in n else n["opening_dists"],float).reshape(len(T),-1)*1000
        a,b=int(d["start_frame"]),min(int(d["end_frame"]),len(T)-1)
    except Exception as x: err[f"{type(x).__name__}: {str(x)[:60]}"]+=1; continue
    if b-a<2: err["window<3"]+=1; continue
    w=T[a:b+1]; p=w[:,:,:3,3]*1000; st=np.linalg.norm(np.diff(p,axis=0),axis=-1); G=p.shape[1]
    reach=np.linalg.norm(p[:,None]-p[None],axis=-1).max((0,1)) if len(p)<600 else np.linalg.norm(p-p[:1],axis=-1).max(0)
    gd=np.ptp(np.linalg.norm(p[:,0]-p[:,1],axis=-1)) if G==2 else 0.
    rows.append(dict(k=k,n=b-a+1,full=len(T),G=G,reach=float(reach.max()),reachmin=float(reach.min()),static=float((st<1e-3).mean(0).max()),jump=float(st.max()),gd=float(gd),op=float(np.ptp(o[a:b+1],axis=0).max()),gb=sum(size[k].values())/1e9,pcd=size[k].get("pcd_clean.tar",0)/1e6,cam=size[k].get("cameras.tar",0)/1e9,ours=k in ours))
json.dump(rows,open(base/"rows.json","w")); print("rows",len(rows),"errors",dict(err))
A=lambda f,s:np.array([r[f] for r in s]); O=[r for r in rows if r["ours"]]
for f in ("n","reach","gd","op","gb"): print(f"{f:6s} all p10/50/90 {np.percentile(A(f,rows),[10,50,90]).round(1).tolist()} | ours median {np.median(A(f,O)):.1f} | percentile of ours' median {(A(f,rows)<np.median(A(f,O))).mean()*100:.0f}")
print("bimanual all %.2f ours %d/%d | frozen(>50%% static) all %.2f ours %d | jump>60mm all %.2f | hours in windows %.2f"%((A("G",rows)==2).mean(),(A("G",O)==2).sum(),len(O),(A("static",rows)>.5).mean(),(A("static",O)>.5).sum(),(A("jump",rows)>60).mean(),A("n",rows).sum()/30/3600))
print("OBJECTS",sorted({r["k"].split("/")[0] for r in rows}))
good=[r for r in rows if r["static"]<.2 and r["jump"]<60 and r["n"]>=60]; print("clean and >=2s",len(good))
for name,key in (("two hands, distance change",lambda r:r["gd"]),("one hand, reach",lambda r:r["reach"] if r["G"]==1 else 0)):
    print("==",name)
    for r in sorted(good,key=key,reverse=True)[:45]: print(f"{r['k']:46s} {r['n']:4d}f reach {r['reach']:4.0f} hands {r['gd']:4.0f} open {r['op']:3.0f} static {r['static']:.2f} jump {r['jump']:3.0f} pcd {r['pcd']:4.0f}MB total {r['gb']:.1f}GB")
