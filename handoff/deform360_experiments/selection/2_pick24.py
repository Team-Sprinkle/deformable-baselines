"""Draws the 24 clips of selected24.json from rows.json. As it was run on 2026-12-25."""
import json,random
from pathlib import Path
b=Path.home()/"data/deformable-baselines/deform360_index"; rows=json.load(open(b/"rows.json"))
line=set("001 002 003 005 067 068 069 071 072 073 074 077 078 079 080 081 123 160 161 174 181 042".split())
notthin=set("029 030 032 055 060 065 105 112 119 129 136 142 158 169 172 176 178 184 098 133 012 015".split())
def cat(k):
    i=k[:3]; o=k.split("/")[0]
    if i in line: return "line"
    if (o.endswith("-cloth") and i not in notthin) or i in ("022","075","106"): return "sheet"
    if o.endswith("-cloth"): return None
    return "volume"
def ok(r): return r["static"]<.05 and r["jump"]<30 and r["n"]>=60 and r["pcd"]>=10 and not r["ours"]
random.seed(0); used=set(); out=[]
for c in ("line","sheet","volume"):
    for G,key in ((1,"reach"),(2,"gd")):
        pool=[r for r in rows if ok(r) and r["G"]==G and cat(r["k"])==c]; pool.sort(key=lambda r:-r[key]); med=pool[len(pool)//2][key]
        def take(seq,n,how):
            for r in seq:
                if n==0: break
                o=r["k"].split("/")[0]
                if o in used: continue
                used.add(o); out.append(dict(r,cat=c,how=how)); n-=1
        take(pool,2,"top"); rest=[r for r in pool if r[key]>=med]; random.shuffle(rest); take(rest,2,"random")
        print(c,"hands",G,"pool",len(pool),"median %.0fmm"%med)
for r in out: print(f"{r['cat']:7s} hands {r['G']} {r['how']:6s} {r['k']:42s} {r['n']/30:5.1f}s reach {r['reach']:4.0f} hand-distance {r['gd']:4.0f} pcd {r['pcd']:4.0f}MB images {r['cam']:.2f}GB all {r['gb']:.1f}GB")
print("n",len(out),"pcd GB %.2f"%(sum(r["pcd"] for r in out)/1e3),"images GB %.1f"%sum(r["cam"] for r in out),"all GB %.1f"%sum(r["gb"] for r in out),"seconds %.0f"%(sum(r["n"] for r in out)/30))
json.dump(out,open(b/"selected24.json","w"),indent=1)
