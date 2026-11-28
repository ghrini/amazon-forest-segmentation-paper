"""Independent checks of the label repair and splits (PIL + shapely-free; no prepare_data import)."""
import csv, glob, hashlib, os
import numpy as np
from collections import Counter, defaultdict
from PIL import Image, ImageDraw
HERE=os.path.dirname(os.path.abspath(__file__)); DATA=os.path.join(HERE,"..","data")
SRC="YOLO_Seg_Dataset"; B=chr(92)
lp=lambda p: B*2+"?"+B+os.path.abspath(p)
def rd(p):
    with open(lp(p),"rb") as f: return np.array(Image.open(f))
def polys(p):
    out=[]
    for l in open(lp(p)):
        t=l.split(); a=np.array(t[1:],float).reshape(-1,2)*512
        out.append((int(t[0]),a))
    return out
def area(a):
    x,y=np.round(a).T; return abs(np.dot(x,np.roll(y,-1))-np.dot(y,np.roll(x,-1)))/2
agree=[];lens=Counter();dbl=[];badlab=0;single=Counter();n=0;npoly=0;short=0;trainsingle=Counter()
for sp in ("train","val","test"):
    for ip in sorted(glob.glob(f"{SRC}/{sp}/images/*.png")):
        st=os.path.basename(ip)[:-4]; n+=1
        gt=rd(os.path.join(DATA,"official",sp,"masks",st+".png"))
        raw=polys(f"{SRC}/{sp}/labels/{st}.txt"); npoly+=len(raw)
        short+=sum(len(a)<3 for _,a in raw)
        im=Image.new("L",(512,512),255); d=ImageDraw.Draw(im); u=[Image.new("1",(512,512)) for _ in (0,1)]
        for c,a in sorted(raw,key=lambda t:-area(t[1])):
            xy=[tuple(map(int,q)) for q in np.round(a)]
            if len(xy)>=3:
                d.polygon(xy,fill=c,outline=c); ImageDraw.Draw(u[c]).polygon(xy,fill=1,outline=1)
        m=np.array(im); agree.append((m==gt).mean()); dbl.append((np.array(u[0])&np.array(u[1])).mean())
        s=set(np.unique(gt))-{255}
        if len(s)==1: single[(sp,next(iter(s)))]+=1
print("tiles",n,"polys",npoly,"short",short,"double-labelled % (PIL)",100*np.mean(dbl))
print("independent painter's raster agrees with masks: mean %.5f min %.5f"%(np.mean(agree),np.min(agree)))
print("single-class tiles (strict, orig split):",dict(single))
rows=list(csv.DictReader(open(os.path.join(DATA,"split_assignment.csv"))))
loc=defaultdict(set)
for r in rows: loc[(r["tile"],int(r["row"]),int(r["col"]))].add(r["split"])
tr={k for k,s in loc.items() if "train" in s}
for s in ("val","test","test_geo"):
    ks=[k for k,v in loc.items() if s in v]
    print(s,len(ks),"locations touching train:",sum((t,r+a,c+b) in tr for t,r,c in ks for a in(-1,0,1) for b in(-1,0,1)))
vt={k for k,s in loc.items() if "val" in s}; te=[k for k,s in loc.items() if "test" in s]
print("test locations touching val:",sum(any((t,r+a,c+b) in vt for a in(-1,0,1) for b in(-1,0,1)) for t,r,c in te),"of",len(te))
o=defaultdict(set)
for r in rows:o[(r["tile"],int(r["row"]),int(r["col"]))].add(r["orig_split"])
ot=[k for k,s in o.items() if "test" in s]; otr={k for k,s in o.items() if "train" in s}
print("orig test tiles w/ train neighbour:",sum(any((t,r+a,c+b) in otr for a in(-1,0,1) for b in(-1,0,1) if (a,b)!=(0,0)) for t,r,c in ot),"of",len(ot),"multi-split locations",sum(len(s)>1 for s in o.values()))
h=defaultdict(list)
for r in rows:
    f=f"{SRC}/{r['orig_split']}/images/{r['stem']}.png"; h[hashlib.md5(open(lp(f),"rb").read()).hexdigest()].append((r["orig_split"],r["split"]))
print("identical images:",[v for v in h.values() if len(v)>1])
print("gaps per pair: folder counts",{s:len(glob.glob(os.path.join(DATA,"spatial",s,"masks","*.png"))) for s in("train","val","test","test_geo")})
print("scenes",Counter(r["scene"] for r in rows))
for s in("_19_09","_19_08"):
    print([ (r["orig_split"],r["split"]) for r in rows if r["stem"].startswith("S2A_MSIL2A_20200111T142701") and r["stem"].endswith(s)])
