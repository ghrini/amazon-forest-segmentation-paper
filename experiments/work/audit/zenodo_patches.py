import csv,glob,os,sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
W=os.path.join(os.path.dirname(os.path.abspath(__file__)),"..");B=chr(92);E8=np.ones((3,3),bool)
def rd(p):
    with open(B*2+"?"+B+os.path.abspath(p),"rb") as f:return np.array(Image.open(f))
orig={os.path.basename(p)[:-4]:p for p in glob.glob(os.path.join(sys.argv[1],"AMAZON","*","*","*.tif")) if os.sep+"image" not in p}
bins=[1,5,10,20,50,100,1024];n=np.zeros((2,2,6),int);kept=np.zeros((2,6),int)
for r in csv.DictReader(open(os.path.join(W,"data","split_assignment.csv"))):
    a=rd(orig[r["stem"]]);a=a[...,0] if a.ndim==3 else a
    o=np.where(a!=0,0,1);g=rd(os.path.join(W,"data","official",r["orig_split"],"masks",r["stem"]+".png"))
    for c in (0,1):
        for j,m in enumerate((o==c,g==c)):
            l,_=ndi.label(m,structure=E8);s=np.bincount(l.ravel())[1:]
            n[c,j]+=np.histogram(s,bins)[0]
            if j==0 and len(s):
                hit=np.bincount(l.ravel(),weights=(g==c).ravel())[1:]/s
                kept[c]+=np.histogram(s[hit>=.5],bins)[0]
for c,nm in enumerate(("forest","non-forest")):
    print(nm,"size bins px",list(zip(bins[:-1],bins[1:])));print("  original",n[c,0],"repaired",n[c,1],"original patches still >=50% present",kept[c], "%",np.round(100*kept[c]/n[c,0],1),"| total kept %.1f%%"%(100*kept[c].sum()/n[c,0].sum()))
