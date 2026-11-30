"""Render a paired skeleton animation from actual held-out test repetitions."""
from pathlib import Path
import argparse,sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation,PillowWriter

BONES=[(11,12),(11,13),(13,15),(12,14),(14,16),(11,23),(12,24),(23,24),
       (23,25),(25,27),(24,26),(26,28),(27,29),(29,31),(28,30),(30,32),(0,7),(0,8)]

def centered(raw):
    p=raw.copy();hip=(p[:,23,:3]+p[:,24,:3])/2
    torso=(p[:,11,:3]+p[:,12,:3])/2-hip
    scale=max(float(np.median(np.linalg.norm(torso,axis=1))),.03)
    p[:,:,:3]=(p[:,:,:3]-hip[:,None,:])/scale
    return p

def main():
    project=Path(__file__).resolve().parents[1]
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code",type=Path,default=project/"code")
    parser.add_argument("--output",type=Path,default=project.parents[1]/"assets/motion-replay.gif")
    args=parser.parse_args();sys.path.insert(0,str(args.code.resolve()))
    from data import raw_sequence,load
    data=load();indices=[2742,2748]
    assert all(int(data["exercise"][i])==6 and int(data["person"][i])==4 for i in indices)
    assert [int(data["y"][i]) for i in indices]==[0,1]
    sequences=[centered(raw_sequence(i)) for i in indices]
    fig,axes=plt.subplots(1,2,figsize=(9.6,4.8),dpi=100)
    fig.patch.set_facecolor("#f5f7fb")
    artists=[]
    for ax,title,color in zip(axes,["Reference | labeled correct","Input | labeled deviation"],["#718096","#326bc0"]):
        ax.set_facecolor("#f5f7fb");ax.set_xlim(-1.7,1.7);ax.set_ylim(-2.25,1.8);ax.set_aspect("equal");ax.axis("off")
        ax.set_title(title,fontsize=12,pad=14,color="#24354b")
        lines=[ax.plot([],[],color=color,lw=2.6,marker="o",markersize=3.5)[0] for _ in BONES]
        artists.append(lines)
    progress=fig.text(.5,.055,"",ha="center",fontsize=10,color="#66768a")
    fig.suptitle("Same exercise. Different execution.",fontsize=17,fontweight="bold",color="#172b43",y=.98)
    def update(frame):
        phase=frame/31
        for sequence,lines in zip(sequences,artists):
            p=sequence[round(phase*(len(sequence)-1))]
            for (a,b),line in zip(BONES,lines):
                if min(p[a,3],p[b,3])<.15:line.set_data([],[])
                else:line.set_data([p[a,0],p[b,0]],[-p[a,1],-p[b,1]])
        progress.set_text(f"Normalized movement progress {phase:.0%} | P05, camera 1 | samples 2742 / 2748")
        return [progress]+[line for lines in artists for line in lines]
    animation=FuncAnimation(fig,update,frames=32,interval=100,blit=False)
    fig.subplots_adjust(left=.02,right=.98,top=.84,bottom=.12,wspace=.06)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    animation.save(args.output,writer=PillowWriter(fps=10));plt.close(fig)
    print(args.output)

if __name__=="__main__":main()
