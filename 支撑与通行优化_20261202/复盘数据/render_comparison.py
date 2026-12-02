"""Synchronize two actual MuJoCo replays; hold the final recorded sample after termination."""
import argparse
import csv
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont


def read_frame(pipe, size):
    data = pipe.read(size[0] * size[1] * 3)
    if not data:
        return None
    return Image.frombytes("RGB", size, data)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--old", type=Path, default=Path("replay_old"))
    parser.add_argument("--new", type=Path, default=Path("replay_selected"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--font", default="C:/Windows/Fonts/msyh.ttc")
    args=parser.parse_args()
    font=ImageFont.truetype(args.font,24)
    small=ImageFont.truetype(args.font,18)
    dirs=[args.old,args.new]
    samples=[]
    readers=[]
    size=(768,360)
    for directory in dirs:
        with (directory/"telemetry.csv").open(encoding="utf-8") as f:
            samples.append(list(csv.DictReader(f)))
        readers.append(subprocess.Popen(["ffmpeg","-v","error","-i",str(directory/"replay.mp4"),
                    "-f","rawvideo","-pix_fmt","rgb24","-"],stdout=subprocess.PIPE))
    dt=float(samples[1][0]["t_out"])-float(samples[1][0]["t_in"])
    writer=subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1536x436",
                             "-r",str(1/dt),"-i","-","-an","-vcodec","libx264","-crf","21","-pix_fmt","yuv420p",
                             "-movflags","+faststart",str(args.out)],stdin=subprocess.PIPE)
    frames=[None,None]
    for i in range(max(map(len,samples))+12):
        canvas=Image.new("RGB",(1536,436),"#14242b")
        draw=ImageDraw.Draw(canvas)
        for j,(rs,p) in enumerate(zip(samples,readers)):
            if i<len(rs):
                frames[j]=read_frame(p.stdout,size)
                if frames[j] is None: raise ValueError("Video ended before the recorded physical trajectory")
            x=768*j
            canvas.paste(frames[j],(x,72))
            draw.text((x+12,4),("旧版" if j==0 else "本次默认") + " · 同一 10 cm 低摩擦路缘",font=font,fill="#f1f5f4")
            r=rs[min(i,len(rs)-1)]
            if i>=len(rs):
                status=("已跌倒" if r["fallen"]=="True" else "已到达")
                label=f"{float(r['t_out']):.2f} 秒  {status} · 保留最后画面"
            else:
                label=f"{float(r['t_in']):.2f} 秒   前进指令 {float(r['vx_cmd']):.2f} m/s   额外抬脚 {float(r['lift_cmd'])*100:.1f} cm"
            draw.text((x+12,40),label,font=small,fill="#ffd292" if j==0 else "#98e1d3")
        writer.stdin.write(canvas.tobytes())
    writer.stdin.close()
    if writer.wait()!=0:raise RuntimeError("Could not encode comparison")
    for p in readers:
        p.stdout.close()
        if p.wait()!=0:raise RuntimeError("Could not decode source video")

if __name__=="__main__":main()

