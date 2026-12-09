"""Appearance-only scan hints and labelled image crops for assembly planning."""
import math
import re


def neutralize_scan_roles(inventory):
    """Unconfirmed functional names must not become physical facts through repetition."""
    for row in inventory:
        if not any(word in row["kind"] for word in ("assembly", "module", "chassis")):
            continue
        attrs=row["attributes"]
        description=attrs.get("description")
        if isinstance(description,str):
            attrs["description"]=re.sub(r"\b(?:front|rear|back|forward|bumper|grille?|intake|exhaust|hood|nose|tail)\b", " ", description, flags=re.I)
            attrs["description"]=" ".join(attrs["description"].split())


def detail_views(images, analysis, max_modules=5):
    """Keep the two originals first; append bounded, unwarped crops labelled in the prompt."""
    import cv2
    import numpy as np
    output=list(images[:13])
    labels=["Image 1: ORIGINAL current parts workspace.", "Image 2: ORIGINAL target/reference appearance."]
    labels += [f"Image {i+1}: ADDITIONAL PARTS VIEW of the same collection; do not double-count physical items." for i in range(2,len(output))]
    decoded=[cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR) for data,_ in images[:2]]
    seen=set()
    modules=[m for m in analysis.get("modules",[]) if isinstance(m,dict)]
    modules.sort(key=lambda m: not bool(m.get("already_assembled")))
    for module in modules:
        if not isinstance(module,dict) or module.get("source_id") in seen:
            continue
        source=module.get("source_id")
        for side,key in enumerate(("source_box","target_box")):
            if side>=len(decoded) or decoded[side] is None:
                continue
            box=module.get(key)
            if not isinstance(box,list) or len(box)!=4 or any(type(v) not in (float,int) or not math.isfinite(v) for v in box):
                continue
            y0,x0,y1,x1=box
            if not 0<=y0<y1<=1000 or not 0<=x0<x1<=1000:
                continue
            h,w=decoded[side].shape[:2]
            pad_y=(y1-y0)*.12;pad_x=(x1-x0)*.12
            ya,xa=max(0,int((y0-pad_y)*h/1000)),max(0,int((x0-pad_x)*w/1000))
            yb,xb=min(h,int((y1+pad_y)*h/1000)),min(w,int((x1+pad_x)*w/1000))
            crop=decoded[side][ya:yb,xa:xb]
            if crop.size==0 or min(crop.shape[:2])<24:
                continue
            scale=min(1.,900/max(crop.shape[:2]))
            if scale<1:crop=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)))
            ok,encoded=cv2.imencode(".jpg",crop,[cv2.IMWRITE_JPEG_QUALITY,94])
            if not ok:continue
            output.append((encoded.tobytes(),"image/jpeg"))
            labels.append(f"Image {len(output)}: {'CURRENT loose section' if side==0 else 'TARGET location hypothesis'} {source}, crop {box} in image {side+1}. A target crop is not a connector observation; reject a bad match.")
        seen.add(source)
        if len(seen)>=max_modules:break
    return output,"\n".join(labels)


def normalized_parts_views(uploads):
    import cv2
    import numpy as np
    views=[]
    for data,ext in uploads:
        if ext.lower() not in (".jpg",".jpeg",".png",".webp",".bmp",".tif",".tiff"):
            raise ValueError("Additional parts views must be still images")
        image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise ValueError("A parts photo could not be decoded")
        h,w=image.shape[:2];scale=min(1.,1800/max(h,w))
        if scale<1:image=cv2.resize(image,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
        ok,encoded=cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,90])
        if not ok:raise ValueError("A parts photo could not be encoded")
        views.append((encoded.tobytes(),"image/jpeg"))
    return views
