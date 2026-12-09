"""Native-pixel camera crops, with explicit coordinate maps back to the overview."""
import copy
import math
import cv2
import numpy as np


def _box(box):
    return (isinstance(box,(list,tuple)) and len(box)==4 and
        all(type(v) in (int,float) and math.isfinite(v) for v in box) and
        0<=box[0]<box[2]<=1 and 0<=box[1]<box[3]<=1)


def current_views(frame,focus_box=None,observation=None,include_details=True):
    from .plan import encode_frame
    data,mime=encode_frame(frame,max_side=1920,quality=94)
    output=[{"data":data,"mime":mime,"view_id":"overview","crop_box":[0,0,1,1],
             "label":"ACTUAL CURRENT CAMERA OVERVIEW (view_id=overview): current progress evidence; box coordinates refer to this full image."}]
    if not include_details or not isinstance(frame,np.ndarray) or min(frame.shape[:2])<400:return output
    h,w=frame.shape[:2]
    boxes=[]
    if isinstance(focus_box,(list,tuple)) and len(focus_box)==4:
        x0,y0,x1,y1=focus_box
        candidate=[y0/h,x0/w,y1/h,x1/w]
        if _box(candidate):boxes.append(candidate)
    if isinstance(observation,dict):
        joint=observation.get("joint",{})
        if isinstance(joint,dict) and _box(joint.get("box")):boxes.append(joint["box"])
        objects=[item.get("box") for item in observation.get("objects",[]) if isinstance(item,dict) and _box(item.get("box"))]
        if objects:boxes.append([min(b[0] for b in objects),min(b[1] for b in objects),max(b[2] for b in objects),max(b[3] for b in objects)])
    regions=[]
    for box in boxes:
        y0,x0,y1,x1=box
        cy,cx=(y0+y1)/2,(x0+x1)/2
        bh,bw=max(.22,(y1-y0)*1.55),max(.22,(x1-x0)*1.55)
        region=[max(0,cy-bh/2),max(0,cx-bw/2),min(1,cy+bh/2),min(1,cx+bw/2)]
        if (region[2]-region[0])*(region[3]-region[1])>.8:continue
        if not any(max(abs(a-b) for a,b in zip(region,old))<.08 for old in regions):regions.append(region)
        if len(regions)>=2:break
    if not regions:
        # Overlap keeps seams near tile boundaries in at least one complete close-up.
        regions=[[0,0,.62,.62],[0,.38,.62,1],[.38,0,1,.62],[.38,.38,1,1]]
    for region in regions:
        y0,x0,y1,x1=region
        ya,xa,yb,xb=int(y0*h),int(x0*w),min(h,int(math.ceil(y1*h))),min(w,int(math.ceil(x1*w)))
        tile=frame[ya:yb,xa:xb]
        if min(tile.shape[:2])<48:continue
        scale=min(1.,1100/max(tile.shape[:2]))
        if scale<1:tile=cv2.resize(tile,(round(tile.shape[1]*scale),round(tile.shape[0]*scale)),interpolation=cv2.INTER_AREA)
        ok,encoded=cv2.imencode(".jpg",tile,[cv2.IMWRITE_JPEG_QUALITY,94])
        if not ok:continue
        actual=[ya/h,xa/w,yb/h,xb/w]
        view_id=f"detail_{len(output)}"
        output.append({"data":encoded.tobytes(),"mime":"image/jpeg","view_id":view_id,"crop_box":actual,
            "label":f"ACTUAL CURRENT CAMERA DETAIL (view_id={view_id}), an unwarped crop of this same current frame. Full-image [ymin,xmin,ymax,xmax]={actual}. This is a search window, not a claim that a joint is here. Use overview to confirm identity. For boxes measured within this crop set view_id={view_id}; otherwise use overview. Hidden faces remain hidden; cropping does not prove engagement."})
    return output


def overview_observation(observation,views):
    """Normalize explicitly identified crop coordinates; never treat a tile box as a full-image box."""
    if not isinstance(observation,dict):return {}
    result=copy.deepcopy(observation)
    lookup={view["view_id"]:view["crop_box"] for view in views if view.get("view_id")}
    objects=result.get("objects")
    entries=[obj for obj in objects if isinstance(obj,dict)] if isinstance(objects,list) else []
    if isinstance(result.get("joint"),dict):entries.append(result["joint"])
    for entry in entries:
        space=entry.get("view_id","overview")
        bounds=lookup.get(space)
        box=entry.get("box")
        if bounds is None or not _box(box):entry["box"]=None;continue
        y0,x0,y1,x1=bounds
        entry["box"]=[y0+box[0]*(y1-y0),x0+box[1]*(x1-x0),y0+box[2]*(y1-y0),x0+box[3]*(x1-x0)]
        entry["source_view_id"]=space;entry["view_id"]="overview"
    result["camera_detail_views"]=max(0,len(views)-1)
    return result
