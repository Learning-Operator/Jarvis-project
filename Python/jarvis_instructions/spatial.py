"""Task-generated spatial programs; reuses the assembly engine's pose/quaternion math.

The model chooses a task-specific scene and operations. Code computes every displayed state.
This is a kinematic reference, not measured camera geometry or a dynamics/strength simulation.
"""
from __future__ import annotations
import copy
import json
import math
from jarvis_assembly.pose import Pose, q_axis_angle, q_conj, q_rotate, v_add, v_sub, v_dot, v_norm, v_scale
from .models import TaskInstructions
from .generator import GenerationError, clean_prompt, extract_json, llm_schema

MAX_OBJECTS, MAX_VERTICES, MAX_STEPS = 60, 1024, 40

def number(value):
    value = float(value)
    if not math.isfinite(value) or abs(value) > 100000:
        raise ValueError("geometry numbers must be finite and within 100000 mm/degrees")
    return value

def vector(value):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("expected a three-component vector")
    return tuple(number(v) for v in value)

def axis(value):
    v = vector(value)
    if v_norm(v) < 1e-8:
        raise ValueError("rotation/crease axis cannot be zero")
    return v_scale(v, 1/v_norm(v))

def mesh(definition):
    shape = definition.get("shape")
    if shape == "mesh":
        vertices = [vector(v) for v in definition.get("vertices_mm", [])]
        faces = definition.get("faces", [])
    else:
        dx, dy, dz = vector(definition.get("size_mm"))
        if min(dx,dy,dz) <= 0:
            raise ValueError("solid dimensions must be positive")
        if shape == "box":
            vertices = [(x*dx/2,y*dy/2,z*dz/2) for x in (-1,1) for y in (-1,1) for z in (-1,1)]
            faces = [[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]
        elif shape == "cylinder":
            n=24
            vertices=[(dx/2*math.cos(2*math.pi*i/n),dy/2*math.sin(2*math.pi*i/n),z*dz/2)
                      for z in (-1,1) for i in range(n)]
            faces=[list(reversed(range(n))),list(range(n,2*n))]
            faces += [[i,(i+1)%n,(i+1)%n+n,i+n] for i in range(n)]
        elif shape == "sphere":
            n,m=16,8
            vertices=[(dx/2*math.sin(math.pi*j/m)*math.cos(2*math.pi*i/n),
                       dy/2*math.sin(math.pi*j/m)*math.sin(2*math.pi*i/n),dz/2*math.cos(math.pi*j/m))
                      for j in range(m+1) for i in range(n)]
            faces=[[j*n+i,j*n+(i+1)%n,(j+1)*n+(i+1)%n,(j+1)*n+i]
                   for j in range(m) for i in range(n)]
        else:
            raise ValueError("shape must be box, cylinder, sphere, or mesh")
    if not 3 <= len(vertices) <= MAX_VERTICES or not 1 <= len(faces) <= 1024:
        raise ValueError("mesh must have 3..1024 vertices and 1..1024 faces")
    polygons=[]
    for face in faces:
        if (not isinstance(face,list) or not 3 <= len(face) <= 128 or
                any(type(i) is not int or not 0 <= i < len(vertices) for i in face)):
            raise ValueError("faces must contain valid vertex indices")
        polygon=[vertices[i] for i in face]
        def cross(a,b): return (a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0])
        normal=None
        for i in range(1,len(polygon)-1):
            candidate=cross(v_sub(polygon[i],polygon[0]),v_sub(polygon[i+1],polygon[0]))
            if v_norm(candidate)>1e-7:
                normal=v_scale(candidate,1/v_norm(candidate));break
        if normal is None:continue
        if any(abs(v_dot(v_sub(v,polygon[0]),normal))>.01 for v in polygon):
            raise ValueError("mesh faces must be planar; triangulate curved surfaces")
        signs=[v_dot(cross(v_sub(b,a),v_sub(c,b)),normal)
               for a,b,c in zip(polygon,polygon[1:]+polygon[:1],polygon[2:]+polygon[:2])]
        if any(v>1e-6 for v in signs) and any(v< -1e-6 for v in signs):
            raise ValueError("mesh faces must be convex; triangulate concave faces")
        polygons.append(polygon)
    if not polygons:raise ValueError("mesh contains no nondegenerate faces")
    return polygons

def clip(polygon, point, normal, positive):
    out=[]
    for a,b in zip(polygon,polygon[1:]+polygon[:1]):
        da,db = v_dot(v_sub(a,point),normal),v_dot(v_sub(b,point),normal)
        ia,ib = (da>=-1e-7,db>=-1e-7) if positive else (da<=1e-7,db<=1e-7)
        if ia: out.append(a)
        if ia != ib:
            out.append(v_add(a,v_scale(v_sub(b,a),da/(da-db))))
    return out

def compile_program(plan, program):
    if not isinstance(program,dict) or program.get("units") != "mm":
        raise ValueError("spatial program requires units: mm")
    definitions=program.get("objects",[])
    if not isinstance(definitions,list) or not 1 <= len(definitions) <= MAX_OBJECTS:
        raise ValueError("spatial program requires 1..60 objects")
    library={}
    for d in definitions:
        if not isinstance(d,dict) or not isinstance(d.get("id"),str) or not d["id"] or d["id"] in library:
            raise ValueError("every spatial object needs a unique id")
        library[d["id"]] = (d,mesh(d))
    stages=program.get("steps",[])
    if not isinstance(stages,list) or len(stages) != len(plan.steps) or len(stages)>MAX_STEPS:
        raise ValueError("spatial stages must match the instruction steps exactly (maximum 40)")
    objects,joints,states={},{},[]
    def descendants(i):
        result=[i]
        for child,obj in objects.items():
            if obj.get("parent")==i: result += descendants(child)
        return result
    def transform(i,pose):
        for ident in descendants(i):
            obj=objects[ident]
            obj["polygons"]=[[pose.apply(p) for p in face] for face in obj["polygons"]]
            obj["pose"]=pose*obj["pose"]
    for step,stage in zip(plan.steps,stages):
        if not isinstance(stage,dict) or stage.get("step") != step.index:
            raise ValueError("spatial steps must be numbered 1..N")
        operations=stage.get("operations",[])
        if not isinstance(operations,list) or not 1 <= len(operations) <= 64:
            raise ValueError("each spatial step needs 1..64 operations")
        changed=set(); actions=[]
        for op in operations:
            if not isinstance(op,dict):raise ValueError("every spatial operation must be an object")
            kind=op.get("op"); ident=op.get("id")
            if not isinstance(ident,str):raise ValueError("every operation requires an object or joint id")
            if kind == "add":
                if ident not in library or ident in objects: raise ValueError("add requires a defined, absent object")
                d,polygons=library[ident]
                pose=Pose.from_dict({"position":op.get("position_mm",[0,0,0]),"rotation":op.get("rotation",[1,0,0,0])})
                vector(pose.p)
                for component in pose.q:number(component)
                objects[ident]={"definition":d,"pose":pose,"parent":None,
                    "polygons":[[pose.apply(p) for p in face] for face in polygons]}
                changed.add(ident)
            elif kind == "remove":
                if ident not in objects: raise ValueError("cannot remove an absent object")
                removed=set(descendants(ident))
                for name in removed: del objects[name]
                joints={k:j for k,j in joints.items() if j["parent"] not in removed and j["child"] not in removed}
            elif kind in ("move","rotate"):
                if ident not in objects: raise ValueError("move/rotate requires an object already in place")
                if kind == "move":
                    pose=Pose(vector(op.get("delta_mm")))
                else:
                    pivot=vector(op.get("pivot_mm")); direction=axis(op.get("axis")); angle=number(op.get("angle_deg"))
                    q=q_axis_angle(direction,angle);pose=Pose(v_sub(pivot,q_rotate(q,pivot)),q)
                changed.update(descendants(ident));transform(ident,pose)
            elif kind == "joint":
                parent,child=op.get("parent"),op.get("child")
                if ident in joints or parent not in objects or child not in objects or parent==child:
                    raise ValueError("joint requires a unique id and two present objects")
                if parent in descendants(child) or objects[child]["parent"] is not None:
                    raise ValueError("joint would create a cycle or a second parent")
                pp=objects[parent]["pose"]
                limits=op.get("limits_deg")
                if limits is not None:
                    if not isinstance(limits,list) or len(limits)!=2:raise ValueError("joint limits require [min,max]")
                    limits=[number(v) for v in limits]
                    if limits[0]>limits[1] or not limits[0]<=0<=limits[1]:raise ValueError("joint limits must include its initial zero angle")
                joints[ident]={"parent":parent,"child":child,"pivot_local":pp.inverse().apply(vector(op.get("pivot_mm"))),
                    "axis_local":q_rotate(q_conj(pp.q),axis(op.get("axis"))),"angle_deg":0,"limits":limits}
                objects[child]["parent"]=parent;changed.add(child)
            elif kind == "actuate":
                if ident not in joints: raise ValueError("actuate requires an existing joint")
                j=joints[ident]; angle=number(op.get("angle_deg"))
                if j["limits"] and not j["limits"][0]<=angle<=j["limits"][1]:raise ValueError("requested joint angle exceeds the stated limits")
                pp=objects[j["parent"]]["pose"]
                pivot=pp.apply(j["pivot_local"]);direction=q_rotate(pp.q,j["axis_local"])
                q=q_axis_angle(direction,angle-j["angle_deg"])
                changed.update(descendants(j["child"]));transform(j["child"],Pose(v_sub(pivot,q_rotate(q,pivot)),q))
                j["angle_deg"]=angle
            elif kind == "fold":
                if ident not in objects:raise ValueError("fold requires a present mesh object")
                obj=objects[ident]
                if obj["definition"]["shape"]!="mesh":raise ValueError("fold applies to sheet meshes, not solid primitives")
                def fold_error(reason):
                    vertices=[v for face in obj["polygons"] for v in face]
                    bounds=[[min(v[i] for v in vertices) for i in range(3)],
                            [max(v[i] for v in vertices) for i in range(3)]]
                    context={"step":step.index,"object":ident,"failed_operation":op,
                             "current_bounds_mm":bounds,
                             "current_faces_mm":[[[round(c,5) for c in v] for v in face]
                                                 for face in obj["polygons"]][:32]}
                    return ValueError(reason+". Repair this operation using the CURRENT world-space sheet, "
                        "not its original coordinates. "+json.dumps(context,separators=(",",":")))
                if op.get("crease_mm") is not None:
                    crease=op["crease_mm"]
                    if not isinstance(crease,list) or len(crease)!=2:
                        raise fold_error("crease_mm needs two distinct endpoints")
                    origin,end=vector(crease[0]),vector(crease[1])
                    direction=axis(v_sub(end,origin))
                    toward=v_sub(vector(op.get("moving_point_mm")),origin)
                    # Derive the cut plane from the crease and a point on the moving region.
                    normal=axis(v_sub(toward,v_scale(direction,v_dot(toward,direction))))
                else:
                    origin=vector(op.get("pivot_mm"));direction=axis(op.get("axis"));normal=axis(op.get("side_normal"))
                if abs(v_dot(direction,normal))>1e-5:raise fold_error("fold selection normal must be perpendicular to crease axis")
                q=q_axis_angle(direction,number(op.get("angle_deg")));polygons=[];moved=False;seams=0
                for face in obj["polygons"]:
                    fixed,turn=clip(face,origin,normal,False),clip(face,origin,normal,True)
                    if len(fixed)>=3:polygons.append(fixed)
                    if (any(v_dot(v_sub(v,origin),normal)>1e-6 for v in face)
                            and any(v_dot(v_sub(v,origin),normal)<-1e-6 for v in face)):
                        for v in fixed+turn:
                            if abs(v_dot(v_sub(v,origin),normal))<1e-5:
                                radial=v_sub(v_sub(v,origin),v_scale(direction,v_dot(v_sub(v,origin),direction)))
                                if v_norm(radial)>.01:raise fold_error("fold hinge is not on the sheet cut: this would tear the mesh")
                                seams+=1
                    if len(turn)>=3 and any(v_dot(v_sub(v,origin),normal)>1e-6 for v in turn):
                        polygons.append([v_add(origin,q_rotate(q,v_sub(v,origin))) for v in turn]);moved=True
                if not moved:raise fold_error("fold crease/side selects no movable sheet area")
                for face in obj["polygons"]:
                    for v in face:
                        if abs(v_dot(v_sub(v,origin),normal))<1e-5:
                            radial=v_sub(v_sub(v,origin),v_scale(direction,v_dot(v_sub(v,origin),direction)))
                            if v_norm(radial)>.01:raise fold_error("fold axis is inconsistent with the existing crease")
                            seams+=1
                if not seams:raise fold_error("fold axis does not intersect the sheet")
                if sum(map(len,polygons))>6000:raise ValueError("fold program is too complex")
                obj["polygons"]=polygons;changed.add(ident)
            elif kind == "inspect":
                if ident not in objects:raise ValueError("inspect requires a present object")
            else:
                raise ValueError("unsupported spatial operation: "+str(kind))
            actions.append(copy.deepcopy(op))
        parts=[];facts=[];warnings=[]
        for ident,obj in objects.items():
            verts=[vector(v) for face in obj["polygons"] for v in face]
            lo=[min(v[k] for v in verts) for k in range(3)];hi=[max(v[k] for v in verts) for k in range(3)]
            definition=obj["definition"]
            details = definition.get("visual_details") or []
            if not isinstance(details, list) or len(details) > 8:
                raise ValueError("Use at most 8 visual details per assembly module")
            rendered_details = []
            for detail in details:
                if not isinstance(detail, dict) or detail.get("shape") not in ("box", "cylinder", "sphere"):
                    raise ValueError("Visual details must be box, cylinder, or sphere")
                detail_polygons = mesh(detail)  # same bounded geometry validation as the main body
                local = Pose.from_dict({"position": detail.get("position_mm", [0,0,0]),
                                        "rotation": detail.get("rotation", [1,0,0,0])})
                vector(local.p)
                for component in local.q: number(component)
                world_pose = obj["pose"] * local
                points = [world_pose.apply(point) for polygon in detail_polygons for point in polygon]
                bounds = [[min(point[k] for point in points) for k in range(3)],
                          [max(point[k] for point in points) for k in range(3)]]
                rendered_details.append({"shape": detail["shape"], "size_mm": list(vector(detail["size_mm"])),
                    "pose": world_pose.to_dict(), "bounds_mm": bounds,
                    "color": detail.get("color", definition.get("color", "#999999")),
                    "surface": detail.get("surface", "plastic")})
            parts.append({"id":ident,"label":definition.get("label",ident),"shape":"mesh",
                "polygons_mm":[[[round(c,5) for c in v] for v in face] for face in obj["polygons"]],
                "color":definition.get("color","#e5e5e2"),"changed":ident in changed,"bounds_mm":[lo,hi],
                "render_primitive": {"shape": definition["shape"], "size_mm": definition.get("size_mm"),
                    "pose": obj["pose"].to_dict(), "surface": definition.get("surface", "plastic")}
                    if definition["shape"] != "mesh" else None,
                "visual_details": rendered_details})
            facts.append({"id":ident,"label":definition.get("label",ident),"bounds_mm":[lo,hi],
                "pose":obj["pose"].to_dict(),"parent":obj["parent"],
                "dimensions_source":definition.get("dimensions_source","assumed"),
                "deformed_sheet":definition["shape"]=="mesh"})
        # Reuse the existing solids checker for conservative collision evidence.
        # AABB intersections are warnings, not a claim of exact mesh/physics collision.
        from jarvis_vision.solid import Solid,collide
        boxes={}
        for part in parts:
            if objects[part["id"]]["definition"]["shape"] == "mesh":continue
            lo,hi=part["bounds_mm"]
            boxes[part["id"]]=Solid(part["id"],"box",*(v/10 for v in lo),*((hi[k]-lo[k])/10 for k in range(3)))
        ids=list(boxes)
        for i,a in enumerate(ids):
            for b in ids[i+1:]:
                if objects[a]["parent"]==b or objects[b]["parent"]==a:continue
                if collide(boxes[a],boxes[b]):warnings.append(f"Bounding boxes of {a} and {b} intersect; inspect for unintended collision.")
        ref={"axes":"right-handed: +x right, +y away from user, +z up; millimetres",
             "parts":facts,"operations":actions,"geometric_warnings":warnings,
             "joints":{k:{"parent":v["parent"],"child":v["child"],"angle_deg":v["angle_deg"],"limits_deg":v["limits"]} for k,v in joints.items()}}
        step.reference=("Computed task-specific spatial state (also used by the 3D preview):\n"+json.dumps(ref,separators=(",",":"))+
            "\nThis is an idealized kinematic target, not a camera measurement. Dimensions marked assumed "
            "are not measured. Compare topology, alignment, relative placement, shape, and joint motion. "
            "Do not infer exact millimetres, forces, stability, electrical safety, hidden joints, or material behavior from one image. "
            "Camera left/right may differ: align object landmarks before giving a directional correction. "
            "If the instruction text contradicts this computed target, explain the mismatch rather than inventing geometry.")
        states.append({"step":step.index,"parts":parts})
    plan.meta.update({"spatial_program":program,"reference_build":{"domain":"objects3d",
        "name":plan.title,"steps":[{"index":s.index,"adds":[],"instruction":s.instruction} for s in plan.steps],
        "geometry_states":states},"geometry_source":"computed task-specific kinematics"})
    return plan


SPATIAL_RULES = """You are JARVIS's task-specific spatial planner. Produce a NEW model and plan for the user's actual task; never substitute a saved project or a fixed sequence. Support rigid assembly, articulated robot mechanisms, spatial manipulation, and sheet folding where these operations suffice. Do not claim dynamics, material stress, real dimensions or camera calibration.
Return {"fits":false,"reason":"..."} for nonspatial tasks or geometry not representable here. When essential dimensions, part identities or joint axes are missing and cannot safely be assumed, return fits:false and a plan with needs_clarification:true and focused questions. For reasonable illustrative assumptions, state them in plan.assumptions and mark dimensions_source:assumed. Respect the supplied inventory and constraints.
Otherwise return {"fits":true,"plan":<TaskInstructions>,"program":<spatial program>}.
The plan needs title,goal,needs_clarification:false,clarifying_questions:[],materials,safety_notes,assumptions,steps. Each step: index,title,instruction,spoken_instruction,expected_result,materials_used,common_mistakes. spoken_instruction is a concise conversational paraphrase, without numbering; preserve all geometric constraints. One main action per step. Instructions must agree with the modeled geometry. For folds identify the moving edge, crease endpoints, stationary region, and expected shape, not ambiguous screen directions. For robotics identify the parent link, child link, joint axis, rotation direction and limits only if known. Never invent actuator ratings or hardware-specific commands.
Program: units:mm, objects:[{id,label,shape,size_mm:[x,y,z],color,dimensions_source:user|measured|assumed}], steps:[{step:1,operations:[...]}]. Every plan step has a corresponding program step. Object definitions are initially absent: add before manipulating. Box/cylinder/sphere origins are their centers; cylinder axis is local z. Mesh instead has vertices_mm and faces (convex planar polygons of vertex indices; prefer triangles). Use mm throughout, z up, +x right, +y away. All operation pivots/axes/deltas are WORLD coordinates. Recompute later fold axes after previous folds, not in the original sheet frame.
Operations:
add: {op:add,id,position_mm:[x,y,z],rotation:[w,x,y,z]} (normalized quaternion, identity [1,0,0,0]).
move: {op:move,id,delta_mm:[dx,dy,dz]}; descendants move with parent.
rotate: {op:rotate,id,pivot_mm:[x,y,z],axis:[x,y,z],angle_deg:number}; right-hand rotation, descendants included.
joint: {op:joint,id,parent,child,pivot_mm:[x,y,z],axis:[x,y,z],limits_deg:[min,max] optional}; establishes a revolute parent/child connection at zero without repositioning parts. Place and orient parts correctly before defining the joint. No cycles or second parents.
actuate: {op:actuate,id:<joint id>,angle_deg:number}; ABSOLUTE angle relative to its defined zero; code derives link motion using the parent frame.
fold: {op:fold,id:<mesh id>,pivot_mm:[x,y,z],axis:[x,y,z],side_normal:[x,y,z],angle_deg:number}; cuts every mesh face at the plane through pivot with side_normal, rotates the POSITIVE side about the crease axis. Axis and side_normal must be perpendicular. Negative side stays fixed. Prefer {op:fold,id,crease_mm:[[x,y,z],[x,y,z]],moving_point_mm:[x,y,z],angle_deg} instead: provide two current world-space crease endpoints and a point strictly INSIDE the moving region; code derives the axis and selection plane. The moving point must not lie on the crease. Both forms use the right-hand rule about the directed crease axis for angle_deg. An unfold operation still needs the current crease and a point on the currently folded region, not the original flat sheet. For overlapping folded layers, use separate panel meshes if only one layer should move. Fold is an isometric hinge operation; do not fabricate stretched vertices. Use separate named mesh objects for independently manipulable sheets or panels.
inspect: {op:inspect,id}; keep geometry unchanged while checking it. remove: {op:remove,id} removes descendants too.
Max 60 objects,40 steps,20 operations per step. All numbers finite. Do not hide a fold in a rotate operation. Do not use a whole-body rotation as a substitute for joint actuation. Decline unsupported deformations rather than faking them as rigid motion. Output JSON only."""

def plan_spatial_task(prompt,backend,context=None):
    prompt=clean_prompt(prompt)
    schema={"type":"object","properties":{"fits":{"type":"boolean"},"reason":{"type":"string"},
        "plan":llm_schema(),"program":{"type":"object"}},"required":["fits"]}
    messages=[{"role":"system","content":SPATIAL_RULES},{"role":"user","content":json.dumps(
        {"request":prompt,"context":context.to_dict() if context else {}},separators=(",",":"))}]
    for attempt in range(2):
        raw=backend.complete(messages,schema)
        try:
            payload=extract_json(raw)
            if payload.get("fits") is not True:
                if isinstance(payload.get("plan"),dict):
                    plan=TaskInstructions.from_dict(payload["plan"])
                    if plan.needs_clarification:return plan
                return None
            plan=TaskInstructions.from_dict(payload["plan"])
            if plan.needs_clarification:return plan
            plan=compile_program(plan,payload["program"])
            # Kinematics alone cannot establish that a coherent shape achieves the user's task.
            review_messages=[{"role":"system","content":
                "Review a task-generated geometric plan against its requested goal. The spatial "
                "states were computed by code. Check that the FINAL shape/mechanism actually fits "
                "the request, that each instruction/expected_result agrees with its state, that "
                "folds/joint motions use the intended axes, and that parts/dimensions follow the "
                "provided context. Reject a coherent model of the wrong thing, ambiguous moving "
                "edges, invented critical measurements or unsupported physics. Return only JSON "
                "{accepted:boolean,issues:[specific problems]}. Do not claim measured accuracy."},
                {"role":"user","content":json.dumps({"request":prompt,
                    "context":context.to_dict() if context else {},
                    "assumptions":plan.assumptions,"steps":[{"instruction":s.instruction,
                        "spoken_instruction":s.spoken_instruction,"expected_result":s.expected_result,"computed_state":s.reference[:4000]}
                        for s in plan.steps]},separators=(",",":"))}]
            review=extract_json(backend.complete(review_messages,{"type":"object","properties":{
                "accepted":{"type":"boolean"},"issues":{"type":"array","items":{"type":"string"}}},
                "required":["accepted","issues"]}))
            if review.get("accepted") is not True:
                raise ValueError("task/geometry consistency review: "+str(review.get("issues",[]))[:1800])
            plan.meta["geometry_review"]="kinematic compilation and model consistency review; not physics validation"
            return plan
        except (KeyError,TypeError,ValueError) as exc:
            if attempt:
                raise GenerationError("The spatial plan could not be represented consistently: "+str(exc)) from None
            messages += [{"role":"assistant","content":raw[:16000]},
                {"role":"user","content":"The geometry compiler rejected this plan: "+str(exc)+
                 ". Correct the full plan and program to match the requested task, or ask for missing information."}]



def reference_for_existing_plan(plan,backend):
    """Generate geometry for this plan, not a different task or a saved preset."""
    schema={"type":"object","properties":{"fits":{"type":"boolean"},"reason":{"type":"string"},
        "program":{"type":"object"}},"required":["fits"]}
    messages=[{"role":"system","content":SPATIAL_RULES+
        "\nThe user's plan is already selected. Keep its exact steps, indices and task unchanged. "
        "Return {fits:true,program:...} with one geometry state per existing step, or "
        "{fits:false,reason:...} if essential dimensions are missing, the instructions are "
        "inconsistent, or the task cannot be represented. Do not return a replacement plan. "
        "Never manufacture a decorative model unrelated to the task."},
        {"role":"user","content":json.dumps(plan.to_dict(),separators=(",",":"))}]
    for attempt in range(4):
        raw=backend.complete(messages,schema)
        try:
            obj=extract_json(raw)
            if obj.get("fits") is not True:
                raise GenerationError(str(obj.get("reason") or "This task needs more detail before a 3D reference can be generated."))
            result=compile_program(TaskInstructions.from_dict(plan.to_dict()),obj["program"])
            review=extract_json(backend.complete([
                {"role":"system","content":"Check whether these computed spatial states match the selected task and each written instruction. Reject wrong final shapes, inconsistent folds or joint axes, and invented critical measurements. Return JSON only: {accepted:boolean,issues:[specific problems]}. This is not physics validation."},
                {"role":"user","content":json.dumps({"task":result.title,"goal":result.goal,
                    "assumptions":result.assumptions,"steps":[{"instruction":s.instruction,
                    "expected":s.expected_result,"computed":s.reference[:4000]} for s in result.steps]})}],
                {"type":"object","properties":{"accepted":{"type":"boolean"},"issues":{"type":"array","items":{"type":"string"}}},"required":["accepted","issues"]}))
            if review.get("accepted") is not True:raise ValueError(str(review.get("issues",[])))
            return result
        except (KeyError,TypeError,ValueError) as exc:
            if attempt==3:raise GenerationError("The 3D reference could not be made consistent: "+str(exc)) from None
            messages += [{"role":"assistant","content":raw[:16000]},
                {"role":"user","content":"Automatically repair the complete program for the exact existing plan. Use the compiler current_faces_mm and bounds to place crease endpoints on the current sheet. Do not reuse pre-fold coordinates or silently skip the failed action. Prefer crease_mm and moving_point_mm over manually guessed normals. Return the whole corrected JSON program: "+str(exc)}]


def reference_for_step(plan,backend,step_index,previous_reference=None):
    """Generate a compact starting scene and motions; compute the final target from them."""
    from dataclasses import replace
    selected=next(s for s in plan.steps if s.index==step_index)
    prompt=("Create ONE illustrative animated 3D demonstration of the CURRENT instruction, not a "
        "whole future task or a preset. Preserve the previous reference's part IDs, proportions, "
        "coordinate frame and completed geometry when supplied; start from its END pose. Generate "
        "new parts only when this step introduces them. Return JSON {before_objects:[{id,label,shape:box|cylinder|sphere|mesh,"
        "size_mm:[x,y,z],vertices_mm:[[x,y,z]],faces:[[vertex indices]],position_mm:[x,y,z],"
        "rotation:[w,x,y,z],color:hex,surface:plastic|rubber|metal|glass|paper,dimensions_source:assumed,"
        "visual_details:[{shape:box|cylinder|sphere,size_mm:[x,y,z],position_mm:[x,y,z],rotation:[w,x,y,z],color:hex,surface:plastic|rubber|metal|glass}]}],motions:[{kind:move|rotate|hinge,"
        "id:string,delta_mm:[x,y,z],pivot_mm:[x,y,z],axis:[x,y,z],angle_deg:number}],assumptions:[string]}. "
        "Use mm, z up, x right, y away; all motion pivots and axes are WORLD coordinates. For move "
        "use delta_mm; for rotate/hinge use pivot_mm,axis,angle_deg (right-hand rule). Code computes "
        "the animation and final target; do NOT return independent after-state vertices. One motion "
        "moves one named object. Demonstrate EVERY action in this instruction, including returning "
        "to a flat sheet if it says fold then unfold. List motions in action order. For simultaneous linked parts use "
        "consecutive motions with the same pivot/axis. "
        "PAPER: split the START sheet at the desired crease into separate stationary and moving "
        "convex panel meshes. Their shared crease endpoints must coincide exactly. Animate only "
        "the moving panel with kind:hinge around that shared edge. Do not rotate the whole sheet "
        "or stretch vertices. A lengthwise half-fold has its crease PARALLEL to the ORIGINAL LONG "
        "side and brings LONG edges together. A widthwise fold is perpendicular to that. For later "
        "folds start from the previous folded configuration and split panels at the new crease. "
        "ASSEMBLY/ROBOTICS: keep stationary parts fixed, place the moving part at its starting "
        "location, and translate/rotate it into position. Show just this action, not unrelated spinning. "
        "Do not guess real fits, actuator limits or measured dimensions. Use labelled illustrative "
        "proportions where dimensions are absent, including ordinary paper. This is a schematic, "
        "not physics. Do not ask for more detail just to draw it. Maximum 24 objects, 240 mesh "
        "vertices total and 16 motions. Mesh faces must be planar convex polygons; omit solid "
        "size_mm for meshes, omit vertices/faces for solids. Only inspection/setup steps may have "
        "no motions. Do not model a desk, room, background or platform unless the task manipulates "
        "it. Focus the animation on the workpiece and moving parts. Honor supplied reference "
        "constraints, pin labels and connectivity. Keep geometry minimal and the action unambiguous. "
        "Use recognizable silhouettes and distinguishing features for actual modules: wheels as "
        "cylinders, rails as separate narrow shapes, tapered bodies as simple meshes. Never show "
        "a whole car as one plain cuboid. Keep actual material colors, using visible charcoal for "
        "black pieces. Depict the moving component clearly separated from its mating surface "
        "at the start, then bring it into the instructed position. Keep all stationary components fixed. "
        "Build recognizable composite modules, not decorative disconnected solids. For a module's "
        "visible wheels, hubs, rails, studs, fasteners, cockpit or housing, add up to 8 visual_details "
        "in that module's LOCAL coordinate system; each detail moves with its parent automatically. "
        "These are visual features only, never invented functional connection evidence. Use only "
        "features supported by the task or supplied descriptions. Do not invent decorative studs "
        "for non-LEGO tasks. Choose plastic, rubber, metal, glass or paper surfaces as appropriate. "
        "Preserve the visual_details of existing modules across steps.")
    context={"task":plan.title,"goal":plan.goal,"materials":[m.name for m in plan.materials],
             "previous_actions":[s.instruction for s in plan.steps if s.index<step_index],
             "instruction":selected.instruction,"expected_result":selected.expected_result,
             "parts_used_this_step":selected.materials_used,
             "reference_constraints":selected.reference[:6000],"assumptions":plan.assumptions}
    if previous_reference:
        context["previous_step_end_geometry"]=previous_reference.get("geometry_states",[])[-1:]
        context["previous_assumptions"]=previous_reference.get("assumptions",[])
    messages=[{"role":"system","content":prompt},{"role":"user","content":json.dumps(context,separators=(",",":"))}]
    for attempt in range(2):
        raw=backend.complete(messages,{"type":"object","required":["before_objects","motions"]})
        try:
            data=extract_json(raw);definitions=data.get("before_objects");motions=data.get("motions")
            if not isinstance(definitions,list) or not 1<=len(definitions)<=24:
                raise ValueError("Return 1..24 before_objects")
            if not isinstance(motions,list) or len(motions)>16:raise ValueError("Return at most 16 motions")
            import re
            instruction=selected.instruction.lower()
            if re.search(r"\b(fold|unfold|move|rotate|insert|attach|connect|place|slide|turn|align|seat|press|fit|mount|snap|join|install)\b",instruction) and not motions:
                raise ValueError("This step requires visible task motion; return motions, not a static model")
            if re.search(r"\bfold\b",instruction) and re.search(r"\bunfold\b",instruction):
                if sum(m.get("kind") in ("hinge","rotate") for m in motions)<2:
                    raise ValueError("Animate BOTH folding and unfolding, in order, to match the written step")
            # Keep existing module appearance stable instead of asking the model to redraw its trim.
            prior_states = previous_reference.get("geometry_states", []) if previous_reference else []
            prior_parts = {part["id"]: part for part in prior_states[-1].get("parts", [])} if prior_states else {}
            for obj in definitions:
                old = prior_parts.get(obj.get("id"))
                if old and old.get("visual_details"):
                    parent = Pose.from_dict({"position": obj.get("position_mm", [0,0,0]),
                                             "rotation": obj.get("rotation", [1,0,0,0])})
                    inherited = []
                    for detail in old["visual_details"]:
                        local = parent.inverse() * Pose.from_dict(detail["pose"])
                        inherited.append({"shape": detail["shape"], "size_mm": detail["size_mm"],
                            "position_mm": list(local.p), "rotation": list(local.q),
                            "color": detail.get("color", "#999999"), "surface": detail.get("surface", "plastic")})
                    obj["visual_details"] = inherited
            adds=[{"op":"add","id":obj["id"],"position_mm":obj.get("position_mm",[0,0,0]),
                   "rotation":obj.get("rotation",[1,0,0,0])} for obj in definitions]
            small=replace(plan,steps=[replace(selected,index=1)],meta={})
            def compile_scene(operations):
                compiled=compile_program(small,{"units":"mm","objects":definitions,
                    "steps":[{"step":1,"operations":operations}]})
                state=compiled.meta["reference_build"]["geometry_states"][0]
                state["step"]=step_index
                return state
            before=compile_scene(adds)
            known={part["id"]:part for part in before["parts"]}
            # A later rigid assembly demonstration must start from the prior actual end pose.
            # Paper panel splitting legitimately changes IDs and bounds, so it uses its fold checks.
            if previous_reference and not re.search(r"\b(fold|unfold|crease|bend)\b", selected.instruction, re.I):
                previous_states = previous_reference.get("geometry_states") or []
                for old in previous_states[-1].get("parts", []) if previous_states else []:
                    current = known.get(old["id"])
                    if current is None:
                        raise ValueError(f"Continuity: prior part {old['id']} disappeared; preserve its ID and geometry")
                    if any(abs(float(a)-float(b)) > .5 for old_bound, new_bound in
                           zip(old["bounds_mm"], current["bounds_mm"]) for a,b in zip(old_bound,new_bound)):
                        raise ValueError(f"Continuity: {old['id']} changed size or pose before this step's motion")
            operations=[];clean=[]
            for motion in motions:
                ident=motion.get("id");kind=motion.get("kind")
                if ident not in known:raise ValueError("motion must name a starting object")
                if kind=="move":
                    delta=vector(motion.get("delta_mm"))
                    operations.append({"op":"move","id":ident,"delta_mm":delta})
                    clean.append({"kind":kind,"id":ident,"delta_mm":delta})
                elif kind in ("rotate","hinge"):
                    pivot=vector(motion.get("pivot_mm"));direction=axis(motion.get("axis"))
                    angle=number(motion.get("angle_deg"))
                    if kind=="hinge":
                        points=[v for face in known[ident]["polygons_mm"] for v in face]
                        on_axis=[]
                        for point in points:
                            offset=v_sub(point,pivot)
                            if v_norm(v_sub(offset,v_scale(direction,v_dot(offset,direction))))<.02:
                                if all(v_norm(v_sub(point,p))>.02 for p in on_axis):on_axis.append(point)
                        if len(on_axis)<2:raise ValueError("hinge axis must lie on two distinct START panel edge vertices; use the actual shared crease")
                    operations.append({"op":"rotate","id":ident,"pivot_mm":pivot,"axis":direction,"angle_deg":angle})
                    clean.append({"kind":kind,"id":ident,"pivot_mm":pivot,"axis":direction,"angle_deg":angle})
                else:raise ValueError("motion kind must be move, rotate or hinge")
            after=compile_scene(adds+operations)
            result=TaskInstructions.from_dict(plan.to_dict());result.meta.pop("spatial_program",None)
            result.meta["reference_build"]={"domain":"objects3d","name":plan.title,
                "reference_step":step_index,"illustrative":True,"geometry_states":[after],
                "geometry_before_states":[before],"animation":{"motions":clean,"duration_ms":max(3000,min(5000,len(clean)*1100))},
                "steps":[{"index":step_index,"adds":[],"instruction":selected.instruction}],
                "assumptions":data.get("assumptions",[])}
            result.meta["geometry_source"]="Autogenerated kinematic illustration; not measured or physics validated."
            return result
        except (ValueError,TypeError,KeyError) as exc:
            if attempt:raise GenerationError("Could not animate this step: "+str(exc)) from None
            messages += [{"role":"assistant","content":raw[:12000]},
                {"role":"user","content":"Repair the starting geometry and motions: "+str(exc)}]
