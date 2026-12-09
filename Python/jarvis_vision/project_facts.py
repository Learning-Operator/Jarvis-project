"""User-confirmed facts scoped to a source/target photo pair, never global build presets."""
import hashlib
import json
from .visual_context import ASSET_DIR

FACTS_DIR = ASSET_DIR.parent / "project-facts"

def project_key(images):
    ids = [hashlib.sha256(data).hexdigest() for data, _ in images[:2]]
    return hashlib.sha256("|".join(ids).encode()).hexdigest()


def reference_key(images):
    return "target-"+hashlib.sha256(images[1][0]).hexdigest()


def load_project_facts(images):
    if len(images)<2:return []
    facts=[]
    for key in (project_key(images),reference_key(images)):
        try:
            value=json.loads((FACTS_DIR/(key+".json")).read_text())
            if isinstance(value,list):
                for fact in value[:20]:
                    fact=fact if isinstance(fact,dict) else str(fact)[:1000]
                    if fact not in facts:facts.append(fact)
        except (OSError,ValueError):pass
    return facts[:20]


def save_project_facts(images,facts):
    FACTS_DIR.mkdir(parents=True,exist_ok=True)
    keys=[project_key(images)]
    if len(images)>=2:keys.append(reference_key(images))
    for key in keys:
        path=FACTS_DIR/(key+".json")
        path.write_text(json.dumps([fact if isinstance(fact,dict) else str(fact)[:1000] for fact in facts[:20]]))
        path.chmod(0o600)


def apply_role_facts(inventory,facts):
    import re
    def compact(value):return re.sub(r"[^a-z0-9]","",str(value).lower())
    for fact in facts:
        if not isinstance(fact,dict) or fact.get("kind") not in ("orientation","connection"):continue
        selector=fact.get("selector") or {}
        attribute=selector.get("attribute")
        needle=compact(selector.get("contains",""))
        zone=fact.get("zone")
        if attribute not in ("description","visual_landmarks","user_role") or len(needle)<3:continue
        if fact["kind"]=="orientation" and zone not in ("front","rear","center","left","right"):continue
        matches=[row for row in inventory if needle in compact(row.get("attributes",{}).get(attribute,""))]
        if len(matches)==1:
            if fact["kind"]=="orientation":
                matches[0]["attributes"].update(user_role=zone,target_zone=zone,zone_basis="user_confirmed")
            elif fact.get("vertical_relation") in ("above","below","level"):
                matches[0]["attributes"]["user_connection"]={key:fact[key] for key in
                    ("vertical_relation","anchor_surface_contains") if key in fact}
