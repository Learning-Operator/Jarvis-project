"""Original assembly guides from workspace and target photos. No retrieval or manual lookup."""
from collections import Counter
import json
import re
from .models import BuildSpec, StepSpec, Entity
from .perception import _strip_fences
from .gemini import GeminiError

ANALYZE = """ASSEMBLY ANALYSIS. The first image is the CURRENT workspace. The second is the
TARGET/reference appearance, which may be printed in an instruction booklet. Treat the depicted
object as the desired result. Do NOT follow official step numbers, search for instructions, or
request a manual. We are designing an ORIGINAL assembly guide from these parts and this target.
Establish one object coordinate frame before planning. Treat user_confirmed_facts and any
attributes.user_role as authoritative identity/orientation corrections. Existing scan descriptions
can contain WRONG front/rear labels: they are appearance hints, not trusted functional names.
Match modules by visible landmarks independently of those guessed names. Output target_zone
(front|center|rear|left|right|unknown) and zone_basis (user_confirmed|visible|inferred) for each
module. Never rename a user-confirmed front module as the rear. If front/rear remains ambiguous,
use the distinctive landmark name instead of guessing a direction. Keep one coordinate frame
throughout the guide; reference-image orientation is independent of the user's camera or body.
Match the source modules using their visible distinctive landmarks, not ambiguous front/rear
labels or black color alone. Preserve already assembled sections and do not enumerate hidden
bricks. Each inventory row has a stable source_id. Return JSON {target_description:string,
modules:[{source_id,landmarks,role,target_zone,zone_basis,already_assembled:boolean,
source_box:[ymin,xmin,ymax,xmax],target_box:[ymin,xmin,ymax,xmax],
visible_interfaces:[{surface,interface:stud|socket|clip|bar|unknown,visible:boolean,evidence:string}]}],
proposed_connections:[{source_id,to_source_id,relative_position,evidence,basis:observed|inferred}],
uncertainties:[string]}. State uncertain hidden connections as inferences, not facts. Separate a
large assembled module from a loose wing or printed panel. Read no page numbers unless asked.
Boxes use 0..1000 coordinates of their respective whole original image. Prioritize assembled
modules first. target_box can be null when hidden; never draw a box on an unrelated part to fill
it. Track height/layer as well as front/back: distinguish a top trim bar from a structural
connection rail. The target appearance does not reveal hidden mating surfaces. A cylindrical
silver detail is not automatically a spike or a front intake. Ignore presumed vehicle/set names
when matching actual appearance. Describe visible features before assigning a functional role.
"""
DESIGN = """ASSEMBLY DESIGN. Create your OWN practical step-by-step assembly guide to reach the
reference appearance from the CURRENT available parts and modules. Do not reproduce or limit
this guide to a numbered instruction page. No web lookup or retrieved manual is available.
Preserve useful existing modules. Honor user_confirmed_facts and user_role corrections over
old guessed scan labels. A front module must stay at the front of the object, not behind the
cockpit or rear section. Keep landmark names consistent with the orientation map. For a
user-confirmed directional module, explicitly set connection.target_zone to that zone when
joining it to the main body. User-confirmed over/under and named contact surfaces are binding: never substitute a different colored surface. Describe the connection relative to visible object landmarks,
not the user's body or arbitrary left/right in the photo. Use stable source_id values to avoid swapping similar black
sections. Describe exact visible landmarks and relative mating orientation, one main physical
action per step. Sequence real joins, then trim, then final placement; do not produce a checklist
of inspections. A role guess such as structural reinforcement is NOT evidence of a mounting
location. Do not tell the user to install small plates into generic internal lower framing or
lower side edges unless the actual mating surfaces and target placement can be identified.
Leave loose parts unused rather than inventing concealed placements to consume the inventory.
An inferred connection must have identifiable compatible surfaces, not merely no contradiction.
Label it inferred and explain the fit assumption, without inventing studs, hidden dimensions or
nonexistent connector hardware. Copy the scanned family and size exactly: a studded plate must
never become a smooth tile. If uncertain, refer to the piece by its source_id and visible landmark. Never force a
connection contradicted by the photos. An unknown critical connection may instead be a single
focused question in uncertainties, while keeping the supported remainder of the guide.
Separate target placement from attachment mechanics. The fact that two modules are adjacent
in the target does NOT prove which face attaches, the insertion direction, or a stud overlap.
Do not use visible top trim rails as structural mating surfaces without direct evidence. Never
invent a stud receiver interface, tan mounting connection or underside rail to sound precise.
If a source mating face is hidden, state that limitation in the step and use only the supported
relative alignment; do not prescribe pressing from above, sliding underneath, squeezing,
forcing or a snap/click. Include ONE specific connector-view question in fit_check instead.
Expected_result must be observable placement/alignment, not an invented hidden snap.
Return JSON {name,description,assumptions:[string],steps:[{title,instruction,
expected_result,action_type:setup|assembly,connection_basis:observed|inferred,fit_check:string,
connection:{moving_source_id,anchor_source_id,moving_surface,anchor_surface,interfaces_visible:boolean,vertical_relation:above|below|level|unknown,attachment_motion:down|up|horizontal|unknown,target_placement,target_zone:front|center|rear|left|right|unknown,evidence},
introduces:[{source_id,count}],uses:[source_id]}]}. Every used source_id must have been introduced
in this or an earlier step. Count each physical item ONCE in introduces, then reuse via uses.
Use only available counts. Include existing chassis sections, not a miniature substitute made
from a few plates. Exclude unrelated leftovers if not needed. At most one setup step, 16 steps
maximum, and at least one actual assembly step. expected_result is the visible joined state,
not the materials list or an unobservable internal condition. Do not mention official step/page
numbers. Describe parts using landmarks visible in the workspace photo, not raw item_ IDs in
spoken instructions. For each inferred join, fit_check is one brief concrete alignment/engagement
check performed DURING that assembly action, not a separate inspection step. Do not assert
invisible slots, mounting channels or stud counts as facts merely to make the guide sound exact.
For every assembly action, connection must identify the actual two parts and both mating
surfaces and give specific visual or known interface evidence. Generic phrases such as lower
framing, internal area, side edge, mounting channel or hidden studs are insufficient evidence
alone. If the first intended connection cannot be grounded, request ONE targeted close-up of
that joint; do not generate many fictitious attachment steps to create a complete-looking plan.
"""
REVIEW = """ASSEMBLY CONNECTION REVIEW. Evaluate this ORIGINAL guide against the workspace and
target APPEARANCE. This is NOT a transcription of an official manual. A different sensible
assembly order is allowed. Do not reject because the guide doesn't follow an arrow or numbered
step printed in the reference. Match the named modules by visible landmarks and source_id.
Honor user_confirmed_facts over scan guesses: putting a confirmed front module behind the
main body or calling it the rear is a concrete contradiction. Do not reverse front and rear
between steps. Unknown role is preferable to inventing an object direction.
Independently re-identify the source and target modules from images; do not inherit the
analysis's role names as facts. Check over/under and height/layer before accepting connector
motion. Merely adjacent body sections do not prove an overlapping stud joint. Explicitly flag
an instruction to press/slide/squeeze/snap when it relies on a hidden mating face, and flag a
trim rail mistaken for a structural attachment rail. Ask what the image actually proves.
Return JSON {accepted:boolean,blocking_issues:[string],uncertainties:[string]}.
Blocking issues are positive contradictions: a different workpiece, an impossible or visibly
wrong relative placement, a misidentified module, unavailable parts, or impossible ordering.
A joint with identifiable compatible surfaces but unknown exact stud count is uncertainty.
A guessed concealed mounting location with no specific mating features is a blocking issue:
there is no established action to execute yet. Reject unsupported generic internal lower framing
or lower side edge placements. Catch plate/tile swaps against the exact source inventory, and
never approve an action solely because the draft sounds mechanically plausible. Inferred joins must be described
as inferred and checked for fit, never certified as mechanically verified. State uncertainty
honestly without rejecting the whole useful guide. Do not invent evidence to approve a join.
"""

def object_json(text):
    """Read one complete object despite Markdown or commentary, never salvage truncated JSON."""
    raw = _strip_fences(text).strip()
    try:
        value = json.loads(raw)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        objects = []
        position = 0
        while position < len(raw):
            start = raw.find("{", position)
            if start < 0:
                break
            # A brace inside a malformed top-level object is not an independent valid answer.
            try:
                value, end = decoder.raw_decode(raw, start)
            except json.JSONDecodeError:
                raise ValueError("The model returned incomplete or malformed guide JSON") from None
            if isinstance(value, dict):
                objects.append(value)
            position = end
        if not objects:
            raise ValueError("The model returned no complete guide JSON object") from None
        if any(value != objects[0] for value in objects[1:]):
            raise ValueError("The model returned conflicting JSON objects instead of one guide")
        value = objects[0]
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def build_guide(draft, inventory):
    if not isinstance(draft, dict) or not isinstance(draft.get("steps"), list) or not 1 <= len(draft["steps"]) <= 16:
        raise ValueError("A guide needs 1..16 action steps")
    lookup = {row["source_id"]: row for row in inventory}
    def human_text(text):
        text = re.sub(r"\s*\(item_\d+\)", "", text)
        def label(match):
            row = lookup.get(match.group(0), {})
            attrs = row.get("attributes", {})
            return str(attrs.get("visual_landmarks") or attrs.get("description") or " ".join(filter(None, [attrs.get("color"), row.get("kind")])).replace("_", " "))
        return re.sub(r"\bitem_\d+\b", label, text).strip()
    counts = Counter()
    introduced = set()
    steps = []
    setup_count = 0
    for index, raw in enumerate(draft["steps"], 1):
        if not isinstance(raw, dict): raise ValueError("Each step must be an object")
        instruction, expected = str(raw.get("instruction") or "").strip(), str(raw.get("expected_result") or "").strip()
        if not instruction or not expected: raise ValueError(f"Step {index} needs an action and visible result")
        action = raw.get("action_type", "assembly")
        if action not in ("assembly", "setup"): raise ValueError("Use action_type assembly or setup")
        if action == "setup": setup_count += 1
        if action == "assembly" and re.match(r"^(inspect|check|show|examine|verify)\b", instruction, re.I):
            raise ValueError(f"Step {index} must assemble, not inspect")
        adds = []
        additions = raw.get("introduces", [])
        if not isinstance(additions, list): raise ValueError("introduces must be a list")
        for addition in additions:
            source = addition.get("source_id") if isinstance(addition, dict) else None
            count = addition.get("count", 1) if isinstance(addition, dict) else 0
            if source not in lookup or type(count) is not int or count < 1:
                raise ValueError(f"Step {index} uses an unknown source_id or invalid quantity")
            row = lookup[source]
            counts[source] += count
            if counts[source] > row["count"]: raise ValueError(f"Too many copies of {source}; only {row['count']} available")
            introduced.add(source)
            adds.append(Entity(kind=row["kind"], location=(0,), orientation=None,
                attributes={**row["attributes"], "source_id": source, "count": count}))
        uses = raw.get("uses", [])
        if not isinstance(uses, list) or not uses or any(source not in introduced for source in uses):
            raise ValueError(f"Step {index} must identify its introduced or previously introduced parts in uses")
        if raw.get("connection_basis") not in ("observed", "inferred"):
            raise ValueError(f"Step {index} must label its connection_basis observed or inferred")
        from .part_facts import identity_conflicts
        conflicts = identity_conflicts(instruction + ". " + expected, [lookup[source] for source in uses])
        if conflicts:
            raise ValueError(f"Step {index} contradicts the inventory: expected {conflicts[0]['expected']}, but describes {conflicts[0]['mentioned']}")
        connection = raw.get("connection") or {}
        if action == "assembly":
            if not isinstance(connection, dict) or any(not isinstance(connection.get(key), str) or not connection[key].strip()
                    for key in ("moving_source_id", "anchor_source_id", "moving_surface", "anchor_surface", "target_placement", "evidence")):
                raise ValueError(f"Step {index} needs the actual moving part, anchor part, mating surfaces, target placement and connection evidence")
            if connection["moving_source_id"] not in uses or connection["anchor_source_id"] not in uses or connection["moving_source_id"] == connection["anchor_source_id"]:
                raise ValueError(f"Step {index} connection must identify two different used source parts")
        if action == "assembly":
            moving = lookup[connection["moving_source_id"]]
            for source,other_surface,inverted in ((moving,"anchor_surface",False),
                    (lookup[connection["anchor_source_id"]],"moving_surface",True)):
                confirmed_contact=source["attributes"].get("user_connection") or {}
                if not confirmed_contact:continue
                relation=confirmed_contact.get("vertical_relation")
                if inverted:relation={"above":"below","below":"above"}.get(relation,relation)
                if connection.get("vertical_relation")!=relation:
                    raise ValueError(f"Step {index} contradicts the user-confirmed over/under relation for {source['source_id']}")
                anchor_term=confirmed_contact.get("anchor_surface_contains")
                if isinstance(anchor_term,str) and anchor_term.lower() not in connection[other_surface].lower():
                    raise ValueError(f"Step {index} substitutes a different surface for the user-confirmed {anchor_term} contact")
            zone = moving["attributes"].get("target_zone")
            role = str(moving["attributes"].get("user_role") or "").lower()
            if role in ("front", "front end"): zone = "front"
            elif role in ("rear", "back", "rear end", "back end"): zone = "rear"
            confirmed_zone = moving["attributes"].get("zone_basis") == "user_confirmed" or bool(role)
            if confirmed_zone and zone in ("front","rear"):
                if connection.get("target_zone") != zone:
                    raise ValueError(f"Step {index} reverses user-confirmed orientation: {moving['source_id']} is {zone}, not {connection.get('target_zone','unspecified')}")
                if zone == "front" and re.search(r"\bbehind\s+(?:the\s+)?(?:cockpit|rear|back|central chassis|main chassis)\b",instruction,re.I):
                    raise ValueError(f"Step {index} puts a user-confirmed front module behind the main body")
        steps.append(StepSpec(index=index, instruction=human_text(instruction), adds=adds,
            expected_result=human_text(expected), title=human_text(str(raw.get("title") or f"Step {index}")), action_type=action,
            reference=json.dumps({"action_type":action,"uses": [lookup[source] for source in uses],
                "connection_basis": raw["connection_basis"], "connection": connection,
                "fit_check": human_text(str(raw.get("fit_check") or ("Confirm that the matching surfaces align and seat without forcing the connection." if raw["connection_basis"] == "inferred" else "")))}, separators=(",", ":"))))
    if setup_count > 1 or all(step.action_type == "setup" for step in steps):
        raise ValueError("At most one setup step and at least one assembly action are required")
    sections = {row["source_id"] for row in inventory if any(word in row["kind"] for word in ("assembly", "chassis", "module"))}
    if sections and not sections.intersection(introduced):
        raise ValueError("Use the existing assembly, not a miniature substitute")
    return BuildSpec(build_id="photo_original_guide", name=str(draft.get("name") or "Your assembly guide"), steps=steps, domain="anything"), sum(counts.values())


def publish_candidate(result, build, draft, count, inventory, analysis, review, issues=None):
    """Keep an inventory-valid draft usable; localize disputed joins rather than erase the guide."""
    issues = [str(issue)[:700] for issue in (issues or [])]
    flagged = set()
    issue_targets = []
    if issues:
        for issue in issues:
            matches = re.findall(r"\bstep\s+(\d+)", issue, re.I)
            for group in re.findall(r"\bsteps\s+([\d, &andto–-]+)", issue, re.I):
                values = [int(value) for value in re.findall(r"\d+", group)]
                if re.search(r"[-–]|\bto\b", group) and len(values) == 2:
                    matches.extend(str(value) for value in range(values[0], values[1]+1))
                else: matches.extend(str(value) for value in values)
            targets = {int(value) for value in matches if 1 <= int(value) <= len(build.steps)}
            issue_targets.append((issue, targets))
            flagged.update(targets)
        if not flagged:
            flagged = {step.index for step in build.steps if step.action_type == "assembly"}
        for step in build.steps:
            if step.index in flagged:
                reference = json.loads(step.reference)
                reference.update(review_required=True, review_status="needs_review",
                    review_issues=[issue for issue, targets in issue_targets if not targets or step.index in targets])
                step.reference = json.dumps(reference, separators=(",", ":"))
    warnings = []
    for values in (draft.get("assumptions", []), analysis.get("uncertainties", []), review.get("uncertainties", [])):
        if isinstance(values, list): warnings.extend(str(value)[:400] for value in values[:5])
    used = Counter()
    for step in build.steps:
        for part in step.adds: used[part.attributes["source_id"]] += part.attributes["count"]
    unassigned = [{**row, "count":row["count"]-used[row["source_id"]]} for row in inventory if row["count"] > used[row["source_id"]]]
    pending = bool(flagged)
    status = "needs_review" if pending else "partial" if unassigned else "photo_draft"
    build.meta.update(planning_version="visual_interfaces_v5",guide_status=status,
        user_confirmed_facts=analysis.get("user_confirmed_facts",[]), orientation_map=analysis.get("modules",[]),review_pending=pending,
        review_issues=issues,unassigned_parts=unassigned,incomplete_target=bool(unassigned),requires_live_fit_checks=True)
    if pending: warnings.insert(0, f"Draft ready. Review {len(flagged)} flagged connection(s) before automatic camera verification.")
    elif unassigned: warnings.insert(0,"Partial guide: some parts have no established placement.")
    result.options.append({"id":build.build_id,"name":build.name,"description":str(draft.get("description") or ""),
        "build":build.to_dict(),"parts":count,"warnings":list(dict.fromkeys(warnings)),"photo_guided":True,
        "scope":"reviewable_draft" if pending else "original_partial" if unassigned else "original_guide",
        "validation":"inventory_checked_review_required" if pending else "inventory_and_visual_review",
        "planning_basis":"user_parts_and_reference","manual_lookup":False})
    result.notes.append("Guide ready to review and edit. Save your rehearsed version to Prepared projects for the demo." if pending
        else "Original guide generated from your photos. You can edit and save it before rehearsal.")
    return result


def generate_photo_guide(items, recognizer, images, constraints=""):
    from .project_facts import load_project_facts, apply_role_facts
    confirmed_facts = load_project_facts(images)
    from .designer import DesignResult, DESIGN_SYSTEM_INSTRUCTION
    result = DesignResult()
    if not callable(getattr(recognizer, "complete_with_images", None)):
        result.notes.append("The configured provider does not support planning from photos.")
        return result
    inventory = [{"source_id": f"item_{i}", "kind": item.kind, "attributes": dict(item.attributes), "count": item.count}
                 for i, item in enumerate(items, 1) if item.count > 0]
    apply_role_facts(inventory, confirmed_facts)
    from .photo_evidence import neutralize_scan_roles, detail_views
    neutralize_scan_roles(inventory)
    planning_images=list(images)
    image_labels="Image 1: ORIGINAL current workspace. Image 2: ORIGINAL reference appearance." + "".join(f"\nImage {i+1}: ADDITIONAL PARTS VIEW of the same collection. Use to resolve identity and contact surfaces; do not double-count repeated items." for i in range(2,len(planning_images)))
    def ask(prompt, temperature=.2):
        json_prompt = prompt + "\nIMAGE KEY:\n" + image_labels + "\nOUTPUT FORMAT: Return exactly ONE complete JSON object. No Markdown fences, commentary, or second JSON document."
        raw = recognizer.complete_with_images(json_prompt, images=planning_images,
            temperature=temperature, system_instruction=DESIGN_SYSTEM_INSTRUCTION)
        try:
            return object_json(raw)
        except ValueError:
            # Retry formatting once; do not blindly take a nested fragment or a conflicting draft.
            repaired = recognizer.complete_with_images(json_prompt +
                "\nYour previous response was not one complete unambiguous JSON object. "
                "Regenerate the requested response in compact valid JSON only.", images=planning_images,
                temperature=0, system_instruction=DESIGN_SYSTEM_INSTRUCTION)
            return object_json(repaired)
    fallback = None
    try:
        data = {"inventory": inventory, "user_confirmed_facts": confirmed_facts, "user_goal": constraints or "Assemble the target appearance using my parts."}
        analysis = ask(ANALYZE + "\nTARGET/reference appearance and source inventory:\n" + json.dumps(data))
        if not isinstance(analysis.get("modules"), list) or not analysis.get("target_description"):
            raise ValueError("The visual module analysis was incomplete")
        for module in analysis["modules"]:
            if not isinstance(module,dict): continue
            row = next((row for row in inventory if row["source_id"] == module.get("source_id")),None)
            if row is None: continue
            if module.get("landmarks"): row["attributes"]["visual_landmarks"] = str(module["landmarks"])
            if module.get("target_zone") in ("front","center","rear","left","right","unknown"):
                row["attributes"]["target_zone"] = module["target_zone"]
                row["attributes"]["zone_basis"] = module.get("zone_basis","inferred")
            role = str(row["attributes"].get("user_role") or "").lower().strip()
            locked = {"front":"front","front end":"front","rear":"rear","back":"rear","rear end":"rear","back end":"rear"}.get(role)
            if locked:
                row["attributes"].update(target_zone=locked, zone_basis="user_confirmed")
                module.update(target_zone=locked, zone_basis="user_confirmed")
        planning_images,image_labels=detail_views(images,analysis)
        analysis["user_confirmed_facts"] = confirmed_facts
        data["visual_analysis"] = analysis
        draft = ask(DESIGN + "\n" + json.dumps(data))
        issues = []
        fallback = None
        for attempt in range(2):
            try:
                build, count = build_guide(draft, inventory)
            except (ValueError, TypeError, KeyError) as exc:
                issues = [str(exc)]
            else:
                try:
                    review = ask(REVIEW + "\n" + json.dumps({**data, "draft": draft}))
                except (GeminiError, ValueError):
                    return publish_candidate(result, build, draft, count, inventory, analysis, {},
                        ["The visual review was unavailable. Check the assembly connections before using automatic verification."])
                blocking = review.get("blocking_issues")
                if blocking is None:
                    blocking = review.get("issues", []) if review.get("accepted") is not True else []
                if not isinstance(blocking, list): raise ValueError("The guide review returned an invalid issue list")
                if not blocking and (review.get("accepted") is True or "blocking_issues" in review):
                    return publish_candidate(result, build, draft, count, inventory, analysis, review)
                issues = [str(value)[:500] for value in blocking]
                # A second semantic rewrite was slow and often introduced a different guess.
                # Keep the first count/identity-valid guide and expose the precise disputed joins.
                return publish_candidate(result, build, draft, count, inventory, analysis, review, issues)
            if attempt == 0:
                draft = ask(DESIGN + "\nREPAIR THIS ORIGINAL GUIDE using the specific contradictions below, "
                    "not an official manual sequence. Correct module identity using source_id and landmarks.\n"
                    + json.dumps({**data, "previous_draft": draft, "problems": issues}))
        if fallback is not None:
            candidate_build, candidate_draft, candidate_count, candidate_review, candidate_issues = fallback
            return publish_candidate(result, candidate_build, candidate_draft, candidate_count, inventory,
                analysis, candidate_review, candidate_issues)
        result.rejected = 1
        result.notes.extend(issues[:3])
        result.notes.append("The proposed guide still contains a specific contradiction; it has not been presented as a working build.")
    except (GeminiError, ValueError, TypeError, KeyError) as exc:
        if fallback is not None:
            candidate_build, candidate_draft, candidate_count, candidate_review, candidate_issues = fallback
            return publish_candidate(result, candidate_build, candidate_draft, candidate_count, inventory,
                analysis, candidate_review, candidate_issues)
        result.notes.append("Could not form a consistent guide from the photo analysis: " + str(exc)[:300])
    return result
