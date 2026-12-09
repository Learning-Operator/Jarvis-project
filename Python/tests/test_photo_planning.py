import io
import json
import unittest
from flask import Flask
import cv2
import numpy as np
from jarvis_vision.api import vision_bp
from jarvis_vision.designer import propose_designs
from jarvis_vision.gemini import GeminiRecognizer
from jarvis_vision.perception import InventoryItem


class PhotoPlanningTests(unittest.TestCase):
    def setUp(self):
        self.requests = []
        self.audit = {"accepted": True, "issues": []}
        self.drafts = [{"name": "Continue the car", "steps": [
            {"instruction": "Inspect the chassis connectors before attaching the nose.",
             "action_type": "inspection", "expected_result": "The chassis underside connectors are visible.",
             "parts": [{"kind": "lego_assembly", "color": "black", "count": 1}]},
            {"instruction": "Seat the light blue trim at the visible matching attachment surface.",
             "action_type": "assembly", "expected_result": "The two light blue trim pieces are seated side by side.",
             "parts": [{"kind": "tile_1x4", "color": "light_blue", "count": 2}]}]}]
        self.analysis = {"target_description": "An assembled car", "modules": [{"source_id": "item_1", "landmarks": "black chassis"}], "uncertainties": []}
        self.guide = {"name": "Assemble your car", "description": "Original assembly sequence", "steps": [
            {"title": "Prepare chassis", "instruction": "Place the chassis on the table.", "expected_result": "The black chassis is on the table.",
             "action_type": "setup", "connection_basis": "observed", "introduces": [{"source_id": "item_1", "count": 1}], "uses": ["item_1"]},
            {"title": "Seat trim", "instruction": "Seat the blue trim on the chassis.", "expected_result": "The blue trim sits on the chassis.",
             "action_type": "assembly", "connection_basis": "inferred", "introduces": [{"source_id": "item_2", "count": 2}], "uses": ["item_1", "item_2"]}]}
        self.guide["steps"][1]["connection"] = {"moving_source_id":"item_2", "anchor_source_id":"item_1",
            "moving_surface":"underside sockets of the blue trim", "anchor_surface":"visible top studs of chassis",
            "target_placement":"trim seated on top of chassis", "evidence":"matching visible stud/socket interfaces"}
        def transport(url, headers, body):
            self.requests.append(body)
            prompt = body["contents"][0]["parts"][0]["text"]
            if prompt.startswith("ASSEMBLY COMBINED"): reply = {"analysis":self.analysis,"guide":self.guide}
            elif prompt.startswith("ASSEMBLY ANALYSIS"): reply = self.analysis
            elif prompt.startswith("ASSEMBLY DESIGN"): reply = self.guide
            elif prompt.startswith("ASSEMBLY CONNECTION REVIEW"): reply = self.audit
            else: reply = {"designs": self.drafts}
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(reply)}]}}]}
        self.model = GeminiRecognizer(api_key="test", transport=transport)
        self.items = [InventoryItem("lego_assembly", {"color": "black"}, 1, .9),
                      InventoryItem("tile_1x4", {"color": "light_blue"}, 2, .9)]
        self.photo = cv2.imencode(".png", np.full((30, 20, 3), 100, dtype=np.uint8))[1].tobytes()

    def test_photos_and_sections_survive_planning(self):
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")] * 2)
        self.assertEqual(len(result.options), 1)
        option = result.options[0]
        self.assertTrue(option["photo_guided"])
        self.assertEqual(option["build"]["domain"], "anything")
        self.assertEqual(option["validation"], "inventory_and_visual_review")
        parts = self.requests[0]["contents"][0]["parts"]
        self.assertEqual(len(parts), 3)
        self.assertIn("lego_assembly", parts[0]["text"])
        self.assertIn("TARGET/reference", parts[0]["text"])

    def test_cannot_replace_chassis_with_loose_tiles(self):
        self.drafts[0]["steps"].pop(0)
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")])
        self.assertFalse(result.options)
        self.assertIn("dropped an existing section", self.requests[1]["contents"][0]["parts"][0]["text"])

    def test_assemblies_without_photos_do_not_silently_disappear(self):
        result = propose_designs(self.items, self.model)
        self.assertFalse(result.options)
        self.assertFalse(self.requests)
        self.assertIn("not been discarded", result.notes[0])

    def test_multipart_reencodes_real_images_and_keeps_reference(self):
        app = Flask(__name__)
        app.register_blueprint(vision_bp)
        app.config["VISION_RECOGNIZER"] = self.model
        response = app.test_client().post("/api/vision/options", data={
            "payload": json.dumps({"items": [i.to_dict() for i in self.items], "generate": True, "domain": "lego"}),
            "source": (io.BytesIO(self.photo), "parts.png"),
            "reference": (io.BytesIO(self.photo), "target.png")})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.json["generated"]), 1)
        for part in self.requests[0]["contents"][0]["parts"][1:]:
            import base64
            inline = part["inline_data"]
            self.assertEqual(inline["mime_type"], "image/jpeg")
            self.assertTrue(base64.b64decode(inline["data"], validate=True).startswith(b"\xff\xd8"))

    def test_inspection_checklist_is_rejected_instead_of_published(self):
        self.drafts[0]["steps"][1].update(instruction="Inspect the trim studs.", action_type="inspection")
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")])
        self.assertFalse(result.options)
        self.assertIn("Inspection-only plan", self.requests[1]["contents"][0]["parts"][0]["text"])

    def test_action_completion_criteria_survive_serialization(self):
        from jarvis_vision.models import BuildSpec
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")])
        encoded = result.options[0]["build"]
        decoded = BuildSpec.from_dict(encoded).to_dict()
        self.assertEqual(decoded["steps"][0]["expected_result"], "The chassis underside connectors are visible.")
        self.assertEqual(decoded["steps"][1]["action_type"], "assembly")

    def test_photo_review_rejects_invented_hidden_connections(self):
        self.audit = {"accepted": False, "issues": ["Step 2 invents a hidden socket; show the instruction page."]}
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")])
        self.assertFalse(result.options)
        self.assertTrue(any("hidden socket" in note for note in result.notes))

    def test_reference_step_does_not_require_unrelated_assembled_sections(self):
        self.items.append(InventoryItem("lego_assembly", {"color": "gray"}, 1, .9))
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertEqual(len(result.options), 1)
        self.assertEqual(result.options[0]["parts"], 3)
        self.assertEqual(result.options[0]["scope"], "original_partial")
        self.assertEqual(result.options[0]["build"]["meta"]["guide_status"], "partial")

    def test_rejected_connection_is_repaired_and_reviewed_before_publication(self):
        audit_count = [0]
        def transport(url, headers, body):
            self.requests.append(body)
            prompt = body["contents"][0]["parts"][0]["text"]
            if prompt.startswith("ASSEMBLY CONNECTION REVIEW"):
                audit_count[0] += 1
                reply = {"accepted": audit_count[0] > 1, "issues": ["Follow only the shown joining action."]}
            elif prompt.startswith("ASSEMBLY COMBINED"): reply = {"analysis":self.analysis,"guide":self.guide}
            elif prompt.startswith("ASSEMBLY ANALYSIS"): reply = self.analysis
            elif prompt.startswith("ASSEMBLY DESIGN"): reply = self.guide
            else: reply = {"designs": self.drafts}
            return {"candidates": [{"content": {"parts": [{"text": json.dumps(reply)}]}}]}
        self.model = GeminiRecognizer(api_key="test", transport=transport)
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertEqual(len(result.options), 1)
        self.assertEqual(audit_count[0], 2)
        self.assertEqual(result.options[0]["scope"], "original_guide")
        prompts = [body["contents"][0]["parts"][0]["text"] for body in self.requests]
        self.assertTrue(any("REPAIR THIS ORIGINAL GUIDE" in prompt for prompt in prompts))

    def test_original_guide_can_state_uncertainty_without_disappearing(self):
        self.audit = {"accepted": False, "blocking_issues": [], "uncertainties": ["The hidden connector fit must be checked."]}
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertEqual(len(result.options), 1)
        self.assertFalse(result.options[0]["manual_lookup"])
        self.assertEqual(result.options[0]["scope"], "original_guide")
        self.assertTrue(any("hidden connector" in value for value in result.options[0]["warnings"]))

    def test_source_ids_preserve_distinct_module_identity_and_limit_counts(self):
        from jarvis_vision.photo_guide import build_guide
        inventory = [{"source_id": "item_1", "kind": "lego_assembly", "attributes": {"description": "wheel chassis"}, "count": 1},
                     {"source_id": "item_2", "kind": "tile", "attributes": {"description": "blue trim"}, "count": 2}]
        build, count = build_guide(self.guide, inventory)
        self.assertEqual(build.steps[0].adds[0].attributes["description"], "wheel chassis")
        self.assertIn('"source_id":"item_1"', build.steps[1].reference)
        self.guide["steps"][1]["introduces"][0]["count"] = 3
        with self.assertRaisesRegex(ValueError, "Too many copies"): build_guide(self.guide, inventory)

    def test_model_review_can_flag_a_step_without_erasing_the_guide(self):
        self.audit = {"accepted": False, "blocking_issues": ["Step 2 attaches trim to the wrong side."], "uncertainties": []}
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertEqual(len(result.options), 1)
        self.assertEqual(result.options[0]["scope"], "reviewable_draft")
        build = result.options[0]["build"]
        self.assertTrue(build["meta"]["review_pending"])
        self.assertFalse(json.loads(build["steps"][0]["reference"]).get("review_required",False))
        self.assertTrue(json.loads(build["steps"][1]["reference"])["review_required"])

    def test_review_service_failure_keeps_a_reviewable_count_checked_draft(self):
        original = self.model.complete_with_images
        def complete(prompt,*args,**kwargs):
            if prompt.startswith("ASSEMBLY CONNECTION REVIEW"):
                from jarvis_vision.gemini import GeminiError
                raise GeminiError("review unavailable")
            return original(prompt,*args,**kwargs)
        self.model.complete_with_images = complete
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertEqual(len(result.options),1)
        self.assertEqual(result.options[0]["scope"],"reviewable_draft")

    def test_later_invalid_step_keeps_only_valid_opening_for_review(self):
        self.guide["steps"].append({**self.guide["steps"][1],
            "instruction": "Attach another blue trim piece.",
            "introduces": [{"source_id": "item_2", "count": 1}]})
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertEqual(len(result.options), 1)
        option = result.options[0]
        self.assertEqual(len(option["build"]["steps"]), 2)
        self.assertEqual(option["scope"], "reviewable_draft")
        self.assertTrue(option["build"]["meta"]["review_pending"])
        self.assertEqual(option["parts"], 3)

    def test_invalid_first_join_cannot_be_skipped_to_salvage_later_actions(self):
        import copy
        valid = copy.deepcopy(self.guide["steps"][1])
        self.guide["steps"][1]["connection"]["moving_source_id"] = "missing_part"
        self.guide["steps"].append(valid)
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertFalse(result.options)

    def test_photo_stages_do_not_receive_idea_generator_output_contract(self):
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertTrue(result.options)
        for body in self.requests:
            system = body["systemInstruction"]["parts"][0]["text"]
            self.assertIn("photo-grounded assembly planner", system)
            self.assertNotIn('{"designs": []}', system)

    def test_check_only_steps_cannot_be_disguised_as_setup_or_assembly(self):
        from jarvis_vision.photo_guide import build_guide
        inventory = [{"source_id": f"item_{i}", "kind": item.kind,
                      "attributes": item.attributes, "count": item.count}
                     for i, item in enumerate(self.items, 1)]
        import copy
        for action in ("setup", "assembly"):
            for instruction in ("Check that the studs engage.", "Ensure the cap sits flush.",
                                "Now verify the joined pieces.", "Confirm the plates are attached."):
                draft = copy.deepcopy(self.guide)
                draft["steps"][1].update(action_type=action, instruction=instruction)
                with self.assertRaisesRegex(ValueError, "must assemble, not inspect"):
                    build_guide(draft, inventory)

    def test_all_parts_mentioned_does_not_mean_reference_is_complete(self):
        self.audit = {"accepted": True, "blocking_issues": [], "target_complete": False,
                      "unresolved_placements": ["The assembled green module still needs placement on the base."]}
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        option = result.options[0]
        self.assertEqual(option["parts"], 3)
        self.assertEqual(option["build"]["meta"]["unassigned_parts"], [])
        self.assertTrue(option["build"]["meta"]["incomplete_target"])
        self.assertEqual(option["scope"], "original_partial")
        self.assertTrue(option["build"]["meta"]["unresolved_placements"])

    def test_unused_spare_does_not_make_a_complete_reference_partial(self):
        self.items.append(InventoryItem("lego_assembly", {"color": "gray"}, 1, .9))
        self.audit = {"accepted": True, "blocking_issues": [], "target_complete": True,
                      "unresolved_placements": []}
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertEqual(result.options[0]["scope"], "original_guide")
        self.assertFalse(result.options[0]["build"]["meta"]["incomplete_target"])

    def test_successful_reference_plan_needs_only_two_model_requests(self):
        result = propose_designs(self.items, self.model, images=[(self.photo, "image/png")]*2)
        self.assertTrue(result.options)
        self.assertEqual(len(self.requests), 2)
        prompts = [body["contents"][0]["parts"][0]["text"] for body in self.requests]
        self.assertTrue(prompts[0].startswith("ASSEMBLY COMBINED"))
        self.assertTrue(prompts[1].startswith("ASSEMBLY CONNECTION REVIEW"))
        for body in self.requests:
            self.assertEqual(body["generationConfig"]["thinkingConfig"], {"thinkingLevel":"LOW"})
        self.assertEqual(self.model.retries, 4)  # Planning does not alter shared scan settings.

    def test_invalid_upload_and_invalid_json_return_400(self):
        app = Flask(__name__)
        app.register_blueprint(vision_bp)
        client = app.test_client()
        for payload, content in [("not json", self.photo), ("{}", b"blob:http://localhost/fake")]:
            response = client.post("/api/vision/options", data={"payload": payload,
                "source": (io.BytesIO(content), "parts.jpg")})
            self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
