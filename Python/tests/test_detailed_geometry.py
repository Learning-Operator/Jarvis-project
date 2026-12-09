import copy
import unittest
from pathlib import Path
from jarvis_loop.plan import load_plan
from jarvis_instructions.spatial import compile_program

class DetailedGeometryTests(unittest.TestCase):
    def setUp(self):
        self.plan=load_plan(str(Path(__file__).resolve().parents[1]/"examples/instructions/paper_airplane.json"))
        self.plan.steps=self.plan.steps[:1]
        self.program={"units":"mm","objects":[{"id":"body","shape":"box","size_mm":[40,20,10],
            "color":"#222222","visual_details":[{"shape":"cylinder","size_mm":[10,10,5],
            "position_mm":[10,0,0],"surface":"rubber","color":"#111111"}]}],
            "steps":[{"step":1,"operations":[{"op":"add","id":"body","position_mm":[20,0,10]},
                {"op":"move","id":"body","delta_mm":[0,15,0]}]}]}
    def test_visual_details_follow_parent_and_preserve_smooth_shape(self):
        result=compile_program(self.plan,self.program).meta["reference_build"]["geometry_states"][0]["parts"][0]
        self.assertEqual(result["render_primitive"]["shape"],"box")
        detail=result["visual_details"][0]
        self.assertEqual(detail["pose"]["position"],[30,15,10])
        self.assertEqual(detail["surface"],"rubber")
        self.assertEqual(detail["bounds_mm"],[ [25,10,7.5], [35,20,12.5] ])
    def test_unbounded_or_invalid_detail_geometry_is_rejected(self):
        for detail in ({"shape":"box","size_mm":[-2,1,1]}, {"shape":"unknown","size_mm":[1,1,1]}):
            program=copy.deepcopy(self.program);program["objects"][0]["visual_details"]=[detail]
            with self.assertRaises(ValueError):compile_program(self.plan,program)

    def test_detailed_scene_can_exceed_the_old_ten_object_limit(self):
        import json
        from types import SimpleNamespace
        from jarvis_instructions.spatial import reference_for_step
        self.plan.steps[0].instruction="Inspect the visible assembly sections."
        definitions=[{"id":f"module_{i}","shape":"box","size_mm":[2,2,2],"position_mm":[i*4,0,0]} for i in range(24)]
        backend=SimpleNamespace(complete=lambda *args:json.dumps({"before_objects":definitions,"motions":[]}))
        result=reference_for_step(self.plan,backend,1)
        self.assertEqual(len(result.meta["reference_build"]["geometry_states"][0]["parts"]),24)

if __name__=="__main__":unittest.main()
