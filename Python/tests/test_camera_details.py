import unittest
import cv2
import numpy as np
from jarvis_loop.camera_details import current_views,overview_observation

class CameraDetailsTests(unittest.TestCase):
    def setUp(self):
        self.frame=np.zeros((900,1600,3),dtype=np.uint8)
        self.frame[350:650,700:1000]=[180,180,180]
        self.frame[470:490,820:850]=[250,250,250]

    def test_native_tiles_keep_actual_pixels_without_upscaling(self):
        views=current_views(self.frame)
        self.assertEqual(len(views),5)
        overview=cv2.imdecode(np.frombuffer(views[0]["data"],np.uint8),cv2.IMREAD_COLOR)
        self.assertEqual(overview.shape[:2],(900,1600))
        for view in views[1:]:
            tile=cv2.imdecode(np.frombuffer(view["data"],np.uint8),cv2.IMREAD_COLOR)
            self.assertLessEqual(max(tile.shape[:2]),1100)
            self.assertEqual(tile.shape[:2],(558,992))
            self.assertIn("unwarped crop",view["label"])

    def test_change_region_gets_a_focused_crop(self):
        views=current_views(self.frame,[700,350,1000,650])
        self.assertEqual(len(views),2)
        y0,x0,y1,x1=views[1]["crop_box"]
        self.assertLess(x0,700/1600);self.assertGreater(x1,1000/1600)
        self.assertLess(y0,350/900);self.assertGreater(y1,650/900)

    def test_detail_boxes_are_mapped_into_full_frame_coordinates(self):
        views=current_views(self.frame,[700,350,1000,650])
        bounds=views[1]["crop_box"]
        observation={"objects":[{"source_id":"part","view_id":"detail_1","box":[.25,.25,.75,.75]}],"joint":{"view_id":"overview","box":[.1,.1,.2,.2]}}
        result=overview_observation(observation,views)
        expected=[bounds[0]+.25*(bounds[2]-bounds[0]),bounds[1]+.25*(bounds[3]-bounds[1]),bounds[0]+.75*(bounds[2]-bounds[0]),bounds[1]+.75*(bounds[3]-bounds[1])]
        self.assertEqual(result["objects"][0]["box"],expected)
        self.assertEqual(result["objects"][0]["view_id"],"overview")
        self.assertEqual(result["joint"]["box"],[.1,.1,.2,.2])
        self.assertEqual(observation["objects"][0]["view_id"],"detail_1")

    def test_unknown_crop_coordinates_are_not_accepted_as_overview(self):
        result=overview_observation({"objects":[{"view_id":"imaginary","box":[.1,.1,.2,.2]}]},current_views(self.frame))
        self.assertIsNone(result["objects"][0]["box"])

    def test_setup_checks_can_skip_extra_images(self):
        self.assertEqual(len(current_views(self.frame,include_details=False)),1)
