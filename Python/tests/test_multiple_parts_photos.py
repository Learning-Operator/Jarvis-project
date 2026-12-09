import io
import json
import unittest
import cv2
import numpy as np
from flask import Flask
from jarvis_vision.api import vision_bp
from jarvis_vision.gemini import GeminiRecognizer
from jarvis_vision.photo_evidence import detail_views

class MultiplePartsPhotoTests(unittest.TestCase):
    def setUp(self):
        self.photos=[cv2.imencode(".jpg",np.full((60,80,3),shade,dtype=np.uint8))[1].tobytes() for shade in (40,90,140)]
        self.calls=[]
        def transport(url,headers,body):
            self.calls.append(body)
            answer={"items":[{"kind":"brick_2x2","color":"red","confidence":.95,"box":[100,100,500,500]}]}
            return {"candidates":[{"content":{"parts":[{"text":json.dumps(answer)}]}}]}
        app=Flask(__name__);app.register_blueprint(vision_bp)
        app.config["VISION_RECOGNIZER"]=GeminiRecognizer(api_key="test",transport=transport)
        self.client=app.test_client()

    def test_views_sent_together_for_one_inventory(self):
        result=self.client.post("/api/vision/recognize",data={
            "file":(io.BytesIO(self.photos[0]),"overview.jpg"),"domain":"lego",
            "parts":[(io.BytesIO(p),f"angle{i}.jpg") for i,p in enumerate(self.photos[1:])]})
        self.assertEqual(result.status_code,200,result.json)
        self.assertEqual(sum(row["count"] for row in result.json["items"]),1)
        self.assertEqual(len(self.calls),1)
        parts=self.calls[0]["contents"][0]["parts"]
        self.assertEqual(len(parts),4)
        self.assertIn("Count the same physical part only once",parts[0]["text"])
        self.assertIn("FIRST overview image",parts[0]["text"])

    def test_all_original_views_survive_crop_enrichment(self):
        images=[(photo,"image/jpeg") for photo in self.photos]*3
        augmented,labels=detail_views(images,{"modules":[]})
        self.assertEqual(augmented,images)
        self.assertIn("ADDITIONAL PARTS VIEW",labels)

    def test_oversized_photo_batch_is_explicitly_rejected(self):
        result=self.client.post("/api/vision/recognize",data={
            "file":(io.BytesIO(self.photos[0]),"overview.jpg"),
            "parts":[(io.BytesIO(self.photos[1]),f"angle{i}.jpg") for i in range(12)]})
        self.assertEqual(result.status_code,400)
        self.assertIn("12 parts photos",result.json["error"])
