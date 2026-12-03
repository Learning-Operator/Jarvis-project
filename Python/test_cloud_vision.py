
from jarvis_vision.detectors.cloud_vision import (
    CloudVisionDetector,
    VisionConfig,
)
from jarvis_vision.detectors.mock_cloud import MockVisionProvider

config = VisionConfig(
    provider="mock",
    model="mock-v1",
    domain="lego",
)

detector = CloudVisionDetector(
    config=config,
    provider=MockVisionProvider(),
)

scene = detector.detect(
    frame=None,
    timestamp=1.5,
)

print(scene.to_dict())
