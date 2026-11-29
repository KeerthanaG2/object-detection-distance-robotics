"""Distance estimation from ONE camera using the pinhole camera model.

Idea (similar triangles):

    bbox_height_px / focal_px  =  real_height_m / distance_m
    =>  distance_m = real_height_m * focal_px / bbox_height_px

We know real_height_m per class (from config), bbox_height_px from the detector,
and focal_px from the camera field of view (or from calibration).
"""
import math


def focal_from_fov(image_width_px: int, hfov_deg: float) -> float:
    """Focal length in pixels from image width and horizontal field of view."""
    return (image_width_px / 2.0) / math.tan(math.radians(hfov_deg) / 2.0)


def calibrate_focal(known_distance_m: float, real_height_m: float, bbox_height_px: float) -> float:
    """Measure focal length once: put an object at a known distance, read its box height."""
    return known_distance_m * bbox_height_px / real_height_m


class DistanceEstimator:
    def __init__(self, object_heights_m: dict, hfov_deg: float = 70.0, focal_px: float = None,
                 max_distance_m: float = None):
        self.heights = object_heights_m
        self.hfov_deg = hfov_deg
        self.focal_px = focal_px  # if None, computed per image from hfov
        self.max_distance_m = max_distance_m  # drop readings past the robot's useful range

    def focal_for(self, image_width_px: int) -> float:
        if self.focal_px is not None:
            return self.focal_px
        return focal_from_fov(image_width_px, self.hfov_deg)

    def estimate(self, class_name: str, bbox_height_px: float, image_width_px: int):
        """Return distance in metres, or None if the class height is unknown / box is empty."""
        real_h = self.heights.get(class_name)
        if real_h is None or bbox_height_px <= 1:
            return None
        dist = real_h * self.focal_for(image_width_px) / bbox_height_px
        # A tiny box means either a very far object or a bad detection. Past the
        # robot's useful range the pixel height is too noisy to trust, so drop it.
        if self.max_distance_m is not None and dist > self.max_distance_m:
            return None
        return dist
