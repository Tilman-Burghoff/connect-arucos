import robotic as ry
import numpy as np
import cv2.aruco
from enum import Enum

class Smoothing(Enum):
    LAST = 0
    AVERAGE = 1
    MOMENTUM = 2

aruco_6x6 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

class ArucoTracker():
    """
    Wrapper around cv2.aruco to track aruco markers 
    by using the rgb and points output of a rgb-d camera.

    Positions are updated every time a marker is discovered with a smoothing low-pass filter.
    The class returns the center position of each marker.
    Args:
        C: The configuration object.
        camera_frame: The camera frame to use.
        marker_dict: The ArUco marker dictionary.
        position_smoothing: How the new measurement updates the marker position.
            Options are:
                - LAST: Only the last measurement is used.
                - AVERAGE: The average of all measurements is used.
                - MOMENTUM: A momentum-based/lowpass approach is used.
        momentum: The momentum factor for the smoothing. The new position is
            calculated as momentum * old_position + (1 - momentum) * new_position
    """
    def __init__(self,
            C: ry.Config,
            camera_frame: str | ry.Frame = 'l_cameraWrist',
            marker_dict: cv2.aruco_Dictionary = aruco_6x6,
            position_smoothing: Smoothing = Smoothing.LAST,
            momentum: float = 0.9
        ):
        self.C = C
        if type(camera_frame) is str:
            self.camera_frame = C.getFrame(camera_frame)
        self.aruco_dict = marker_dict
        self.position_smoothing = position_smoothing
        self.momentum = momentum
        self.marker_visits = dict() # used to calculate the average
        self.marker_positions = dict()
        # TODO: better name for momentum?

    def _camera_to_global_pos(self, position):
        """Transforms a position in camera coordinates to global coordinates."""
        homogenous_coord = np.concatenate([position, np.ones(1)])
        global_pos = self.camera_frame.getTransform() @ homogenous_coord
        return global_pos[:3] / global_pos[3] # is that needed?

    def _calculate_marker_position(self, corners, points):
        """calculates the position of a detected marker."""
        corner_pixels = corners.squeeze().astype("int")
        corner_points = points[corner_pixels[:,1],corner_pixels[:,0]]
        rel_position = np.average(corner_points, axis=0)
        return self._camera_to_global_pos(rel_position)

    def _update_marker(self, id, position):
        """Updates the position of a detected marker."""
        if id not in self.marker_positions:
            self.marker_positions[id] = position
            self.marker_visits[id] = 1
            return
        
        match self.position_smoothing:
            case Smoothing.LAST:
                self.marker_positions[id] = position
            case Smoothing.AVERAGE:
                self.marker_positions[id] = (self.marker_positions[id] * self.marker_visits[id] + position) / (self.marker_visits[id] + 1)
                self.marker_visits[id] += 1
            case Smoothing.MOMENTUM:
                self.marker_positions[id] = self.momentum * self.marker_positions[id] + (1 - self.momentum) * position

    def track_markers(self, 
            rgb: np.ndarray, 
            points: np.ndarray
        ) -> list[int]:
        """Tracks aruco markers in the given RGB image.
        Args:
            rgb: The RGB image from the camera as a [h,w,3] array.
            points: The 3D points corresponding to the RGB image as a [h,w,3] array.

        Returns:
            List of ids of the detected markers.
        """
        corners, ids, _ = cv2.aruco.detectMarkers(rgb, self.aruco_dict)

        if ids is not None:
            for corner, id in zip(corners, ids):
                position = self._calculate_marker_position(corner, points)
                self._update_marker(id, position)

        return list(ids.flatten()) if ids is not None else []