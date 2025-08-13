import robotic as ry
import numpy as np
import cv2.aruco



aruco_6x6 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)

class ArucoTracker():
    def __init__(self,
            C: ry.Config,
            camera_frame_name: str = 'l_cameraWrist',
            marker_dict: cv2.aruco_Dictionary = aruco_6x6,
            rolling_avg_weight: float = 1.0,
        ):
        self.C = C
        self.aruco_dict = marker_dict
        self.rolling_avg_weight = rolling_avg_weight
        self.marker_positions = dict()
        self.helper_marker = C.addFrame('helper', camera_frame_name)

    def _update_marker(self, id, cornerq, points):
        corner_pixels = cornerq.squeeze().astype("int")
        corner_points = points[corner_pixels[:,1],corner_pixels[:,0]]
        rel_position = np.average(corner_points, axis=0)
        self.helper_marker.setPosition(rel_position)
        positon = self.helper_marker.getPosition()
        if id in self.marker_positions:
            self.marker_positions[id] = (1 - self.rolling_avg_weight) * self.marker_positions +\
                self.rolling_avg_weight * positon
        else:
            self.marker_positions[id] = positon

    def track_markers(self, rgb, points):
        corners, ids, _ = cv2.aruco.detectMarkers(rgb, self.aruco_dict)

        if ids is not None:
            for corner, id in zip(corners, ids):
                self._update_marker(id, corner, points)