#!/usr/bin/env python3

# Iliana Platona cdp1436

import math
from typing import List, Optional, Tuple
import time     # needed for callback timing
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from sensor_msgs.msg import LaserScan


class MappingNodeForStudents(Node):
    """
    Student template for mapping with known poses in the MuJoCo.

    Required TODOs:
    1) update_binary_map(...)
    2) update_log_odds_map(...)
    3) build_inflated_map(...)
    4) bresenham(...)
    5) log_odds_to_occupancy(...)
    """

    def __init__(self) -> None:
        super().__init__("mapping_for_students")

        # define parameters for map configuration and log-odds updates, add more as needed

        self.declare_parameter("map_resolution", 0.01)
        self.declare_parameter("map_size_m", 10.0)
        self.declare_parameter("map_origin_x", -5.0)
        self.declare_parameter("map_origin_y", -5.0)
        self.declare_parameter("map_frame", "odom")

        self.declare_parameter("unknown_value", 50)
        self.declare_parameter("binary_free_value", 0)
        self.declare_parameter("binary_occ_value", 100)

        self.declare_parameter("l_free", -0.4)
        self.declare_parameter("l_occ", 0.85)
        self.declare_parameter("min_log_odds", -5.0)
        self.declare_parameter("max_log_odds", 5.0)

        self.declare_parameter("inflation_radius_m", 0.18)
        self.declare_parameter("inflation_margin_m", 0.05)
        self.declare_parameter("inflation_occ_threshold", 65)

        self.resolution = float(self.get_parameter("map_resolution").value)
        self.map_size_m = float(self.get_parameter("map_size_m").value)
        self.origin_x = float(self.get_parameter("map_origin_x").value)
        self.origin_y = float(self.get_parameter("map_origin_y").value)
        self.map_frame = str(self.get_parameter("map_frame").value)

        self.unknown_value = int(self.get_parameter("unknown_value").value)
        self.binary_free_value = int(self.get_parameter("binary_free_value").value)
        self.binary_occ_value = int(self.get_parameter("binary_occ_value").value)

        self.l_free = float(self.get_parameter("l_free").value)
        self.l_occ = float(self.get_parameter("l_occ").value)
        self.min_log_odds = float(self.get_parameter("min_log_odds").value)
        self.max_log_odds = float(self.get_parameter("max_log_odds").value)

        self.inflation_radius_m = float(self.get_parameter("inflation_radius_m").value)
        self.inflation_margin_m = float(self.get_parameter("inflation_margin_m").value)
        self.inflation_occ_threshold = int(
            self.get_parameter("inflation_occ_threshold").value
        )

        self.width = int(round(self.map_size_m / self.resolution))
        self.height = int(round(self.map_size_m / self.resolution))

        self.binary_map = np.full(
            (self.height, self.width),
            self.unknown_value,
            dtype=np.int16,
        )
        self.log_odds_map = np.zeros((self.height, self.width), dtype=np.float32)

        self.latest_odom: Optional[Odometry] = None

        self.create_subscription(Odometry, "/odom", self.odom_callback, 10)
        self.create_subscription(LaserScan, "/scan", self.scan_callback, 10)

        self.binary_pub = self.create_publisher(OccupancyGrid, "/map/binary", 10)
        self.logodds_pub = self.create_publisher(OccupancyGrid, "/map/logodds", 10)
        self.inflated_pub = self.create_publisher(OccupancyGrid, "/map/inflated", 10)

        self.get_logger().info("Student mapping template started (MuJoCo project).")

    def odom_callback(self, msg: Odometry) -> None:
        self.latest_odom = msg

    def scan_callback(self, scan_msg: LaserScan) -> None:
        if self.latest_odom is None:
            return

        xr, yr, theta = self.extract_pose(self.latest_odom)
        self.binary_map = self.update_binary_map(xr, yr, theta, scan_msg, self.binary_map)
        self.log_odds_map = self.update_log_odds_map(
            xr, yr, theta, scan_msg, self.log_odds_map
        )
        self.publish_maps(scan_msg.header.stamp)

    @staticmethod
    def get_yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
        siny_cosp = 2.0 * (w * z + x * y)
        cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
        return math.atan2(siny_cosp, cosy_cosp)

    def extract_pose(self, odom_msg: Odometry) -> Tuple[float, float, float]:
        pose = odom_msg.pose.pose
        yaw = self.get_yaw_from_quaternion(
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        )
        return pose.position.x, pose.position.y, yaw

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        return gx, gy

    def is_inside_map(self, gx: int, gy: int) -> bool:
        return 0 <= gx < self.width and 0 <= gy < self.height

    ######################################################################
    # Start coding TODO functions below. You can add helper functions as needed.
    ######################################################################
    @staticmethod
    def bresenham(start: Tuple[int, int], end: Tuple[int, int]) -> List[Tuple[int, int]]:
        """
        TODO(student):
        Implement integer Bresenham line tracing from start=(x0, y0) to end=(x1, y1).

        Requirements:
        1) Return a list of (x, y) grid cells in traversal order.
        2) Include both the start cell and the end cell.
        3) Work for all octants (steep/shallow, positive/negative slope).
        4) Do not use floating-point interpolation for the line stepping.

        Hint:
        Use dx, dy, step signs (sx, sy), and an accumulated error term.
        """
        x0, y0 = start
        x1, y1 = end
        points = [] # List to return the results
        dx = abs(x1 - x0)
        dy = abs(y1 - y0)
        x, y = x0, y0
        if x0 > x1: 
            sx = -1 
        else:
            sx = 1
        if y0 > y1:
            sy = -1
        else:
            sy = 1
        if dx > dy: 
            err = dx // 2 # integer division => no floats 
            while x != x1:
                points.append((x, y))
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy // 2
            while y != y1:
                points.append((x, y))
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy

        points.append((x, y))
        return points


        
        # return


    def update_binary_map(
        self,
        xr: float,
        yr: float,
        theta: float,
        scan_msg: LaserScan,
        bin_map: np.ndarray,
    ) -> np.ndarray:
        """
        TODO(student):
        1) For each beam, compute endpoint from range + angle.
        2) Trace free cells along the beam (using your bresenham function).
        3) Mark hit cell as occupied when a valid range is observed.
        4) Clamp and return map in [0, 100].
        """


        angle_min = scan_msg.angle_min
        angle_increment = scan_msg.angle_increment
        ranges = np.array(scan_msg.ranges)

        for i, r in enumerate(ranges):
            if np.isinf(r) or np.isnan(r): # skips invalid beams
                continue

            beam_angle = theta + angle_min + i * angle_increment # absolute beam angle in world frame

            x_end = xr + r * math.cos(beam_angle)
            y_end = yr + r * math.sin(beam_angle)

            # Conversion to map grid coordinates
            x0 = int((xr - self.origin_x) / self.resolution)
            y0 = int((yr - self.origin_y) / self.resolution)
            x1 = int((x_end - self.origin_x) / self.resolution)
            y1 = int((y_end - self.origin_y) / self.resolution)

            # Use of bresenham's line from above to trace free cells along the beam
            for x, y in MappingNodeForStudents.bresenham((x0, y0), (x1, y1)):
                if 0 <= x < self.width and 0 <= y < self.height:
                    bin_map[y, x] = 0  # free

            if 0 <= x1 < self.width and 0 <= y1 < self.height:
                bin_map[y1, x1] = 100  # occupied

        return bin_map


        # return
    
    @staticmethod
    def log_odds_to_occupancy(log_odds_map: np.ndarray) -> np.ndarray:
        """
        TODO(student):
        Convert a log-odds map to OccupancyGrid integer values.

        Requirements:
        1) Convert log-odds to probability using sigmoid:
           p = 1 / (1 + exp(-l))
        2) Scale probability to [0, 100].
        3) Return dtype np.int8 for ROS OccupancyGrid compatibility.
        4) Clip final values to [0, 100].
        """
        p = 1.0 / (1.0 + np.exp(-log_odds_map))  # sigmoid so that we converge log-odds to probability [0,1]
        occupancy = np.round(p * 100).astype(np.int8)  # [0, 100] for the OccupancyGrid
        return np.clip(occupancy, 0, 100).astype(np.int8)  # clip to valid range, and int8

        # return

    def update_log_odds_map(
        self,
        xr: float,
        yr: float,
        theta: float,
        scan_msg: LaserScan,
        log_odds_map: np.ndarray,
    ) -> np.ndarray:
        """
        TODO(student):
        1) Add l_free to cells traversed by each beam.
        2) Add l_occ to endpoint cells for valid obstacle hits.
        3) Clamp to [min_log_odds, max_log_odds].
        4) Publish-ready conversion is done by your log_odds_to_occupancy function.
        """

        angle_min = scan_msg.angle_min
        angle_increment = scan_msg.angle_increment

        for i, r in enumerate(scan_msg.ranges):
            if np.isinf(r) or np.isnan(r):  # skip invalid beams
                continue

            # beam angle in world frame
            beam_angle = theta + angle_min + i * angle_increment

            x_end = xr + r * math.cos(beam_angle)
            y_end = yr + r * math.sin(beam_angle)

            # converts to grid coordinates
            x0 = int((xr - self.origin_x) / self.resolution)
            y0 = int((yr - self.origin_y) / self.resolution)
            x1 = int((x_end - self.origin_x) / self.resolution)
            y1 = int((y_end - self.origin_y) / self.resolution)

            for x, y in MappingNodeForStudents.bresenham((x0, y0), (x1, y1))[:-1]:  # all cells along the beam except the endpoint are free

                if self.is_inside_map(x, y):
                    log_odds_map[y, x] += self.l_free  # lower probability => more free

            if r < scan_msg.range_max and self.is_inside_map(x1, y1):   # endpoint is occupied only for real hits, not max range readings

                log_odds_map[y1, x1] += self.l_occ  # raise probability => more occupied

        np.clip(log_odds_map, self.min_log_odds, self.max_log_odds, out=log_odds_map)
        return log_odds_map
        # return

    def build_inflated_map(self, occupancy_map: np.ndarray) -> np.ndarray:
        """
        TODO(student):
        Inflate occupied regions by robot radius + safety margin.
        Return occupancy map in [0, 100].
        """
   
        inflated = occupancy_map.copy().astype(np.int16)

        # inflation distance from meters to grid cells
        radius_cells = int(math.ceil((self.inflation_radius_m + self.inflation_margin_m) / self.resolution))

        # occupied cells
        occ_ys, occ_xs = np.where(occupancy_map >= self.inflation_occ_threshold)

        for cy, cx in zip(occ_ys, occ_xs):
            y0 = max(0, cy - radius_cells)
            y1 = min(self.height, cy + radius_cells + 1)
            x0 = max(0, cx - radius_cells)
            x1 = min(self.width, cx + radius_cells + 1)

            inflated[y0:y1, x0:x1] = 100 # whole area around => occupied

        return np.clip(inflated, 0, 100).astype(np.int8)

   
   
        # return
    

    ######################################################################
    # End coding. You can add helper functions as needed.
    ######################################################################
    
    def scan_callback(self, scan_msg: LaserScan) -> None:
        if self.latest_odom is None:
            return

        # measure callback duration
        t_start = time.time()

        xr, yr, theta = self.extract_pose(self.latest_odom)
        self.binary_map = self.update_binary_map(xr, yr, theta, scan_msg, self.binary_map)
        self.log_odds_map = self.update_log_odds_map(
            xr, yr, theta, scan_msg, self.log_odds_map
        )
        self.publish_maps(scan_msg.header.stamp)

        # log timing and coverage every callback
        elapsed_ms = (time.time() - t_start) * 1000.0
        known = np.sum(self.binary_map != self.unknown_value)
        coverage = 100.0 * known / self.binary_map.size
        self.get_logger().info(
            f"callback={elapsed_ms:.2f}ms | coverage={coverage:.2f}%"
        )
    ###############################################################################################################

    def build_grid_msg(self, data_2d: np.ndarray, stamp) -> OccupancyGrid:
        msg = OccupancyGrid()
        msg.header.stamp = stamp
        msg.header.frame_id = self.map_frame

        msg.info.map_load_time = self.get_clock().now().to_msg()
        msg.info.resolution = float(self.resolution)
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.origin_x
        msg.info.origin.position.y = self.origin_y
        msg.info.origin.position.z = 0.0
        msg.info.origin.orientation.x = 0.0
        msg.info.origin.orientation.y = 0.0
        msg.info.origin.orientation.z = 0.0
        msg.info.origin.orientation.w = 1.0

        msg.data = data_2d.reshape(-1).astype(np.int8).tolist()
        return msg

    def publish_maps(self, stamp) -> None:
        bin_map_int8 = np.clip(self.binary_map, 0, 100).astype(np.int8)
        logodds_map_int8 = self.log_odds_to_occupancy(self.log_odds_map)
        inflated_map_int8 = np.clip(self.build_inflated_map(logodds_map_int8), 0, 100).astype(
            np.int8
        )

        self.binary_pub.publish(self.build_grid_msg(bin_map_int8, stamp))
        self.logodds_pub.publish(self.build_grid_msg(logodds_map_int8, stamp))
        self.inflated_pub.publish(self.build_grid_msg(inflated_map_int8, stamp))


def main(args=None) -> None:
    rclpy.init(args=args)
    node = MappingNodeForStudents()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
