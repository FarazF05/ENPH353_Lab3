#!/usr/bin/env python3

## @file
#  @brief Minimal line follower node that finds a midpoint between two edges
#         and steers with a P/D controller.

import rospy
import cv2
import numpy as np
from sensor_msgs.msg import Image
from geometry_msgs.msg import Twist
from cv_bridge import CvBridge, CvBridgeError

SKIP = 0               ##< rows to skip from the bottom of the frame 
THRESH = 127           ##< fixed threshold value 
ROWS_TO_AVG = 10       ##< how many neighbor rows to average for midpoint 
NUMBER_OF_MISSED_FRAMES = 6  ##< simple hysteresis: how many frames missed which are allowed


class line_follower_node:
    ## @brief ROS node that subscribes to a camera, computes a midpoint between two edges,
    #         and publishes /cmd_vel using a proportional + derivative control.
  

    def __init__(self):
        ## @brief Set up bridge, subscribers/publishers, and initial parameters/state.
        #  Uses private (~) parameters when available.
        self.bridge = CvBridge()

        # Subscribes to the camera; callback does all the work 
        self.image_sub = rospy.Subscriber("/camera/image_raw", Image, self.callback, queue_size=1)

        # Publishes /cmd_vel 
        self.cmd_pub = rospy.Publisher(
            rospy.get_param("~cmd_vel_topic", "/cmd_vel"),  # kept as-is
            Twist, queue_size=10)

        # Tunables pulled from param launcher
        self.forward_speed = rospy.get_param("~forward_speed", 0.50)   ##< base forward speed 
        self.kp = rospy.get_param("~kp", 0.052)                        ##< proportional gain 
        self.kd = rospy.get_param("~kd", 0.000001)                     ##< derivative gain 
        self.max_ang = rospy.get_param("~max_ang", 5.0)                ##< angular limit
        self.n_rows = rospy.get_param("n_rows", 30)                    ##< ROI height in rows 

        # Variables for hysteresis + derivative 
        self.last_mid = None  ##< last good midpoint 
        self.misses = 0       ##< consecutive frames with no midpoint
        self.prev_e = 0.0     ##< previous error 
        self.prev_t = None    ##< previous time 

    def callback(self, data):
        ## @brief Main processing: crop ROI, detect edges, compute midpoint, P/D control, and publish Twist.

        try:
            cv_image = self.bridge.imgmsg_to_cv2(data, "bgr8")
        except CvBridgeError as e:
            print(e)

        # Live param refresh so I can tune without restarting 
        self.kp = rospy.get_param("~kp", self.kp)
        self.kd = rospy.get_param("~kd", self.kd)
        self.forward_speed = rospy.get_param("~forward_speed", self.forward_speed)
        self.max_ang = rospy.get_param("~max_ang", self.max_ang)
        self.n_rows = rospy.get_param("~n_rows", self.n_rows)

        # Cropping each image to skip SKIP rows and include self.n_rows
        H = cv_image.shape[0]
        W = cv_image.shape[1]
        y_base = H - (SKIP + self.n_rows)
        cutFrame = cv_image[H - (SKIP + self.n_rows): H - SKIP, 0:W]

        # Gray scale and blur the image
        grayFrame = cv2.cvtColor(cutFrame, cv2.COLOR_BGR2GRAY)
        blurFrame = cv2.GaussianBlur(grayFrame, (7, 7), 0)

        # Threshold Image
        ret, binFrame = cv2.threshold(blurFrame, THRESH, 255, 0)

        # Edge detection
        edgesFrame = cv2.Canny(blurFrame, 50, 100)
        h, w = edgesFrame.shape
        averageMidpoint = None
        found = False

        # Midpoint between edges detector and averager
        for yRow in range(h):
            xColumns = np.flatnonzero(edgesFrame[yRow])  # columns where edges exist
            if len(xColumns) > 1:  # ensures atleast 2 edges were detected
                midpointsInWindow = []
                lastRowToCheck = min(h, yRow + ROWS_TO_AVG)  # look at the next few rows below it if they exist
                for rowNeighbour in range(yRow, lastRowToCheck):
                    columnNeighbour = np.flatnonzero(edgesFrame[rowNeighbour])
                    # find the midpoint for each row
                    if len(columnNeighbour) > 1:
                        leftEdge = columnNeighbour[0]
                        rightEdge = columnNeighbour[-1]
                        midpoint = (leftEdge + rightEdge) // 2
                        midpointsInWindow.append(midpoint)
                # If it found midpoints in this window, average them
                if midpointsInWindow:
                    averageMidpoint = int(np.mean(midpointsInWindow))
                    found = True
            # Stop after the first set of rows with edges is processed
            if found:
                break

        # Midpoint of the actual camera frame to determine error for robot
        x_ref = W / 2

        if averageMidpoint is not None:
            self.last_mid = int(averageMidpoint)
            self.misses = 0
        else:
            # Determines how many frames pass without a center point being determined
            self.misses += 1

        if (self.last_mid is not None) and (self.misses <= NUMBER_OF_MISSED_FRAMES):
            # Error of how far apart the cameras center point is from the center of the road
            e = float(self.last_mid - x_ref)
            t = rospy.Time.now().to_sec()
            # Condition for the first loop since time isnt measured yet
            if (self.prev_t is None) or (t <= self.prev_t):
                e_d = 0.0
            else:
                dt = t - self.prev_t
                if dt < 1e-4:  # Safety measure for blowing Kd to infinity
                    e_d = 0.0
                else:
                    e_d = (e - self.prev_e) / dt
            if not np.isfinite(e_d):  # Second safety measure for blowing Kd in case the previous one wasn't strict enough
                e_d = 0.0

            # PID value to change the rotation of the robot by
            omega = self.kp * e + self.kd * e_d
            if not np.isfinite(omega):
                omega = 0.0
            omega = float(np.clip(omega, -self.max_ang, self.max_ang))  # Make sure the error angle is inbetween a specified range so no crazy stuff happens

            twist = Twist()
            twist.linear.x = self.forward_speed # Keep the speed constant while following the road
            twist.angular.z = -omega
            self.prev_e = e
            self.prev_t = t

        # Hysterisis protocal
        else:
            twist = Twist()
            if self.last_mid is not None:  # Uses the last known midpoint value
                e = float(self.last_mid - x_ref)
                direction = -np.sign(e)
                spin_rate = 0.5  # Determines how much slower the angle and speed should go when the road is lost
                # When the tape is lost, the forward speed and turning speed is reduced by spin_rate
                omega_lost = direction * (spin_rate * self.max_ang)
                v_lost = self.forward_speed * (1.0 - spin_rate)

                twist.linear.x = v_lost
                twist.angular.z = omega_lost
            else:
                twist.angular.z = 0.0
                twist.linear.x = 0.0

        self.cmd_pub.publish(twist)


def main():
    ## @brief Standard ROS node bootstrap 
    rospy.init_node('line_follower', anonymous=True)
    node = line_follower_node()
    rospy.spin()


if __name__ == "__main__":
    main()
