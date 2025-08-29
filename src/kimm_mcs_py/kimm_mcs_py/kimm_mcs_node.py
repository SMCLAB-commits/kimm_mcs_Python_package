import rclpy
from rclpy.node import Node
import serial
import math
from threading import Lock
import tf_transformations

from kimm_mcs_msgs.msg import UgvCtrlCmd
from sensor_msgs.msg import NavSatFix, PointCloud
from geometry_msgs.msg import QuaternionStamped
from std_msgs.msg import ByteMultiArray


class KimmMcsNode(Node):
    def __init__(self):
        super().__init__("kimm_mcs")

        self.port = self.declare_parameter("serial_port", "/dev/ttyUSB0").value
        self.baud_rate = self.declare_parameter("baud_rate", 57600).value
        self.simulation = self.declare_parameter("simulation", False).value

        self.pub = self.create_publisher(UgvCtrlCmd, "mcs_cmd", 10)

        self.sub_ugv = self.create_subscription(
            PointCloud, "ugv_sen", self.sub_ugv_callback, 10
        )
        self.sub_gps = self.create_subscription(
            NavSatFix, "fix", self.sub_gps_callback, 10
        )
        self.sub_heading = self.create_subscription(
            QuaternionStamped, "heading", self.sub_heading_callback, 10
        )
        self.sub_lp = self.create_subscription(
            ByteMultiArray, "lp_status", self.sub_lp_callback, 10
        )
        self.recv_buffer = bytearray()

        self.lock = Lock()

        # 변수 초기화
        self.fd = None
        self.recved_packet = bytearray(256)
        self.f_gmcs_connected = False
        self.f_emergency = False
        self.info_time = self.get_clock().now().nanoseconds / 1e9

        # 변수 선언 (C++ 멤버 변수들)
        self.DATASET_N = 0
        self.GPS_SAT_N = 0
        self.ROLL_ANGLE = 0.0
        self.PITCH_ANGLE = 0.0
        self.YAW_ANGLE = 0.0
        self.UGV_LAT = 0.0
        self.UGV_LON = 0.0
        self.UGV_ALT = 0.0
        self.GROUND_SPEED = 0
        self.SIMULATION_ONOFF = 0
        self.ERROR_STATE = 0
        self.EMERGENCY_CONTROLLING = 0
        self.SYSTEM_VOLTAGE1 = 0
        self.LP1_STATE = 0
        self.LP2_STATE = 0

        # 수신 제어 관련 변수들 (예, operation_mode 등)
        self.operation_mode = 0
        self.stick_steer_cmd = 0.0
        self.stick_brake_cmd = 0.0
        self.stick_accel_cmd = 0.0
        self.stick_ruddr_cmd = 0

        self.waypt_altitude_cmd = 0.0
        self.waypt_max_spd_cmd = 0.0
        self.waypt_head_ang_cmd = 0.0

        self.takeoff_altitude_cmd = 0.0
        self.takeoff_climbrate_cmd = 0.0
        self.takeoff_head_ang_cmd = 0.0

        self.landing_site_cmd = 0.0
        self.landing_climbrate_cmd = 0.0
        self.landing_head_ang_cmd = 0.0

        self.emergency_mode = False

        self.tar_waypt_latitude = 0.0
        self.tar_waypt_longitude = 0.0

        self.switch_cmd_1_8 = 0
        self.switch_cmd_9_16 = 0

        self.lp1_landing_cmd = 0
        self.lp1_takeoff_cmd = 0
        self.lp1_landing_done = 0
        self.lp1_takeoff_done = 0
        self.lp2_landing_cmd = 0
        self.lp2_takeoff_cmd = 0
        self.lp2_landing_done = 0
        self.lp2_takeoff_done = 0

        self.lat_0 = 34.6109320
        self.lon_0 = 127.2078780
        self.lat_cur = self.lat_0
        self.lon_cur = self.lon_0
        self.simul_time = 0.0

        # UGV 실시간 센서 데이터
        self.ugv_real_str = 0.0
        self.ugv_real_brk = 0.0
        self.ugv_real_vel = 0.0
        self.ugv_real_volt = 0.0

        # Serial open
        if not self.simulation:
            try:
                self.fd = serial.Serial(self.port, self.baud_rate, timeout=0.1)
                self.get_logger().info(f"Serial port {self.port} opened")
            except Exception as e:
                self.get_logger().error(f"Failed to open serial port {self.port}: {e}")
                rclpy.shutdown()

        # Timers: 100ms 주기
        self.read_timer = self.create_timer(0.1, self.read_serial_data)
        self.write_timer = self.create_timer(0.1, self.send_packet)

    def read_serial_data(self):
        if self.simulation:
            return

        if self.fd is None or not self.fd.is_open:
            return

        try:
            data = self.fd.read(self.fd.in_waiting or 1)
            if data:
                self.recv_buffer.extend(data)

                while True:
                    header_pos = self.recv_buffer.find(b"\xaa\x55")
                    if header_pos == -1:
                        if len(self.recv_buffer) > 1024:
                            self.recv_buffer.clear()
                        break

                    if header_pos > 0:
                        del self.recv_buffer[:header_pos]

                    if len(self.recv_buffer) < 63:
                        break

                    packet = self.recv_buffer[:63]

                    if len(packet) >= 63:
                        self.process_packet(packet[:63])
                        del self.recv_buffer[:63]
                    else:
                        del self.recv_buffer[0]
        except Exception as e:
            self.get_logger().warn(f"Error reading serial data: {e}")

    def send_packet(self):
        if self.simulation:
            # 시뮬레이션 모드라면 send_packet 처리 안하거나 시뮬레이션 데이터 처리
            return

        if not self.f_gmcs_connected:
            return

        with self.lock:
            # 63 바이트 패킷 생성
            send_packet = bytearray(63)

            # 패킷 헤더
            send_packet[0] = 0xAA
            send_packet[1] = 0x55

            # echo from recved_packet 2~31
            send_packet[2:32] = self.recved_packet[2:32]

            # dataset alternation
            if self.DATASET_N == 0:
                self.SIMULATION_ONOFF = 0
                send_packet[32] = self.DATASET_N
                send_packet[33] = self.GPS_SAT_N

                # 각도 데이터 16비트 변환 (0~65535)
                def angle_to_short(angle):
                    return int((angle + 180.0) / 360.0 * 65535) & 0xFFFF

                temp_short = angle_to_short(self.ROLL_ANGLE)
                send_packet[34] = (temp_short >> 8) & 0xFF
                send_packet[35] = temp_short & 0xFF

                temp_short = angle_to_short(self.PITCH_ANGLE)
                send_packet[36] = (temp_short >> 8) & 0xFF
                send_packet[37] = temp_short & 0xFF

                temp_short = angle_to_short(self.YAW_ANGLE)
                send_packet[38] = (temp_short >> 8) & 0xFF
                send_packet[39] = temp_short & 0xFF

                # 위도/경도 4바이트 정수 변환
                def double_to_int_bytes(value):
                    int_val = int(value * 1e7)
                    return [
                        (int_val >> 24) & 0xFF,
                        (int_val >> 16) & 0xFF,
                        (int_val >> 8) & 0xFF,
                        int_val & 0xFF,
                    ]

                send_packet[40:44] = bytes(double_to_int_bytes(self.UGV_LAT))
                send_packet[44:48] = bytes(double_to_int_bytes(self.UGV_LON))

                # 고도 (float -> 16bit)
                alt_short = int((self.UGV_ALT + 100.0) / 1100.0 * 65535) & 0xFFFF
                send_packet[48] = (alt_short >> 8) & 0xFF
                send_packet[49] = alt_short & 0xFF

                # 지상 속도 (0.1 m/s 단위 char)
                send_packet[50] = int(self.GROUND_SPEED) & 0xFF

                # 코스 헤딩 (yaw 각 변환)
                temp_double = (-self.YAW_ANGLE + 0.5 * math.pi) / math.pi * 180.0
                if temp_double > 180:
                    temp_double -= 360
                if temp_double < -180:
                    temp_double += 360
                temp_short = int(temp_double + 180) & 0xFFFF
                send_packet[51] = (temp_short >> 8) & 0xFF
                send_packet[52] = temp_short & 0xFF

                send_packet[53] = self.SIMULATION_ONOFF << 7
                send_packet[54] = (self.ERROR_STATE << 7) | (
                    self.EMERGENCY_CONTROLLING << 6
                )

                voltage_short = int(self.SYSTEM_VOLTAGE1) & 0xFFFF
                send_packet[55] = (voltage_short >> 8) & 0xFF
                send_packet[56] = voltage_short & 0xFF

                # 나머지 4바이트 0으로 초기화
                send_packet[57:61] = b"\x00\x00\x00\x00"

                self.DATASET_N = 2

            else:
                send_packet[32] = 2
                send_packet[33] = self.LP1_STATE
                send_packet[34] = self.LP2_STATE
                send_packet[35:61] = b"\x00" * (61 - 35)
                self.DATASET_N = 0

            # checksum 계산
            checksum = sum(send_packet[2:61]) & 0xFFFF
            send_packet[61] = (checksum >> 8) & 0xFF
            send_packet[62] = checksum & 0xFF

            try:
                self.fd.write(send_packet)
            except Exception as e:
                self.get_logger().warn(f"Failed to send packet: {e}")

            # 1초에 한 번 로그 출력
            now = self.get_clock().now().nanoseconds / 1e9
            if now - self.info_time > 1.0:
                self.info_time = now
                self.get_logger().info(
                    "==================== From GMCS ===================="
                )
                self.get_logger().info(f"operation mode : {self.operation_mode}")
                if self.operation_mode == 1:
                    self.get_logger().info(
                        f"str : {self.stick_steer_cmd:.3f} deg, brk : {self.stick_brake_cmd:.3f}, acc : {self.stick_accel_cmd:.3f}"
                    )
                if self.operation_mode == 2:
                    self.get_logger().info(
                        f"tar lat : {self.tar_waypt_latitude:.6f}, tar lon : {self.tar_waypt_longitude:.6f}"
                    )
                if self.operation_mode == 5:
                    self.get_logger().info(
                        f"take off heading angle : {self.takeoff_head_ang_cmd:.3f}"
                    )
                if self.operation_mode == 6:
                    self.get_logger().info(
                        f"landing heading angle : {self.landing_head_ang_cmd:.3f}"
                    )
                self.get_logger().info(
                    "==================== From DCS ===================="
                )
                self.get_logger().info(
                    f"UGV str : {self.ugv_real_str:.3f}, UGV vel : {self.ugv_real_vel:.3f}, UGV brk : {self.ugv_real_brk:.3f}, UGV voltage : {self.ugv_real_volt:.3f}"
                )
                self.get_logger().info(
                    f"LP1 - charge : {(self.LP1_STATE >> 7) & 0x01}, fix : {(self.LP1_STATE >> 6) & 0x01}, up/down : {(self.LP1_STATE >> 5) & 0x01}, T/L ready : {(self.LP1_STATE >> 4) & 0x01}, T/L ok : {(self.LP1_STATE >> 3) & 0x01}, UAV OCC : {(self.LP1_STATE >> 2) & 0x01}"
                )
                self.get_logger().info(
                    f"LP2 - charge : {(self.LP2_STATE >> 7) & 0x01}, fix : {(self.LP2_STATE >> 6) & 0x01}, up/down : {(self.LP2_STATE >> 5) & 0x01}, T/L ready : {(self.LP2_STATE >> 4) & 0x01}, T/L ok : {(self.LP2_STATE >> 3) & 0x01}, UAV OCC : {(self.LP2_STATE >> 2) & 0x01}"
                )

    def process_packet(self, packet):
        if packet[0] != 0xAA or packet[1] != 0x55 or len(packet) != 63:
            self.get_logger().info("packet is broken")
            return

        checksum_calc = sum(packet[2:61]) & 0xFFFF
        checksum_recv = (packet[61] << 8) | packet[62]

        self.get_logger().info(
            f"checksum calc: {checksum_calc}, checksum recv: {checksum_recv}"
        )

        if checksum_calc != checksum_recv:
            self.get_logger().info(
                f"checksum mismatch: calc {checksum_calc}, recv {checksum_recv}"
            )
            return

        # self.get_logger().info("checksum OK")

        # 체크섬이 맞을 경우만 파싱 및 퍼블리시 진행
        with self.lock:
            self.recved_packet = bytearray(packet)
            self.f_gmcs_connected = True

            self.payload_length = packet[2]
            self.packet_sequency = packet[3]
            self.source_id = packet[4]
            self.destination_id = packet[6]
            self.message_id = packet[9]
            self.operation_mode = packet[10]

            self.f_emergency = self.operation_mode == 255

            if self.operation_mode == 1:
                self.stick_steer_cmd = (
                    (packet[11] << 8) | packet[12]
                ) * 180.0 / 65535.0 - 90.0
                self.stick_brake_cmd = (
                    ((packet[13] << 8) | packet[14]) * 100.0 / 65535.0
                )
                self.stick_accel_cmd = (
                    ((packet[15] << 8) | packet[16]) * 100.0 / 65535.0
                )
                self.stick_ruddr_cmd = 0
            else:
                self.stick_steer_cmd = 0.0
                self.stick_brake_cmd = 0.0
                self.stick_accel_cmd = 0.0
                self.stick_ruddr_cmd = 0

            if self.operation_mode == 2:
                self.waypt_altitude_cmd = (
                    ((packet[11] << 8) | packet[12]) * 1000.0 / 65535.0
                )
                self.waypt_max_spd_cmd = (
                    ((packet[13] << 8) | packet[14]) * 1000.0 / 65535.0
                )
                self.waypt_head_ang_cmd = (
                    ((packet[15] << 8) | packet[16]) * 360.0 / 65535.0
                )

            if self.operation_mode == 5:
                self.takeoff_altitude_cmd = (
                    ((packet[11] << 8) | packet[12]) * 1000.0 / 65535.0
                )
                self.takeoff_climbrate_cmd = (
                    (packet[13] << 8) | packet[14]
                ) * 100.0 / 65535.0 - 100.0
                self.takeoff_head_ang_cmd = (
                    ((packet[15] << 8) | packet[16]) * 360.0 / 65535.0
                )

            if self.operation_mode == 6:
                self.landing_site_cmd = float(packet[11])
                self.landing_climbrate_cmd = (
                    (packet[13] << 8) | packet[14]
                ) * 100.0 / 65535.0 - 100.0
                self.landing_head_ang_cmd = (
                    ((packet[15] << 8) | packet[16]) * 360.0 / 65535.0
                )

            # 위도/경도 처리
            temp_lat = (
                (packet[21] << 24) | (packet[22] << 16) | (packet[23] << 8) | packet[24]
            )
            temp_lon = (
                (packet[25] << 24) | (packet[26] << 16) | (packet[27] << 8) | packet[28]
            )
            if temp_lat & 0x80000000:
                temp_lat -= 0x100000000
            if temp_lon & 0x80000000:
                temp_lon -= 0x100000000
            self.tar_waypt_latitude = temp_lat * 1e-7
            self.tar_waypt_longitude = temp_lon * 1e-7

            # LP 상태 처리
            lp_byte = packet[29]
            self.lp1_landing_cmd = (lp_byte & 0b10000000) >> 7
            self.lp1_takeoff_cmd = (lp_byte & 0b01000000) >> 6
            self.lp1_landing_done = (lp_byte & 0b00100000) >> 5
            self.lp1_takeoff_done = (lp_byte & 0b00010000) >> 4
            self.lp2_landing_cmd = (lp_byte & 0b00001000) >> 3
            self.lp2_takeoff_cmd = (lp_byte & 0b00000100) >> 2
            self.lp2_landing_done = (lp_byte & 0b00000010) >> 1
            self.lp2_takeoff_done = lp_byte & 0b00000001

            self.switch_cmd_1_8 = packet[30] - 256 if packet[30] > 127 else packet[30]
            self.switch_cmd_9_16 = packet[31] - 256 if packet[31] > 127 else packet[31]

            # 메시지 퍼블리시
            msg = UgvCtrlCmd()
            msg.operation_mode = self.operation_mode
            msg.stick_steer_cmd = self.stick_steer_cmd
            msg.stick_brake_cmd = self.stick_brake_cmd
            msg.stick_accel_cmd = self.stick_accel_cmd
            msg.stick_ruddr_cmd = self.stick_ruddr_cmd
            msg.waypt_altitude_cmd = self.waypt_altitude_cmd
            msg.waypt_max_spd_cmd = self.waypt_max_spd_cmd
            msg.waypt_head_ang_cmd = self.waypt_head_ang_cmd
            msg.takeoff_altitude_cmd = self.takeoff_altitude_cmd
            msg.takeoff_climbrate_cmd = self.takeoff_climbrate_cmd
            msg.takeoff_head_ang_cmd = self.takeoff_head_ang_cmd
            msg.landing_site_cmd = self.landing_site_cmd
            msg.landing_climbrate_cmd = self.landing_climbrate_cmd
            msg.landing_head_ang_cmd = self.landing_head_ang_cmd
            msg.emergency_mode = int(self.f_emergency)
            msg.tar_waypt_latitude = self.tar_waypt_latitude
            msg.tar_waypt_longitude = self.tar_waypt_longitude
            msg.switch_cmd_1_8 = self.switch_cmd_1_8
            msg.switch_cmd_9_16 = self.switch_cmd_9_16

            self.pub.publish(msg)

    # ROS2 구독 콜백들
    def sub_ugv_callback(self, msg):
        if len(msg.channels) >= 3:
            self.UGV_STEER = msg.channels[0].values[0]
            self.UGV_BRAKE = msg.channels[1].values[0]
            self.UGV_VEL = msg.channels[2].values[0]

    def sub_gps_callback(self, msg: NavSatFix):
        # 위도, 경도, 고도 수신 처리
        self.UGV_LAT = msg.latitude
        self.UGV_LON = msg.longitude
        self.UGV_ALT = msg.altitude
        self.GPS_SAT_N = msg.status.service  # 대략적으로 위성 수? (맞는 필드 확인 필요)

    def sub_heading_callback(self, msg: QuaternionStamped):
        # Quaternion을 yaw (heading) 각도로 변환

        quaternion = (
            msg.quaternion.x,
            msg.quaternion.y,
            msg.quaternion.z,
            msg.quaternion.w,
        )
        euler = tf_transformations.euler_from_quaternion(quaternion)
        self.YAW_ANGLE = math.degrees(euler[2])  # yaw

        # roll, pitch는 별도로 처리 가능
        self.ROLL_ANGLE = math.degrees(euler[0])
        self.PITCH_ANGLE = math.degrees(euler[1])

    def sub_lp_callback(self, msg: ByteMultiArray):
        # LP 상태 바이트 처리 (예시)
        if len(msg.data) > 0:
            self.LP1_STATE = msg.data[0]
            if len(msg.data) > 1:
                self.LP2_STATE = msg.data[1]

    def destroy_node(self):
        if self.fd is not None and self.fd.is_open:
            self.fd.close()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = KimmMcsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
