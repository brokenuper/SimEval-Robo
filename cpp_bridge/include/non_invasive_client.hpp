#pragma once

// SimEval-Robo C++17 非侵入式端侧接入数据结构与线程安全观测缓存

#include <array>
#include <cstdint>
#include <mutex>
#include <string>

namespace simeval {

// 仿真端下发给端侧算法的观测消息结构
struct ObservationMsg {
    uint64_t seq_id = 0;
    double sim_time_s = 0.0;
    std::array<double, 6> joint_positions{};
    std::array<double, 6> joint_velocities{};
    double gripper_opening = 1.0;
    std::array<double, 3> eef_pos{};
    std::array<double, 3> detected_object_pos{};
    std::array<double, 3> goal_pos{};
};

// 端侧算法回传给仿真端的控制指令结构
struct ControlCommandMsg {
    uint64_t seq_id = 0;
    std::string mode = "eef_pose";  // "joint_position" 或 "eef_pose"
    std::array<double, 6> target_joints{};
    std::array<double, 3> target_eef_pos{};
    // 默认顶视抓取姿态 [0, pi, 0]，与 Python 侧坐标系约定保持一致
    std::array<double, 3> target_eef_rpy{0.0, 3.14159265, 0.0};
    double gripper_target = 1.0;    // 1.0 张开，0.0 闭合
    int64_t client_timestamp_ns = 0;
};

// 线程安全的最新观测缓存：通信线程写入，控制线程读取最新帧
class ObservationBuffer {
public:
    void update(const ObservationMsg& msg) {
        std::lock_guard<std::mutex> lock(mu_);
        latest_ = msg;
        has_data_ = true;
    }

    bool latest(ObservationMsg& out) const {
        std::lock_guard<std::mutex> lock(mu_);
        if (!has_data_) {
            return false;
        }
        out = latest_;
        return true;
    }

private:
    mutable std::mutex mu_;
    ObservationMsg latest_{};
    bool has_data_ = false;
};

}  // namespace simeval
