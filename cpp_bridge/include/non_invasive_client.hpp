#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace simeval {

/// Lock-free-style thread-safe ring buffer for onboard sensor/state synchronization.
template <typename T, std::size_t Capacity>
class StateRingBuffer {
public:
    void push(const T& item) {
        std::lock_guard<std::mutex> lock(mu_);
        buffer_[head_] = item;
        head_ = (head_ + 1) % Capacity;
        if (count_ < Capacity) {
            ++count_;
        }
    }

    std::optional<T> latest() const {
        std::lock_guard<std::mutex> lock(mu_);
        if (count_ == 0) {
            return std::nullopt;
        }
        const std::size_t idx = (head_ + Capacity - 1) % Capacity;
        return buffer_[idx];
    }

    std::size_t size() const {
        std::lock_guard<std::mutex> lock(mu_);
        return count_;
    }

private:
    mutable std::mutex mu_;
    std::array<T, Capacity> buffer_{};
    std::size_t head_{0};
    std::size_t count_{0};
};

struct ObservationMsg {
    uint64_t seq_id{0};
    double sim_time_s{0.0};
    std::array<double, 6> joint_positions{};
    std::array<double, 6> joint_velocities{};
    double gripper_opening{1.0};
    std::array<double, 3> eef_pos{};
    std::array<double, 3> detected_object_pos{};
    std::array<double, 3> goal_pos{};
};

struct ControlCommandMsg {
    uint64_t seq_id{0};
    std::string mode{"eef_pose"}; // "joint_position" or "eef_pose"
    std::array<double, 6> target_joints{};
    std::array<double, 3> target_eef_pos{};
    std::array<double, 3> target_eef_rpy{3.14159265, 0.0, 0.0};
    double gripper_target{1.0};
    int64_t client_timestamp_ns{0};
};

} // namespace simeval
