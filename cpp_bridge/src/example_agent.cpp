#include "non_invasive_client.hpp"

#include <chrono>
#include <cmath>
#include <iostream>

int main() {
    simeval::StateRingBuffer<simeval::ObservationMsg, 32> rx_buffer;

    // Simulate receiving an observation snapshot from the non-invasive bridge
    simeval::ObservationMsg obs;
    obs.seq_id = 1;
    obs.sim_time_s = 0.05;
    obs.eef_pos = {0.35, 0.0, 0.30};
    obs.detected_object_pos = {0.48, -0.18, 0.025};
    obs.goal_pos = {0.48, 0.18, 0.025};
    rx_buffer.push(obs);

    auto latest = rx_buffer.latest();
    if (!latest.has_value()) {
        std::cerr << "No observation available\n";
        return 1;
    }

    // Simple P-step toward pre-grasp hover above object
    simeval::ControlCommandMsg cmd;
    cmd.seq_id = latest->seq_id;
    cmd.mode = "eef_pose";
    cmd.target_eef_pos = {
        latest->detected_object_pos[0],
        latest->detected_object_pos[1],
        latest->detected_object_pos[2] + 0.12
    };
    cmd.gripper_target = 1.0;
    cmd.client_timestamp_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()
    ).count();

    std::cout << "[C++ Onboard Policy Stub] seq=" << cmd.seq_id
              << " target_eef=(" << cmd.target_eef_pos[0] << ", "
              << cmd.target_eef_pos[1] << ", " << cmd.target_eef_pos[2] << ")\n";
    return 0;
}
