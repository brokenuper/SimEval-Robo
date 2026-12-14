// C++17 端侧非侵入式策略最小示例：演示接收观测缓存并生成悬停控制指令

#include "non_invasive_client.hpp"

#include <chrono>
#include <iostream>

int main() {
    simeval::ObservationBuffer rx_buffer;

    // 模拟通信线程写入一帧来自仿真桥的观测数据
    simeval::ObservationMsg obs;
    obs.seq_id = 1;
    obs.sim_time_s = 0.05;
    obs.eef_pos = {0.35, 0.0, 0.30};
    obs.detected_object_pos = {0.48, -0.18, 0.025};
    obs.goal_pos = {0.48, 0.18, 0.025};
    rx_buffer.update(obs);

    // 控制线程读取最新观测帧
    simeval::ObservationMsg latest;
    if (!rx_buffer.latest(latest)) {
        std::cerr << "当前没有可用观测帧\n";
        return 1;
    }

    // 生成移动至目标物正上方 0.12m 处的预抓取悬停指令
    simeval::ControlCommandMsg cmd;
    cmd.seq_id = latest.seq_id;
    cmd.mode = "eef_pose";
    cmd.target_eef_pos = {
        latest.detected_object_pos[0],
        latest.detected_object_pos[1],
        latest.detected_object_pos[2] + 0.12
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
