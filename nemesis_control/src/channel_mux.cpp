// channel_mux.cpp
// SOLE publisher to /control/channels (single arbiter).
//
// Fail-closed safety design:
//   - Starts in MANUAL mode (override_active_ = true): autonomous NEVER starts on.
//   - Watchdog on /nemesis/override (0.25 s): if /nemesis/override has never been
//     received or its heartbeat is older than 0.25 s, forces override_active_ = true
//     (MANUAL) and blocks /policy/channels.
//   - On transition autonomous (false) -> manual (true) or on watchdog timeout,
//     immediately publishes one neutral brake frame [0.0, 0.0, -1.0, 0.0] on
//     /control/channels so the robot stops even if no radio sticks are plugged in.
//   - Sanitizes every forwarded channel: non-finite -> 0.0 (treads/arm) or -1.0 (blade),
//     clamped to [-1.0, 1.0].
//
// Inputs:
//   /radiomaster/channels  (std_msgs/Float32MultiArray)  manual RC sticks
//   /policy/channels       (std_msgs/Float32MultiArray)  autonomous policy output
//   /nemesis/override      (std_msgs/Bool)               dashboard heartbeat (20 Hz)
// Output:
//   /control/channels      (std_msgs/Float32MultiArray)  sole command stream to sim2real

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_msgs/msg/float32_multi_array.hpp"

class ChannelMux : public rclcpp::Node
{
public:
    static constexpr double OVERRIDE_TIMEOUT_SEC = 0.25;
    static constexpr double POLICY_TIMEOUT_SEC   = 0.20;

    ChannelMux()
    : Node("channel_mux"),
      override_active_(true),
      override_received_(false),
      policy_received_(false),
      policy_stale_braked_(false)
    {
        pub_ = create_publisher<std_msgs::msg::Float32MultiArray>(
            "/control/channels", 10);

        manual_sub_ = create_subscription<std_msgs::msg::Float32MultiArray>(
            "/radiomaster/channels", 10,
            [this](std_msgs::msg::Float32MultiArray::SharedPtr msg) {
                const auto now = std::chrono::steady_clock::now();
                if (!override_active_ && !override_is_fresh(now)) {
                    override_active_ = true;
                    RCLCPP_WARN(
                        get_logger(),
                        "/nemesis/override timed out (> %.2fs) -> forcing MANUAL",
                        OVERRIDE_TIMEOUT_SEC);
                }
                if (!override_active_ || msg->data.size() < 2) {
                    return;
                }
                std_msgs::msg::Float32MultiArray out;
                out.data.resize(msg->data.size());
                for (std::size_t i = 0; i < msg->data.size(); ++i) {
                    const float fallback = (i == 2) ? -1.0f : 0.0f;
                    out.data[i] = sanitize_channel(msg->data[i], fallback);
                }
                pub_->publish(out);
            });

        policy_sub_ = create_subscription<std_msgs::msg::Float32MultiArray>(
            "/policy/channels", 10,
            [this](std_msgs::msg::Float32MultiArray::SharedPtr msg) {
                const auto now = std::chrono::steady_clock::now();
                if (!override_active_ && !override_is_fresh(now)) {
                    force_manual_timeout();
                    return;
                }
                if (override_active_ || msg->data.size() < 2) {
                    return;
                }
                last_policy_time_ = now;
                policy_received_ = true;
                policy_stale_braked_ = false;
                std_msgs::msg::Float32MultiArray out;
                out.data = {
                    sanitize_channel(msg->data[0], 0.0f),
                    sanitize_channel(msg->data[1], 0.0f),
                    (msg->data.size() > 2) ? sanitize_channel(msg->data[2], -1.0f) : -1.0f,
                    (msg->data.size() > 3) ? sanitize_channel(msg->data[3], 0.0f) : 0.0f,
                };
                pub_->publish(out);
            });

        override_sub_ = create_subscription<std_msgs::msg::Bool>(
            "/nemesis/override", 10,
            [this](std_msgs::msg::Bool::SharedPtr msg) {
                last_override_time_ = std::chrono::steady_clock::now();
                override_received_ = true;
                const bool prev = override_active_;
                override_active_ = msg->data;

                if (!prev && override_active_) {
                    RCLCPP_INFO(
                        get_logger(),
                        "Override ON -> MANUAL (publishing neutral brake frame)");
                    publish_neutral();
                } else if (prev && !override_active_) {
                    last_policy_time_ = std::chrono::steady_clock::now();
                    policy_received_ = false;
                    policy_stale_braked_ = false;
                    RCLCPP_INFO(get_logger(), "Override OFF -> AUTONOMOUS");
                }
            });

        watchdog_timer_ = create_wall_timer(
            std::chrono::milliseconds(25),
            [this]() {
                const auto now = std::chrono::steady_clock::now();
                if (!override_active_ && !override_is_fresh(now)) {
                    force_manual_timeout();
                    return;
                }
                // Defense-in-depth: if in AUTONOMOUS mode and /policy/channels stalls (> 0.20s),
                // actively publish neutral brake [0, 0, -1, 0] on /control/channels.
                if (!override_active_ && !policy_stale_braked_) {
                    const double pol_age =
                        std::chrono::duration<double>(now - last_policy_time_).count();
                    if (pol_age > POLICY_TIMEOUT_SEC) {
                        policy_stale_braked_ = true;
                        RCLCPP_WARN(
                            get_logger(),
                            "/policy/channels stalled (> %.2fs) in AUTONOMOUS -> publishing neutral brake frame",
                            POLICY_TIMEOUT_SEC);
                        publish_neutral();
                    }
                }
            });

        RCLCPP_INFO(
            get_logger(),
            "channel_mux started in MANUAL mode (sole /control/channels publisher, "
            "override watchdog=%.2fs)",
            OVERRIDE_TIMEOUT_SEC);
    }

private:
    bool override_is_fresh(const std::chrono::steady_clock::time_point & now) const
    {
        if (!override_received_) {
            return false;
        }
        const double age =
            std::chrono::duration<double>(now - last_override_time_).count();
        return age <= OVERRIDE_TIMEOUT_SEC;
    }

    static float sanitize_channel(float v, float fallback)
    {
        if (!std::isfinite(v)) {
            return fallback;
        }
        return std::clamp(v, -1.0f, 1.0f);
    }

    void publish_neutral()
    {
        std_msgs::msg::Float32MultiArray msg;
        msg.data = {0.0f, 0.0f, -1.0f, 0.0f};
        pub_->publish(msg);
    }

    void force_manual_timeout()
    {
        override_active_ = true;
        RCLCPP_WARN(
            get_logger(),
            "/nemesis/override heartbeat timed out (> %.2fs) -> forcing MANUAL "
            "and publishing neutral brake frame",
            OVERRIDE_TIMEOUT_SEC);
        publish_neutral();
    }

    bool override_active_;
    bool override_received_;
    bool policy_received_;
    bool policy_stale_braked_;
    std::chrono::steady_clock::time_point last_override_time_{};
    std::chrono::steady_clock::time_point last_policy_time_{};

    rclcpp::Publisher<std_msgs::msg::Float32MultiArray>::SharedPtr pub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr manual_sub_;
    rclcpp::Subscription<std_msgs::msg::Float32MultiArray>::SharedPtr policy_sub_;
    rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr override_sub_;
    rclcpp::TimerBase::SharedPtr watchdog_timer_;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    rclcpp::spin(std::make_shared<ChannelMux>());
    rclcpp::shutdown();
    return 0;
}

