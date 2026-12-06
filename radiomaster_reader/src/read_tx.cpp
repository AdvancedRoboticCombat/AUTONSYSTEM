#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/float32_multi_array.hpp>
#include <SDL2/SDL.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <string>

namespace {

constexpr float SAFE_TREAD = 0.0f;
constexpr float SAFE_BLADE = -1.0f;  // -1.0 -> 1000 us stopped
constexpr float SAFE_ARM = 0.0f;

float norm_axis(int16_t v) {
  float out = v >= 0 ? v / 32767.0f : v / 32768.0f;
  if (!std::isfinite(out)) {
    return 0.0f;
  }
  return std::clamp(out, -1.0f, 1.0f);
}

std::string to_lower_copy(const char* s) {
  if (!s) return "";
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool looks_like_rc_tx(const std::string& name_lower) {
  return name_lower.find("radiomaster") != std::string::npos ||
         name_lower.find("zorro") != std::string::npos ||
         name_lower.find("edgetx") != std::string::npos ||
         name_lower.find("opentx") != std::string::npos;
}

// Prefer an RC transmitter with >= 4 axes, then any >= 4-axis joystick, then index 0.
SDL_Joystick* open_rc_joystick(int& chosen_index) {
  chosen_index = -1;
  const int count = SDL_NumJoysticks();
  if (count <= 0) {
    return nullptr;
  }

  // Pass 1: known RC transmitter name with >= 4 axes
  for (int i = 0; i < count; ++i) {
    const std::string lower = to_lower_copy(SDL_JoystickNameForIndex(i));
    if (!looks_like_rc_tx(lower)) continue;
    SDL_Joystick* cand = SDL_JoystickOpen(i);
    if (cand && SDL_JoystickNumAxes(cand) >= 4) {
      chosen_index = i;
      return cand;
    }
    if (cand) SDL_JoystickClose(cand);
  }

  // Pass 2: any joystick with >= 4 axes
  for (int i = 0; i < count; ++i) {
    SDL_Joystick* cand = SDL_JoystickOpen(i);
    if (cand && SDL_JoystickNumAxes(cand) >= 4) {
      chosen_index = i;
      return cand;
    }
    if (cand) SDL_JoystickClose(cand);
  }

  // Pass 3: fallback to index 0
  SDL_Joystick* cand = SDL_JoystickOpen(0);
  if (cand) {
    chosen_index = 0;
  }
  return cand;
}

float read_safe_axis(SDL_Joystick* js, int axis_idx, int num_axes, float fallback) {
  if (!js || axis_idx >= num_axes) {
    return fallback;
  }
  const float val = norm_axis(SDL_JoystickGetAxis(js, axis_idx));
  return std::isfinite(val) ? val : fallback;
}

}  // namespace

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  auto node = rclcpp::Node::make_shared("radiomaster_reader");

  if (SDL_Init(SDL_INIT_JOYSTICK) < 0) {
    RCLCPP_ERROR(node->get_logger(), "SDL_Init failed: %s", SDL_GetError());
    rclcpp::shutdown();
    return 1;
  }
  SDL_JoystickEventState(SDL_ENABLE);

  auto pub = node->create_publisher<std_msgs::msg::Float32MultiArray>(
      "/radiomaster/channels", 10);

  auto publish_safe_neutral = [&]() {
    std_msgs::msg::Float32MultiArray msg;
    msg.data = {SAFE_TREAD, SAFE_TREAD, SAFE_BLADE, SAFE_ARM};
    pub->publish(msg);
  };

  SDL_Joystick* js = nullptr;
  SDL_JoystickID js_id = -1;
  int js_index = -1;
  bool ever_connected = false;
  int reconnect_poll_ticks = 0;

  auto try_connect = [&]() {
    if (js != nullptr) return;
    int idx = -1;
    SDL_Joystick* opened = open_rc_joystick(idx);
    if (!opened) return;
    js = opened;
    js_id = SDL_JoystickInstanceID(js);
    js_index = idx;
    const char* name = SDL_JoystickName(js);
    const int axes = SDL_JoystickNumAxes(js);
    if (ever_connected) {
      RCLCPP_INFO(node->get_logger(),
                  "RC transmitter reconnected: SDL[%d] '%s' (%d axes, id=%d)",
                  js_index, name ? name : "unknown", axes, static_cast<int>(js_id));
    } else {
      ever_connected = true;
      RCLCPP_INFO(node->get_logger(),
                  "RC transmitter connected: SDL[%d] '%s' (%d axes, id=%d)",
                  js_index, name ? name : "unknown", axes, static_cast<int>(js_id));
    }
  };

  auto handle_disconnect = [&](const char* reason) {
    if (js != nullptr) {
      SDL_JoystickClose(js);
      js = nullptr;
    }
    js_id = -1;
    js_index = -1;
    // Immediately command safe neutral [0, 0, -1, 0] so treads stop and blade disarms on unplug
    publish_safe_neutral();
    RCLCPP_WARN(node->get_logger(),
                "RC transmitter disconnected (%s)! Published safe neutral [0.0, 0.0, -1.0, 0.0]; "
                "waiting for USB reconnect...",
                reason);
  };

  // Attempt initial connection; stay alive and wait for hotplug if not plugged in yet
  try_connect();
  if (!js) {
    RCLCPP_WARN(node->get_logger(),
                "No RC transmitter found at startup; publishing safe neutral and waiting for USB connect...");
    publish_safe_neutral();
  }

  auto timer = node->create_wall_timer(
      std::chrono::milliseconds(5),  // 200 Hz
      [&]() {
        SDL_PumpEvents();

        bool removed_event = false;
        bool added_event = false;
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
          if (ev.type == SDL_JOYDEVICEREMOVED) {
            if (js != nullptr && ev.jdevice.which == js_id) {
              removed_event = true;
            }
          } else if (ev.type == SDL_JOYDEVICEADDED) {
            added_event = true;
          }
        }

        if (removed_event) {
          handle_disconnect("SDL_JOYDEVICEREMOVED");
          return;
        }

        if (js != nullptr && !SDL_JoystickGetAttached(js)) {
          handle_disconnect("SDL_JoystickGetAttached == false");
          return;
        }

        if (js == nullptr) {
          // Auto-reconnect on SDL_JOYDEVICEADDED or periodic 250 ms poll
          ++reconnect_poll_ticks;
          if (added_event || reconnect_poll_ticks >= 50) {
            reconnect_poll_ticks = 0;
            try_connect();
          }
          if (js == nullptr) {
            RCLCPP_WARN_THROTTLE(
                node->get_logger(), *node->get_clock(), 5000,
                "RC transmitter disconnected; waiting for USB joystick reconnect...");
            return;
          }
        }

        SDL_JoystickUpdate();
        if (!SDL_JoystickGetAttached(js)) {
          handle_disconnect("lost during SDL_JoystickUpdate");
          return;
        }

        const int num_axes = SDL_JoystickNumAxes(js);
        const float ch1 = read_safe_axis(js, 0, num_axes, SAFE_TREAD);
        const float ch2 = read_safe_axis(js, 1, num_axes, SAFE_TREAD);
        const float ch3 = read_safe_axis(js, 2, num_axes, SAFE_BLADE);
        const float ch4 = read_safe_axis(js, 3, num_axes, SAFE_ARM);

        std_msgs::msg::Float32MultiArray msg;
        msg.data = {ch1, ch2, ch3, ch4};
        pub->publish(msg);

        RCLCPP_INFO_THROTTLE(
            node->get_logger(), *node->get_clock(), 2000,
            "CH %.2f %.2f %.2f %.2f", ch1, ch2, ch3, ch4);
      });

  rclcpp::spin(node);

  if (js != nullptr) {
    SDL_JoystickClose(js);
  }
  SDL_Quit();
  rclcpp::shutdown();
  return 0;
}
