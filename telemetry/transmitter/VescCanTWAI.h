#ifndef VESC_CAN_TWAI_H
#define VESC_CAN_TWAI_H

#include <Arduino.h>
#include <driver/twai.h>

class VescCanTWAI {
public:
  static const uint8_t MAX_MOTORS = 4;

  uint32_t rxId;
  uint8_t len;
  uint8_t rxBuf[8];

  float dutyCycleNow;
  float avgMotorCurrent;
  int32_t erpm;

  uint8_t motorIds[MAX_MOTORS];
  int32_t motorErpm[MAX_MOTORS];
  uint32_t motorLastSeenMs[MAX_MOTORS];
  bool isInitialized;

  VescCanTWAI();
  bool initialize(gpio_num_t tx_pin, gpio_num_t rx_pin, uint32_t bitrate = 500);
  void spin();
  bool get_frame(uint32_t timeout_ms = 0);
  void print_raw_can_data();
  void vesc_set_duty(float duty);
  void vesc_set_current(float current);
  void vesc_set_erpm(float erpm);
  uint8_t activeMotorCount(uint32_t now_ms, uint32_t timeout_ms) const;

private:
  void process_status_frame();
  int32_t decodeSigned32(const uint8_t *data) const;
};

#endif
