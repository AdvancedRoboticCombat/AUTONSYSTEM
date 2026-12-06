#include "VescCanTWAI.h"

namespace {
const uint8_t VESC_CAN_PACKET_STATUS = 9;
const uint32_t MOTOR_ID_REUSE_TIMEOUT_MS = 2000;
}

VescCanTWAI::VescCanTWAI()
    : rxId(0),
      len(0),
      dutyCycleNow(0.0f),
      avgMotorCurrent(0.0f),
      erpm(0),
      isInitialized(false) {
  memset(rxBuf, 0, sizeof(rxBuf));
  for (uint8_t i = 0; i < MAX_MOTORS; ++i) {
    motorIds[i] = 0xFF;
    motorErpm[i] = 0;
    motorLastSeenMs[i] = 0;
  }
}

bool VescCanTWAI::initialize(gpio_num_t tx_pin, gpio_num_t rx_pin,
                             uint32_t bitrate) {
  twai_general_config_t general_config =
      TWAI_GENERAL_CONFIG_DEFAULT(tx_pin, rx_pin, TWAI_MODE_NORMAL);

  twai_timing_config_t timing_config;
  switch (bitrate) {
    case 250:
      timing_config = TWAI_TIMING_CONFIG_250KBITS();
      break;
    case 500:
      timing_config = TWAI_TIMING_CONFIG_500KBITS();
      break;
    case 1000:
      timing_config = TWAI_TIMING_CONFIG_1MBITS();
      break;
    default:
      Serial.printf("Unsupported CAN bitrate %lu kbit/s\n",
                    static_cast<unsigned long>(bitrate));
      return false;
  }

  twai_filter_config_t filter_config = TWAI_FILTER_CONFIG_ACCEPT_ALL();
  if (twai_driver_install(&general_config, &timing_config, &filter_config) !=
      ESP_OK) {
    Serial.println("VESC CAN: TWAI driver install failed");
    return false;
  }

  if (twai_start() != ESP_OK) {
    Serial.println("VESC CAN: TWAI start failed");
    twai_driver_uninstall();
    return false;
  }

  isInitialized = true;
  Serial.println("VESC CAN: passive status-frame listener started");
  return true;
}

void VescCanTWAI::spin() {
  if (!get_frame()) {
    return;
  }

  process_status_frame();
}

bool VescCanTWAI::get_frame(uint32_t timeout_ms) {
  if (!isInitialized) {
    return false;
  }

  twai_message_t message = {};
  if (twai_receive(&message, pdMS_TO_TICKS(timeout_ms)) != ESP_OK) {
    return false;
  }

  rxId = message.identifier;
  len = message.data_length_code;
  memset(rxBuf, 0, sizeof(rxBuf));
  for (uint8_t i = 0; i < len && i < sizeof(rxBuf); ++i) {
    rxBuf[i] = message.data[i];
  }

  if (!message.extd || message.rtr) {
    len = 0;
    return false;
  }

  return true;
}

void VescCanTWAI::process_status_frame() {
  const uint8_t packet_type = static_cast<uint8_t>((rxId >> 8) & 0xFF);
  const uint8_t controller_id = static_cast<uint8_t>(rxId & 0xFF);
  if (packet_type != VESC_CAN_PACKET_STATUS || controller_id == 0xFF ||
      len != 8) {
    return;
  }

  const int32_t reported_erpm = decodeSigned32(rxBuf);
  const uint16_t current_raw =
      (static_cast<uint16_t>(rxBuf[4]) << 8) | rxBuf[5];
  const uint16_t duty_raw =
      (static_cast<uint16_t>(rxBuf[6]) << 8) | rxBuf[7];
  const int32_t current_tenths = (current_raw & 0x8000)
                                     ? static_cast<int32_t>(current_raw) - 0x10000
                                     : current_raw;
  const int32_t duty_thousandths = (duty_raw & 0x8000)
                                       ? static_cast<int32_t>(duty_raw) - 0x10000
                                       : duty_raw;

  int8_t slot = -1;
  int8_t stale_slot = -1;
  const uint32_t now_ms = millis();
  for (uint8_t i = 0; i < MAX_MOTORS; ++i) {
    if (motorIds[i] == controller_id) {
      slot = static_cast<int8_t>(i);
      break;
    }
    if (slot < 0 && motorIds[i] == 0xFF) {
      slot = static_cast<int8_t>(i);
    }
    if (motorIds[i] != 0xFF && stale_slot < 0 &&
        now_ms - motorLastSeenMs[i] > MOTOR_ID_REUSE_TIMEOUT_MS) {
      stale_slot = static_cast<int8_t>(i);
    }
  }

  if (slot < 0) {
    slot = stale_slot;
  }
  if (slot < 0) {
    return;
  }

  const bool newly_discovered = motorIds[slot] != controller_id;
  motorIds[slot] = controller_id;
  motorErpm[slot] = reported_erpm;
  motorLastSeenMs[slot] = now_ms;
  if (newly_discovered) {
    Serial.printf("Discovered VESC CAN ID %u\n", controller_id);
  }

  erpm = reported_erpm;
  avgMotorCurrent = current_tenths * 0.1f;
  dutyCycleNow = duty_thousandths * 0.001f;
}

int32_t VescCanTWAI::decodeSigned32(const uint8_t *data) const {
  const uint32_t raw = (static_cast<uint32_t>(data[0]) << 24) |
                       (static_cast<uint32_t>(data[1]) << 16) |
                       (static_cast<uint32_t>(data[2]) << 8) |
                       static_cast<uint32_t>(data[3]);
  const int64_t signed_value = (raw & 0x80000000UL)
                                   ? static_cast<int64_t>(raw) - 0x100000000LL
                                   : static_cast<int64_t>(raw);
  return static_cast<int32_t>(signed_value);
}

uint8_t VescCanTWAI::activeMotorCount(uint32_t now_ms,
                                      uint32_t timeout_ms) const {
  uint8_t count = 0;
  for (uint8_t i = 0; i < MAX_MOTORS; ++i) {
    if (motorIds[i] != 0xFF && now_ms - motorLastSeenMs[i] <= timeout_ms) {
      ++count;
    }
  }
  return count;
}

void VescCanTWAI::print_raw_can_data() {
  Serial.printf("Extended ID: 0x%08lX DLC: %u Data:",
                static_cast<unsigned long>(rxId), len);
  for (uint8_t i = 0; i < len; ++i) {
    Serial.printf(" %02X", rxBuf[i]);
  }
  Serial.println();
}

void VescCanTWAI::vesc_set_duty(float duty) {
  const int32_t value = static_cast<int32_t>(duty * 100000.0f);
  uint8_t data[4] = {
      static_cast<uint8_t>(value >> 24),
      static_cast<uint8_t>(value >> 16),
      static_cast<uint8_t>(value >> 8),
      static_cast<uint8_t>(value),
  };
  twai_message_t message = {};
  message.identifier = 0x0000000A;
  message.extd = 1;
  message.data_length_code = sizeof(data);
  memcpy(message.data, data, sizeof(data));
  twai_transmit(&message, pdMS_TO_TICKS(100));
}

void VescCanTWAI::vesc_set_current(float current) {
  const int32_t value = static_cast<int32_t>(current * 1000.0f);
  uint8_t data[4] = {
      static_cast<uint8_t>(value >> 24),
      static_cast<uint8_t>(value >> 16),
      static_cast<uint8_t>(value >> 8),
      static_cast<uint8_t>(value),
  };
  twai_message_t message = {};
  message.identifier = 0x0000010A;
  message.extd = 1;
  message.data_length_code = sizeof(data);
  memcpy(message.data, data, sizeof(data));
  twai_transmit(&message, pdMS_TO_TICKS(100));
}

void VescCanTWAI::vesc_set_erpm(float requested_erpm) {
  const int32_t value = static_cast<int32_t>(requested_erpm);
  uint8_t data[4] = {
      static_cast<uint8_t>(value >> 24),
      static_cast<uint8_t>(value >> 16),
      static_cast<uint8_t>(value >> 8),
      static_cast<uint8_t>(value),
  };
  twai_message_t message = {};
  message.identifier = 0x0000030A;
  message.extd = 1;
  message.data_length_code = sizeof(data);
  memcpy(message.data, data, sizeof(data));
  twai_transmit(&message, pdMS_TO_TICKS(100));
}
