#include "LoRaWan_APP.h"
#include "Arduino.h"
#include "SerialTransfer.h"
#include "HT_SSD1306Wire.h"
#include <FastLED.h>

SerialTransfer serialTransfer;

#define STATUS_LED_PIN 35
#define OLED_UPDATE_INTERVAL_MS 250
#define PACKET_STALE_INTERVAL_MS 3000

CRGB statusLed[1];
static SSD1306Wire display(0x3c, 500000, SDA_OLED, SCL_OLED,
                           GEOMETRY_128_64, RST_OLED);

// Set to 915000000 on BOTH transmitter and receiver if using US 915 MHz boards/antennas.
#define RF_FREQUENCY 433000000 // Hz
#define LORA_BANDWIDTH 2 // 500 kHz ([0: 125 kHz, 1: 250 kHz, 2: 500 kHz])
#define LORA_SPREADING_FACTOR 7 // SF7 -> SF12 // ^SF, then ^sensitivity, but slower
#define LORA_CODINGRATE 1 // 4/5 (4/5 -> 4/8) // ^CR for slower data rate, but less RX Errors
#define LORA_PREAMBLE_LENGTH 8
#define LORA_SYMBOL_TIMEOUT 0
#define LORA_FIX_LENGTH_PAYLOAD_ON false
#define LORA_IQ_INVERSION_ON false
// #define BUFFER_SIZE 12 // test package // 152 // 38 floats × 4 bytes
// #define BUFFER_SIZE 20 // 38 floats × 4 bytes

static RadioEvents_t RadioEvents;


#pragma pack(push, 1)
struct TelemetryPacket {
  uint8_t version;
  uint8_t motorCount;
  uint16_t flags;
  uint32_t timestamp;
  float qw;
  float qx;
  float qy;
  float qz;

  float gx;
  float gy;
  float gz;

  float ax;
  float ay;
  float az;
  uint8_t motorIds[4];
  int32_t motorErpm[4];
};
#pragma pack(pop)

static_assert(sizeof(TelemetryPacket) == 68, "Unexpected telemetry packet size");

TelemetryPacket receivedPacket = {};
bool hasValidPacket = false;
bool hasInvalidPacket = false;
uint32_t lastValidPacketMs = 0;
uint32_t lastInvalidPacketMs = 0;
uint32_t lastDisplayUpdateMs = 0;
int16_t lastRssi = 0;
int8_t lastSnr = 0;

void OnRxDone(uint8_t *payload, uint16_t size, int16_t rssi, int8_t snr);
void OnRxTimeout(void);
void OnRxError(void);
void updateDisplay();
void updateStatusLed();

void setup() {
  Serial.begin(115200);
  serialTransfer.begin(Serial);

  Mcu.begin(HELTEC_BOARD, SLOW_CLK_TPYE);

  pinMode(Vext, OUTPUT);
  digitalWrite(Vext, LOW);
  delay(100);

  display.init();
  display.screenRotate(ANGLE_180_DEGREE);
  display.setFont(ArialMT_Plain_10);
  display.clear();
  display.drawString(0, 0, "Telemetry receiver");
  display.drawString(0, 12, "Heltec WiFi LoRa 32 V4");
  display.drawString(0, 24, "Waiting for packets...");
  display.display();

  FastLED.addLeds<NEOPIXEL, STATUS_LED_PIN>(statusLed, 1);
  FastLED.setBrightness(48);

  RadioEvents.RxDone = OnRxDone;
  RadioEvents.RxTimeout = OnRxTimeout;
  RadioEvents.RxError = OnRxError;

  Radio.Init(&RadioEvents);
  Radio.SetChannel(RF_FREQUENCY);

  Radio.SetRxConfig(MODEM_LORA, LORA_BANDWIDTH, LORA_SPREADING_FACTOR,
                    LORA_CODINGRATE, 0, LORA_PREAMBLE_LENGTH,
                    LORA_SYMBOL_TIMEOUT, LORA_FIX_LENGTH_PAYLOAD_ON, 0, true,
                    0, 0, LORA_IQ_INVERSION_ON, true);

  Serial.println("Telemetry receiver listening (RxBoosted max LNA gain)");
  Radio.RxBoosted(0); // continuous boosted RX (+3 dB SX1262 LNA + V4 external FEM LNA)
}

void loop() {
  Radio.IrqProcess();
  updateDisplay();
  updateStatusLed();
}

void OnRxDone(uint8_t *payload, uint16_t size, int16_t rssi, int8_t snr) {
  if (size != sizeof(receivedPacket)) {
    hasInvalidPacket = true;
    lastInvalidPacketMs = millis();
    Radio.RxBoosted(0);
    return;
  }

  memcpy(&receivedPacket, payload, sizeof(receivedPacket));
  if (receivedPacket.version != 1 || receivedPacket.motorCount > 4) {
    hasInvalidPacket = true;
    lastInvalidPacketMs = millis();
    Radio.RxBoosted(0);
    return;
  }

  // Forward the same framed packet consumed by telemetry_receiver.py and the ROS node.
  serialTransfer.txObj(receivedPacket);
  serialTransfer.sendData(sizeof(receivedPacket));
  hasValidPacket = true;
  hasInvalidPacket = false;
  lastValidPacketMs = millis();
  lastRssi = rssi;
  lastSnr = snr;
  Radio.RxBoosted(0); // keep boosted listening
}

void OnRxTimeout(void) {
  Radio.RxBoosted(0);
}

void OnRxError(void) {
  Radio.RxBoosted(0);
}

void updateDisplay() {
  const uint32_t now = millis();
  if (now - lastDisplayUpdateMs < OLED_UPDATE_INTERVAL_MS) {
    return;
  }
  lastDisplayUpdateMs = now;

  display.clear();
  char line[32];

  if (!hasValidPacket) {
    display.drawString(0, 0, "RX: WAITING");
    display.drawString(0, 12, "No telemetry received");
    if (hasInvalidPacket && now - lastInvalidPacketMs < 3000) {
      display.drawString(0, 24, "Invalid packet received");
    }
    display.display();
    return;
  }

  const bool packet_is_fresh = now - lastValidPacketMs <= PACKET_STALE_INTERVAL_MS;
  snprintf(line, sizeof(line), "RX:%s RSSI:%d",
           packet_is_fresh ? "LIVE" : "STALE", lastRssi);
  display.drawString(0, 0, line);

  snprintf(line, sizeof(line), "SNR:%ddB IMU:%s", lastSnr,
           (receivedPacket.flags & 0x0001) ? "OK" : "--");
  display.drawString(0, 9, line);

  snprintf(line, sizeof(line), "CAN motors: %u/4",
           static_cast<unsigned>(receivedPacket.motorCount));
  display.drawString(0, 18, line);

  for (uint8_t i = 0; i < 4; ++i) {
    if (receivedPacket.motorIds[i] == 0xFF) {
      snprintf(line, sizeof(line), "M%u: --", static_cast<unsigned>(i));
    } else {
      snprintf(line, sizeof(line), "ID %u: %ld ERPM",
               static_cast<unsigned>(receivedPacket.motorIds[i]),
               static_cast<long>(receivedPacket.motorErpm[i]));
    }
    display.drawString(0, 27 + i * 9, line);
  }

  display.display();
}

void updateStatusLed() {
  static uint32_t lastUpdateMs = 0;
  const uint32_t now = millis();
  if (now - lastUpdateMs < 20) {
    return;
  }
  lastUpdateMs = now;

  if (hasInvalidPacket && now - lastInvalidPacketMs < 300) {
    statusLed[0] = CRGB::Red;
  } else if (hasValidPacket && now - lastValidPacketMs < 200) {
    statusLed[0] = CRGB::Green;
  } else if (hasValidPacket && now - lastValidPacketMs <= PACKET_STALE_INTERVAL_MS) {
    statusLed[0] = CRGB::Blue;
  } else if (!hasValidPacket) {
    statusLed[0] = CRGB(0, 0, 20);
  } else {
    statusLed[0] = CRGB::Black;
  }
  FastLED.show();
}
