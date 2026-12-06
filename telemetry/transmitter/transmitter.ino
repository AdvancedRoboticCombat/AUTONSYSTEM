#include <ArduinoJson.h>
#include "FS.h"
#include "SD.h"
#include <time.h>

#include <SPI.h>
#include <Adafruit_BNO08x.h>

#include "LoRaWan_APP.h"
#include "Arduino.h"

#include <math.h>

#include <driver/twai.h>

#include <FastLED.h>

#include "VescCanTWAI.h"

#include <Wire.h>



#define SOUL_SEGMENT_LENGTH 20
#define UNDERGLOW_HALF_LENGTH 46
//9 on each side, 20 in center, 38 total
#define NUM_LEDS 112
#define NUM_STATUS_LEDS 4
#define LED_DATA_PIN 46

CRGB leds[NUM_LEDS];


// Set to 915000000 on BOTH transmitter and receiver if using US 915 MHz boards/antennas.
#define RF_FREQUENCY 433000000  // Hz

// Maximum RF output power for steel-armor / long-range penetration (always keep antenna attached!):
//   - Heltec V3 (SX1262): +22 dBm (158 mW, 50x stronger than +5 dBm)
//   - Heltec V4 (SX1262 + external PA): +28 dBm
#if defined(WIFI_LORA_32_V4) || defined(WIFI_LORA_32_V4_R8)
#define TX_OUTPUT_POWER 28  // dBm
#else
#define TX_OUTPUT_POWER 22  // dBm
#endif

#define LORA_BANDWIDTH 2         // [0: 125 kHz, 1: 250 kHz, 2: 500 kHz] (500 kHz = max Hz; use 1 for +3 dB range)
#define LORA_SPREADING_FACTOR 7  // [SF7..SF12] (SF7 = max Hz)
#define LORA_CODINGRATE 1        // [1: 4/5, 2: 4/6, 3: 4/7, 4: 4/8] (use 2 for extra EMI error correction)
#define LORA_PREAMBLE_LENGTH 8   // Same for Tx and Rx
#define LORA_SYMBOL_TIMEOUT 0    // Symbols
#define LORA_FIX_LENGTH_PAYLOAD_ON false
#define LORA_IQ_INVERSION_ON false
#define TX_WATCHDOG_MS 1000      // Auto-recover radio if TxDone IRQ ever drops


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

TelemetryPacket telemetryPacket = {};
uint8_t txpacket[sizeof(telemetryPacket)];

volatile bool lora_idle = true;
bool canReady = false;
bool imuReady = false;
bool imuHasEvent = false;
bool txFailed = false;
bool txSucceeded = false;
unsigned long lastImuEvent = 0;
unsigned long lastTxDone = 0;
unsigned long lastTransmit = 0;
unsigned long lastBnoPrint = 0;
unsigned long lastLedUpdate = 0;

static RadioEvents_t RadioEvents;
void OnTxDone(void);
void OnTxTimeout(void);


// # ESP PINOUT:
// CAN RX   34
// CAN TX   33
// CAN S    48
// SD CS    30
// SD DI    41
// SD CLK   40
// SD DO    39
// BNO SDA  5
// BNO SCL  7
// BNO INT  2
// BNO CS   4
// BNO DI   6
// BNO RST  47
// STATUS   35
// SOUL     38


#define BNO08X_CS   4
#define BNO08X_INT  2
#define BNO08X_RST  47
#define BNO08X_SCK  7
#define BNO08X_SDA  5
#define BNO08X_DI   6

#define CAN_RX      34
#define CAN_TX      33
#define CAN_S       48
#define VESC_CAN_BITRATE_KBPS 500
#define SD_CS       30
#define SD_DI       41
#define SD_DO       39
#define SD_CLK      40
#define LED_STATUS  35
#define LED_SOUL    38

sh2_RotationVector_t GameRotationVector;
// sh2_Gyroscope_t GyroData;
// sh2_LinearAcceleration_t LinAccelData;

void controlLEDs();

VescCanTWAI vesc;

SPIClass bnoSPI(HSPI);
Adafruit_BNO08x bno08x(BNO08X_RST);
sh2_SensorValue_t sensorValue;

void setup() {
  Serial.begin(115200);

  Serial.println("=== LORA INIT ===");

  Mcu.begin(HELTEC_BOARD, SLOW_CLK_TPYE);

  RadioEvents.TxDone = OnTxDone;
  RadioEvents.TxTimeout = OnTxTimeout;

  Radio.Init(&RadioEvents);
  Radio.SetChannel(RF_FREQUENCY);
  Radio.SetTxConfig(MODEM_LORA, TX_OUTPUT_POWER, 0, LORA_BANDWIDTH,
                    LORA_SPREADING_FACTOR, LORA_CODINGRATE,
                    LORA_PREAMBLE_LENGTH, LORA_FIX_LENGTH_PAYLOAD_ON,
                    true, 0, 0, LORA_IQ_INVERSION_ON, 3000);


  delay(500);

  Serial.println();
  Serial.println("=== HELTEC BNO08x SPI INIT ===");

  bnoSPI.begin(BNO08X_SCK, BNO08X_SDA, BNO08X_DI, BNO08X_CS);
  Serial.println("SPI started");

  if (!bno08x.begin_SPI(BNO08X_CS, BNO08X_INT, &bnoSPI)) {
    Serial.println(" BNO08x NOT FOUND");
    Serial.println("Check: CS, PS0, PS1, SCK, MISO, MOSI, INT");
  } else {
    imuReady = true;
    Serial.println(" BNO08x FOUND");

    if (!bno08x.enableReport(SH2_GAME_ROTATION_VECTOR, 10000)) {
      Serial.println("Failed to enable rotation vector");
      imuReady = false;
    }

    if (!bno08x.enableReport(SH2_GYROSCOPE_CALIBRATED, 10000)) {
      Serial.println("Failed to enable gyroscope");
      imuReady = false;
    }

    if (!bno08x.enableReport(SH2_LINEAR_ACCELERATION, 10000)) {
      Serial.println("Failed to enable linear acceleration");
      imuReady = false;
    }
  }


  Serial.println("=== FASTLED INIT ===");
  FastLED.addLeds<NEOPIXEL, LED_STATUS>(leds, NUM_STATUS_LEDS);
  FastLED.setBrightness(48);

  Serial.println("=== SD CARD INIT ===");


  Serial.println("=== VESC CAN/TWAI INIT ===");
  pinMode(CAN_S, OUTPUT);
  digitalWrite(CAN_S, LOW);
  canReady = vesc.initialize((gpio_num_t)CAN_TX, (gpio_num_t)CAN_RX,
                             VESC_CAN_BITRATE_KBPS);
  if (!canReady) {
    Serial.println("VESC CAN initialization failed!");
  }

  Serial.println("=== SETUP COMPLETE ===");
  Serial.printf("BNO INT initial state: %d\n", digitalRead(BNO08X_INT));
}

void loop() {
  Radio.IrqProcess();

  if (canReady) {
    vesc.spin();
  }

  // Drain all queued BNO08x SPI reports so every LoRa frame carries the freshest IMU state
  uint8_t imuEvents = 0;
  while (imuReady && digitalRead(BNO08X_INT) == LOW && imuEvents < 12 &&
         bno08x.getSensorEvent(&sensorValue)) {
    ++imuEvents;
    lastImuEvent = millis();
    imuHasEvent = true;
    switch (sensorValue.sensorId) {
      case SH2_GAME_ROTATION_VECTOR:
        telemetryPacket.qw = sensorValue.un.gameRotationVector.real;
        telemetryPacket.qx = sensorValue.un.gameRotationVector.i;
        telemetryPacket.qy = sensorValue.un.gameRotationVector.j;
        telemetryPacket.qz = sensorValue.un.gameRotationVector.k;
        break;

      case SH2_GYROSCOPE_CALIBRATED:
        telemetryPacket.gx = sensorValue.un.gyroscope.x;
        telemetryPacket.gy = sensorValue.un.gyroscope.y;
        telemetryPacket.gz = sensorValue.un.gyroscope.z;
        break;

      case SH2_LINEAR_ACCELERATION:
        telemetryPacket.ax = sensorValue.un.linearAcceleration.x;
        telemetryPacket.ay = sensorValue.un.linearAcceleration.y;
        telemetryPacket.az = sensorValue.un.linearAcceleration.z;
        break;
    }

    if (millis() - lastBnoPrint >= 500) {
      lastBnoPrint = millis();
      Serial.printf("BNO: id=%d q=(%.3f, %.3f, %.3f, %.3f)\n",
                    sensorValue.sensorId, telemetryPacket.qw,
                    telemetryPacket.qx, telemetryPacket.qy,
                    telemetryPacket.qz);
    }
  }

  // Watchdog: recover if radio TX ever stalls without firing OnTxDone/OnTxTimeout
  if (!lora_idle && millis() - lastTransmit >= TX_WATCHDOG_MS) {
    Radio.Sleep();
    txFailed = true;
    lora_idle = true;
  }

  // Max-Hz back-to-back transmission: send immediately as soon as previous packet finishes (~30-32 Hz)
  if (lora_idle) {
    lastTransmit = millis();
    telemetryPacket.version = 1;
    telemetryPacket.timestamp = millis();
    telemetryPacket.flags = 0;
    if (imuReady && imuHasEvent && millis() - lastImuEvent <= 2000) {
      telemetryPacket.flags |= 0x0001;
    }
    if (canReady) {
      telemetryPacket.flags |= 0x0002;
    }

    telemetryPacket.motorCount = 0;
    for (uint8_t i = 0; i < VescCanTWAI::MAX_MOTORS; ++i) {
      const bool active = canReady && vesc.motorIds[i] != 0xFF &&
                          millis() - vesc.motorLastSeenMs[i] <= 2000;
      telemetryPacket.motorIds[i] = active ? vesc.motorIds[i] : 0xFF;
      telemetryPacket.motorErpm[i] = active ? vesc.motorErpm[i] : 0;
      if (active) {
        ++telemetryPacket.motorCount;
      }
    }

    memcpy(txpacket, &telemetryPacket, sizeof(telemetryPacket));
    lora_idle = false;
    Radio.Send(txpacket, sizeof(telemetryPacket));
  }

  controlLEDs();
}

void controlLEDs() {
  if (millis() - lastLedUpdate < 50) {
    return;
  }
  lastLedUpdate = millis();

  leds[0] = CRGB::Green;
  leds[1] = (imuReady && imuHasEvent && millis() - lastImuEvent <= 2000)
                ? CRGB::Green
                : CRGB::Red;

  if (!lora_idle) {
    leds[2] = CRGB::Blue;
  } else if (txFailed) {
    leds[2] = CRGB::Red;
  } else if (txSucceeded && millis() - lastTxDone <= 1500) {
    leds[2] = CRGB::Green;
  } else {
    leds[2] = CRGB::Black;
  }

  const uint8_t found_motors = canReady ? vesc.activeMotorCount(millis(), 2000) : 0;
  if (!canReady || found_motors == 0) {
    leds[3] = CRGB::Red;
  } else if (found_motors < VescCanTWAI::MAX_MOTORS) {
    leds[3] = CRGB::Orange;
  } else {
    leds[3] = CRGB::Green;
  }
  FastLED.show();
}


void OnTxDone(void) {
  txFailed = false;
  txSucceeded = true;
  lastTxDone = millis();
  lora_idle = true;
}

void OnTxTimeout(void) {
  Radio.Sleep();
  txFailed = true;
  txSucceeded = false;
  lora_idle = true;
}




/* SD CARD HELPER FUNCTIONS */



void listDir(fs::FS &fs, const char * dirname, uint8_t levels){
    Serial.printf("Listing directory: %s\n", dirname);

    File root = fs.open(dirname);
    if(!root){
        Serial.println("Failed to open directory");
        return;
    }
    if(!root.isDirectory()){
        Serial.println("Not a directory");
        return;
    }

    File file = root.openNextFile();
    while(file){
        if(file.isDirectory()){
            Serial.print("  DIR : ");
            Serial.print (file.name());
            time_t t= file.getLastWrite();
            struct tm * tmstruct = localtime(&t);
            Serial.printf("  LAST WRITE: %d-%02d-%02d %02d:%02d:%02d\n",(tmstruct->tm_year)+1900,( tmstruct->tm_mon)+1, tmstruct->tm_mday,tmstruct->tm_hour , tmstruct->tm_min, tmstruct->tm_sec);
            if(levels){
                listDir(fs, file.name(), levels -1);
            }
        } else {
            Serial.print("  FILE: ");
            Serial.print(file.name());
            Serial.print("  SIZE: ");
            Serial.print(file.size());
            time_t t= file.getLastWrite();
            struct tm * tmstruct = localtime(&t);
            Serial.printf("  LAST WRITE: %d-%02d-%02d %02d:%02d:%02d\n",(tmstruct->tm_year)+1900,( tmstruct->tm_mon)+1, tmstruct->tm_mday,tmstruct->tm_hour , tmstruct->tm_min, tmstruct->tm_sec);
        }
        file = root.openNextFile();
    }
}

void createDir(fs::FS &fs, const char * path){
    Serial.printf("Creating Dir: %s\n", path);
    if(fs.mkdir(path)){
        Serial.println("Dir created");
    } else {
        Serial.println("mkdir failed");
    }
}

void removeDir(fs::FS &fs, const char * path){
    Serial.printf("Removing Dir: %s\n", path);
    if(fs.rmdir(path)){
        Serial.println("Dir removed");
    } else {
        Serial.println("rmdir failed");
    }
}

void readFile(fs::FS &fs, const char * path){
    Serial.printf("Reading file: %s\n", path);

    File file = fs.open(path);
    if(!file){
        Serial.println("Failed to open file for reading");
        return;
    }

    Serial.print("Read from file: ");
    while(file.available()){
        Serial.write(file.read());
    }
    file.close();
}

void writeFile(fs::FS &fs, const char * path, const char * message){
    Serial.printf("Writing file: %s\n", path);

    File file = fs.open(path, FILE_WRITE);
    if(!file){
        Serial.println("Failed to open file for writing");
        return;
    }
    if(file.print(message)){
        Serial.println("File written");
    } else {
        Serial.println("Write failed");
    }
    file.close();
}

void appendFile(fs::FS &fs, const char * path, const char * message){
    Serial.printf("Appending to file: %s\n", path);

    File file = fs.open(path, FILE_APPEND);
    if(!file){
        Serial.println("Failed to open file for appending");
        return;
    }
    if(file.print(message)){
        Serial.println("Message appended");
    } else {
        Serial.println("Append failed");
    }
    file.close();
}

void renameFile(fs::FS &fs, const char * path1, const char * path2){
    Serial.printf("Renaming file %s to %s\n", path1, path2);
    if (fs.rename(path1, path2)) {
        Serial.println("File renamed");
    } else {
        Serial.println("Rename failed");
    }
}

void deleteFile(fs::FS &fs, const char * path){
    Serial.printf("Deleting file: %s\n", path);
    if(fs.remove(path)){
        Serial.println("File deleted");
    } else {
        Serial.println("Delete failed");
    }
}