/*
  ESP32 hand bridge (USB + TCP)
  -----------------------------
  Text protocol examples:
    HAND STATUS
    WHOAMI
    SERVO 90
    SERVO LEFT 45
    SERVO RIGHT 120
    SERVO BOTH 80

  Response contract:
    - OK ... on success
    - ERR ... on failure
*/

#include <Arduino.h>
#include <WiFi.h>

#if __has_include(<ESP32Servo.h>)
#include <ESP32Servo.h>
#define MYSETUP_SERVO_BACKEND "ESP32Servo"
#elif __has_include(<Servo.h>)
#include <Servo.h>
#define MYSETUP_SERVO_BACKEND "Servo"
#else
// Fallback (no external Servo library): use native LEDC PWM.
// This keeps firmware flashable on fresh ESP32 setups.
#ifndef MYSETUP_FALLBACK_SERVO_FREQ
#define MYSETUP_FALLBACK_SERVO_FREQ 50
#endif
#ifndef MYSETUP_FALLBACK_SERVO_RES_BITS
#define MYSETUP_FALLBACK_SERVO_RES_BITS 16
#endif

class Servo {
public:
  Servo() : pin_(-1), minUs_(500), maxUs_(2500), attached_(false) {}

  int attach(int pin, int minUs = 500, int maxUs = 2500) {
    if (pin < 0) {
      return 0;
    }
    pin_ = pin;
    minUs_ = minUs;
    maxUs_ = maxUs;
    attached_ = ledcAttach((uint8_t)pin_, MYSETUP_FALLBACK_SERVO_FREQ, MYSETUP_FALLBACK_SERVO_RES_BITS);
    return attached_ ? 1 : 0;
  }

  void write(int angle) {
    if (!attached_) {
      return;
    }
    int clamped = angle;
    if (clamped < 0) {
      clamped = 0;
    } else if (clamped > 180) {
      clamped = 180;
    }
    const int us = minUs_ + ((maxUs_ - minUs_) * clamped) / 180;
    writeMicroseconds(us);
  }

  void writeMicroseconds(int us) {
    if (!attached_) {
      return;
    }
    int clamped = us;
    if (clamped < minUs_) {
      clamped = minUs_;
    } else if (clamped > maxUs_) {
      clamped = maxUs_;
    }
    const uint32_t maxDuty = (1UL << MYSETUP_FALLBACK_SERVO_RES_BITS) - 1UL;
    const uint32_t duty = (uint32_t)(((uint64_t)clamped * maxDuty * MYSETUP_FALLBACK_SERVO_FREQ) / 1000000ULL);
    ledcWrite((uint8_t)pin_, duty);
  }

private:
  int pin_;
  int minUs_;
  int maxUs_;
  bool attached_;
};

#define MYSETUP_SERVO_BACKEND "LEDC fallback"
#endif

#ifndef LEFT_SERVO_PIN
#define LEFT_SERVO_PIN 18
#endif

#ifndef RIGHT_SERVO_PIN
#define RIGHT_SERVO_PIN 19
#endif

#ifndef LEFT_HAND_AVAILABLE
#define LEFT_HAND_AVAILABLE 1
#endif

#ifndef RIGHT_HAND_AVAILABLE
#define RIGHT_HAND_AVAILABLE 1
#endif

#ifndef USB_SERIAL_BAUD
#define USB_SERIAL_BAUD 115200
#endif

#ifndef BRIDGE_PASSTHROUGH_ENABLED
#define BRIDGE_PASSTHROUGH_ENABLED 1
#endif

#if defined(CONFIG_IDF_TARGET_ESP32S3)
// Force fixed S3 bridge pins in firmware to avoid ambiguous runtime config.
// Physical wiring required: Waveshare GND <-> ESP32 GND.
#ifdef BRIDGE_BUS_UART_INDEX
#undef BRIDGE_BUS_UART_INDEX
#endif
#define BRIDGE_BUS_UART_INDEX 1
#ifdef BRIDGE_BUS_RX_PIN
#undef BRIDGE_BUS_RX_PIN
#endif
#define BRIDGE_BUS_RX_PIN 44
#ifdef BRIDGE_BUS_TX_PIN
#undef BRIDGE_BUS_TX_PIN
#endif
#define BRIDGE_BUS_TX_PIN 43
#ifdef BRIDGE_BUS_ALT_ENABLED
#undef BRIDGE_BUS_ALT_ENABLED
#endif
#define BRIDGE_BUS_ALT_ENABLED 0
#ifdef BRIDGE_BUS_ALT_UART_INDEX
#undef BRIDGE_BUS_ALT_UART_INDEX
#endif
#define BRIDGE_BUS_ALT_UART_INDEX 2
#ifdef BRIDGE_BUS_ALT_RX_PIN
#undef BRIDGE_BUS_ALT_RX_PIN
#endif
#define BRIDGE_BUS_ALT_RX_PIN -1
#ifdef BRIDGE_BUS_ALT_TX_PIN
#undef BRIDGE_BUS_ALT_TX_PIN
#endif
#define BRIDGE_BUS_ALT_TX_PIN -1
#else
#ifndef BRIDGE_BUS_UART_INDEX
#define BRIDGE_BUS_UART_INDEX 1
#endif
#ifndef BRIDGE_BUS_RX_PIN
#define BRIDGE_BUS_RX_PIN 16
#endif

#ifndef BRIDGE_BUS_TX_PIN
#define BRIDGE_BUS_TX_PIN 17
#endif
#ifndef BRIDGE_BUS_ALT_ENABLED
#define BRIDGE_BUS_ALT_ENABLED 0
#endif
#ifndef BRIDGE_BUS_ALT_UART_INDEX
#define BRIDGE_BUS_ALT_UART_INDEX 2
#endif
#ifndef BRIDGE_BUS_ALT_RX_PIN
#define BRIDGE_BUS_ALT_RX_PIN -1
#endif
#ifndef BRIDGE_BUS_ALT_TX_PIN
#define BRIDGE_BUS_ALT_TX_PIN -1
#endif
#endif

#ifndef BRIDGE_BUS_BAUD
#define BRIDGE_BUS_BAUD 1000000
#endif

#ifndef BRIDGE_USB_TEXT_PROTOCOL
#define BRIDGE_USB_TEXT_PROTOCOL 0
#endif

#ifndef SERVO_MIN_US
#define SERVO_MIN_US 500
#endif

#ifndef SERVO_MAX_US
#define SERVO_MAX_US 2500
#endif

#ifndef WIFI_SSID
#define WIFI_SSID ""
#endif

#ifndef WIFI_PASSWORD
#define WIFI_PASSWORD ""
#endif

#ifndef TCP_PORT
#define TCP_PORT 7777
#endif

#ifndef WIFI_CONNECT_TIMEOUT_MS
#define WIFI_CONNECT_TIMEOUT_MS 12000
#endif

static const bool kLeftAvailable = (LEFT_HAND_AVAILABLE != 0) && (LEFT_SERVO_PIN >= 0);
static const bool kRightAvailable = (RIGHT_HAND_AVAILABLE != 0) && (RIGHT_SERVO_PIN >= 0);
static const bool kBusEnabled = (BRIDGE_PASSTHROUGH_ENABLED != 0) && (BRIDGE_BUS_RX_PIN >= 0) && (BRIDGE_BUS_TX_PIN >= 0) && (BRIDGE_BUS_BAUD > 0);
#if (BRIDGE_BUS_ALT_ENABLED != 0) && (BRIDGE_BUS_ALT_UART_INDEX != BRIDGE_BUS_UART_INDEX)
#define BRIDGE_BUS_ALT_COMPILED 1
#else
#define BRIDGE_BUS_ALT_COMPILED 0
#endif
static const bool kAltBusEnabled = (BRIDGE_BUS_ALT_COMPILED != 0) && (BRIDGE_PASSTHROUGH_ENABLED != 0) && (BRIDGE_BUS_ALT_RX_PIN >= 0) && (BRIDGE_BUS_ALT_TX_PIN >= 0) && (BRIDGE_BUS_BAUD > 0);

Servo leftServo;
Servo rightServo;

WiFiServer tcpServer(TCP_PORT);
WiFiClient tcpClient;

String serialLineBuffer;
String tcpLineBuffer;

float leftAngle = 90.0f;
float rightAngle = 90.0f;
bool wifiReady = false;

#if BRIDGE_BUS_UART_INDEX == 2
HardwareSerial busUart(2);
#else
HardwareSerial busUart(1);
#endif

#if BRIDGE_BUS_ALT_COMPILED != 0
#if BRIDGE_BUS_ALT_UART_INDEX == 2
HardwareSerial busUartAlt(2);
#else
HardwareSerial busUartAlt(1);
#endif
#endif

static float clampAngle(float angle) {
  if (angle < 0.0f) {
    return 0.0f;
  }
  if (angle > 180.0f) {
    return 180.0f;
  }
  return angle;
}

static bool parseFloatStrict(const String &token, float *outValue) {
  if (!outValue) {
    return false;
  }
  String tmp = token;
  tmp.trim();
  if (tmp.length() == 0 || tmp.length() > 32) {
    return false;
  }

  char buf[33];
  tmp.toCharArray(buf, sizeof(buf));
  char *endPtr = nullptr;
  float value = strtof(buf, &endPtr);
  if (endPtr == buf || *endPtr != '\0') {
    return false;
  }
  *outValue = value;
  return true;
}

static String defaultHandLabel() {
  // Intentional: on dual setup we keep explicit "right" label to stay compatible
  // with older firmware strings; backend infers BOTH from Probe IDs.
  if (kLeftAvailable && kRightAvailable) {
    return "right";
  }
  if (kLeftAvailable) {
    return "left";
  }
  if (kRightAvailable) {
    return "right";
  }
  return "unknown";
}

static String probeIdsLine() {
  if (kLeftAvailable && kRightAvailable) {
    return "1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16";
  }
  if (kLeftAvailable) {
    return "1, 2, 3, 4, 5, 6, 7, 8";
  }
  if (kRightAvailable) {
    return "9, 10, 11, 12, 13, 14, 15, 16";
  }
  return "";
}

static void writeServoTarget(const String &target, float angle, Print &out) {
  const float clamped = clampAngle(angle);

  if (target == "LEFT") {
    if (!kLeftAvailable) {
      out.println("ERR hand not available");
      return;
    }
    leftAngle = clamped;
    leftServo.write((int)leftAngle);
    out.printf("OK SERVO LEFT %.1f\n", leftAngle);
    return;
  }

  if (target == "RIGHT") {
    if (!kRightAvailable) {
      out.println("ERR hand not available");
      return;
    }
    rightAngle = clamped;
    rightServo.write((int)rightAngle);
    out.printf("OK SERVO RIGHT %.1f\n", rightAngle);
    return;
  }

  if (target == "BOTH") {
    if (!kLeftAvailable || !kRightAvailable) {
      out.println("ERR hand not available");
      return;
    }
    leftAngle = clamped;
    rightAngle = clamped;
    leftServo.write((int)leftAngle);
    rightServo.write((int)rightAngle);
    out.printf("OK SERVO BOTH %.1f\n", clamped);
    return;
  }

  out.println("ERR unknown hand target");
}

static void emitHandStatus(Print &out) {
  const String label = defaultHandLabel();
  const String ids = probeIdsLine();

  out.println("Connected");
  out.printf("Hand: %s\n", label.c_str());
  out.println("USB-UART bridge");
  if (kBusEnabled) {
    out.printf("Bridge BUS UART%d RX=%d TX=%d BAUD=%d\n", BRIDGE_BUS_UART_INDEX, BRIDGE_BUS_RX_PIN, BRIDGE_BUS_TX_PIN, BRIDGE_BUS_BAUD);
    if (kAltBusEnabled) {
      out.printf("Bridge BUS ALT UART%d RX=%d TX=%d BAUD=%d\n", BRIDGE_BUS_ALT_UART_INDEX, BRIDGE_BUS_ALT_RX_PIN, BRIDGE_BUS_ALT_TX_PIN, BRIDGE_BUS_BAUD);
    }
  } else {
    out.println("Bridge BUS disabled");
  }
  out.println("Probe IDs");
  if (ids.length() > 0) {
    out.println(ids);
  }
  out.printf("OK HAND %s\n", label.c_str());
}

static void handleCommand(const String &raw, Print &out) {
  String cmd = raw;
  cmd.trim();
  if (cmd.length() == 0) {
    return;
  }

  String upper = cmd;
  upper.toUpperCase();

  if (upper == "HAND STATUS" || upper == "WHOAMI") {
    emitHandStatus(out);
    return;
  }

  if (upper.startsWith("SERVO")) {
    int firstSpace = cmd.indexOf(' ');
    if (firstSpace < 0) {
      out.println("ERR missing angle");
      return;
    }

    String tail = cmd.substring(firstSpace + 1);
    tail.trim();
    if (tail.length() == 0) {
      out.println("ERR missing angle");
      return;
    }

    String target = "BOTH";
    String angleToken = tail;

    int secondSpace = tail.indexOf(' ');
    if (secondSpace > 0) {
      String maybeTarget = tail.substring(0, secondSpace);
      maybeTarget.trim();
      maybeTarget.toUpperCase();
      if (maybeTarget == "LEFT" || maybeTarget == "RIGHT" || maybeTarget == "BOTH") {
        target = maybeTarget;
        angleToken = tail.substring(secondSpace + 1);
      }
    }

    float angle = 0.0f;
    if (!parseFloatStrict(angleToken, &angle)) {
      out.println("ERR invalid angle");
      return;
    }
    writeServoTarget(target, angle, out);
    return;
  }

  out.println("ERR unknown command");
}

static void processStream(Stream &in, Print &out, String &buffer) {
  while (in.available() > 0) {
    char c = (char)in.read();
    if (c == '\n' || c == '\r') {
      if (buffer.length() > 0) {
        handleCommand(buffer, out);
        buffer = "";
      }
      continue;
    }

    if (buffer.length() < 128) {
      buffer += c;
    } else {
      // Overflow protection for malformed input.
      buffer = "";
      out.println("ERR command too long");
    }
  }
}

static void forwardUsbToBus() {
  if (!kBusEnabled) {
    return;
  }
  while (Serial.available() > 0) {
    const int b = Serial.read();
    if (b < 0) {
      break;
    }
    busUart.write((uint8_t)b);
#if BRIDGE_BUS_ALT_COMPILED != 0
    if (kAltBusEnabled) {
      busUartAlt.write((uint8_t)b);
    }
#endif
  }
}

static void forwardBusToUsb() {
  if (!kBusEnabled) {
    return;
  }
  while (busUart.available() > 0) {
    const int b = busUart.read();
    if (b < 0) {
      break;
    }
    Serial.write((uint8_t)b);
  }
#if BRIDGE_BUS_ALT_COMPILED != 0
  if (kAltBusEnabled) {
    while (busUartAlt.available() > 0) {
      const int b = busUartAlt.read();
      if (b < 0) {
        break;
      }
      Serial.write((uint8_t)b);
    }
  }
#endif
}

void setup() {
  Serial.begin(USB_SERIAL_BAUD);
  delay(50);

  if (kBusEnabled) {
    busUart.begin(BRIDGE_BUS_BAUD, SERIAL_8N1, BRIDGE_BUS_RX_PIN, BRIDGE_BUS_TX_PIN);
    delay(5);
  }
#if BRIDGE_BUS_ALT_COMPILED != 0
  if (kAltBusEnabled) {
    busUartAlt.begin(BRIDGE_BUS_BAUD, SERIAL_8N1, BRIDGE_BUS_ALT_RX_PIN, BRIDGE_BUS_ALT_TX_PIN);
    delay(5);
  }
#endif

  if (kLeftAvailable) {
    leftServo.attach(LEFT_SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);
    leftServo.write((int)leftAngle);
  }
  if (kRightAvailable) {
    rightServo.attach(RIGHT_SERVO_PIN, SERVO_MIN_US, SERVO_MAX_US);
    rightServo.write((int)rightAngle);
  }

  if (strlen(WIFI_SSID) > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    const unsigned long t0 = millis();
    while (WiFi.status() != WL_CONNECTED && (millis() - t0) < WIFI_CONNECT_TIMEOUT_MS) {
      delay(120);
    }
    if (WiFi.status() == WL_CONNECTED) {
      tcpServer.begin();
      tcpServer.setNoDelay(true);
      wifiReady = true;
    }
  }
}

void loop() {
  // In passthrough mode, USB serial is reserved for raw Feetech bus packets
  // (rustypot/host scan/control). Text protocol stays available over TCP.
  if (kBusEnabled) {
    forwardUsbToBus();
    forwardBusToUsb();
  } else if (BRIDGE_USB_TEXT_PROTOCOL != 0) {
    processStream(Serial, Serial, serialLineBuffer);
  }

  if (!wifiReady) {
    return;
  }

  if (!tcpClient || !tcpClient.connected()) {
    WiFiClient incoming = tcpServer.available();
    if (incoming) {
      if (tcpClient) {
        tcpClient.stop();
      }
      tcpClient = incoming;
      tcpClient.setNoDelay(true);
      tcpLineBuffer = "";
    }
  }

  if (tcpClient && tcpClient.connected()) {
    processStream(tcpClient, tcpClient, tcpLineBuffer);
  }
}
