/*
 * SuryaGrid Bhubaneswar — ESP32 Preventive DERMS Hardware-in-the-Loop (HIL) Demo Node
 *
 * ENGINEERING BOUNDARY:
 * - Primary 33/11 kV transformer/feeder breaker protection stays strictly on hardware
 *   ANSI 59/27 numerical protection relays (20-50 ms). This ESP32 NEVER trips a primary breaker.
 * - This node simulates 3 preventive DERMS actuators driven over MQTT:
 *     GPIO 25 -> BESS Charge/Discharge Relay / LED (Tier 1+)
 *     GPIO 26 -> Smart Inverter Curtailment Relay / LED (Tier 2+)
 *     GPIO 27 -> OLTC Tap-Down Actuator Relay / LED (Tier 2/3)
 *     GPIO 14 -> Watchdog Failsafe LED (ON if heartbeat missing > 60 seconds)
 *
 * Libraries required in Arduino IDE:
 *   - PubSubClient (by Nick O'Leary)
 *   - ArduinoJson  (by Benoit Blanchon, v7+)
 */

#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

// ---- Configure for your local hackathon Wi-Fi & MQTT Broker ----
const char* WIFI_SSID     = "YOUR_WIFI_SSID";
const char* WIFI_PASS     = "YOUR_WIFI_PASSWORD";
const char* MQTT_BROKER   = "broker.hivemq.com";   // Or local Mosquitto IP (e.g. 192.168.1.50)
const int   MQTT_PORT     = 1883;
const char* MQTT_TOPIC    = "suryagrid/bbsr/patia/derms/cmd";

// ---- Preventive Actuator GPIO Pins ----
const int PIN_BESS_RELAY     = 25;
const int PIN_CURTAIL_RELAY  = 26;
const int PIN_OLTC_RELAY     = 27;
const int PIN_FAILSAFE_LED   = 14;

// ---- 60-Second Failsafe Watchdog ----
const unsigned long WATCHDOG_TIMEOUT_MS = 60000UL;
unsigned long lastHeartbeatMs = 0;
bool failsafeActive = false;

WiFiClient espClient;
PubSubClient mqtt(espClient);

void revertToLocalAutonomousFailsafe() {
  digitalWrite(PIN_BESS_RELAY, LOW);
  digitalWrite(PIN_CURTAIL_RELAY, LOW);
  digitalWrite(PIN_OLTC_RELAY, LOW);
  digitalWrite(PIN_FAILSAFE_LED, HIGH);
  if (!failsafeActive) {
    Serial.println("[WATCHDOG] >60s heartbeat timeout! Reverted to local autonomous IEEE 1547 droop.");
    failsafeActive = true;
  }
}

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  StaticJsonDocument<512> doc;
  DeserializationError err = deserializeJson(doc, payload, length);
  if (err) {
    Serial.print("[MQTT] JSON parse error: ");
    Serial.println(err.c_str());
    return;
  }

  lastHeartbeatMs = millis();

  bool failsafeCmd   = doc["failsafe_revert"] | false;
  float wmaxPct      = doc["inverter_wmax_pct"] | 100.0;
  float bessCmdKw    = doc["bess_cmd_kw"] | 0.0;
  int oltcTargetTap  = doc["oltc_target_tap"] | 0;
  int tier           = doc["tier"] | 0;

  if (failsafeCmd) {
    revertToLocalAutonomousFailsafe();
    return;
  }

  failsafeActive = false;
  digitalWrite(PIN_FAILSAFE_LED, LOW);

  // Actuate preventive DERMS outputs (never primary breaker trip)
  digitalWrite(PIN_BESS_RELAY,    (fabs(bessCmdKw) > 1.0) ? HIGH : LOW);
  digitalWrite(PIN_CURTAIL_RELAY, (wmaxPct < 99.5)        ? HIGH : LOW);
  digitalWrite(PIN_OLTC_RELAY,    (oltcTargetTap != 0)    ? HIGH : LOW);

  Serial.printf(
    "[DERMS ACK] Tier=%d | WMax=%.1f%% | BESS=%.1fkW | OLTC_Tap=%d\n",
    tier, wmaxPct, bessCmdKw, oltcTargetTap
  );
}

void ensureMqttConnected() {
  while (!mqtt.connected()) {
    String clientId = "SuryaGrid-ESP32-" + String((uint32_t)ESP.getEfuseMac(), HEX);
    if (mqtt.connect(clientId.c_str())) {
      mqtt.subscribe(MQTT_TOPIC, 1);
      Serial.print("[MQTT] Subscribed to ");
      Serial.println(MQTT_TOPIC);
    } else {
      delay(2000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(PIN_BESS_RELAY, OUTPUT);
  pinMode(PIN_CURTAIL_RELAY, OUTPUT);
  pinMode(PIN_OLTC_RELAY, OUTPUT);
  pinMode(PIN_FAILSAFE_LED, OUTPUT);

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(400);
    Serial.print(".");
  }
  Serial.println("\n[WIFI] Connected.");

  mqtt.setServer(MQTT_BROKER, MQTT_PORT);
  mqtt.setCallback(onMqttMessage);
  lastHeartbeatMs = millis();
}

void loop() {
  if (!mqtt.connected()) {
    ensureMqttConnected();
  }
  mqtt.loop();

  if (millis() - lastHeartbeatMs > WATCHDOG_TIMEOUT_MS) {
    revertToLocalAutonomousFailsafe();
  }
}
