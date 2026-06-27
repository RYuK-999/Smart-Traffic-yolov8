#include <ESP8266WiFi.h>
#include <WiFiClientSecure.h>
#include <ESP8266HTTPClient.h>

const char* ssid = "vivo Y28e 5G";
const char* password = "Ap@160306";

String projectId = "smart-faculty-dashboard";
String documentId = "dr_kabilan";

int reedPin = D1;

int lastState = -1;

void setup() {

Serial.begin(115200);

pinMode(reedPin, INPUT_PULLUP);

WiFi.begin(ssid, password);

Serial.print("Connecting WiFi");

while (WiFi.status() != WL_CONNECTED) {
delay(500);
Serial.print(".");
}

Serial.println("\nWiFi Connected!");

}

void loop() {

int state = digitalRead(reedPin);

if(state != lastState){

lastState = state;

if(state == 0){
Serial.println("Door Locked → Not Available");
sendUpdate("not_available");
}

else{
Serial.println("Door Unlocked → Available");
sendUpdate("available");
}

}

delay(300);

}

void sendUpdate(String status){

if(WiFi.status()==WL_CONNECTED){

WiFiClientSecure client;
client.setInsecure();   // bypass SSL certificate

HTTPClient http;

String url =
"https://firestore.googleapis.com/v1/projects/" +
projectId +
"/databases/(default)/documents/faculty/" +
documentId +
"?updateMask.fieldPaths=status";

http.begin(client, url);

http.addHeader("Content-Type", "application/json");

String body =
"{\"fields\":{\"status\":{\"stringValue\":\"" + status + "\"}}}";

int code = http.PATCH(body);

Serial.print("Firebase Response: ");
Serial.println(code);

http.end();

}

}