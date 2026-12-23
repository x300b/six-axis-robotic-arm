// ESP32 + PCA9685 serial-controlled six-axis prototype.
#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
Adafruit_PWMServoDriver pwm(0x40);
int angles[6] = {90,90,90,90,90,90};
const int lowPulse = 150, highPulse = 600;
void writeJoint(int joint, int angle) {
  pwm.setPWM(joint, 0, map(angle, 0, 180, lowPulse, highPulse));
}
void setup() {
  Serial.begin(115200);
  Wire.begin(22, 23);
  pwm.begin();
  pwm.setPWMFreq(50);
  for(int i=0;i<6;i++) writeJoint(i, angles[i]);
}
void loop() {
  if (!Serial.available()) return;
  String line = Serial.readStringUntil('\n');
  int target[6]; char tail;
  if (sscanf(line.c_str(), "MOVE %d %d %d %d %d %d %c",
      &target[0], &target[1], &target[2], &target[3], &target[4], &target[5], &tail) != 6) {
    Serial.println("ERR format"); return;
  }
  for(int i=0;i<6;i++) if(target[i]<0 || target[i]>180) {
    Serial.println("ERR angle"); return;
  }
  bool moving = true;
  while(moving) {
    moving = false;
    for(int i=0;i<6;i++) {
      if(angles[i] == target[i]) continue;
      angles[i] += target[i] > angles[i] ? 1 : -1;
      writeJoint(i, angles[i]); moving = true;
    }
    delay(15);
  }
  Serial.println("OK");
}

