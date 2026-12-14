#pragma once

// All Wi-Fi and Firebase credentials for every sketch and for the Python tools (pai/config.py).
// credentials.h is gitignored; copy credentials.example.h to credentials.h and fill it in.

// Wi-Fi network the ESP32 joins to reach Firebase
const char *WIFI_SSID = "YOUR_WIFI_SSID";
const char *WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

// Firebase project (Project settings -> General -> Web API key; Realtime Database URL)
const char *FIREBASE_API_KEY = "YOUR_WEB_API_KEY";
const char *FIREBASE_DATABASE_URL = "https://YOUR_PROJECT-default-rtdb.REGION.firebasedatabase.app"; // no trailing slash
const char *FIREBASE_USER_EMAIL = "YOUR_FIREBASE_USER_EMAIL";
const char *FIREBASE_USER_PASSWORD = "YOUR_FIREBASE_USER_PASSWORD";

// Legacy database secret (unused by current sketches)
const char *FIREBASE_AUTH_TOKEN = "YOUR_FIREBASE_AUTH_TOKEN";
