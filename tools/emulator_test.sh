#!/usr/bin/env bash
# Runs inside reactivecircus/android-emulator-runner (see .github/workflows/emulator.yml).
# Installs the released APK, runs the in-app self-test (SelfTest.java, assets/selftest-*.js)
# and collects logcat + screenshots into out/.
set -u
OUT=out; mkdir -p $OUT
PKG=com.gerf.findit
D=/sdcard/Android/data/$PKG/files
shot() { adb exec-out screencap -p > "$OUT/$1.png" 2>/dev/null || true; }

echo "== device"
adb shell getprop ro.build.version.sdk
adb shell getprop ro.product.cpu.abilist
adb shell dumpsys webviewupdate | grep -iE "current webview|package:" | head -3 || true
adb shell cat /proc/meminfo | head -2

echo "== install"
adb install -r -g FindIt.apk || { echo "SELFTEST FAIL install"; exit 1; }
adb shell am start -W -n $PKG/.MainActivity >/dev/null
sleep 10
shot 0-first-start
adb shell am force-stop $PKG
adb push selftest.jpg $D/selftest.jpg && adb shell ls -l $D/

echo "== self-test"
adb logcat -c
adb shell am start -n $PKG/.MainActivity --ez findit.selftest true
start=$(date +%s); n=0
while true; do
  sleep 20; n=$((n+1))
  adb logcat -d -v brief -s FindItJS:* FindIt:* AndroidRuntime:E > $OUT/progress.txt 2>/dev/null
  grep -E "SELFTEST|E/FindIt|E/AndroidRuntime" $OUT/progress.txt | tail -n +$(( ${seen:-0} + 1 ))
  seen=$(grep -cE "SELFTEST|E/FindIt|E/AndroidRuntime" $OUT/progress.txt)
  [ $((n % 6)) -eq 0 ] && shot "progress-$n"
  if grep -q "SELFTEST END" $OUT/progress.txt; then echo "== finished"; break; fi
  if grep -q "FATAL EXCEPTION" $OUT/progress.txt; then echo "== app crashed"; break; fi
  if [ $(( $(date +%s) - start )) -gt 3000 ]; then echo "== timed out"; break; fi
done
shot 9-end
adb logcat -d -v threadtime > $OUT/logcat.txt
echo "== FindIt / ORT / crash lines"
grep -E " (FindIt|FindItJS|AndroidRuntime|onnxruntime|DEBUG|libc)\b|FATAL|ORT" $OUT/logcat.txt | grep -v "SELFTEST wait" | tail -300
# The emulator's software-rendered camera is slow under ARM translation: in the first
# phase one analysed frame with no errors is enough (the model-switch phases need two each).
grep "SELFTEST FAIL" $OUT/logcat.txt | grep -vE "camera frames analysed: [1-9][0-9]*, errors: 0" > $OUT/fails.txt
if [ -s $OUT/fails.txt ] || grep -q "FATAL EXCEPTION" $OUT/logcat.txt || ! grep -q "SELFTEST END live" $OUT/logcat.txt; then
  echo "SELF-TEST FAILED"; exit 1
fi
echo "SELF-TEST PASSED"
