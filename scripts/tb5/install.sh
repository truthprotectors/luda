set -e
mkdir -p /usr/local/sbin
install -m 755 -o root -g wheel /tmp/luda-tb5.sh /usr/local/sbin/luda-tb5.sh
install -m 644 -o root -g wheel /tmp/luda-tb5.plist /Library/LaunchDaemons/com.luda.tb5.plist
launchctl bootout system/com.luda.tb5 2>/dev/null || true
launchctl bootstrap system /Library/LaunchDaemons/com.luda.tb5.plist
sleep 2; launchctl print system/com.luda.tb5 | grep -E "state|last exit" | head -2
for i in en2 en3 en4 en5; do ifconfig $i 2>/dev/null | grep -o "inet 10\.88\.[0-9.]*" | sed "s/^/$i /"; done
