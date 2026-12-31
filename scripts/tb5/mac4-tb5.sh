#!/bin/sh
# LUDA TB5 point-to-point /30 aliases (docs/BUILD-PLAN.md link map). Additive; EXO link-local untouched. Idempotent.
for pair in en3:10.88.2.2 en5:10.88.4.2 en4:10.88.6.2; do
  ifc=${pair%%:*}; ip=${pair#*:}
  i=0; while ! /sbin/ifconfig $ifc >/dev/null 2>&1 && [ $i -lt 120 ]; do sleep 2; i=$((i+2)); done
  /sbin/ifconfig $ifc | grep -q "inet $ip " || /sbin/ifconfig $ifc inet $ip netmask 255.255.255.252 alias
done
