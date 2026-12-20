#!/bin/sh
# Remove the server from the Dot: DOT=<address> HA=<address> dot/rollback.sh
# Then delete its Wyoming entry in Home Assistant.
: "${DOT:?set DOT to the address of the Dot}" "${HA:?set HA to the Home Assistant address}"
# HA goes into a root shell on the Dot, so only an IPv4 address is accepted.
case "$HA" in *[!0-9.]*) echo "HA must be an IPv4 address" >&2 && exit 1 ;; esac
# $HA is meant to expand here, not on the Dot.
# shellcheck disable=SC2029
ssh "root@$DOT" "rm -f /data/techo5-linux/rc.local
kill \$(cat /run/phonon-run.pid) 2>/dev/null
killall ptts-openai-server
iptables-legacy -D INPUT -p tcp -s $HA --dport 10200 -j ACCEPT
rm -rf /data/techo5-linux/phonon"
