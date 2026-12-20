#!/bin/sh
# Phonon 13M TTS on the Dot: Wyoming on :10200 for Home Assistant on the Home Assistant host only, HTTP on loopback.
# Lowest CPU priority, and first to be killed if memory runs out, so echod is never starved.
#
# Supervision: every 30 s, check that the child this script started is alive and runs with the
# production flags, and restart it if not. A stray second server therefore cannot stand in for
# it, though one holding the ports makes the restart fail, once per loop, in the log.
# The log is appended to and capped at LOG_MAX_KB, with one older copy kept as $LOG.1.
P=/data/techo5-linux/phonon
# The only host let in on port 10200.
HA=${HA:-$(cat $P/ha-address)}
[ -n "$HA" ] || {
	echo "no Home Assistant address: set HA or write $P/ha-address" >&2
	exit 1
}
LOG=/tmp/phonon.log
# Size cap (KB) for $LOG; rotation keeps one generation ($LOG.1).
LOG_MAX_KB=${LOG_MAX_KB:-1024}
echo $$ >/run/phonon-run.pid
SRV_PID=""
parity_ok() {
	# $1 = pid: alive AND running the production parity vector?
	[ -n "$1" ] || return 1
	kill -0 "$1" 2>/dev/null || return 1
	CL=$(tr '\0' ' ' </proc/"$1"/cmdline 2>/dev/null) || return 1
	# An empty cmdline means a zombie (kill -0 still succeeds) or a gone proc: not parity.
	[ -n "$CL" ] || return 1
	case "$CL" in
	*"--quant q8_0"*"--wyoming-addr"* | *"--wyoming-addr"*"--quant q8_0"*) return 0 ;;
	*) return 1 ;;
	esac
}
while :; do
	iptables-legacy -C INPUT -p tcp -s "$HA" --dport 10200 -j ACCEPT 2>/dev/null ||
		iptables-legacy -A INPUT -p tcp -s "$HA" --dport 10200 -j ACCEPT
	# Capped rotation, checked every loop: copy to $LOG.1 (one generation, overwritten),
	# then truncate in place. The running server's O_APPEND fd keeps pointing at the same
	# inode, so its next append lands at offset 0 of the fresh file — no restart needed.
	if [ -f "$LOG" ]; then
		SZ=$(wc -c <"$LOG" 2>/dev/null | tr -dc 0-9)
		[ -n "$SZ" ] || SZ=0
		if [ "$SZ" -ge $((LOG_MAX_KB * 1024)) ]; then
			cp "$LOG" "$LOG.1" 2>/dev/null && : >"$LOG"
		fi
	fi
	if parity_ok "$SRV_PID"; then
		: # healthy
	else
		if [ -n "$SRV_PID" ]; then
			if kill -0 "$SRV_PID" 2>/dev/null && [ -s "/proc/$SRV_PID/cmdline" ]; then
				# Alive with a real cmdline but failed the parity check: never mask it.
				# Log what it is, then respawn (a port-holder here makes the respawn
				# crash-loop loudly with evidence instead of failing silently).
				echo "$(date -u +%FT%TZ) RESTART reason=non-parity-instance-alive pid=$SRV_PID cmd=$(tr '\0' ' ' </proc/$SRV_PID/cmdline 2>/dev/null)" >>"$LOG"
			else
				# Death (or zombie child): reap for the exit status, then record evidence.
				wait "$SRV_PID" 2>/dev/null
				RC=$?
				echo "$(date -u +%FT%TZ) RESTART reason=death prev-exit=$RC" >>"$LOG"
				# Kernel-side prev-exit evidence where available (OOM arm of the restart drill).
				dmesg 2>/dev/null | grep -i -e oom -e "killed process" | tail -2 >>"$LOG"
			fi
		fi
		SRV_PID=""
		(
			echo 1000 >/proc/self/oom_score_adj
			XN_SPIN_BUDGET=0 RAYON_NUM_THREADS=3 exec nice -n 19 $P/ptts-openai-server --addr 127.0.0.1:8880 \
				--wyoming-addr 0.0.0.0:10200 --model $P/model --voice-catalog '' --lang en --quant q8_0
		) >>"$LOG" 2>&1 </dev/null &
		SRV_PID=$!
	fi
	sleep 30
done
