#!/bin/bash
# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Which process owns a TCP port - ONE answer for the kit, source it and call `port_pid <port>`.
#
# The kit asked this question in four places and got it wrong in three: loom-benchmark's `_lib.sh` (#20) found the server with
# `ss -ltnpH`, and serve.sh, llamacpp_server.sh and start_ui.sh each carried
#
#     listeners() { if command -v ss; then ss -ltnp | grep ":$port "; else netstat -ano -p tcp | grep LISTENING …; fi; }
#
# i.e. "no ss means Windows". The strixhalo image ships no iproute2 (`ss: command not found`), so the Windows branch ran on Linux
# and matched nothing: measured 2026-12-12, `python3 -m http.server` on :8803 listening, `netstat -ltnp` showing the row, and that
# `listeners()` returning empty. Downstream, `loom_down` never stopped Loom (engine#4087), serve.sh exited 3 "answered but is not
# owned" for a server it had started (#22), and the two scripts above would have called a busy port free.
#
# So probe the DIALECT, not the platform:
#   ss -ltnp                        row ends "pid=NNN,"                     (Linux, iproute2 present)
#   netstat -ltnp                   row ends "NNN/python3", says LISTEN     (Linux without iproute2 - our image)
#   netstat -ano -p tcp             row ends " NNN", says LISTENING         (Windows / Git Bash)
#   lsof -t -iTCP:<port> -sTCP:LISTEN                                       (last resort)
#
# A caller that wants the rows (to print them) uses `port_listeners <port>`; a caller that wants the owner uses `port_pid <port>`,
# which prints nothing when there is no listener - never a guess, and never a table.

# The listening rows for a port, in whichever dialect this platform speaks. Empty when nothing listens.
port_listeners() {   # <port>
    local port=$1
    if command -v ss >/dev/null 2>&1; then
        ss -ltnp 2>/dev/null | grep ":$port "
    elif netstat -ltnp >/dev/null 2>&1; then
        netstat -ltnp 2>/dev/null | tr -d '\r' | grep ":$port "
    else
        netstat -ano -p tcp 2>/dev/null | tr -d '\r' | grep LISTENING | grep ":$port "
    fi
}

# The pid listening on a port, or empty. Numeric or empty: a table, a "-" or an error message is not a pid.
port_pid() {   # <port>
    local port=$1 pid=""
    if command -v ss >/dev/null 2>&1; then
        pid=$(ss -ltnpH "sport = :$port" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
    fi
    if [ -z "$pid" ] && netstat -ltnp >/dev/null 2>&1; then
        pid=$(netstat -ltnp 2>/dev/null | tr -d '\r' |
              awk -v p=":$port" '$1 ~ /^tcp/ && $4 ~ p"$" && $6 == "LISTEN" { split($7, a, "/"); print a[1]; exit }')
    fi
    if [ -z "$pid" ] && command -v netstat >/dev/null 2>&1; then
        pid=$(netstat -ano -p tcp 2>/dev/null | tr -d '\r' |
              awk -v p=":$port" '$2 ~ p"$" && $4 == "LISTENING" { print $5; exit }')
    fi
    if [ -z "$pid" ] && command -v lsof >/dev/null 2>&1; then
        pid=$(lsof -t -iTCP:"$port" -sTCP:LISTEN 2>/dev/null | head -1)
    fi
    case "$pid" in ''|*[!0-9]*) pid="";; esac
    printf '%s' "$pid"
}
