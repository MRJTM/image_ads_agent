#!/bin/bash
# spark-sql against the SG Hive catalog from the MLX devbox (local driver).
# usage: sparksql.sh <sql_file> <out_log>
# - SPARK_CONF_FOR_LAS=conf-sg: the devbox consul dc is maliva -> default conf-va, but the label table lives in SG.
# - SPARK_LOCAL_IP=<pod ipv6>: /etc/hosts only has an IPv6 entry for the hostname; without this the JVM
#   intermittently fails InetAddress.getLocalHost (Inet4AddressImpl) or binds 127.0.0.1 and then cannot reach
#   the IPv6-only HDFS/metastore ("Protocol family unavailable").
# - HIVE_PRE_SQL: optional statements prepended to every query (e.g. the sanctioned region declaration once the
#   owner provides it). Nothing is declared by default.
set -u
SQL_FILE=$1; OUT=$2
export SPARK_CONF_FOR_LAS=conf-sg
export _JAVA_OPTIONS="-Djava.net.preferIPv4Stack=false -Djava.net.preferIPv6Addresses=true -Dio.netty.transport.noNative=true"
export SPARK_LOCAL_IP=$(getent hosts "$(hostname)" | awk '{print $1}' | head -1)
SQL="${HIVE_PRE_SQL:-}$(cat "$SQL_FILE")"
# DOAS_ROW=1: run spark-sql under a GDPR token minted by `doas -p <psm> -e row` (owner-approved ROW/non-EU
# declaration for the EU Clover check; needs a prior SSO device-flow login). Token stays in the child env only.
PRE=()
if [ "${DOAS_ROW:-0}" = "1" ] && [ -z "${SEC_TOKEN_STRING:-}" ]; then
  # (if the caller already exported SEC_TOKEN_STRING -- minted once per stream, valid ~24h -- reuse it; the SSO
  #  device session behind doas lapses after ~1h, so minting per chunk needs repeated owner logins)
  # doas talks to sso.bytedance.com through the DAC TLS proxy: needs the proxy root CA (see tmp/mlxenv.sh)
  export SSL_CERT_FILE=/mnt/bn/genai-global-apply-ml/zhijie/code/algo/image_ads_agent/tmp/certs/ca-bundle-dac.crt
  # DOAS_PSM empty (default) = user identity token (the owner's account lacks zti.doas.token on the merlin PSM).
  # Token is kept in this process env only (SEC_TOKEN_STRING), never written to disk.
  DO=(/workspace/doas -e row --login-type deviceflow --login-display-mode browser --no-interaction --print-env)
  [ -n "${DOAS_PSM:-}" ] && DO=(/workspace/doas -p "$DOAS_PSM" -e row --login-type deviceflow --login-display-mode browser --no-interaction --print-env)
  TOK=$("${DO[@]}" 2>/dev/null | grep -o -E 'eyJ[A-Za-z0-9._-]+' | tail -1)
  [ -n "$TOK" ] || { echo "[sparksql] doas row token unavailable (login needed?)" >&2; exit 3; }
  export SEC_TOKEN_STRING="$TOK"; unset TOK
fi
for i in 1 2 3; do
  nice -n 19 "${PRE[@]}" /opt/tiger/spark_deploy/spark-3.2/spark-stable/bin/spark-sql \
    --master "local[${SPARK_CORES:-2}]" --driver-memory "${DRIVER_MEM:-6g}" \
    --conf spark.ui.enabled=false --conf spark.kryoserializer.buffer.max=1g --conf spark.driver.maxResultSize=1g -e "$SQL" > "$OUT" 2>"$OUT.stderr"
  rc=$?
  if [ $rc -ne 0 ] && grep -q -E "UnknownHostException: mlxlab|Protocol family unavailable" "$OUT.stderr"; then
    echo "[sparksql] network/hostname failure, retry $i" >&2; sleep 10; continue
  fi
  exit $rc
done
exit 1
