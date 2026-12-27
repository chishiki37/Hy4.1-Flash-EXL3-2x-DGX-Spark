set -eu
: "${HEAD_IP:?set head fabric IPv4 address}"
rank=$1
case $rank in 0|1) ;; *) exit 2;; esac
docker exec -d -w /lab/hy41-spark -e HEAD_IP="$HEAD_IP" -e BIND="${BIND:-127.0.0.1}" -e EXL3_NGRAM_STREAM=1 -e EXL3_MOE_DP4A=0 -e PYTHONPATH=/lab/hy41-spark:/lab/packed12:/lab/p12ex -e OMP_NUM_THREADS=4 -e NCCL_SOCKET_IFNAME="${IFACE:-enp1s0f0np0}" -e NCCL_IB_HCA="${HCA:-rocep1s0f0,roceP2p1s0f0}" -e NCCL_DEBUG=INFO -e NCCL_DEBUG_SUBSYS=INIT,NET -e HY_RANK="$rank" -e EXL3_NGRAM_CACHE_MB=512 hy41-wide bash -c 'exec python3 -u serve.py > /lab/hy41-serve.log 2>&1'
