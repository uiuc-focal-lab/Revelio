PORT="${1:-}"
CARLA_CONTAINER="${2:-carla-sim}"

if [ -n "$PORT" ]; then
  sudo lsof -ti:"$PORT" | xargs -r kill -9
fi

sudo docker rm -f "$CARLA_CONTAINER" >/dev/null 2>&1 || true
# Backward-compat cleanup in case old default name was used.
sudo docker rm -f carla-sim >/dev/null 2>&1 || true
sudo pkill -9 -u vvjain3 -f "carla_scenic.*python3.8"
sudo pkill -9 -u isha -f "carla_scenic.*python3.8"