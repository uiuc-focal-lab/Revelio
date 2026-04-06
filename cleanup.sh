sudo lsof -ti:$1 | xargs -r kill -9
sudo docker rm -f carla-sim >/dev/null 2>&1 || true
sudo pkill -9 -u vvjain3 -f "carla_scenic.*python3.8"
sudo pkill -9 -u isha -f "carla_scenic.*python3.8"