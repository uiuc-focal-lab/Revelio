param map = localPath('Scenic/assets/maps/CARLA/Town05.xodr')
param carla_map = 'Town05'
model scenic.simulators.carla.model

ego = new Car with blueprint "vehicle.lincoln.mkz_2017"  # concept: base

Car_1 = new Car with blueprint "vehicle.ford.ambulance", with lights "on",  # concept: EmergencyVehicleAheadSimple/far#1; mods:EmergencyVehicleAheadSimple/far#1
    ahead of ego by Uniform(20, 30)
