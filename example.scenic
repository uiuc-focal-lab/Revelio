param map = localPath('Scenic/assets/maps/CARLA/Town01.xodr')
param carla_map = 'Town01'
param weather = 'ClearNoon'
model scenic.simulators.carla.model

ego = new Car  # concept: base

Car_1 = new Car,  # concept: ev_3297; mods:ev_3297
    ahead of ego by Uniform(40, 60)

ObstructionBox_1 = new Prop with blueprint "static.prop.container",  # concept: obs_4794; mods:obs_4794
    ahead of ego by Uniform(12, 18)

