param map = localPath('../Scenic/assets/maps/CARLA/Town01.xodr')
param carla_map = 'Town01'
param weather = 'WetCloudyNoon'
model scenic.simulators.carla.model

ego = new Car with blueprint "vehicle.lincoln.mkz_2017"  # concept: base

Prop_1 = new Prop with blueprint "static.prop.dirtdebris01", with regionContainedIn network.drivableRegion, with requireVisible True,  # concept: debris_field; mods:debris_far
    offset along roadDirection by (-1.2, Range(15, 25)) relative to ego

Prop_2 = new Prop with blueprint "static.prop.dirtdebris02", with regionContainedIn network.drivableRegion, with requireVisible True,  # concept: debris_field; mods:debris_far
    offset along roadDirection by (0.0, Range(15, 25)) relative to ego

Prop_3 = new Prop with blueprint "static.prop.dirtdebris03", with regionContainedIn network.drivableRegion, with requireVisible True,  # concept: debris_field; mods:debris_far
    offset along roadDirection by (1.2, Range(15, 25)) relative to ego
