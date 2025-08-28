import gymnasium as gym
from gymnasium import spaces
import numpy as np
from utils import get_map, get_maps, cs_to_radius, ar_to_ms

class SimulatedOsuEnv(gym.Env):
    def __init__(self, weights, dt=0.02, max_visible_objects=10):
        super().__init__()
        # How much we increment time every step. Currently, .02 seconds which results in the model viewing 50 frames per second. We reward the model for moving the cursor closer to the next circle. Good to think on a per frame basis since we are processign so many
        self.dt = dt

        # How many objects the model can view at any given time
        self.max_visible_objects = max_visible_objects

        # Get all paths of valid osu beatmaps
        self.maps = get_maps()

        # Set weights (how much of each difficulty of easy, medium, hard we are using). Mostly easy in the beginning, then a mix, then mostly hard after lots of training. This changes by environment as noted by the weights passed in init
        self.weights = list(map(float, weights))

        # Current map we are on. This gets updated in reset
        self.current_map = None

        # Time since start. useful for determining when "done" in step()
        self.current_time = 0 # seconds

        # Beatmap metadata
        self.hit_objects = None 
        self.circle_radius = None # pixels. calculated via helper function cs_to_radius
        self.preempt = None # milliseconds. calculated via helper function def ar_to_ms. This is the time from when the circle first appears to when the circle needs to be clicked
        self.map_length = None # seconds
        self.OD = None # int. Overall difficulty. Causes changes in hit window calculations
        self.hit_object_count = 0

        # How many 300s, 100s, 50s, and misses the model got
        self.hit_results = {"300": 0, "100": 0, "50": 0, "miss": 0}

        # How many milliseconds the circle has to be clicked within
        self.hit_window = { 
            "300": 0.000,
            "100": 0.000,
            "50": 0.000
        }
        
        # Combo (how many notes are succesfully hit in a row). Scales reward positively
        self.combo = 1
        
        # Track which object we are on
        self.object_index = 0

        # Current position of model's "cursor". Is updated every time in step
        self.pos = np.array([0.5, 0.5], dtype=np.float32)

        # Scale delta movement in step
        self.movement_scalar = .04 

        # Spaces that the models makes its observations and action in. In this case we use a Box which is a bounded space with upper and lower limits of any n-dimensional shape
        # Holds the following of the next max_visible_objects objects: position of object, time until hit, object_type, current_position, distance_from_object
        # Positional values are x, y coordinates normalized from 0 to 1
        # We use 10 objects to give the model foresight
        self.observation_space = spaces.Box(
            low=0, high=1, shape=(self.max_visible_objects, 5), dtype=np.float32
        )

        # Ranges x, y from -1 to 1; -1 is full left, 1 is full right. Scales based on movement_scalar. 
        self.action_space = spaces.Box(low=np.array([-1.0, -1.0]), high=np.array([1.0, 1.0]), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        # Print results of last episode
        print(f"Results: {self.hit_results}")

        # Reset everything in init() between episodes (maps)
        self.current_map = None
        self.current_time = 0
        self.hit_objects = None
        self.circle_radius = None
        self.preempt = None
        self.map_length = None
        self.OD = None
        self.hit_object_count = 0
        self.pos = np.array([0.5, 0.5], dtype=np.float32)
        self.object_index = 0
        self.hit_results = {"300": 0, "100": 0, "50": 0, "miss": 0}
        self.hit_window = {
            "300": 0.000,
            "100": 0.000,
            "50": 0.000
        }

        # Get new map
        self.current_map = get_map(self.maps, self.weights)

        # Set metadata
        self.hit_objects = self.current_map['hit_objects']
        self.hit_object_count = len(self.hit_objects)
        self.circle_radius = cs_to_radius
        self.OD = self.current_map["difficulty_data"]["OverallDifficulty"]
        self.hit_window = {
            "300": (80 - 6 * self.OD) / 1000,  
            "100": (140 - 8 * self.OD) / 1000,
            "50": (200 - 10 * self.OD) / 1000
        }
        self.circle_radius = cs_to_radius(self.current_map['difficulty_data'].get('CircleSize', 4))
        self.preempt = ar_to_ms(self.current_map['difficulty_data'].get('ApproachRate'))
        self.beatmap_length = self.current_map['beatmap_length']

        return self.get_obs(), {}
    
    def step(self, action):
        # Increment time
        self.current_time += self.dt
        
        # Get action (delta from previous coords). Doesn't have use in this function just explanatory
        dx = action[0]
        dy = action[1]

        # Get current state
        obs = self.get_obs()

        # Calculate reward based on how current state differs from last state. Returns reward and a flag to tell us if we got a hit, miss, or just moved
        reward, flag = self.calculate_reward(action)

        # Check flag
        if flag != "none":
            self.object_index += 1
        
        # If the current_time exceeds the beatmap's length then we know we are done
        done = self.current_time >= self.beatmap_length

        # Return info for diagnostics if any
        info = {}

        return obs, reward, done, False, info
    
    def get_obs(self):
        next_objs = []
        # Get current state of environment in a format that the model can understand. We defined this in the observation space earlier
        if self.object_index + self.max_visible_objects <= len(self.hit_objects):
            for i in range(self.object_index, self.object_index + self.max_visible_objects):
                # Holds the following of the next max_visible_objects objects: position of object, time until hit, object_type, current_position, distance_from_object

                # Get object
                obj = self.hit_objects[i]

                # Put into a format the model can better parse (int) instead of string
                obj_type_map = {"circle": 0, "slider": 1, "spinner": 2}
                obj_type = obj_type_map.get(obj["object_type"], 0)  
                obj_type = float(obj_type)

                # Don't have slider and spinner support yet. Just skip for now
                if obj_type != 0:
                    self.hit_object_count -= 1
                    self.object_index += 1
                    continue

                # Get object position
                objx = obj["x"]
                objy = obj["y"]
                obj_pos = np.array([objx, objy], dtype=np.float32)

                # Get time until hit for object.
                time_to_hit = (obj["time"] / 1000) - self.current_time + self.preempt / 1000

                # Get object_type.
                obj_type = obj["object_type"]

                # Get current position (numpy array with x, y)
                current_pos = self.pos

                # Distance from object. Need to clip? Still numpy array format
                distance = np.linalg.norm(obj_pos - current_pos)  # Euclidean distance

                # Make and append entry
                entry = [obj_pos, time_to_hit, obj_type, current_pos, distance]
                next_objs.append(entry)

        else:
            # Need to do padding since we are the end of the hit_objects list and don't have enough objects to push. 

            # Get the rest of the valid objects we can until end of array
            added = 0
            while self.object_index < len(self.hit_objects):
                # Get object
                obj = self.hit_objects[self.object_index]

                # Get object position
                objx = obj["x"]
                objy = obj["y"]
                obj_pos = np.array([objx, objy], dtype=np.float32)

                # Get time until hit for object
                time_to_hit = (obj["time"] / 1000) - self.current_time + self.preempt / 1000

                # Get object_type.
                obj_type_map = {"circle": 0, "slider": 1, "spinner": 2}
                obj_type = obj_type_map.get(obj["object_type"], 0)  
                obj_type = float(obj_type)

                # Don't have slider and spinner support yet. Just skip for now
                if obj_type != 0:
                    self.hit_object_count -= 1
                    self.object_index += 1
                    continue

                # Get current position (numpy array with x, y)
                current_pos = self.pos

                # Distance from object. Need to clip? Still numpy array format
                distance = np.linalg.norm(obj_pos - current_pos)  # Euclidean distance

                entry = [objx, objy, time_to_hit, obj_type, current_pos[0], current_pos[1], distance]
                next_objs.append(entry)

                self.object_index += 1
                added += 1

            # Add last object repeatedly
            while added < self.max_visible_objects:
                # Get last object that isn't a spinner or slider
                i = len(self.hit_objects)-1
                while True:
                    if self.hit_objects[i]["object_type"] == "circle":
                        break
                    else:
                        i -= 1
                
                obj = self.hit_objects[-1]

                # Get object position
                objx = obj["x"]
                objy = obj["y"]
                obj_pos = np.array([objx, objy], dtype=np.float32)

                # Get time until hit for object
                time_to_hit = (obj["time"] / 1000) - self.current_time + self.preempt / 1000

                # Get object_type.
                obj_type_map = {"circle": 0, "slider": 1, "spinner": 2}
                obj_type = obj_type_map.get(obj["object_type"], 0)  
                obj_type = float(obj_type)

                # Don't have slider and spinner support yet. Just skip for now
                if obj_type != 0:
                    self.hit_object_count -= 1
                    self.object_index += 1
                    continue

                # Get current position (numpy array with x, y)
                current_pos = self.pos

                # Distance from object. Need to clip? Still numpy array format
                distance = np.linalg.norm(obj_pos - current_pos)  # Euclidean distance

                entry = [objx, objy, time_to_hit, obj_type, current_pos[0], current_pos[1], distance]
                next_objs.append(entry)

                added += 1

        return next_objs
    
    def calculate_reward(self, action):
        #TODO: Calculate separate reward for sliders and spinners.

        # Calculate reward. 
        # Reward is increased if: closer distance to next hit object compared to previous distance or model got a 300, 100, or 50
        # Reward is decreased if: the model misses or moves away from the next hit object
        reward = 0
        
        # Get next hit object
        hit_object = self.hit_objects[self.object_index]
        objx = hit_object["x"]
        objy = hit_object["y"]
        objtime = hit_object["time"] / 1000
        obj_pos = np.array([objx, objy])
        obj_type = hit_object["object_type"]

        # Check time to see if we can still hit object. If current time is greater than the objtime + the window for getting a 50 then we know the window to hit the object has passed.
        if self.current_time > objtime + self.hit_window["50"]:
            # Model missed
            reward -= 5
            return reward, "miss"
        
        # We can still reach the object. Check to see if we are on the object. 
        x = self.pos[0]
        y = self.pos[1]
        circle_radius = self.circle_radius

        # Check to see if model's cursor is on the circle and on time
        if (x >= objx - circle_radius and x <= objx + circle_radius) and (y >= objy - circle_radius and y <= objy + circle_radius) and (self.current_time >= objtime - self.preempt and self.current_time <= objtime):
            # Model's "cursor" is on the circle and inside the acceptable time frame. Now need to calculate just how accurate the time was
            hit_window_300 = self.hit_window["300"]
            hit_window_100 = self.hit_window["100"]
            hit_window_50 = self.hit_window["50"]

            if self.current_time <= objtime + hit_window_300 and self.current_time >= objtime - hit_window_300:
                # Model hit note and receives 300 
                reward += 10
                self.hit_results["300"] += 1
            
            elif self.current_time <= objtime + hit_window_100 and self.current_time >= objtime - hit_window_100:
                # Model hit note and receives 100
                reward += 7
                self.hit_results["100"] += 1
            
            elif self.current_time <= objtime + hit_window_50 and self.current_time >= objtime - hit_window_50:
                # Model hit note and receives 50
                reward += 4
                self.hit_results["50"] += 1

            return reward, "hit"

        # The model's cursor isn't on the circle and we still have time to make it; check to see if we moved closer to the next hit object
        else:
            # Log last position
            old_position = self.pos

            # Get action (delta from previous position)
            dx = action[0]
            dy = action[1]

            # Update current position. We multiply by movement scalar to mimic human motion. This also allows easy demoing later
            self.pos += self.movement_scalar * np.array([dx, dy])
        
            # Calculate euclidean distance change between model's "cursor" and next hit object. If the value is negative we got closer -> reward model. If value is positive we got further -> penalize model.
            distance_delta = np.linalg.norm(self.pos - obj_pos) - np.linalg.norm(old_position - obj_pos)
            
            # Reward model because distance difference was lower (i.e. we grew closer)
            if distance_delta < 0:
                reward += 1 * self.movement_scalar
            
            # Penalize model because distance was higher (i.e. we grew farther)
            if distance_delta > 0:
                reward += 1 * self.movement_scalar

            return reward, "none"
        
        

