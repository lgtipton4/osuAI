import os
import time
import csv
import random

def read_map(path):
    # print(f"Loading {path}")

    with open(path, 'r', encoding='utf-8') as f:
        text = f.read()

    sections = text.split('\n\n')

    for section in sections:
        # found difficulty section
        if '[Difficulty]' in section:
            difficulty_data = {}

            # get CircleSize, SliderMultiplier... OverallDifficulty as shown in keys
            keys = ["CircleSize", "SliderMultiplier", "ApproachRate", "OverallDifficulty"]

            # loop through and get these values
            for line in section.splitlines():
                if ":" in line:
                    key, value = line.split(":")
                    key, value = key.strip(), value.strip()
                    if key in keys:
                        difficulty_data[key] = float(value)

        # found timingpoints section
        if '[TimingPoints]' in section:
            section = section.splitlines()[1:]
            timing_data = []
            reader = csv.reader(section)
            for row in reader:
                # Skip malformed rows. Sometimes beatmap files have small inconsistencies with newlines and that causes the first row to be [TimingPoints]
                if "[TimingPoints]" in row:
                    continue

                # convert row
                row = list(map(float, row))  

                # data we want extracted
                item = {
                    "time": row[0], # time since beatmap start in milliseconds
                    "beatLength": row[1], # time of beat length in millseconds or if negative, it is a percentage increase from the SliderMultiplier. Dependent on uninherited.
                    "uninherited": row[6] # (0 or 1, if its 0 then its a percentage increase/decrease from the SliderMultiplier. If it's 1 then beatLength is in milliseconds)
                }
                # append item
                timing_data.append(item)

        # Found hitobjects section. These are all the notes such as sliders, circles, or spinners.
        if '[HitObjects]' in section:
            # delete first line to remove [HitObjects] string
            section = section.splitlines()[1:]

            # the when the last object is in milliseconds, i.e. the length of the map. We convert to seconds
            last_row = section[-1].split(",")
            beatmap_length = int(last_row[2]) / 1000

            hit_objects = []
            reader = csv.reader(section)

            for row in reader:
                # inconsistencies can still cause hitobjects to appear even if we remove first row
                if row[0] == '[HitObjects]':
                    continue
                
                # get relevant data
                item = {
                    "x": int(int(row[0]) * 2.25 + 384), # starts in osu pixel format, we convert to 1920 x 1080 here
                    "y": int(int(row[1]) * 2.25 + 126), # starts in osu pixel format, we convert to 1920 x 1080 here
                    "time": int(row[2]), # time since start of map in milliseconds
                    "object_type": (
                        # bitmasking to find what type the object is.
                        'spinner' if int(row[3]) & 8 else 
                        'slider' if int(row[3]) & 2 else
                        'circle' if int(row[3]) & 1 else
                        'unknown'
                        ),
                    # get slider data if its a slider
                    "slider_data": row[5] if int(row[3]) & 2 else None,
                    "slider_points": None
                }
                # get more slider data if its a slider
                if item["object_type"] == 'slider':
                    slider_data = item["slider_data"]
                    slider_type = slider_data.split('|')[0]
                    if ":" in slider_data:
                        item["slider_points"] = extract_slider_points(slider_type, slider_data)
                    else:
                        item["slider_points"] = None
                else:
                    item["slider_points"] = None

                # append item
                hit_objects.append(item)

    # print(f"Found {len(hit_objects)} objects")
    return {
        "difficulty_data": difficulty_data,  
        "timing_points": timing_data,        
        "hit_objects": hit_objects,           
        "beatmap_length": beatmap_length
    }

# helper function to read_map
def extract_slider_points(slider_type, slider_data):
        points = slider_data.split('|')
        extracted_points = [tuple(map(int, point.split(':'))) for point in points[1:]]
        return extracted_points

# convert osu's circle size to radius
def cs_to_radius(cs):
    return (54.4 - 4.48 * cs) * 2.25  # scale for 1920x1080

# convert AR (approach rate) to milliseconds
def ar_to_ms(ar):
    if ar < 5:
        return 1800 - 120 * ar
    else:
        return 1200 - 150 * (ar - 5)
    


# return list of all valid maps
def get_maps():
    osu_songs_folder = r'C:\Users\Levi\AppData\Local\osu!\Songs'

    osu_file_paths = []

    for root, dirs, files in os.walk(osu_songs_folder):
        for file in files:
            if file.endswith('.osu'):
                path = os.path.join(root, file)
                
                with open(path, 'r', encoding="utf-8") as f:
                    lines = f.readlines()

                    for line in lines:
                        if "Mode:" in line:
                            # . split returns the left and right side, we want the right side (the value) so we do indexing at the 1st position
                            value = line.split(":")[1].strip()
                            value = value.strip()
                            # print(value)
                            if value == "0":
                                # print(f"Beatmap at {path} was good")
                                osu_file_paths.append(os.path.join(root, file))
                                break
                            else:
                                print(f"Beatmap at {path} was bad")
                                break

    return osu_file_paths

def get_map(bucketed, weights):
    # First, flatten the bucketed dict into a single list of file paths
    combined_maps = []
    combined_weights = []

    for diff, weight in zip(["easy", "medium", "hard"], weights):
        maps = bucketed.get(diff, [])
        if not maps:
            continue  # skip empty buckets
        combined_maps.extend(maps)
        combined_weights.extend([weight] * len(maps))

    if not combined_maps:
        raise ValueError("No available maps to select from after weighting.")

    # Randomly choose one map based on the combined weights
    selected_path = random.choices(combined_maps, weights=combined_weights, k=1)[0]
    return read_map(selected_path)


def get_osu_beatmaps_bucketed(file_paths):
    buckets = {
        "easy": [],
        "medium": [],
        "hard": []
    }

    for file_path in file_paths:
        if not file_path.endswith('.osu'):
            continue
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()

            in_difficulty = False
            od = None
            for line in lines:
                if '[Difficulty]' in line:
                    in_difficulty = True
                elif in_difficulty:
                    if line.startswith('['):  # New section
                        break
                    if 'OverallDifficulty' in line:
                        od = float(line.split(':')[1].strip())
                        break

            if od is not None:
                if od < 4.5:
                    buckets["easy"].append((od, file_path))
                elif od < 7.0:
                    buckets["medium"].append((od, file_path))
                elif od > 7.0:
                    buckets["hard"].append((od, file_path))
        except Exception as e:
            print(f"Error reading {file_path}: {e}")
            continue

    # Sort each bucket by OD ascending
    for key in buckets:
        buckets[key].sort(key=lambda x: x[0])
        buckets[key] = [fp for _, fp in buckets[key]]  # Remove OD from final list

    return buckets


def test():
    paths = get_maps()
    
    for path in paths:
        data = read_map(path)
        if data is None:
            print("problem")


if __name__ == "__main__":
    test()