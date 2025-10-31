import carla
import cv2
import numpy as np
import random
import time
import onnxruntime as ort
import threading
import queue
from collections import deque

# ================= YOLOv8 SETUP =================
onnx_path = "last.onnx"
try:
    session = ort.InferenceSession(onnx_path, providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    dummy_input = np.zeros((1, 3, 640, 640), dtype=np.float32)
    _ = session.run([output_name], {input_name: dummy_input})
    print("✅ ONNX model loaded and tested successfully.")
except Exception as e:
    print(f"❌ Failed to load or test ONNX model: {e}")
    exit()

# Vehicle classes (COCO IDs: car=2, motorcycle=3, bus=5, truck=7)
VEHICLE_CLASSES = [2, 3, 5, 7]

CONF_THRESH = 0.0001
IOU_THRESH = 0.45
MODEL_SIZE = (640, 640)
CLOSE_HEIGHT_RATIO = 0.20  # <--- MODIFIED: Adjusted for higher resolution

def preprocess_image(image):
    """Convert CARLA BGRA image to BGR NumPy array + resize for YOLOv8."""
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    img_bgr = array[:, :, :3][:, :, ::-1].copy()
    img_input = cv2.resize(img_bgr, MODEL_SIZE)
    img_input = img_input.astype(np.float32) / 255.0
    img_input = np.transpose(img_input, (2, 0, 1))[np.newaxis, :, :, :]
    return img_input, img_bgr

def parse_yolov8_onnx(outputs, orig_w, orig_h, conf_thresh=CONF_THRESH):
    """Parse YOLOv8 ONNX outputs into scaled boxes, scores, and class IDs."""
    model_w, model_h = MODEL_SIZE
    preds = outputs[0]
    boxes, scores, class_ids = [], [], []
    N = preds.shape[1]

    for i in range(N):
        xc, yc, w, h = preds[0:4, i]
        objectness = preds[4, i]
        class_probs = preds[5:, i]
        cls_id = int(np.argmax(class_probs))
        cls_score = class_probs[cls_id]
        conf = objectness * cls_score

        if conf < conf_thresh:
            continue

        x1 = (xc - w / 2) * orig_w / model_w
        y1 = (yc - h / 2) * orig_h / model_h
        x2 = (xc + w / 2) * orig_w / model_w
        y2 = (yc + h / 2) * orig_h / model_h

        boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
        scores.append(float(conf))
        class_ids.append(cls_id)

    return boxes, scores, class_ids

def detect_and_draw(img_input, img_show):
    """YOLO inference + NMS + draw bounding boxes. Returns (image, total_count, close_count)."""
    orig_h, orig_w, _ = img_show.shape
    outputs = session.run([output_name], {input_name: img_input})[0]

    boxes, scores, class_ids = parse_yolov8_onnx(outputs, orig_w, orig_h, CONF_THRESH)

    total_count, close_count = 0, 0
    if len(boxes) == 0:
        return img_show, 0, 0

    idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESH, IOU_THRESH)
    if len(idxs) > 0:
        for i in idxs.flatten():
            x, y, w, h = boxes[i]
            conf = scores[i]
            cls = class_ids[i]

            if cls in VEHICLE_CLASSES:
                total_count += 1
                if (h / orig_h) >= CLOSE_HEIGHT_RATIO:
                    close_count += 1

                cv2.rectangle(img_show, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.putText(img_show, f"{conf:.2f}", (x, max(0, y - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

    return img_show, total_count, close_count

# ================= CARLA SETUP =================
client = carla.Client("localhost", 2000)
client.set_timeout(60.0)
world = client.get_world()

print("🧹 Cleaning up old actors...")
for actor in world.get_actors().filter("vehicle.*"):
    actor.destroy()
for actor in world.get_actors().filter("sensor.*"):
    actor.destroy()
for actor in world.get_actors().filter("walker.*"):
    actor.destroy()
print("✅ Cleaned up old vehicles, sensors, and pedestrians.")

bp_lib = world.get_blueprint_library()

# Ego vehicle (Tesla Model 3)
vehicle_bp = bp_lib.filter("model3")[0]
spawn_points = world.get_map().get_spawn_points()
random.shuffle(spawn_points)
vehicle = None
for sp in spawn_points:
    vehicle = world.try_spawn_actor(vehicle_bp, sp)
    if vehicle:
        print(f"✅ Ego vehicle spawned at: {sp.location}")
        break

if vehicle is None:
    raise RuntimeError("❌ No valid spawn point found! Try restarting CARLA.")

# ================= SPAWN TRAFFIC =================
print("🚗 Spawning vehicles...")
ALL_VEHICLE_BLUEPRINTS = bp_lib.filter("vehicle.*")
num_vehicles = 247
vehicles_list = []
traffic_spawn_points = random.sample(spawn_points, min(len(spawn_points), num_vehicles))
for i in range(num_vehicles):
    try:
        vehicle_bp = random.choice(ALL_VEHICLE_BLUEPRINTS)
        if i < len(traffic_spawn_points):
            spawn_point = traffic_spawn_points[i]
        else:
            spawn_point = random.choice(spawn_points)
        npc_vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if npc_vehicle:
            vehicles_list.append(npc_vehicle)
    except Exception as e:
        print(f"❌ Failed to spawn vehicle: {e}")
print(f"✅ Spawned {len(vehicles_list)} vehicles.")

# ================= SPAWN PEDESTRIANS =================
print("🚶 Spawning pedestrians...")
num_pedestrians = 30
pedestrian_bp_list = bp_lib.filter("walker.pedestrian.*")
pedestrian_list = []
for i in range(num_pedestrians):
    try:
        spawn_point = carla.Transform()
        spawn_point.location = world.get_random_location_from_navigation()
        ped_bp = random.choice(pedestrian_bp_list)
        pedestrian = world.try_spawn_actor(ped_bp, spawn_point)
        if pedestrian:
            pedestrian_list.append(pedestrian)
    except Exception as e:
        print(f"❌ Failed to spawn pedestrian: {e}")
print(f"✅ Spawned {len(pedestrian_list)} pedestrians.")

print("⏳ Waiting for the simulator to stabilize...")
time.sleep(5.0)

settings = world.get_settings()
settings.synchronous_mode = True
settings.fixed_delta_seconds = 0.05
world.apply_settings(settings)

tm = client.get_trafficmanager(8000)
tm.set_synchronous_mode(True)

vehicle.set_autopilot(True, tm.get_port())

# Camera setup
cam_bp = bp_lib.find("sensor.camera.rgb")
cam_bp.set_attribute("image_size_x", "1920")  # <--- MODIFIED: High resolution
cam_bp.set_attribute("image_size_y", "1080") # <--- MODIFIED: High resolution
cam_bp.set_attribute("fov", "110")           # <--- MODIFIED: Wider FOV

cam_transform = carla.Transform(
    carla.Location(x=-6, y=0, z=5), # <--- MODIFIED: Closer to ego vehicle
    carla.Rotation(pitch=-15)
)
camera = world.spawn_actor(cam_bp, cam_transform, attach_to=vehicle)
print("📷 Camera attached to ego vehicle.")

image_queue = queue.Queue(maxsize=1)

def process_carla_image(image):
    if not image_queue.full():
        image_queue.put(image)

camera.listen(process_carla_image)

is_running = True

def process_yolo_and_display():
    global is_running
    cv2.namedWindow("CARLA Camera with YOLO", cv2.WINDOW_AUTOSIZE)
    count_history = deque(maxlen=10)

    while is_running:
        try:
            image = image_queue.get(block=True, timeout=0.01)
            img_input, img_show = preprocess_image(image)
            img_show, total_count, close_count = detect_and_draw(img_input, img_show)

            count_history.append(total_count)
            avg_total = sum(count_history) / len(count_history)

            traffic_threshold = 2
            status = "🚦 High Traffic" if avg_total >= traffic_threshold else "✅ Low Traffic"
            color = (0, 0, 255) if "High" in status else (0, 255, 0)

            cv2.putText(img_show,
                        f"{status}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)

            cv2.imshow("CARLA Camera with YOLO", img_show)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                is_running = False
                break

        except queue.Empty:
            continue
        except Exception as e:
            print(f"Error in YOLO thread: {e}")
            is_running = False
            break

    cv2.destroyAllWindows()

yolo_thread = threading.Thread(target=process_yolo_and_display)
yolo_thread.start()

# ================= SIMULATION LOOP =================
try:
    print("🚀 Starting simulation. Press 'q' on the OpenCV window to exit.")
    walker_controller_bp = bp_lib.find("controller.ai.walker")
    controller_list = []
    for pedestrian in pedestrian_list:
        controller = world.spawn_actor(walker_controller_bp, carla.Transform(), attach_to=pedestrian)
        controller_list.append(controller)
        controller.start()
        controller.go_to_location(world.get_random_location_from_navigation())
        controller.set_max_speed(1 + random.random())

    for npc in vehicles_list:
        npc.apply_control(carla.VehicleControl(throttle=0.3))

    while is_running:
        world.tick()

except KeyboardInterrupt:
    print("🛑 Interrupted by user.")
finally:
    print("🧹 Cleaning up actors...")
    is_running = False
    yolo_thread.join()

    settings.synchronous_mode = False
    world.apply_settings(settings)

    actor_list = world.get_actors()
    for actor in list(actor_list.filter('vehicle.')) + list(actor_list.filter('walker.')) + list(actor_list.filter('sensor.*')):
        if actor.is_alive:
            actor.destroy()

    print("✅ Cleanup complete.")
