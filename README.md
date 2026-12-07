# YOLOv8-Object-Detection-Using-Laptop-Camera.

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

* Anaconda
* Jupyter Notebook
* Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```

## code

```
def capture_and_detect(scene_name):

    print(f"\nStarting {scene_name}")

    # Open laptop camera
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("Error: Unable to access laptop camera")
        return

    print("Camera opened successfully")
    print("Position the objects in front of the camera")
    print("Capturing image in 5 seconds...")

    # Wait for 5 seconds
    time.sleep(5)

    # Capture image
    ret, frame = camera.read()

    # Release camera
    camera.release()

    if not ret:
        print("Error: Image capture failed")
        return

    # Save original image
    original_path = f"original_images/{scene_name}.jpg"
    cv2.imwrite(original_path, frame)

    print("Original image captured and saved")

    # Display original image
    original_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(8, 6))
    plt.imshow(original_rgb)
    plt.title(f"Original Image - {scene_name}")
    plt.axis("off")
    plt.show()

    # Perform YOLOv8 object detection
    results = model(frame)

    # Get detected image with bounding boxes
    detected_image = results[0].plot()

    # Save detected image
    detected_path = f"detected_images/{scene_name}_detected.jpg"
    cv2.imwrite(detected_path, detected_image)

    print("Detected image saved")

    # Display detected image
    detected_rgb = cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 7))
    plt.imshow(detected_rgb)
    plt.title(f"YOLOv8 Detection Output - {scene_name}")
    plt.axis("off")
    plt.show()

    # Display detected object names
    print("Detected Objects:")

    if len(results[0].boxes) == 0:
        print("No objects detected")

    else:
        for box in results[0].boxes:

            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            object_name = model.names[class_id]

            print(f"{object_name} - Confidence: {confidence:.2f}")

    print(f"{scene_name} completed successfully")
```

## output
<img width="788" height="617" alt="image" src="https://github.com/user-attachments/assets/fa76f349-4eb4-49b1-a1a7-ffd4f32b5ad0" />
<img width="927" height="727" alt="image" src="https://github.com/user-attachments/assets/1c2d0157-1529-481b-a414-b420661b6daf" />

