#!/bin/python3
import cv2 as cv
import sys
import numpy as np

from tflite_runtime.interpreter import Interpreter, load_delegate
from picamera2 import Picamera2, MappedArray

labels = []

picam2 = Picamera2()
main = {"format": 'RGB888', "size": (300, 300)}
lores = {"format": "YUV420", "size": (300, 300)}
picam2.configure(picam2.create_preview_configuration(main, lores=lores))
picam2.start()

# Modell laden und Speicher reservieren
interpreter = Interpreter(model_path="ssd_mobilenet_v2_coco_quant_postprocess.tflite")
interpreter.allocate_tensors()

# Details über die Ein- und Ausgänge holen
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Fragt die vom Modell erwartete Größe ab
input_details = interpreter.get_input_details()
height = input_details[0]['shape'][1]
width = input_details[0]['shape'][2]
print(f"Modell erwartet: {width}x{height}")

cv.startWindowThread()

def load_labels(path):
    global labels
    with open(path, 'r', encoding='utf-8') as f:
        labels = []
        for line in f.readlines():
            pair = line.strip()
            labels.append(line)
        return labels

labels = load_labels('coco_labels.txt')

while True:
	with picam2.captured_request() as request:
		image = request.make_array('main')[:300, :300]
		#print(f"Bild Shape: {image.shape}")
		input_data = np.expand_dims(image, axis=0).astype(np.uint8)

		# 2. Modell füttern und Berechnung starten
		interpreter.set_tensor(input_details[0]['index'], input_data)
		interpreter.invoke()

		# 3. Ergebnisse aus den Output-Tensors ziehen
		# Die Indizes 0 bis 3 sind bei den Google-SSD-Modellen fest vergeben:
		boxes = interpreter.get_tensor(output_details[0]['index'])[0]   # Koordinaten
		classes = interpreter.get_tensor(output_details[1]['index'])[0] # Objekt-IDs
		scores = interpreter.get_tensor(output_details[2]['index'])[0]  # Wahrscheinlichkeit
		count = int(interpreter.get_tensor(output_details[3]['index'])[0]) # Anzahl Funde
		#print(f"IDs gefunden: {classes}")

		for i in range(count):
			if scores[i] > 0.5: # 50% Sicherheitsschwelle
				# Koordinaten kommen als Werte zwischen 0 und 1
				ymin, xmin, ymax, xmax = boxes[i]
				# Umrechnen auf deine echte Bildgröße (z.B. 640x480)
				left = int(xmin * image.shape[1])
				top = int(ymin * image.shape[0])
				right = int(xmax * image.shape[1])
				bottom = int(ymax * image.shape[0])

				class_id = int(classes[i])
				try:
					object_name = labels[class_id]
				except:
					pass
				label = f"ID {class_id} {object_name} "

				# Zeichnen
				cv.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
				cv.putText(image, f"{label}: {int(scores[i]*100)}%", (left, top-10),cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
		#cv.imwrite('test.jpg', image)
		cv.imshow("Output", image)
		cv.waitKey(1)
