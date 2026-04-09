# computer-vison
A Python , Open-CV , tensorflow Object detector 

A Follow up of my One day journey with Google Gemini on my side to set this up on a Raspberry Pi 5 / 4GB

- Installed Raspian Bookworm with Desktop on a SD Card 
	- needet a specific python version for this to work 3.11.X

My setup Contains the Gen 2 Raspberry Pi 7" Display , this is what i need to change to get it running.
#### Desktop is 7" gen.2 TFT with touch 
- modded /boot/firmware/config.txt 
    - comment: #display_auto_detect=1
    - added: dtoverlay=vc4-kms-dsi-ili9881-7inch,rotation=90
 - modded ~/.config/labwc/autostart
    - wlr-randr --output DSI-2 --transform 270 &

Added now the APT Packges:

	sudo apt install libcamera-apps cheese gstreamer1.0-opencv python3-numpy libarmnnaclcommon22 python3-pyarmnn

Testet the Camera with:

	rpicam-hello

createt a Project Folder you can now clone it

	cd /home/user/Dokumente/projekte/
	git clone https://github.com/4PXKHF9IK8ZL7XKN/computer-vison.git

i also needet some packges with pip3, i ignored all warnings and installed them system wide.

	pip install --upgrade pip
	pip install picamera2
	pip install tflite-runtime
	pip install numpy
	pip install opencv-python
	pip install mediapipe 

as everything is now in the place should you be able to start the example object detection with:

	cd /home/user/Dokumente/projekte/
	python3 computer-vison.py


References:

	https://github.com/raspberrypi/picamera2/blob/main/examples/opencv_face_detect.py
	https://github.com/tensorflow/models/blob/master/research/object_detection/g3doc/tf1_detection_zoo.md
	
	# model
	https://github.com/google-coral/test_data/raw/refs/heads/master/ssd_mobilenet_v2_coco_quant_postprocess.tflite
