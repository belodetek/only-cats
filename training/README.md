# training
> needs a GPU

## base weights

	python3 -m venv .venv
	source .venv/bin/activate

	pip install --upgrade pip
	pip install -r requirements.txt

	# e.g. https://universe.roboflow.com/flappie/prey-detection
	unzip -q Prey-detection.v1i.yolov11.zip -d prey_dataset
	# training
	# ├── prey_dataset
	# │   ├── data.yaml
	# │   ├── README.dataset.txt
	# │   ├── README.roboflow.txt
	# │   ├── test
	# │   │   ├── images
	# │   │   └── labels
	# │   ├── train
	# │   │   ├── images
	# │   │   └── labels
	# │   └── valid
	# │       ├── images
	# │       └── labels
	# └── train.py

	# update data.yaml (e.g. nc: 1, names: ['prey'])

	python3 train.py

## stage 1 (cat/dog gate)
> fine-tunes stock `yolo26s.pt` (preserving 80-class COCO indices `15: cat`, `16: dog`) on
  full-frame porch captures (`../tune/images` + `s1/labels`) and exports FP16 OpenVINO IR to
  `s1/weights/yolo26s_openvino_model`

    pushd s1

    # (optional) draft Stage 1 labels for any newly added full-frame images in ../tune/images
    python3 predict.py

    # (optional) render boxed verification previews into s1/verify/
    python3 verify.py

    # fine-tune yolo26s.pt on MPS GPU, export OpenVINO, and verify recall/specificity
    python3 tune.py --device mps

    popd

## tuning (stage 2 prey)
> [scp-uuid] in your own training images, generate draft labels, verify and fine tune the
  base model

    pushd tune

    # scp in your own training images from live runtime (beware overwriting manually generated labels)
    scp-uuid -r {{uuid}}.balena:/mnt/data/docker/volumes/{{volume-id}}_resin-data/_data/{images,labels} tune/

    # .. or better, download /dataset export from the Web UI and unpack to tune/


    # generate draft labels (prey coordinates in image) or manually edit boxes
    python3 predict.py

    # .. and verify box placement
    python3 verify.py

    # fine tune the base weights
    python3 tune.py

    # .. and test new weights against new training images
    find verify -name *_boxed.* | sed 's/_boxed//g' | sed 's/verify/images/g' \
      | xargs python3 test.py --images


[scp-uuid]: https://github.com/pdcastro/ssh-uuid#file-transfer-with-scp
