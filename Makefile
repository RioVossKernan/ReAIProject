IMAGE := reai-dev:cpu
CMD ?= run_random.py

.PHONY: build shell run clean

build:
	docker build -t $(IMAGE) .

shell: build
	docker run --rm -it -v "$(PWD):/app" $(IMAGE) bash

run: build
	docker run --rm -v "$(PWD):/app" $(IMAGE) python $(CMD)

clean:
	docker rmi $(IMAGE)
