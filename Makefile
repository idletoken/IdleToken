# Unbundled development build. All platforms use the same local host.
.PHONY: all test run
all:
	python3 -B scripts/build_local.py build
test:
	python3 -B scripts/build_local.py test
run:
	python3 -B scripts/build_local.py run
include scripts/local-coord.mk
