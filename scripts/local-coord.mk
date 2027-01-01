# Standalone local API host. Windows uses scripts/build_local_coord_win.bat.
BUILD ?= build
LOCAL_TARGET := $(BUILD)/idletoken-coord-local
LOCAL_SOURCES := src/coord/local_main.c src/coord/local_sidecar.c \
    src/common/local_net.c src/common/http.c src/common/resource.c src/common/apiconv.c
LOCAL_FLAGS := -std=c99 -O3 -Wall -Wextra -ffunction-sections -fdata-sections -Iinclude
LOCAL_LIBS := -pthread -lm
ifeq ($(shell uname -s),Darwin)
LOCAL_SOURCES += src/platform/mac/mac_gpu.m
LOCAL_LIBS += -framework Metal -framework Foundation -Wl,-dead_strip
else
LOCAL_FLAGS += -D_GNU_SOURCE
LOCAL_LIBS += -ldl -Wl,--gc-sections
endif

.PHONY: local-coord
local-coord: $(LOCAL_TARGET)
$(LOCAL_TARGET): $(LOCAL_SOURCES) $(wildcard src/coord/local_*.inc src/coord/local_*.h include/idletoken_*.h) scripts/local-coord.mk
	@mkdir -p "$(@D)"
	$(CC) $(LOCAL_FLAGS) $(LOCAL_SOURCES) $(LOCAL_LIBS) -o "$@"
