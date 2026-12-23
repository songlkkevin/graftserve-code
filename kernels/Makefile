BUILD ?= build
NVCC ?= nvcc
ARCH ?= sm_90
NVFLAGS = -std=c++17 -arch=$(ARCH) -O3 -lineinfo -Xcompiler=-fPIC
CXXFLAGS += -std=c++17 -O3 -Wall -Wextra -fPIC
PYTHON ?= python3
COMMON = problem.cuh stream.cuh operand.cuh
JOINT = $(COMMON) joint_codec.cuh stripe.cuh

.PHONY: all subset joint test test-cpu
all: subset
subset: joint $(BUILD)/subset.so
joint: $(BUILD)/pack.so $(BUILD)/decode.so $(BUILD)/joint.so

$(BUILD):
	mkdir -p $@

$(BUILD)/pack.so: pack.cpp root12.hpp byte.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -shared $< -o $@

$(BUILD)/decode.so: decode.cu $(COMMON) prefetch.cuh | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared $< -lcublas -o $@

$(BUILD)/joint.so: joint.cu $(JOINT) | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared $< -o $@

$(BUILD)/subset.so: subset.cu $(JOINT) | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared $< -o $@

test-cpu:
	$(PYTHON) -B -m unittest discover -s .

test: all test-cpu
	$(PYTHON) -B verify_gpu.py --build $(BUILD)
	$(PYTHON) -B verify_joint.py --build $(BUILD)
	$(PYTHON) -B verify_subset.py --build $(BUILD)

# Optional upstream baseline. Each target generates its own adapter headers.
.PHONY: zipserv zip-cpu
ZIP ?= ../ZipServ
zip-cpu: | $(BUILD)
	mkdir -p "$(BUILD)/zip-cpu"
	$(PYTHON) -B zipserv_build.py --cpu "$(ZIP)" "$(BUILD)/zip-cpu/zip_api_cpu.hpp"
	$(CXX) $(CXXFLAGS) -shared -isystem "$(BUILD)/zip-cpu" zip_cpu.cpp -o "$(BUILD)/zip_cpu.so"

zipserv: | $(BUILD)
	$(PYTHON) -B zipserv_build.py "$(ZIP)" "$(BUILD)/zip_api_121.cu"
	$(NVCC) $(NVFLAGS) --use_fast_math -I"$(BUILD)" -I"$(ZIP)/csrc" --shared zip_bridge.cu -o "$(BUILD)/zip.so"
