BUILD ?= build
NVCC ?= nvcc
ARCH ?= sm_90
NVFLAGS = -std=c++17 -arch=$(ARCH) -O3 -lineinfo -Xcompiler=-fPIC
CXXFLAGS += -std=c++17 -O3 -Wall -Wextra -fPIC
PYTHON ?= python3

COMMON = common/problem.cuh common/stream.cuh common/operand.cuh
JOINT = $(COMMON) common/stripe.cuh codec/layout.cuh codec/direct12.cuh codec/u8s.cuh decode/inputs.cuh
BASELINES = baselines/cublas.cu baselines/dense.cu baselines/direct12.cu

# Stable library names for callers. joint.so owns both bank conversion and Full.
.PHONY: all subset joint test test-cpu
all: subset
subset: joint $(BUILD)/subset.so
joint: $(BUILD)/pack.so $(BUILD)/decode.so $(BUILD)/joint.so

$(BUILD):
	mkdir -p "$@"

$(BUILD)/pack.so: codec/pack.cpp codec/direct12.hpp codec/u8s.hpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) -shared $< -o "$@"

$(BUILD)/decode.so: $(BASELINES) $(COMMON) codec/direct12.cuh baselines/reference.cuh Makefile | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. --shared $(BASELINES) -lcublas -o "$@"

$(BUILD)/joint.so: decode/full.cu codec/layout.cu $(JOINT) Makefile | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. --shared $(filter %.cu,$^) -o "$@"

$(BUILD)/subset.so: decode/selective.cu $(JOINT) Makefile | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. --shared $< -o "$@"

test-cpu:
	$(PYTHON) -B -m unittest discover -s tests

test: all test-cpu
	$(PYTHON) -B -m tests.verify_gpu --build "$(BUILD)"
	$(PYTHON) -B -m tests.verify_joint --build "$(BUILD)"
	$(PYTHON) -B -m tests.verify_subset --build "$(BUILD)"

# Optional upstream baseline. Each target generates its own adapter headers.
.PHONY: zipserv zip-cpu
ZIP ?= ../ZipServ
zip-cpu: | $(BUILD)
	mkdir -p "$(BUILD)/zip-cpu"
	$(PYTHON) -B baselines/zipserv_build.py --cpu "$(ZIP)" "$(BUILD)/zip-cpu/zip_api_cpu.hpp"
	$(CXX) $(CXXFLAGS) -shared -isystem "$(BUILD)/zip-cpu" baselines/zip_cpu.cpp -o "$(BUILD)/zip_cpu.so"

zipserv: | $(BUILD)
	$(PYTHON) -B baselines/zipserv_build.py "$(ZIP)" "$(BUILD)/zip_api_121.cu"
	$(NVCC) $(NVFLAGS) --use_fast_math -I"$(BUILD)" -I"$(ZIP)/csrc" --shared baselines/zipserv.cu -o "$(BUILD)/zip.so"
