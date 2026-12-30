BUILD ?= build
NVCC ?= nvcc
ARCH ?= sm_90
NVFLAGS = -std=c++17 -arch=$(ARCH) -O3 -lineinfo -Xcompiler=-fPIC
CXXFLAGS += -std=c++17 -O3 -Wall -Wextra -fPIC
PYTHON ?= python3

COMMON = common/problem.cuh common/stream.cuh common/operand.cuh
BASELINES = baselines/dense.cu baselines/direct12.cu

.PHONY: all test test-cpu test-gpu
all: $(BUILD)/pack.so $(BUILD)/decode.so

$(BUILD):
	mkdir -p "$@"

$(BUILD)/pack.so: codec/pack.cpp codec/direct12.hpp Makefile | $(BUILD)
	$(CXX) $(CXXFLAGS) -shared $< -o "$@"

$(BUILD)/decode.so: $(BASELINES) $(COMMON) codec/direct12.cuh baselines/reference.cuh Makefile | $(BUILD)
	$(NVCC) $(NVFLAGS) -I. --shared $(BASELINES) -o "$@"

test-cpu:
	$(PYTHON) -B -m unittest discover -s tests

test-gpu: all
	$(PYTHON) -B -m tests.verify_gpu --build "$(BUILD)"

test: test-cpu test-gpu
