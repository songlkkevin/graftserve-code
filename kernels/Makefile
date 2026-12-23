BUILD ?= build
NVCC ?= nvcc
ARCH ?= sm_90
NVFLAGS = -std=c++17 -arch=$(ARCH) -O3 -lineinfo -Xcompiler=-fPIC
CXXFLAGS += -std=c++17 -O3 -Wall -Wextra -fPIC

.PHONY: all test
all: $(BUILD)/pack.so $(BUILD)/decode.so

$(BUILD):
	mkdir -p $@

$(BUILD)/pack.so: pack.cpp width.hpp root12.hpp anchor.hpp byte.hpp ans_byte.hpp ans_pair.hpp ans_register.hpp ../compression/codec.cpp ../compression/t2.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) -shared pack.cpp ../compression/codec.cpp -o $@

$(BUILD)/decode.so: decode.cu operand.cuh problem.cuh stream.cuh vector.cuh block.cuh prefetch.cuh zip_root.cuh | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared decode.cu -lcublas -o $@

.PHONY: width
width: $(BUILD)/pack.so $(BUILD)/width.so
$(BUILD)/width.so: width.cu width.cuh operand.cuh problem.cuh stream.cuh | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared width.cu -o $@

.PHONY: hopper
hopper: $(BUILD)/hopper.so
$(BUILD)/hopper.so: hopper.cu problem.cuh stream.cuh | $(BUILD)
	$(NVCC) -std=c++17 -arch=sm_90a -O3 -lineinfo -Xcompiler=-fPIC --shared hopper.cu -o $@

test: all
	python3 -B -m unittest discover -s .
	python3 -B verify_gpu.py --build $(BUILD)

.PHONY: zipserv zip-cpu
ZIP ?= ../ZipServ
zip-cpu: | $(BUILD)
	python3 -B zipserv_build.py --cpu "$(ZIP)" "$(BUILD)/zip_api_cpu.hpp"
	$(CXX) $(CXXFLAGS) -shared -isystem "$(BUILD)" zip_cpu.cpp -o "$(BUILD)/zip_cpu.so"

zipserv: | $(BUILD)
	python3 -B zipserv_build.py "$(ZIP)" "$(BUILD)/zip_api_121.cu"
	$(NVCC) $(NVFLAGS) --use_fast_math -I"$(BUILD)" -I"$(ZIP)/csrc" --shared zip_bridge.cu -o "$(BUILD)/zip.so"

.PHONY: bandwidth
bandwidth: all width $(BUILD)/bandwidth.so
$(BUILD)/bandwidth.so: bandwidth.cu problem.cuh operand.cuh stripe.cuh stream.cuh | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared bandwidth.cu -o $@

.PHONY: joint
joint: bandwidth $(BUILD)/joint.so
$(BUILD)/joint.so: joint.cu joint_codec.cuh problem.cuh operand.cuh stripe.cuh stream.cuh | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared joint.cu -o $@

.PHONY: subset
subset: joint $(BUILD)/subset.so
$(BUILD)/subset.so: subset.cu joint_codec.cuh problem.cuh operand.cuh stripe.cuh stream.cuh | $(BUILD)
	$(NVCC) $(NVFLAGS) --shared subset.cu -o $@
