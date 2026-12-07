CXX      := g++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Wpedantic -Wunused -Iinclude
SANFLAGS := -std=c++20 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Iinclude

.PHONY: all test sanitize mutate run bench data audit-asm clean

all: build/qpu_vm build/live_property_suite build/bench_qft

build:
	mkdir -p build

build/qpu_vm: src/main.cpp include/qpu/*.hpp | build
	$(CXX) $(CXXFLAGS) src/main.cpp -o $@

build/live_property_suite: tests/live_property_suite.cpp include/qpu/*.hpp | build
	$(CXX) $(CXXFLAGS) tests/live_property_suite.cpp -o $@

build/bench_qft: benchmarks/bench_qft.cpp include/qpu/*.hpp | build
	$(CXX) $(CXXFLAGS) benchmarks/bench_qft.cpp -o $@

build/live_property_suite_san: tests/live_property_suite.cpp include/qpu/*.hpp | build
	$(CXX) $(SANFLAGS) tests/live_property_suite.cpp -o $@

test: build/live_property_suite build/qpu_vm
	./build/live_property_suite
	python3 tests/live_fuzz_oracle.py

sanitize: build/live_property_suite_san
	./build/live_property_suite_san

mutate:
	python3 tests/run_mutation_suite.py --export-csv

run: build/qpu_vm
	./build/qpu_vm

bench: build/bench_qft
	./build/bench_qft

data: build/qpu_vm build/bench_qft
	./build/qpu_vm --export-csv
	./build/bench_qft > data/qft_scaling_bench.csv
	python3 benchmarks/bench_numpy_qft.py > data/qft_numpy_bench.csv

audit-asm:
	bash benchmarks/audit_compiler.sh

clean:
	rm -rf build
