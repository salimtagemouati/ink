CXX ?= c++
CXXFLAGS ?= -O3 -DNDEBUG
FLAGS = -std=c++20 -Wall -Wextra -Wpedantic -Isrc
ifeq ($(shell uname),Darwin)
  FLAGS += -DACCELERATE_NEW_LAPACK
  LIBS = -framework Accelerate
endif
HEADERS = $(wildcard src/*.hpp)
.PHONY: all test sanitize metal train serve bench clean
all: bin/ink
bin:
	mkdir -p bin
bin/ink: src/main.cpp $(HEADERS) | bin
	$(CXX) $(FLAGS) $(CXXFLAGS) $< -o $@ $(LIBS)
bin/tests: tests/tests.cpp $(HEADERS) | bin
	$(CXX) $(FLAGS) $(CXXFLAGS) $< -o $@ $(LIBS)
test: bin/tests bin/ink
	bin/tests
	python3 tests/integration.py
sanitize: | bin
	$(CXX) $(FLAGS) -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer tests/tests.cpp -o bin/sanitize $(LIBS)
	bin/sanitize
metal: | bin
	$(CXX) $(FLAGS) -O3 -fobjc-arc src/metal.mm -o bin/metal $(LIBS) -framework Foundation -framework Metal
	bin/metal
train: bin/ink
	bin/ink train
bench: bin/ink
	bin/ink bench
serve: bin/ink
	python3 web/server.py
clean:
	rm -rf bin

.PHONY: reproduce
reproduce: bin/ink
	python3 tests/reproduce.py

PYTHON ?= python3
.PHONY: oracle
bin/oracle: tests/oracle.cpp $(HEADERS) | bin
	$(CXX) $(FLAGS) $(CXXFLAGS) $< -o $@ $(LIBS)
oracle: bin/oracle
	$(PYTHON) tests/oracle.py
	$(PYTHON) tests/validation.py

.PHONY: micro
micro: bin/micro
	bin/micro
bin/micro: tools/micro.cpp $(HEADERS) | bin
	$(CXX) $(FLAGS) $(CXXFLAGS) $< -o $@ $(LIBS)

.PHONY: tsan
tsan: | bin
	$(CXX) $(FLAGS) -O1 -g -fsanitize=thread tests/tests.cpp -o bin/tsan $(LIBS)
	bin/tsan

.PHONY: scale
scale: bin/ink
	$(PYTHON) tools/scale.py
