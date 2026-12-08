CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra

all: rf rf_b tests_b

rf: main.cpp data.cpp data.h
	$(CXX) $(CXXFLAGS) main.cpp data.cpp -o rf

rf_b: main_b.cpp data.cpp data.h evaluation.cpp evaluation.h kmeans.cpp kmeans.h knn.cpp knn.h vote.cpp vote.h
	$(CXX) $(CXXFLAGS) main_b.cpp data.cpp evaluation.cpp kmeans.cpp knn.cpp vote.cpp -o rf_b

tests_b: tests_b.cpp data.cpp data.h evaluation.cpp evaluation.h kmeans.cpp kmeans.h knn.cpp knn.h vote.cpp vote.h
	$(CXX) $(CXXFLAGS) tests_b.cpp data.cpp evaluation.cpp kmeans.cpp knn.cpp vote.cpp -o tests_b

test: tests_b
	./tests_b

clean:
	rm -f rf rf_b tests_b

.PHONY: all test clean
